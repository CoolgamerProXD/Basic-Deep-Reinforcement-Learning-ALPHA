"""Regression tests for the Godot<->Python wire format.

Bug being guarded: Godot's step reply used to be the raw simulation payload
(godot/env.gd::last -> obs/reward/term/trunc/dist/steps/ret) with NO ok/type
envelope, while drl/env.py::_rpc requires ok==1 and type=="step". The first
training step therefore raised "godot error" on a perfectly valid response.
The Python mock always sent the enveloped shape, which is why the rest of
the suite passed while the real Godot link crashed.

These tests replay the EXACT reply shape of the real Godot server (captured
from an actual run) through the real GodotEnv code path, and statically pin
the Godot send sites to the envelope contract.
"""

import json
import re
import socket
import threading
from pathlib import Path

import pytest

from drl import proto
from drl.env import GodotEnv
from drl.mock import MockGodot

ROOT = Path(__file__).resolve().parent.parent
GODOT = ROOT / "godot"

# Captured from a real Godot step reply: payload keys are built by
# godot/env.gd::_finish (var `last`), envelope added by godot/main.gd::_send_step.
GOLDEN_STEP = {
    "ok": 1,
    "type": "step",
    "dist": 3.68869876861572,
    "obs": [
        0.456179976463318,
        -0.0670922324061394,
        -0.00602819910272956,
        0.200687244534492,
        0.461087346076965,
        0.200777754187584,
    ],
    "ret": -0.0383887481689453,
    "reward": -0.0383887481689453,
    "steps": 1,
    "term": False,
    "trunc": False,
}
GOLDEN_RESET = {
    "ok": 1,
    "type": "reset",
    "obs": GOLDEN_STEP["obs"],
    "dist": 3.68869876861572,
}
STEP_PAYLOAD_KEYS = {"obs", "reward", "term", "trunc", "dist", "steps", "ret"}


class FakeGodot:
    """Single-client TCP server that replays Godot-shaped replies."""

    def __init__(self, step_reply: dict, reset_reply: dict | None = None):
        self.step_reply = step_reply
        self.reset_reply = dict(GOLDEN_RESET if reset_reply is None else reset_reply)
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(1)
        self.port = self._srv.getsockname()[1]
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> "FakeGodot":
        self._thread.start()
        return self

    def stop(self) -> None:
        try:
            self._srv.close()
        except OSError:
            pass

    def _run(self) -> None:
        try:
            conn, _ = self._srv.accept()
        except OSError:
            return
        with conn:
            buf = b""
            while True:
                try:
                    data = conn.recv(4096)
                except OSError:
                    return
                if not data:
                    return
                buf += data
                while b"\n" in buf:
                    line, _, buf = buf.partition(b"\n")
                    if not line.strip():
                        continue
                    msg = json.loads(line.decode("utf-8"))
                    cmd = msg.get("cmd")
                    if cmd == "ping":
                        reply = {"ok": 1, "type": "pong"}
                    elif cmd == "reset":
                        reply = dict(self.reset_reply)
                    elif cmd == "step":
                        reply = dict(self.step_reply)
                    elif cmd == "hud":
                        reply = {"ok": 1, "type": "hud"}
                    elif cmd == "bye":
                        conn.sendall(proto.encode({"ok": 1, "type": "bye"}))
                        return
                    else:
                        reply = {"ok": 0, "type": "err", "msg": "unknown cmd"}
                    conn.sendall(proto.encode(reply))


def test_env_accepts_actual_godot_format():
    """ping + reset + step + hud + bye round-trip against Godot-shaped replies."""
    fake = FakeGodot(GOLDEN_STEP).start()
    env = GodotEnv(port=fake.port, connect_timeout=5.0)
    try:
        obs, info = env.reset(seed=1)  # connect() sends ping first
        assert obs.shape == (proto.OBS_DIM,)
        assert obs.dtype == "float32"
        assert info["dist"] == pytest.approx(GOLDEN_RESET["dist"])

        obs, reward, term, trunc, info = env.step([0.1, -0.1])
        assert reward == pytest.approx(GOLDEN_STEP["reward"])
        assert term is False and trunc is False
        assert info["dist"] == pytest.approx(GOLDEN_STEP["dist"])
        assert info["steps"] == 1
        assert info["ep_ret"] == pytest.approx(GOLDEN_STEP["ret"])

        env.send_hud("training 100%")  # hud reply validated
        env.close()  # bye reply validated
        assert env._ls is None
    finally:
        fake.stop()


def test_env_still_rejects_unenveloped_reply():
    """The raw payload without ok/type must remain an error — no suppression."""
    raw = {k: v for k, v in GOLDEN_STEP.items() if k not in ("ok", "type")}
    assert set(raw) == STEP_PAYLOAD_KEYS  # exactly the buggy old format
    fake = FakeGodot(raw).start()
    env = GodotEnv(port=fake.port, connect_timeout=5.0)
    try:
        env.reset(seed=1)
        with pytest.raises(RuntimeError, match="godot error"):
            env.step([0.0, 0.0])
    finally:
        env.close()
        fake.stop()


def test_env_rejects_wrong_type_reply():
    """ok=1 but type does not match the command -> error, not silent accept."""
    wrong = dict(GOLDEN_RESET)
    wrong["type"] = "step"  # a reset answered with a step-typed reply
    fake = FakeGodot(GOLDEN_STEP, reset_reply=wrong).start()
    env = GodotEnv(port=fake.port, connect_timeout=5.0)
    try:
        with pytest.raises(RuntimeError, match="expected type"):
            env.reset(seed=1)
    finally:
        env.close()
        fake.stop()


def test_godot_send_sites_all_enveloped():
    """Every literal send({...}) site in godot/ carries ok+type, and the
    simulation payload is never put on the wire unwrapped."""
    main = (GODOT / "main.gd").read_text(encoding="utf-8")
    assert "net.send(env.last)" not in main, "raw env.last must not be sent"
    assert '"type": "step"' in main, "step reply must set type"
    assert "resp.merge(payload" in main, "step payload must be merged into envelope"

    for f in sorted(GODOT.glob("*.gd")):
        text = f.read_text(encoding="utf-8")
        for m in re.finditer(r"(?:net\.)?send\((\{[^{}]*\})\)", text):
            body = m.group(1)
            assert '"ok"' in body, f"{f.name}: reply without ok: {body}"
            assert '"type"' in body, f"{f.name}: reply without type: {body}"


def test_godot_step_payload_matches_python_expectations():
    """godot/env.gd `last` builds exactly the keys drl/env.py::step reads."""
    envgd = (GODOT / "env.gd").read_text(encoding="utf-8")
    for key in STEP_PAYLOAD_KEYS:
        assert f'"{key}"' in envgd, f"env.gd payload missing {key}"
    # the captured real reply's payload keys == what env.gd builds
    assert set(GOLDEN_STEP) - {"ok", "type"} == STEP_PAYLOAD_KEYS


def test_mock_replies_match_godot_shape():
    """The mock server must speak the identical envelope + payload shape."""
    srv = MockGodot().start()
    try:
        s = socket.create_connection(("127.0.0.1", srv.port), timeout=3)
        ls = proto.LineSock(s, timeout=3)
        ls.send({"cmd": "ping"})
        assert set(ls.recv()) == {"ok", "type"}
        ls.send({"cmd": "reset", "level": 1, "seed": 3})
        r = ls.recv()
        assert r["ok"] == 1 and r["type"] == "reset"
        assert {"obs", "dist"} <= set(r)
        ls.send({"cmd": "step", "action": [0.1, 0.1]})
        r = ls.recv()
        assert set(r) == set(GOLDEN_STEP), f"mock {set(r)} != godot {set(GOLDEN_STEP)}"
        ls.send({"cmd": "bye"})
        assert ls.recv() == {"ok": 1, "type": "bye"}
        s.close()
    finally:
        srv.stop()
