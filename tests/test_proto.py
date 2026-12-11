"""Protocol unit tests: framing, observation math, Godot<->Python const sync."""

import re
import socket
import threading
from pathlib import Path

import pytest

from drl import proto

GD_ENV = Path(proto.__file__).resolve().parent.parent / "godot" / "env.gd"


def test_encode_is_json_line():
    data = proto.encode({"cmd": "step", "action": [0.1, -0.2]})
    assert data.endswith(b"\n")
    assert data.count(b"\n") == 1


def test_linesock_roundtrip():
    a, b = socket.socketpair()
    ls = proto.LineSock(a, timeout=2.0)
    got = {}

    def reader():
        got["msg"] = ls.recv()

    t = threading.Thread(target=reader)
    t.start()
    b.sendall(proto.encode({"cmd": "ping"}) + proto.encode({"cmd": "bye"}))
    t.join(timeout=3.0)
    assert got["msg"] == {"cmd": "ping"}
    assert ls.recv(timeout=2.0) == {"cmd": "bye"}
    a.close()
    b.close()


def test_linesock_eof_raises():
    a, b = socket.socketpair()
    ls = proto.LineSock(a, timeout=2.0)
    b.close()
    with pytest.raises(ConnectionError):
        ls.recv()
    a.close()


def test_compute_obs_bounds():
    obs = proto.compute_obs(100.0, -100.0, 50.0, -50.0, 0.0, 0.0)
    assert len(obs) == proto.OBS_DIM
    assert all(-1.0 <= v <= 1.0 for v in obs)
    # goal at origin, agent at origin -> dx=dz=d=0
    obs0 = proto.compute_obs(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert obs0 == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def test_goal_dist():
    assert proto.goal_dist(0.0, 0.0, 3.0, 4.0) == pytest.approx(5.0)


def _gd_scalars(text: str) -> dict:
    out = {}
    for m in re.finditer(r"(?:const|var)\s+(\w+)\s*:=\s*(-?\d+\.?\d*)", text):
        out[m.group(1)] = float(m.group(2))
    return out


def _gd_pairs(text: str, name: str) -> dict:
    m = re.search(rf"const {name} := \{{([^}}]+)\}}", text)
    assert m, f"{name} not found in godot/env.gd"
    pairs = {}
    for part in m.group(1).split(","):
        k, v = part.split(":")
        pairs[int(k.strip())] = float(v.strip())
    return pairs


def _gd_str_pairs(text: str, name: str) -> dict:
    m = re.search(rf"const {name} := \{{([^}}]+)\}}", text)
    assert m, f"{name} not found"
    out = {}
    for part in m.group(1).split(","):
        k, v = part.split(":", 1)
        out[int(k.strip())] = v.strip().strip('"')
    return out


def test_constants_match_godot():
    """Python and Godot must mirror the same simulation constants."""
    text = open(GD_ENV, encoding="utf-8").read()
    gd = _gd_scalars(text)
    for key in (
        "DECIM",
        "FORCE",
        "MAX_V",
        "SUCCESS",
        "OBS_SCALE",
        "VEL_SCALE",
        "R_PROGRESS",
        "R_TIME",
        "R_GOAL",
        "max_steps",
    ):
        assert key in gd, f"{key} missing in godot/env.gd"
        assert float(gd[key]) == pytest.approx(float(getattr(proto, key.upper()))), key
    assert _gd_pairs(text, "LEVELS") == {k: float(v) for k, v in proto.LEVELS.items()}
    assert _gd_pairs(text, "MIN_SEP") == {k: float(v) for k, v in proto.MIN_SEP.items()}
    assert _gd_pairs(text, "SUCCESS_R") == {
        k: float(v) for k, v in proto.SUCCESS_R.items()
    }
    assert _gd_pairs(text, "OBSTACLE_COUNT") == {
        k: float(v) for k, v in proto.OBSTACLE_COUNT.items()
    }
    # level names must match on every surface the user reads
    assert _gd_str_pairs(text, "LEVEL_NAMES") == proto.LEVEL_NAMES
    ui_text = (GD_ENV.parent / "ui.gd").read_text(encoding="utf-8")
    assert _gd_str_pairs(ui_text, "LEVEL_NAMES") == proto.LEVEL_NAMES
