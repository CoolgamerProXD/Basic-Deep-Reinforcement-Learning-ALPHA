"""Gymnasium environment backed by the Godot simulation over TCP."""

from __future__ import annotations

import socket
import time

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import proto


class GodotEnv(gym.Env):
    """Remote-control wrapper around the running Godot scene.

    reset():  {"cmd": "reset", "level": n, "seed": s}
    step():   {"cmd": "step", "action": [a0, a1]}
    Replies carry obs / reward / term / trunc / dist.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        host: str = proto.DEFAULT_HOST,
        port: int = proto.DEFAULT_PORT,
        level: int = 1,
        timeout: float = 15.0,
        connect_timeout: float = 30.0,
    ):
        super().__init__()
        self.host = host
        self.port = port
        self.level = int(level)
        self.timeout = timeout
        self.connect_timeout = connect_timeout
        self.observation_space = spaces.Box(
            -1.0, 1.0, shape=(proto.OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            -1.0, 1.0, shape=(proto.ACTION_DIM,), dtype=np.float32
        )
        self._ls: proto.LineSock | None = None

    # --- connection -----------------------------------------------------
    def connect(self) -> None:
        if self._ls is not None:
            return
        deadline = time.time() + self.connect_timeout
        last_err: Exception | None = None
        while time.time() < deadline:
            try:
                s = socket.create_connection((self.host, self.port), timeout=3.0)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._ls = proto.LineSock(s, self.timeout)
                pong = self._rpc({"cmd": "ping"}, expect="pong")
                if pong.get("ok") != 1:
                    raise RuntimeError(f"bad ping reply: {pong}")
                return
            except OSError as e:
                last_err = e
                self._ls = None
                time.sleep(0.3)
        raise ConnectionError(
            f"could not reach Godot at {self.host}:{self.port} "
            f"within {self.connect_timeout}s: {last_err}"
        )

    def _rpc(self, msg: dict, expect: str | None = None) -> dict:
        """Send one command; validate the {ok, type} envelope Godot replies with.

        Every command (ping/reset/step/hud/bye) goes through here so all
        replies are checked the same way: ok must be 1 and type must match
        what the command promises.
        """
        if self._ls is None:
            raise ConnectionError("not connected")
        cmd = msg.get("cmd")
        self._ls.send(msg)
        resp = self._ls.recv()
        if resp.get("ok") != 1:
            raise RuntimeError(f"godot error for cmd={cmd!r}: {resp}")
        if expect is not None and resp.get("type") != expect:
            raise RuntimeError(
                f"bad reply for cmd={cmd!r}: expected type={expect!r}, got: {resp}"
            )
        return resp

    def set_level(self, level: int) -> None:
        self.level = int(level)

    # --- gym API --------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        self.connect()
        level = int(options.get("level", self.level))
        if "seed" in options:
            sd = int(options["seed"])
        else:
            sd = int(self.np_random.integers(0, 2**31 - 1))
        resp = self._rpc({"cmd": "reset", "level": level, "seed": sd}, expect="reset")
        obs = np.asarray(resp["obs"], dtype=np.float32)
        assert obs.shape == (proto.OBS_DIM,), f"bad obs shape {obs.shape}"
        info = {"dist": float(resp["dist"]), "seed": sd, "level": level}
        return obs, info

    def step(self, action):
        a = np.asarray(action, dtype=np.float32).ravel()
        if a.shape[0] != proto.ACTION_DIM:
            raise ValueError(f"expected {proto.ACTION_DIM} action dims, got {a.shape}")
        a = np.clip(a, -1.0, 1.0)
        resp = self._rpc(
            {"cmd": "step", "action": [float(a[0]), float(a[1])]}, expect="step"
        )
        obs = np.asarray(resp["obs"], dtype=np.float32)
        reward = float(resp["reward"])
        terminated = bool(resp["term"])
        truncated = bool(resp["trunc"])
        info = {
            "dist": float(resp["dist"]),
            "steps": int(resp["steps"]),
            "ep_ret": float(resp["ret"]),
        }
        return obs, reward, terminated, truncated, info

    def send_hud(self, text: str) -> None:
        """Push a status line to the Godot overlay (best effort)."""
        if self._ls is None:
            return
        try:
            self._rpc({"cmd": "hud", "text": str(text)[:200]}, expect="hud")
        except (OSError, TimeoutError, ConnectionError, RuntimeError):
            pass

    def send_stats(self, stats: dict, text: str = "") -> None:
        """Push structured training telemetry to the Godot HUD (best effort).

        `stats` is displayed verbatim by the HUD's LEARNING PROGRESS section —
        every field must be real training/evaluation data (see drl/train.py).
        The `text` field is kept for older HUDs, so the wire format stays
        backward compatible.
        """
        if self._ls is None:
            return
        try:
            self._rpc(
                {"cmd": "hud", "text": str(text)[:200], "stats": stats},
                expect="hud",
            )
        except (OSError, TimeoutError, ConnectionError, RuntimeError):
            pass

    def close(self):
        if self._ls is not None:
            try:
                # same envelope validation as every other command; shutdown
                # must never raise, so swallow any failure and close anyway
                self._rpc({"cmd": "bye"}, expect="bye")
            except (OSError, TimeoutError, ConnectionError, RuntimeError):
                pass
            try:
                self._ls.sock.close()
            except OSError:
                pass
            self._ls = None
        super().close()
