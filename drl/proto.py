"""Shared protocol between Godot and Python.

Transport: newline-delimited JSON over TCP (Godot listens, Python connects).

Envelope contract — every reply Godot sends carries two fields:
    {"ok": 1, "type": "<pong|reset|step|hud|bye>", ...payload}
    {"ok": 0, "type": "err", "msg": "..."}          (failures)
Python validates both fields in GodotEnv._rpc() for every command.
The step payload (godot/env.gd::last) is wrapped by godot/main.gd::_send_step.

The optional "stats" field on a "hud" command carries structured training
telemetry (see GodotEnv.send_stats) — older HUDs that only read "text"
keep working, so the protocol stays backward compatible.

Constants mirror godot/env.gd — keep the two files in sync.
"""

from __future__ import annotations

import json
import socket

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

# --- mirrors of godot/env.gd ---
DECIM = 4                 # physics ticks per env step
PHYS_HZ = 60.0
DT = DECIM / PHYS_HZ      # seconds per env step
FORCE = 20.0              # N at full action
MAX_V = 6.0               # m/s speed cap
MAX_STEPS = 300           # episode step limit
SUCCESS = 0.55            # default goal reach radius (m)
OBS_SCALE = 8.0
VEL_SCALE = 4.0
R_PROGRESS = 4.0
R_TIME = -0.02
R_GOAL = 8.0

# --- 8-level curriculum (mirrors godot/env.gd) ---
# half-range of start/goal placement per level
LEVELS = {
    1: 2.5, 2: 5.0, 3: 7.5, 4: 5.0,
    5: 7.5, 6: 7.5, 7: 7.5, 8: 7.5,
}
# minimum start-to-goal distance per level
MIN_SEP = {
    1: 1.5, 2: 3.0, 3: 5.0, 4: 3.0,
    5: 4.0, 6: 5.0, 7: 6.0, 8: 6.5,
}
# goal reach radius per level (precision levels are smaller)
SUCCESS_R = {
    1: 0.55, 2: 0.55, 3: 0.55, 4: 0.32,
    5: 0.55, 6: 0.55, 7: 0.40, 8: 0.33,
}
# static obstacle count per level (levels 1-4: none)
OBSTACLE_COUNT = {1: 0, 2: 0, 3: 0, 4: 0, 5: 1, 6: 3, 7: 2, 8: 4}
LEVEL_NAMES = {
    1: "First Contact",
    2: "Distance Training",
    3: "Directional Control",
    4: "Precision",
    5: "Navigation",
    6: "Obstacle Course",
    7: "Advanced Navigation",
    8: "Final Challenge",
}
NUM_LEVELS = 8

OBS_DIM = 6
ACTION_DIM = 2


def encode(msg: dict) -> bytes:
    """Serialize one message as a JSON line."""
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")


def goal_dist(px: float, pz: float, gx: float, gz: float) -> float:
    return float(((gx - px) ** 2 + (gz - pz) ** 2) ** 0.5)


def compute_obs(
    px: float, pz: float, vx: float, vz: float, gx: float, gz: float
) -> list[float]:
    """6-dim observation: goal offset, velocity, distance, speed (all clipped)."""
    d = goal_dist(px, pz, gx, gz)
    dx = max(-1.0, min(1.0, (gx - px) / OBS_SCALE))
    dz = max(-1.0, min(1.0, (gz - pz) / OBS_SCALE))
    nvx = max(-1.0, min(1.0, vx / VEL_SCALE))
    nvz = max(-1.0, min(1.0, vz / VEL_SCALE))
    nd = max(0.0, min(1.0, d / OBS_SCALE))
    sp = max(0.0, min(1.0, ((vx * vx + vz * vz) ** 0.5) / VEL_SCALE))
    return [dx, dz, nvx, nvz, nd, sp]


class LineSock:
    """Buffered newline-delimited JSON over a connected socket."""

    def __init__(self, sock: socket.socket, timeout: float = 15.0):
        self.sock = sock
        self.timeout = timeout
        self.buf = bytearray()

    def send(self, msg: dict) -> None:
        self.sock.sendall(encode(msg))

    def recv(self, timeout: float | None = None) -> dict:
        """Read one message; raises ConnectionError on EOF, TimeoutError on stall."""
        t = self.timeout if timeout is None else timeout
        old = self.sock.gettimeout()
        self.sock.settimeout(t)
        try:
            while True:
                i = self.buf.find(b"\n")
                if i >= 0:
                    line = bytes(self.buf[:i])
                    del self.buf[: i + 1]
                    msg = json.loads(line.decode("utf-8"))
                    if not isinstance(msg, dict):
                        raise ConnectionError("non-object message")
                    return msg
                chunk = self.sock.recv(4096)
                if not chunk:
                    raise ConnectionError("connection closed by peer")
                self.buf.extend(chunk)
        finally:
            self.sock.settimeout(old)
