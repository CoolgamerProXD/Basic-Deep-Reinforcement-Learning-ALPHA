"""Mock Godot server: same TCP protocol, simplified point-mass physics.

Lets the full Python stack (protocol, Gymnasium env, PPO training, tests)
run without a Godot binary. Mirrors godot/env.gd: same level system,
success radii, seeded start/goal sampling and static obstacles (as
circles instead of boxes). Physics: force -> velocity with damping,
speed cap, goal distance in the XZ plane.
"""

from __future__ import annotations

import json
import random
import socket
import threading

from . import proto

DAMP = 0.92          # velocity retained per env step
WALL = 7.9           # arena half-size (walls at +-8)
OBST_R = 0.5         # obstacle radius (m)
OBST_CONTACT = 0.75  # cube-center distance at contact (obst radius + half cube)


class MockGodot:
    def __init__(self, host: str = "127.0.0.1", port: int = 0):
        self.host = host
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((host, port))
        self.port = self._srv.getsockname()[1]
        self._srv.listen(2)
        self._srv.settimeout(0.2)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_stats: dict | None = None  # captured from "hud" (for tests)

    def start(self) -> "MockGodot":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    # --- server loop ----------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except (OSError, socket.timeout):
                continue
            try:
                self._serve(conn)
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def _serve(self, conn: socket.socket) -> None:
        conn.settimeout(0.3)
        buf = bytearray()
        # sim state
        rng = random.Random(0)
        level = 1
        px = pz = vx = vz = 0.0
        gx = gz = 0.0
        obst: list[tuple[float, float]] = []
        steps = 0
        ep_ret = 0.0
        prev_d = 0.0

        def send(obj: dict) -> None:
            conn.sendall(proto.encode(obj))

        def obstacle_ok(x: float, z: float, placed) -> bool:
            if proto.goal_dist(px, pz, x, z) < 1.7:
                return False
            if proto.goal_dist(gx, gz, x, z) < 1.6:
                return False
            for qx, qz in placed:
                if proto.goal_dist(x, z, qx, qz) < 1.8:
                    return False
            return True

        while not self._stop.is_set():
            try:
                chunk = conn.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                i = buf.find(b"\n")
                if i < 0:
                    break
                line = bytes(buf[:i])
                del buf[: i + 1]
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line.decode("utf-8"))
                except (ValueError, UnicodeDecodeError):
                    send({"ok": 0, "type": "err", "msg": "bad json"})
                    continue
                if not isinstance(msg, dict):
                    continue
                cmd = msg.get("cmd")

                if cmd == "ping":
                    send({"ok": 1, "type": "pong"})
                elif cmd == "hud":
                    self.last_stats = msg.get("stats")
                    send({"ok": 1, "type": "hud"})
                elif cmd == "bye":
                    send({"ok": 1, "type": "bye"})
                    return
                elif cmd == "reset":
                    level = max(1, min(proto.NUM_LEVELS, int(msg.get("level", 1))))
                    seed = int(msg.get("seed", 0))
                    rng = random.Random(seed)
                    half = proto.LEVELS[level]
                    sep = proto.MIN_SEP[level]
                    for _ in range(64):
                        px = rng.uniform(-half, half)
                        pz = rng.uniform(-half, half)
                        gx = rng.uniform(-half, half)
                        gz = rng.uniform(-half, half)
                        if proto.goal_dist(px, pz, gx, gz) >= sep:
                            break
                    # obstacles AFTER start/goal draws (levels 1-4: none,
                    # so their seeded scenarios stay baseline-identical)
                    obst = []
                    want = proto.OBSTACLE_COUNT[level]
                    for _ in range(want):
                        x = z = 0.0
                        ok = False
                        for _try in range(40):
                            x = rng.uniform(-6.4, 6.4)
                            z = rng.uniform(-6.4, 6.4)
                            if obstacle_ok(x, z, obst):
                                ok = True
                                break
                        if not ok:
                            for sx, sz in (
                                (4.5, 4.5), (-4.5, 4.5),
                                (-4.5, -4.5), (4.5, -4.5), (0.0, 4.5),
                            ):
                                if obstacle_ok(sx, sz, obst):
                                    x, z, ok = sx, sz, True
                                    break
                        if not ok:
                            dx, dz = x - gx, z - gz
                            n = (dx * dx + dz * dz) ** 0.5 or 1.0
                            x, z = gx + dx / n * 2.2, gz + dz / n * 2.2
                        obst.append((x, z))
                    vx = vz = 0.0
                    steps = 0
                    ep_ret = 0.0
                    prev_d = proto.goal_dist(px, pz, gx, gz)
                    send(
                        {
                            "ok": 1,
                            "type": "reset",
                            "obs": proto.compute_obs(px, pz, vx, vz, gx, gz),
                            "dist": prev_d,
                        }
                    )
                elif cmd == "step":
                    a = msg.get("action", [0.0, 0.0])
                    if not isinstance(a, (list, tuple)) or len(a) < 2:
                        send({"ok": 0, "type": "err", "msg": "bad action"})
                        continue
                    a0 = max(-1.0, min(1.0, float(a[0])))
                    a1 = max(-1.0, min(1.0, float(a[1])))
                    # point-mass with damping (approximates the Godot cube)
                    vx = (vx + a0 * proto.FORCE * proto.DT) * DAMP
                    vz = (vz + a1 * proto.FORCE * proto.DT) * DAMP
                    sp = (vx * vx + vz * vz) ** 0.5
                    if sp > proto.MAX_V:
                        vx, vz = vx / sp * proto.MAX_V, vz / sp * proto.MAX_V
                    px += vx * proto.DT
                    pz += vz * proto.DT
                    # static obstacles: push the cube back out + kill inward speed
                    for ox, oz in obst:
                        dx = px - ox
                        dz = pz - oz
                        d = (dx * dx + dz * dz) ** 0.5
                        if d < OBST_CONTACT:
                            if d < 1e-6:
                                dx, dz, d = 1.0, 0.0, 1.0
                            nx, nz = dx / d, dz / d
                            px = ox + nx * OBST_CONTACT
                            pz = oz + nz * OBST_CONTACT
                            vn = vx * nx + vz * nz
                            if vn < 0.0:
                                vx -= nx * vn * 1.3
                                vz -= nz * vn * 1.3
                    # arena walls (soft bounce)
                    if abs(px) > WALL:
                        px = max(-WALL, min(WALL, px))
                        vx *= -0.3
                    if abs(pz) > WALL:
                        pz = max(-WALL, min(WALL, pz))
                        vz *= -0.3
                    steps += 1
                    d = proto.goal_dist(px, pz, gx, gz)
                    r = proto.R_PROGRESS * (prev_d - d) + proto.R_TIME
                    term = d < proto.SUCCESS_R[level]
                    if term:
                        r += proto.R_GOAL
                    prev_d = d
                    ep_ret += r
                    trunc = steps >= proto.MAX_STEPS and not term
                    send(
                        {
                            "ok": 1,
                            "type": "step",
                            "obs": proto.compute_obs(px, pz, vx, vz, gx, gz),
                            "reward": r,
                            "term": term,
                            "trunc": trunc,
                            "dist": d,
                            "steps": steps,
                            "ret": ep_ret,
                        }
                    )
                else:
                    send({"ok": 0, "type": "err", "msg": "unknown cmd"})
