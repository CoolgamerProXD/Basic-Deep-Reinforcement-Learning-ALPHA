"""PPO training with a distance curriculum (Stable-Baselines3).

Usage:
    python -m drl.train                # spawns Godot headless, trains
    python -m drl.train --no-spawn     # attach to a manually started Godot
    python -m drl.train --mock         # train against the Python mock server
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from . import gproc, proto
from .env import GodotEnv
from .mock import MockGodot

ROOT = Path(__file__).resolve().parent.parent


def evaluate(model, env: GodotEnv, eps: int, seed0: int, level: int) -> dict:
    """Run `eps` deterministic episodes on unseen random scenarios."""
    succ = 0
    dists: list[float] = []
    rets: list[float] = []
    lens: list[int] = []
    for i in range(eps):
        obs, info = env.reset(options={"seed": seed0 + i, "level": level})
        done = False
        ret = 0.0
        n = 0
        term = False
        last_dist = info["dist"]
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            ret += r
            n += 1
            last_dist = info["dist"]
            done = term or trunc
        succ += int(term)
        dists.append(last_dist)
        rets.append(ret)
        lens.append(n)
    return {
        "episodes": eps,
        "success": succ / max(1, eps),
        "avg_dist": float(np.mean(dists)),
        "min_dist": float(np.min(dists)),
        "avg_ret": float(np.mean(rets)),
        "avg_len": float(np.mean(lens)),
    }


def make_stats(
    mode: str,
    level: int,
    m: dict,
    steps: int,
    success_hist: list,
    best_dist: float,
) -> dict:
    """Assemble the HUD telemetry payload from real metrics only.

    Every field maps 1:1 to an evaluation result or a training counter —
    nothing here is smoothed, invented, or derived from a single episode.
    `mastery` is the latest evaluation success rate on the current level.
    """
    return {
        "mode": mode,
        "level": int(level),
        "level_name": proto.LEVEL_NAMES.get(level, "?"),
        "success": float(m["success"]),
        "success_hist": [float(x) for x in success_hist][-30:],
        "avg_ret": float(m["avg_ret"]),
        "avg_dist": float(m["avg_dist"]),
        "best_dist": float(best_dist) if best_dist != float("inf") else 0.0,
        "steps": int(steps),
        "mastery": float(m["success"]),
        "eval_eps": int(m["episodes"]),
    }


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="PPO training for the Godot cube agent")
    ap.add_argument("--host", default=proto.DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=proto.DEFAULT_PORT)
    ap.add_argument("--no-spawn", action="store_true",
                    help="attach to an already-running Godot (visible sim)")
    ap.add_argument("--mock", action="store_true",
                    help="use the built-in Python mock server instead of Godot")
    ap.add_argument("--godot", default=None, help="path to the Godot binary")
    ap.add_argument("--ts", type=float, default=4.0,
                    help="Godot time scale for headless speed-up")
    ap.add_argument("--chunk", type=int, default=4096,
                    help="training steps between evaluations")
    ap.add_argument("--per-level", type=int, default=60000,
                    help="max training steps per curriculum level")
    ap.add_argument("--eval-eps", type=int, default=20)
    ap.add_argument("--thresh", type=float, default=0.8,
                    help="eval success rate required to advance a level")
    ap.add_argument("--levels", type=int, default=8,
                    help="number of curriculum levels (1-8)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models")
    ap.add_argument("--n-steps", type=int, default=512)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--force-next", action="store_true",
                    help="continue to the next level even if the current one "
                         "was not passed (for smoke tests)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    mock: MockGodot | None = None
    proc = None
    env: GodotEnv | None = None
    port = args.port

    try:
        if args.mock:
            mock = MockGodot(
                port=args.port if args.port != proto.DEFAULT_PORT else 0
            ).start()
            port = mock.port
            print(f"[train] mock godot on port {port}")
        elif not args.no_spawn:
            if args.godot:
                import os

                os.environ["GODOT_BIN"] = args.godot
            try:
                proc = gproc.spawn_godot(port, ts=args.ts, log_path=out / "godot.log")
                print(f"[train] spawned godot (log: {out / 'godot.log'})")
            except FileNotFoundError as e:
                print(f"[train] ERROR: {e}", file=sys.stderr)
                return 2

        env = GodotEnv(host=args.host, port=port, level=1, connect_timeout=30.0)
        env.connect()
        print(f"[train] connected to sim on {args.host}:{port}")

        model = PPO(
            "MlpPolicy",
            env,
            n_steps=args.n_steps,
            batch_size=args.batch,
            n_epochs=10,
            gamma=0.99,
            learning_rate=3e-4,
            ent_coef=0.005,
            seed=args.seed,
            verbose=1,
        )

        history_path = out / "history.json"
        history: list[dict] = []
        if history_path.exists():
            try:
                history = json.loads(history_path.read_text())
            except ValueError:
                history = []

        best_key: tuple[float, float] | None = None
        all_passed = True

        for level in range(1, args.levels + 1):
            env.set_level(level)
            lname = proto.LEVEL_NAMES.get(level, "?")
            print(f"\n=== level {level}: {lname} ===")
            level_start = model.num_timesteps
            passed = False
            # HUD history is scoped to THIS level: mixing levels would make
            # a promotion look like a learning regression. Seeded from real
            # evals recorded in history.json (previous runs included).
            prior = [e for e in history if e.get("level") == level]
            success_hist: list = [
                float(e["success"]) for e in prior
            ]  # raw eval success rate per evaluation (last 30 applied on push)
            best_dist = min(
                (float(e.get("min_dist", e["avg_dist"])) for e in prior),
                default=float("inf"),
            )  # best final distance evaluated on this level
            while True:
                model.learn(
                    total_timesteps=args.chunk,
                    reset_num_timesteps=False,
                    progress_bar=False,
                )
                model._last_obs = None  # fresh reset for eval + next chunk
                seed0 = args.seed * 1_000_000 + level * 100_000 + model.num_timesteps
                m = evaluate(model, env, args.eval_eps, seed0, level)
                entry = {
                    "level": level,
                    "level_name": lname,
                    "steps": int(model.num_timesteps),
                    "time": time.time(),
                    **m,
                }
                history.append(entry)
                _write_json(history_path, history)
                print(
                    f"  steps={entry['steps']}  success={m['success']:.0%}  "
                    f"dist={m['avg_dist']:.2f}  ret={m['avg_ret']:.1f}  "
                    f"len={m['avg_len']:.0f}"
                )
                model.save(str(out / "last"))
                key = (m["success"], -m["avg_dist"])
                if best_key is None or key > best_key:
                    best_key = key
                    model.save(str(out / "best"))
                success_hist.append(float(m["success"]))
                if m["min_dist"] < best_dist:
                    best_dist = float(m["min_dist"])
                try:
                    env.send_stats(
                        make_stats(
                            "TRAINING", level, m,
                            int(model.num_timesteps), success_hist, best_dist,
                        )
                    )
                except Exception:
                    pass
                if m["success"] >= args.thresh:
                    model.save(str(out / f"l{level}"))
                    print(f"  level {level} PASSED -> saved l{level}.zip")
                    passed = True
                    break
                if model.num_timesteps - level_start >= args.per_level:
                    break
            if not passed:
                all_passed = False
                print(
                    f"  level {level} NOT passed within {args.per_level} steps. "
                    "Check eval stats in models/history.json before changing "
                    "anything (see README, Failure Recovery)."
                )
                if not args.force_next:
                    break

        model.save(str(out / "final"))
        print(f"\n[train] done. history: {history_path}")
        print(f"[train] models in: {out.resolve()}")
        return 0 if all_passed else 1
    except ConnectionError as e:
        print(f"[train] connection failed: {e}", file=sys.stderr)
        if proc is not None and proc.poll() is not None:
            print(f"[train] godot exited with code {proc.returncode}", file=sys.stderr)
        return 2
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        gproc.stop_proc(proc)
        if mock is not None:
            mock.stop()


if __name__ == "__main__":
    sys.exit(main())
