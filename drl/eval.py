"""Independent evaluation of a trained model.

Usage:
    python -m drl.eval --model models/best.zip --level 2 --eps 50
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from stable_baselines3 import PPO

from . import gproc, proto
from .env import GodotEnv
from .mock import MockGodot
from . import analysis
from .train import _write_json, evaluate, make_stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate a trained DRL model")
    ap.add_argument("--model", required=True, help="path to a .zip model")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--eps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--host", default=proto.DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=proto.DEFAULT_PORT)
    ap.add_argument("--no-spawn", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--godot", default=None)
    ap.add_argument("--ts", type=float, default=4.0)
    ap.add_argument("--out", default="models")
    args = ap.parse_args(argv)

    model = PPO.load(args.model, device="cpu")
    out = Path(args.out)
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
        elif not args.no_spawn:
            if args.godot:
                import os

                os.environ["GODOT_BIN"] = args.godot
            proc = gproc.spawn_godot(port, ts=args.ts, log_path=out / "godot_eval.log")

        env = GodotEnv(host=args.host, port=port, connect_timeout=30.0)
        env.connect()
        t0 = time.time()
        m = evaluate(model, env, args.eps, seed0=args.seed, level=args.level)
        m.update(
            {
                "model": str(args.model),
                "level": args.level,
                "seed": args.seed,
                "wall_time_s": round(time.time() - t0, 1),
                "time": time.time(),
            }
        )
        hist_path = out / "eval_history.json"
        hist = []
        if hist_path.exists():
            try:
                hist = json.loads(hist_path.read_text())
            except ValueError:
                hist = []
        hist.append(m)
        _write_json(hist_path, hist)

        # push real telemetry to the HUD: success history for this level comes
        # from previously recorded evaluation runs (no invented numbers)
        same = [e for e in hist if e.get("level") == args.level]
        succ_hist = [float(e["success"]) for e in same][-29:]
        best = min(
            float(e.get("min_dist", e.get("avg_dist", 0.0))) for e in same
        )
        env.send_stats(
            make_stats(
                "EVALUATION", args.level, m,
                int(model.num_timesteps), succ_hist, best,
                trend=analysis.trend_label(same),
            ),
            text="independent evaluation complete",
        )

        print("\n=== evaluation ===")
        print(f"model:      {args.model}")
        print(f"level:      {args.level}")
        print(f"episodes:   {m['episodes']}")
        print(f"success:    {m['success']:.0%}")
        print(f"avg dist:   {m['avg_dist']:.2f} m")
        print(f"avg return: {m['avg_ret']:.2f}")
        print(f"avg length: {m['avg_len']:.1f} steps")
        print(f"history:    {hist_path}")
        return 0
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
