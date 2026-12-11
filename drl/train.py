"""PPO training with a distance curriculum (Stable-Baselines3).

Usage:
    python -m drl.train                # spawns Godot headless, trains
    python -m drl.train --no-spawn     # attach to a manually started Godot
    python -m drl.train --mock         # train against the Python mock server
    python -m drl.train --resume       # continue the run in models/session.json
    python -m drl.train --fresh        # explicitly start over (archives session)

Safety model:
- Checkpoints (last.zip/best.zip/l*.zip) are written only BETWEEN PPO
  updates, via tmp+replace so a failed save never corrupts the previous
  good file.
- models/session.json is the ONLY marker of a resumable session; an
  ordinary last.zip alone is never treated as one.
- Ctrl+C / SIGTERM sets a flag; the loop finishes its current safe
  operation (PPO update + evaluation + saves) and exits cleanly with
  status "stopped".
- Experiment records (experiments/<run_id>.json) are written atomically
  and never overwritten across runs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from . import analysis, exps, gproc, proto, stop
from .env import GodotEnv
from .mock import MockGodot

ROOT = Path(__file__).resolve().parent.parent


def evaluate(model, env: GodotEnv, eps: int, seed0: int, level: int) -> dict:
    """Run `eps` deterministic episodes on unseen random scenarios.

    Also derives per-episode BEHAVIOUR metrics from the observation
    stream (real simulation telemetry — the policy's inputs are not
    changed in any way):
      exact      : progress (start dist - final dist)
      lower bound: distance travelled / speeds (obs speed saturates at
                   4 m/s by VEL_SCALE clipping, so fast segments
                   underestimate — reported as >=)
      heuristic  : moving/still thresholds (0.5 / 0.15 m/s) and
                   velocity-reversal counting
    """
    succ = 0
    dists: list[float] = []
    rets: list[float] = []
    lens: list[int] = []
    beh = {
        "progress": [], "dist_travel": [], "avg_speed": [],
        "max_speed": [], "frac_moving": [], "frac_still": [],
        "reversals": [], "closing": [],
    }
    dt = proto.DT
    for i in range(eps):
        obs, info = env.reset(options={"seed": seed0 + i, "level": level})
        start_d = float(info["dist"])
        done = False
        ret = 0.0
        n = 0
        term = False
        last_dist = info["dist"]
        # behaviour accumulators
        travel = 0.0
        max_sp = 0.0
        moving = 0
        still = 0
        reversals = 0
        closing = 0
        eligible = 0
        prev_vx = prev_vz = prev_sp = 0.0
        prev_dd = float(obs[4])
        have_prev = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            ret += r
            n += 1
            last_dist = info["dist"]
            done = term or trunc
            # --- behaviour metrics from this step's observation ---
            sp = float(obs[5]) * proto.VEL_SCALE   # m/s, saturates at 4
            vx, vz = float(obs[2]), float(obs[3])
            dd = float(obs[4])
            travel += sp * dt
            if sp > max_sp:
                max_sp = sp
            if sp >= 0.5:
                moving += 1
            if sp < 0.15:
                still += 1
            if have_prev and sp >= 0.5 and prev_sp >= 0.5:
                if vx * prev_vx + vz * prev_vz < 0.0:
                    reversals += 1
            # approach consistency only where dd is unsaturated (d < 8 m)
            if have_prev and prev_dd < 1.0 and dd < 1.0:
                eligible += 1
                if dd < prev_dd:
                    closing += 1
            prev_vx, prev_vz, prev_sp, prev_dd = vx, vz, sp, dd
            have_prev = True
        succ += int(term)
        dists.append(last_dist)
        rets.append(ret)
        lens.append(n)
        beh["progress"].append(start_d - float(last_dist))
        beh["dist_travel"].append(travel)
        beh["avg_speed"].append(travel / (n * dt) if n else 0.0)
        beh["max_speed"].append(max_sp)
        beh["frac_moving"].append(moving / n if n else 0.0)
        beh["frac_still"].append(still / n if n else 0.0)
        beh["reversals"].append(float(reversals))
        beh["closing"].append((closing, eligible))

    def _mean(xs: list[float]) -> float:
        return float(np.mean(xs)) if xs else 0.0

    total_close = sum(c for c, _ in beh["closing"])
    total_elig = sum(e for _, e in beh["closing"])
    return {
        "episodes": eps,
        "success": succ / max(1, eps),
        "avg_dist": float(np.mean(dists)),
        "min_dist": float(np.min(dists)),
        "avg_ret": float(np.mean(rets)),
        "avg_len": float(np.mean(lens)),
        # --- behaviour metrics (measured/derived as documented above) ---
        "beh_progress": _mean(beh["progress"]),
        "beh_dist_travel": _mean(beh["dist_travel"]),
        "beh_avg_speed": _mean(beh["avg_speed"]),
        "beh_max_speed": _mean(beh["max_speed"]),
        "beh_frac_moving": _mean(beh["frac_moving"]),
        "beh_frac_still": _mean(beh["frac_still"]),
        "beh_reversals": _mean(beh["reversals"]),
        "beh_closing_frac": (total_close / total_elig) if total_elig else None,
    }


def make_stats(
    mode: str,
    level: int,
    m: dict,
    steps: int,
    success_hist: list,
    best_dist: float,
    *,
    run_id: str = "",
    ckpt_at: str = "",
    trend: str = "",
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
        "run_id": str(run_id),
        "ckpt_at": str(ckpt_at),
        "trend": str(trend),
    }


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def _safe_save(model, stem: Path) -> bool:
    """Save via tmp+replace: a failed save never corrupts the last good
    checkpoint (the previous file stays exactly as it was).

    The temp name must be SUFFIX-FREE: SB3 only appends ".zip" when the
    path has no extension, so "last.new" would be written as-is.
    """
    tmp = Path(str(stem) + "-new")  # e.g. models/last-new -> last-new.zip
    try:
        model.save(str(tmp))
        os.replace(str(tmp) + ".zip", str(stem) + ".zip")
        return True
    except Exception as e:  # noqa: BLE001 - must never kill training
        print(
            f"[train] checkpoint save FAILED for {stem.name}.zip: {e} "
            "- keeping previous checkpoint",
            file=sys.stderr,
        )
        try:
            Path(str(tmp) + ".zip").unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _rng_state() -> dict:
    """Capture torch/NumPy RNG state so a resumed run continues the same
    random stream where practical (best effort — never fatal)."""
    st: dict = {}
    try:
        import torch

        st["torch"] = torch.get_rng_state().numpy().tobytes().hex()
    except Exception:
        pass
    try:
        s = np.random.get_state()
        st["numpy"] = {
            "array": [int(x) for x in s[1].tolist()],
            "pos": int(s[2]),
            "has_gauss": int(s[3]),
            "cached": float(s[4]),
        }
    except Exception:
        pass
    return st


def _restore_rng(st: dict | None) -> None:
    if not st:
        return
    try:
        if "torch" in st:
            import torch

            buf = bytearray.fromhex(st["torch"])
            torch.set_rng_state(torch.frombuffer(buf, dtype=torch.uint8).clone())
    except Exception as e:  # noqa: BLE001
        print(f"[train] note: could not restore torch RNG: {e}", file=sys.stderr)
    try:
        if "numpy" in st:
            n = st["numpy"]
            np.random.set_state(
                (
                    "MT19937",
                    np.array(n["array"], dtype=np.uint32),
                    int(n["pos"]),
                    int(n["has_gauss"]),
                    float(n["cached"]),
                )
            )
    except Exception as e:  # noqa: BLE001
        print(f"[train] note: could not restore numpy RNG: {e}", file=sys.stderr)


def _session_path(out: Path) -> Path:
    return out / "session.json"


def _read_session(out: Path) -> dict | None:
    p = _session_path(out)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except ValueError:
        return None


def _write_session(out: Path, session: dict) -> None:
    session["saved_at"] = datetime.now().isoformat(timespec="seconds")
    try:
        session["rng"] = _rng_state()
    except Exception:
        pass
    _write_json(_session_path(out), session)


def _archive_session(out: Path, session: dict) -> Path:
    """--fresh must never delete the previous session: park it aside."""
    rid = str(session.get("run_id", "unknown"))
    bak = out / f"session-{rid}.json"
    n = 1
    while bak.exists():
        bak = out / f"session-{rid}-{n}.json"
        n += 1
    os.replace(_session_path(out), bak)
    return bak


def _finalize_record(rec_path: Path | None, status: str, reason: str = "", **extra) -> None:
    """Best-effort record update: tracking must never break training."""
    if rec_path is None:
        return
    try:
        exps.update_record(rec_path, status=status, status_reason=reason, **extra)
    except Exception as e:  # noqa: BLE001
        print(f"[train] warning: could not update record: {e}", file=sys.stderr)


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
                    help="training steps between evaluations (also the "
                         "automatic checkpoint interval)")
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
    ap.add_argument("--fresh", action="store_true",
                    help="start a NEW run (archives any existing session.json)")
    ap.add_argument("--resume", action="store_true",
                    help="resume the run recorded in <out>/session.json")
    ap.add_argument("--start-level", type=int, default=1,
                    help="fresh runs begin at this curriculum level")
    ap.add_argument("--total", type=int, default=0,
                    help="stop after this many total timesteps (0 = no limit)")
    ap.add_argument("--exps", default="experiments",
                    help="folder for experiment records (JSON, one per run)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.resume and args.fresh:
        print("[train] --resume and --fresh are mutually exclusive", file=sys.stderr)
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    exps_dir = Path(args.exps)

    mock: MockGodot | None = None
    proc = None
    env: GodotEnv | None = None
    port = args.port
    rec_path: Path | None = None
    session: dict | None = None
    run_id = ""
    stopper = stop.Stopper()
    stopper.install()
    started_epoch = time.time()
    started_at = datetime.now().timestamp()
    stop_now = False
    stop_reason = ""
    final_status = "error"
    final_reason = ""
    rc = 3
    level = 1               # loop variable, safe before the level loop
    base_duration = 0.0     # accumulated wall time from previous processes

    try:
        # ---- run identity: resume an existing session or start fresh ----
        existing = _read_session(out)
        if args.resume:
            if existing is None:
                print(
                    f"[train] nothing to resume: {_session_path(out)} not found.\n"
                    "        (a plain last.zip is only a model checkpoint, not a "
                    "resumable session — use --fresh to start a new run)",
                    file=sys.stderr,
                )
                return 2
            if not (out / "last.zip").exists():
                print(
                    f"[train] cannot resume: {out / 'last.zip'} missing "
                    "but session.json exists — checkpoints were deleted?",
                    file=sys.stderr,
                )
                return 2
            session = existing
            run_id = str(session["run_id"])
            start_level = int(session.get("level", 1))
            levels_passed = list(session.get("levels_passed", []))
            if int(session.get("args", {}).get("levels", args.levels)) > args.levels:
                print(
                    f"[train] warning: session was trained with "
                    f"--levels {session['args']['levels']}, current --levels "
                    f"{args.levels} — lowering the ceiling.",
                    file=sys.stderr,
                )
        else:
            if existing is not None and not args.fresh:
                print(
                    f"[train] {_session_path(out)} exists "
                    f"(run {existing.get('run_id')}, level {existing.get('level')}, "
                    f"status {existing.get('status')}).\n"
                    "        Choose:  --resume   continue that run\n"
                    "                 --fresh    start a new run (old session "
                    "archived, records kept)",
                    file=sys.stderr,
                )
                return 2
            if existing is not None and args.fresh:
                bak = _archive_session(out, existing)
                print(f"[train] previous session archived -> {bak.name}")
            run_id = exps.new_run_id(args.seed)
            start_level = max(1, min(8, args.start_level))
            levels_passed = []
            session = None  # created below, after config is final

        # ---- connect to the simulator ----
        if args.mock:
            mock = MockGodot(
                port=args.port if args.port != proto.DEFAULT_PORT else 0
            ).start()
            port = mock.port
            print(f"[train] mock godot on port {port}")
        elif not args.no_spawn:
            if args.godot:
                import os as _os

                _os.environ["GODOT_BIN"] = args.godot
            try:
                proc = gproc.spawn_godot(port, ts=args.ts, log_path=out / "godot.log")
                print(f"[train] spawned godot (log: {out / 'godot.log'})")
            except FileNotFoundError as e:
                print(f"[train] ERROR: {e}", file=sys.stderr)
                _finalize_record(None, "error")
                return 2

        env = GodotEnv(host=args.host, port=port, level=start_level,
                       connect_timeout=30.0)
        env.connect()
        print(f"[train] connected to sim on {args.host}:{port}")

        # ---- model: load (resume) or create (fresh) ----
        if args.resume:
            model = PPO.load(str(out / "last.zip"), env=env)
            _restore_rng(session.get("rng"))
            print(
                f"[train] RESUMED run {run_id} at level {start_level}, "
                f"timesteps={model.num_timesteps}"
            )
            rec_path = exps_dir / f"{run_id}.json"
            if rec_path.exists():
                rec = exps.load_record(rec_path)
                base_duration = float(rec.get("duration_s", 0.0))
                exps.update_record(
                    rec_path,
                    status="running",
                    status_reason="",
                    resumes=int(rec.get("resumes", 0)) + 1,
                )
            else:
                # record lost but session intact: rebuild minimally, honestly
                rec_path = exps.create_record(
                    exps_dir,
                    exps.new_record(
                        run_id, int(session.get("seed", args.seed)),
                        dict(session.get("args", {})),
                    ),
                )
                exps.update_record(
                    rec_path, resumes=1, status_reason="record recreated from session"
                )
            seed_eff = int(session.get("seed", args.seed))
            config = dict(session.get("args", {}))
        else:
            seed_eff = int(args.seed)
            config = {
                "levels": args.levels, "start_level": start_level,
                "chunk": args.chunk, "per_level": args.per_level,
                "eval_eps": args.eval_eps, "thresh": args.thresh,
                "n_steps": args.n_steps, "batch": args.batch,
                "seed": seed_eff, "total": args.total, "force_next": args.force_next,
                "ts": args.ts, "host": args.host, "mock": bool(args.mock),
            }
            model = PPO(
                "MlpPolicy",
                env,
                n_steps=args.n_steps,
                batch_size=args.batch,
                n_epochs=10,
                gamma=0.99,
                learning_rate=3e-4,
                ent_coef=0.005,
                seed=seed_eff,
                verbose=1,
            )
            rec_path = exps.create_record(
                exps_dir, exps.new_record(run_id, seed_eff, config)
            )
            print(f"[train] new experiment {run_id} -> {rec_path}")

        session = {
            "run_id": run_id,
            "seed": seed_eff,
            "level": start_level,
            "levels_passed": levels_passed,
            "timesteps": int(model.num_timesteps),
            "args": config,
            "model": "last.zip",
            "status": "running",
            "started_epoch": (
                float(existing.get("started_epoch", started_at))
                if args.resume and existing
                else started_at
            ),
        }
        _write_session(out, session)

        history_path = out / "history.json"
        history: list[dict] = []
        if history_path.exists():
            try:
                history = json.loads(history_path.read_text())
            except ValueError:
                history = []

        best_key: tuple[float, float] | None = None
        all_passed = True
        ckpt_at = ""
        latest_eval: dict | None = None
        best_eval_dist: float | None = None

        for level in range(start_level, args.levels + 1):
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
                if stopper.requested:
                    stop_now, stop_reason = True, f"stopped by {stopper.how}"
                    break
                model.learn(
                    total_timesteps=args.chunk,
                    reset_num_timesteps=False,
                    progress_bar=False,
                )
                model._last_obs = None  # fresh reset for eval + next chunk
                seed0 = seed_eff * 1_000_000 + level * 100_000 + model.num_timesteps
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
                # analysis: facts vs labelled heuristics (eval data only)
                level_entries = [e for e in history if e.get("level") == level]
                print("  " + analysis.summarize_line(level_entries, args.thresh))
                if _safe_save(model, out / "last"):
                    ckpt_at = datetime.now().strftime("%H:%M:%S")
                key = (m["success"], -m["avg_dist"])
                if best_key is None or key > best_key:
                    best_key = key
                    _safe_save(model, out / "best")
                success_hist.append(float(m["success"]))
                if m["min_dist"] < best_dist:
                    best_dist = float(m["min_dist"])
                latest_eval = {
                    "level": level, "success": float(m["success"]),
                    "episodes": int(m["episodes"]),
                    "avg_ret": float(m["avg_ret"]),
                    "avg_dist": float(m["avg_dist"]),
                    "min_dist": float(m["min_dist"]),
                }
                if best_eval_dist is None or m["min_dist"] < best_eval_dist:
                    best_eval_dist = float(m["min_dist"])
                # persist session + record at every safe boundary
                session.update(
                    level=level, levels_passed=levels_passed,
                    timesteps=int(model.num_timesteps), status="running",
                )
                _write_session(out, session)
                _finalize_record(
                    rec_path, "running",
                    timesteps=int(model.num_timesteps),
                    level_reached=level,
                    levels_passed=list(levels_passed),
                    latest_eval=latest_eval,
                    best_eval_dist=best_eval_dist,
                    duration_s=round(base_duration + time.time() - started_epoch, 1),
                    ckpt_at=ckpt_at or None,
                )
                trend = analysis.trend_label(level_entries)
                try:
                    env.send_stats(
                        make_stats(
                            "TRAINING", level, m,
                            int(model.num_timesteps), success_hist, best_dist,
                            run_id=run_id, ckpt_at=ckpt_at, trend=trend,
                        )
                    )
                except Exception:
                    pass
                if m["success"] >= args.thresh:
                    _safe_save(model, out / f"l{level}")
                    print(f"  level {level} PASSED -> saved l{level}.zip")
                    passed = True
                    break
                if model.num_timesteps - level_start >= args.per_level:
                    break
                if stopper.requested:
                    stop_now, stop_reason = True, f"stopped by {stopper.how}"
                    break
                if args.total and model.num_timesteps >= args.total:
                    stop_now = True
                    stop_reason = f"reached --total {args.total} timesteps"
                    break
            if stop_now:
                break
            if passed:
                if level not in levels_passed:
                    levels_passed.append(level)
                session.update(levels_passed=list(levels_passed))
                _write_session(out, session)
            else:
                all_passed = False
                print(
                    f"  level {level} NOT passed within {args.per_level} steps. "
                    "Check eval stats in models/history.json before changing "
                    "anything (see README, Failure Recovery)."
                )
                if not args.force_next:
                    break

        # ---- finalise ----
        if stop_now:
            final_status, final_reason = "stopped", stop_reason
        elif all_passed:
            final_status, final_reason = "completed", "all levels passed"
        else:
            final_status = "stopped"
            final_reason = "level budget exhausted without passing all levels"
        _safe_save(model, out / "final")
        session.update(
            timesteps=int(model.num_timesteps),
            status=final_status, status_reason=final_reason,
        )
        _write_session(out, session)
        _finalize_record(
            rec_path, final_status, final_reason,
            timesteps=int(model.num_timesteps),
            level_reached=level,
            levels_passed=levels_passed,
            latest_eval=latest_eval,
            best_eval_dist=best_eval_dist,
            duration_s=round(base_duration + time.time() - started_epoch, 1),
            ckpt_at=ckpt_at or None,
        )
        print(f"\n[train] {final_status}: {final_reason}")
        print(f"[train] history: {history_path}")
        print(f"[train] record:  {rec_path}")
        print(f"[train] session: {_session_path(out)}")
        print(f"[train] models in: {out.resolve()}")
        rc = 0 if (all_passed and not stop_now) else (0 if stop_now else 1)
        return rc
    except ConnectionError as e:
        print(f"[train] connection failed: {e}", file=sys.stderr)
        if proc is not None and proc.poll() is not None:
            print(f"[train] godot exited with code {proc.returncode}", file=sys.stderr)
        _finalize_record(rec_path, "error", f"connection failed: {e}")
        return 2
    except Exception as e:  # noqa: BLE001 - record then report
        _finalize_record(rec_path, "error", f"{type(e).__name__}: {e}",
                         error=f"{type(e).__name__}: {e}")
        raise
    finally:
        # belt & braces: an unexpected exit must not leave a stale
        # "running" record pretending the experiment is alive
        if rec_path is not None:
            try:
                cur = exps.load_record(rec_path)
                if cur.get("status") == "running":
                    _finalize_record(rec_path, "interrupted",
                                     "process exited without finalising")
            except Exception:
                pass
        if session is not None:
            try:
                if session.get("status") == "running":
                    session["status"] = "interrupted"
                    _write_session(out, session)
            except Exception:
                pass
        stopper.restore()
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
