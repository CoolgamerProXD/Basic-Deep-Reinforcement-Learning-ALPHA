"""Experiment records: one JSON file per training run, never overwritten.

Records live in their own folder (default: ``experiments/``) separate from
the active training state (``models/``). Every write is atomic (tmp file +
``os.replace``), so a crash or power loss can never leave a half-written
record: the previous complete version survives on disk.

CLI (PowerShell: ``.venv\\Scripts\\python -m drl.exps list``)::

    python -m drl.exps list
    python -m drl.exps compare RUN_A RUN_B

Honesty rules encoded here:
- a record only ever contains measured values (eval metrics, counters,
  versions, timestamps) — no derived "score";
- ``compare`` refuses to present runs as equivalent when their eval
  episode counts, thresholds or PPO configurations differ — it prints
  explicit warnings instead.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import uuid
from datetime import datetime
from pathlib import Path

# a record still marked "running" after this long is flagged as likely
# interrupted (the process died without finalising it)
STALE_S = 3600.0

STATUS_NEW = "running"
CONFIG_KEYS = (
    "levels", "start_level", "chunk", "per_level", "eval_eps", "thresh",
    "n_steps", "batch", "seed", "total",
)


def _versions() -> dict:
    import importlib.metadata as md

    def ver(pkg: str) -> str:
        try:
            return md.version(pkg)
        except Exception:
            return "?"

    torch_v = "?"
    try:
        import torch

        torch_v = torch.__version__
    except Exception:
        pass
    return {
        "python": platform.python_version(),
        "sb3": ver("stable-baselines3"),
        "torch": torch_v,
    }


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def new_run_id(seed: int) -> str:
    """Unique, sortable, human-readable run id: <time>-s<seed>-<rand>."""
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{ts}-s{int(seed):04d}-{uuid.uuid4().hex[:4]}"


def _atomic_write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False), encoding="utf-8")
    os.replace(tmp, path)


def create_record(folder: Path, rec: dict) -> Path:
    """Write a brand-new record. Refuses to ever overwrite an existing one."""
    path = Path(folder) / f"{rec['run_id']}.json"
    if path.exists():
        raise FileExistsError(f"experiment record already exists: {path}")
    _atomic_write(path, rec)
    return path


def load_record(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def update_record(path: Path, **fields) -> dict:
    """Atomic read-modify-write of one record (same run only)."""
    rec = load_record(path)
    rec.update(fields)
    rec["updated"] = now_iso()
    rec["updated_epoch"] = datetime.now().timestamp()
    _atomic_write(path, rec)
    return rec


def new_record(run_id: str, seed: int, config: dict) -> dict:
    v = _versions()
    ts = now_iso()
    return {
        "run_id": run_id,
        "kind": "training",
        "created": ts,
        "updated": ts,
        "created_epoch": datetime.now().timestamp(),
        "updated_epoch": datetime.now().timestamp(),
        "status": STATUS_NEW,
        "status_reason": "",
        "seed": int(seed),
        "python": v["python"],
        "sb3": v["sb3"],
        "torch": v["torch"],
        "config": dict(config),
        "timesteps": 0,
        "level_reached": 0,
        "levels_passed": [],
        "latest_eval": None,
        "best_eval_dist": None,
        "duration_s": 0.0,
        "resumes": 0,
        "ckpt_at": None,
        "error": None,
    }


def list_records(folder: Path) -> list[dict]:
    """All records, oldest first, with stale 'running' runs annotated."""
    folder = Path(folder)
    if not folder.exists():
        return []
    out = []
    for p in sorted(folder.glob("*.json")):
        try:
            rec = load_record(p)
        except (OSError, ValueError):
            continue  # never let one bad file hide the rest
        rec["_path"] = str(p)
        age = datetime.now().timestamp() - float(rec.get("updated_epoch", 0.0))
        rec["_age_s"] = age
        rec["_stale"] = rec.get("status") == "running" and age > STALE_S
        out.append(rec)
    return out


def compare(a: dict, b: dict) -> dict:
    """Side-by-side comparison of two records with honesty warnings.

    Returns {"rows": [(label, va, vb), ...], "warnings": [str, ...]}.
    Warnings flag anything that makes the two runs NOT directly
    equivalent; the caller must display them prominently.
    """
    rows: list[tuple[str, object, object]] = []
    warnings: list[str] = []

    def row(label: str, ka, kb=None) -> None:
        kb = ka if kb is None else kb
        rows.append((label, _get(a, ka), _get(b, kb)))

    row("run id", "run_id")
    row("status", "status")
    row("seed", "seed")
    row("timesteps", "timesteps")
    row("level reached", "level_reached")
    row("levels passed", "levels_passed")
    row("duration (s)", "duration_s")
    row("latest eval success", ("latest_eval", "success"))
    row("latest eval avg dist", ("latest_eval", "avg_dist"))
    row("best eval dist", "best_eval_dist")
    row("eval episodes", ("latest_eval", "episodes"))
    row("python", "python")
    row("sb3", "sb3")
    row("torch", "torch")
    for k in CONFIG_KEYS:
        row(f"cfg {k}", ("config", k))

    # --- honesty warnings -------------------------------------------
    ea, eb = _get(a, ("latest_eval", "success")), _get(b, ("latest_eval", "success"))
    na, nb = _get(a, ("latest_eval", "episodes")), _get(b, ("latest_eval", "episodes"))
    if na is not None and nb is not None and na != nb:
        warnings.append(
            f"NOT DIRECTLY EQUIVALENT: eval episode counts differ "
            f"({na} vs {nb}) — success rates have different confidence."
        )
    ca, cb = _cfg(a), _cfg(b)
    if ca.get("thresh") != cb.get("thresh"):
        warnings.append(
            f"NOT DIRECTLY EQUIVALENT: promotion thresholds differ "
            f"({ca.get('thresh')} vs {cb.get('thresh')})."
        )
    if ca.get("levels") != cb.get("levels") or ca.get("start_level") != cb.get("start_level"):
        warnings.append(
            "NOT DIRECTLY EQUIVALENT: curriculum coverage differs "
            f"(levels {ca.get('levels')}/start {ca.get('start_level')} vs "
            f"{cb.get('levels')}/start {cb.get('start_level')})."
        )
    ppo_keys = ("n_steps", "batch", "seed")
    diff_ppo = [k for k in ppo_keys if ca.get(k) != cb.get(k)]
    if diff_ppo:
        warnings.append(
            "PPO/training configuration differs ("
            + ", ".join(f"{k}: {ca.get(k)} vs {cb.get(k)}" for k in diff_ppo)
            + ") — deliberate comparison only; nothing was auto-changed."
        )
    ta, tb = _get(a, "timesteps"), _get(b, "timesteps")
    if ta and tb and min(ta, tb) / max(ta, tb) < 0.8:
        warnings.append(
            f"training durations differ a lot ({ta} vs {tb} steps) — "
            "longer runs have simply seen more data."
        )
    la, lb = _get(a, "level_reached"), _get(b, "level_reached")
    if la != lb:
        warnings.append(
            f"curriculum progress differs (level {la} vs {lb}) — "
            "same-metric comparisons across different levels are indicative only."
        )
    if _get(a, "kind") != _get(b, "kind"):
        warnings.append("record kinds differ (training vs other).")
    if ea is None or eb is None:
        warnings.append("one run has no evaluation yet — nothing to compare.")
    return {"rows": rows, "warnings": warnings}


def _cfg(rec: dict) -> dict:
    return rec.get("config") or {}


def _get(rec: dict, key) -> object:
    if isinstance(key, tuple):
        cur: object = rec
        for k in key:
            if not isinstance(cur, dict):
                return None
            cur = cur.get(k)
        return cur
    return rec.get(key)


# --- CLI ---------------------------------------------------------------
def _fmt(v: object) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    if isinstance(v, list):
        return ",".join(str(x) for x in v) if v else "-"
    return str(v)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DRL experiment records")
    ap.add_argument("action", choices=["list", "compare"])
    ap.add_argument("ids", nargs="*", help="run ids for compare")
    ap.add_argument("--exps", default="experiments")
    args = ap.parse_args(argv)
    folder = Path(args.exps)

    if args.action == "list":
        recs = list_records(folder)
        if not recs:
            print(f"no experiment records in {folder.resolve()}")
            return 0
        hdr = f"{'run id':30} {'status':12} {'seed':>5} {'steps':>9} {'lvl':>4} {'last eval':>10} {'age':>8}"
        print(hdr)
        print("-" * len(hdr))
        for r in recs:
            status = r.get("status", "?")
            if r["_stale"]:
                status = "INTERRUPTED?"
            ev = r.get("latest_eval") or {}
            succ = f"{ev['success']:.0%}" if "success" in ev else "-"
            age_h = r["_age_s"] / 3600.0
            age = f"{age_h:.1f}h" if age_h < 48 else f"{age_h / 24:.1f}d"
            print(
                f"{r.get('run_id','?'):30} {status:12} {r.get('seed',0):>5} "
                f"{r.get('timesteps',0):>9} {r.get('level_reached',0):>4} "
                f"{succ:>10} {age:>8}"
            )
        return 0

    if args.action == "compare":
        if len(args.ids) != 2:
            print("usage: python -m drl.exps compare RUN_A RUN_B")
            return 2
        recs = {r["run_id"]: r for r in list_records(folder)}
        try:
            a = recs[args.ids[0]]
            b = recs[args.ids[1]]
        except KeyError as e:
            print(f"unknown run id: {e.args[0]}  (see 'list')")
            return 2
        res = compare(a, b)
        w = max(len(lbl) for lbl, _, _ in res["rows"])
        print(f"{'field':{w}}  {args.ids[0]:>28}  {args.ids[1]:>28}")
        print("-" * (w + 62))
        for lbl, va, vb in res["rows"]:
            print(f"{lbl:{w}}  {_fmt(va):>28}  {_fmt(vb):>28}")
        if res["warnings"]:
            print("\nEQUIVALENCE WARNINGS:")
            for wn in res["warnings"]:
                print(f"  ! {wn}")
        else:
            print("\nno equivalence warnings (same eval/config profile).")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
