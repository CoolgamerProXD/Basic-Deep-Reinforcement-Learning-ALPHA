"""Phase 3: experiment tracking, resume, graceful stop, comparison.

Covers unique run IDs, records surviving restarts, interrupted-run
flagging, atomic checkpoint saves, session round-trips, the fresh/resume
guard, curriculum-state restoration across a resume, real-data
comparisons with honesty warnings, the stop controller, behaviour
metrics, per-level analysis separation, and HUD telemetry leaving the
environment untouched.
"""

from __future__ import annotations

import json
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from drl import analysis, exps, stop as stopmod
from drl.train import (
    _read_session,
    _safe_save,
    _write_session,
    main as train_main,
)

ROOT = Path(__file__).resolve().parent.parent


# --- unique run IDs ----------------------------------------------------
def test_run_ids_unique_and_formatted():
    ids = {exps.new_run_id(7) for _ in range(50)}
    assert len(ids) == 50, "run ids must be unique"
    for rid in ids:
        assert re.fullmatch(r"\d{8}-\d{6}-s\d{4,}-[0-9a-f]{4}", rid), rid


# --- records: atomic, never overwritten, survive restart ---------------
def test_record_create_update_never_overwrite(tmp_path):
    rec = exps.new_record("r-1", 3, {"eval_eps": 10})
    path = exps.create_record(tmp_path, rec)
    assert path.exists()
    assert not list(tmp_path.glob("*.tmp")), "writes must be atomic (no tmp left)"
    with pytest.raises(FileExistsError):
        exps.create_record(tmp_path, rec)  # never overwrite an experiment
    exps.update_record(path, timesteps=123, status="stopped")
    again = exps.load_record(path)
    assert again["timesteps"] == 123 and again["status"] == "stopped"
    assert again["seed"] == 3  # original fields preserved


def test_records_carry_versions_and_config():
    rec = exps.new_record("r-v", 1, {"n_steps": 512, "eval_eps": 20})
    assert rec["python"] and rec["sb3"] and rec["torch"]
    assert rec["config"]["n_steps"] == 512
    assert rec["status"] == "running"
    assert rec["created"] and rec["updated"]


def test_interrupted_record_is_flagged(tmp_path):
    rec = exps.new_record("r-dead", 0, {})
    path = exps.create_record(tmp_path, rec)
    # simulate a process that died hours ago without finalising
    stale = dict(exps.load_record(path))
    stale["updated_epoch"] = time.time() - 7200
    exps._atomic_write(path, stale)
    listed = exps.list_records(tmp_path)
    assert len(listed) == 1
    assert listed[0]["_stale"] is True, "old 'running' record must be flagged"
    # a fresh running record is not flagged
    exps.update_record(path, updated_epoch=time.time())
    assert exps.list_records(tmp_path)[0]["_stale"] is False


# --- comparison of real data with honesty warnings ---------------------
def _mk(run_id, **over):
    rec = exps.new_record(run_id, over.pop("seed", 1), over.pop("config", {}))
    rec.update(over)
    return rec


def test_compare_identical_profile_has_no_warnings():
    a = _mk("a", latest_eval={"success": 0.9, "episodes": 20},
            config={"eval_eps": 20, "thresh": 0.8, "levels": 8,
                    "start_level": 1, "n_steps": 512, "batch": 128, "seed": 1})
    b = dict(a)
    b["run_id"] = "b"
    res = exps.compare(a, b)
    assert res["warnings"] == [], res["warnings"]
    labels = [r[0] for r in res["rows"]]
    assert "latest eval success" in labels and "cfg eval_eps" in labels


def test_compare_flags_nonequivalent_runs():
    a = _mk("a", latest_eval={"success": 0.9, "episodes": 10},
            timesteps=10000, level_reached=2,
            config={"eval_eps": 10, "thresh": 0.8, "levels": 8,
                    "start_level": 1, "n_steps": 512, "batch": 128, "seed": 1})
    b = _mk("b", latest_eval={"success": 0.9, "episodes": 50},
            timesteps=100, level_reached=8,
            config={"eval_eps": 50, "thresh": 0.6, "levels": 3,
                    "start_level": 1, "n_steps": 256, "batch": 64, "seed": 2})
    res = exps.compare(a, b)
    joined = " | ".join(res["warnings"])
    assert "NOT DIRECTLY EQUIVALENT" in joined
    assert "eval episode counts differ" in joined
    assert "thresholds differ" in joined
    assert "curriculum coverage differs" in joined
    assert "configuration differs" in joined
    assert "durations differ" in joined
    assert "curriculum progress differs" in joined


# --- checkpoint integrity ---------------------------------------------
class _BoomSave:
    def save(self, path):
        Path(str(path) + ".zip").write_text("partial garbage")
        raise OSError("disk full")


class _OkSave:
    def save(self, path):
        Path(str(path) + ".zip").write_text("FRESH MODEL DATA")


def test_safe_save_keeps_previous_on_failure(tmp_path):
    stem = tmp_path / "last"
    (tmp_path / "last.zip").write_text("GOOD OLD CHECKPOINT")
    ok = _safe_save(_BoomSave(), stem)
    assert ok is False
    assert (tmp_path / "last.zip").read_text() == "GOOD OLD CHECKPOINT", (
        "a failed save must never corrupt the previous checkpoint"
    )
    assert not list(tmp_path.glob("*-new.zip")), "temp file must be cleaned up"


def test_safe_save_success_replaces_atomically(tmp_path):
    stem = tmp_path / "last"
    (tmp_path / "last.zip").write_text("OLD")
    assert _safe_save(_OkSave(), stem) is True
    assert (tmp_path / "last.zip").read_text() == "FRESH MODEL DATA"
    assert not list(tmp_path.glob("*-new.zip"))


# --- session round-trip ------------------------------------------------
def test_session_roundtrip(tmp_path):
    s = {"run_id": "r-9", "seed": 5, "level": 3, "levels_passed": [1, 2],
         "timesteps": 4242, "args": {"levels": 8}, "status": "running"}
    _write_session(tmp_path, s)
    back = _read_session(tmp_path)
    assert back["level"] == 3 and back["levels_passed"] == [1, 2]
    assert back["run_id"] == "r-9" and back["saved_at"]
    # RNG state is captured for practical resume continuity
    assert isinstance(back.get("rng"), dict)
    assert "torch" in back["rng"] and "numpy" in back["rng"]
    assert _read_session(tmp_path / "nowhere") is None


# --- training controls: fresh / resume guards --------------------------
def _fast_args(tmp_path, extra):
    return [
        "--mock", "--chunk", "128", "--per-level", "256",
        "--eval-eps", "1", "--n-steps", "64", "--batch", "32",
        "--seed", "5", "--out", str(tmp_path),
        "--exps", str(tmp_path / "exps"),
    ] + list(extra)


def test_fresh_guard_and_archive(tmp_path):
    rc = train_main(_fast_args(tmp_path, ["--levels", "1", "--force-next"]))
    assert rc in (0, 1), rc
    assert (tmp_path / "session.json").exists()
    first_run = _read_session(tmp_path)["run_id"]

    # second plain run must REFUSE (no silent overwrite of the session)
    rc2 = train_main(_fast_args(tmp_path, ["--levels", "1", "--force-next"]))
    assert rc2 == 2
    assert _read_session(tmp_path)["run_id"] == first_run, "session untouched"

    # explicit --fresh starts a new run and ARCHIVES the old session
    rc3 = train_main(_fast_args(tmp_path, ["--levels", "1", "--force-next", "--fresh"]))
    assert rc3 in (0, 1), rc3
    assert _read_session(tmp_path)["run_id"] != first_run
    assert list(tmp_path.glob("session-*.json")), "old session must be archived"
    # experiment records of BOTH runs still exist — nothing deleted
    recs = list((tmp_path / "exps").glob("*.json"))
    assert len(recs) >= 2, "every run keeps its own record"


def test_resume_restores_curriculum_state(tmp_path):
    # run 1: two levels, hard stop at --total so it ends mid-curriculum
    rc = train_main(_fast_args(
        tmp_path,
        ["--levels", "2", "--force-next", "--total", "300"],
    ))
    assert rc == 0, f"expected clean --total stop, got {rc}"
    s1 = _read_session(tmp_path)
    assert s1["status"] == "stopped"
    assert s1["level"] == 2, f"stopped inside level {s1['level']}, not level 2"
    run1 = s1["run_id"]
    hist1 = json.loads((tmp_path / "history.json").read_text())
    rec1 = json.loads((tmp_path / "exps" / f"{run1}.json").read_text())
    assert rec1["status"] == "stopped"
    assert rec1["timesteps"] >= 300

    # run 2: resume — must continue level 2 under the SAME run id
    rc2 = train_main(_fast_args(
        tmp_path,
        ["--resume", "--levels", "2", "--force-next", "--total", "100000"],
    ))
    assert rc2 in (0, 1), rc2
    s2 = _read_session(tmp_path)
    assert s2["run_id"] == run1, "resume must keep the same experiment"
    hist2 = json.loads((tmp_path / "history.json").read_text())
    assert len(hist2) > len(hist1), "history must be appended, never truncated"
    new_entries = hist2[len(hist1):]
    assert new_entries, "resumed run must produce evaluations"
    assert all(e["level"] == 2 for e in new_entries), (
        "resumed run must continue at the saved curriculum level"
    )
    rec2 = json.loads((tmp_path / "exps" / f"{run1}.json").read_text())
    assert rec2["resumes"] == 1
    assert rec2["timesteps"] >= rec1["timesteps"]
    assert rec2["duration_s"] >= rec1["duration_s"], (
        "duration must accumulate across resumes"
    )


# --- graceful stop -----------------------------------------------------
def test_stopper_sets_flag_without_raising():
    st = stopmod.Stopper()
    st.install()
    try:
        st._handler(signal.SIGINT, None)
        assert st.requested is True and st.how == "SIGINT"
    finally:
        st.restore()
    # after restore the default disposition is back
    assert signal.getsignal(signal.SIGINT) is not st._handler


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal delivery")
def test_graceful_stop_subprocess(tmp_path):
    """Ctrl+C during training: finish the current safe operation, save,
    exit 0 with status 'stopped' — a real end-to-end check."""
    # thresh 1.1 makes level 1 un-passable on purpose, so the run is
    # guaranteed to still be training when the stop signal arrives
    cmd = [
        sys.executable, "-m", "drl.train",
        "--mock", "--chunk", "128", "--per-level", "1000000",
        "--eval-eps", "2", "--levels", "1", "--thresh", "1.1",
        "--n-steps", "64", "--batch", "32", "--total", "1000000",
        "--out", str(tmp_path), "--exps", str(tmp_path / "exps"),
    ]
    p = subprocess.Popen(
        cmd, cwd=ROOT, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True,
    )
    try:
        sess = tmp_path / "session.json"
        deadline = time.time() + 90
        while time.time() < deadline and not sess.exists():
            if p.poll() is not None:
                break
            time.sleep(0.2)
        assert sess.exists(), "training never started (no session.json)"
        time.sleep(1.5)  # ensure the handler is installed and training runs
        assert p.poll() is None, (
            "training finished before the stop signal — test config too small"
        )
        p.send_signal(signal.SIGINT)
        out, _ = p.communicate(timeout=150)
        assert p.returncode == 0, f"graceful stop must exit 0, got {p.returncode}\n{out[-3000:]}"
        s = json.loads(sess.read_text())
        assert s["status"] == "stopped", s
        recs = list((tmp_path / "exps").glob("*.json"))
        assert recs, "experiment record must exist"
        r = json.loads(recs[0].read_text())
        assert r["status"] == "stopped", r
        assert r["timesteps"] > 0
        assert (tmp_path / "last.zip").exists(), "checkpoint must be saved"
    finally:
        if p.poll() is None:
            p.kill()


# --- analysis: facts vs heuristics, per-level separation ---------------
def test_analysis_trend_and_mastery_on_real_series():
    improving = [{"success": s, "avg_ret": 1, "avg_dist": 1, "min_dist": 1,
                  "episodes": 10, "steps": 100 * i}
                 for i, s in enumerate([0.0, 0.2, 0.4, 0.6, 0.8])]
    a = analysis.analyze(improving, thresh=0.8)
    assert a["facts"]["n_evals"] == 5
    assert a["facts"]["last_success"] == 0.8
    assert a["heuristics"]["trend"] == "improving"
    assert a["heuristics"]["mastery"] is True          # latest eval >= 0.8
    assert a["heuristics"]["promotion_justified"] is True

    flat = [dict(improving[0], success=0.5) for _ in range(5)]
    assert analysis.analyze(flat)["heuristics"]["trend"] == "stagnating"
    declining = [dict(improving[i], success=s)
                 for i, s in enumerate([0.9, 0.7, 0.5, 0.3, 0.1])]
    d = analysis.analyze(declining)
    assert d["heuristics"]["trend"] == "declining"
    assert d["heuristics"]["promotion_justified"] is False
    # one evaluation is never enough for an interpretation
    one = analysis.analyze(improving[:1])
    assert one["heuristics"]["trend"] == "insufficient data"
    assert one["heuristics"]["promotion_justified"] is False
    # empty history stays honest
    assert analysis.analyze([])["facts"]["n_evals"] == 0


def test_analysis_is_per_level():
    l1 = [{"success": 1.0, "avg_ret": 9, "avg_dist": 0.2, "min_dist": 0.1,
           "episodes": 20, "steps": 1000, "level": 1}]
    l2 = [{"success": 0.1, "avg_ret": 1, "avg_dist": 5.0, "min_dist": 3.0,
           "episodes": 20, "steps": 1000, "level": 2}]
    a1 = analysis.analyze([e for e in l1 + l2 if e["level"] == 1])
    a2 = analysis.analyze([e for e in l1 + l2 if e["level"] == 2])
    assert a1["facts"]["last_success"] == 1.0
    assert a2["facts"]["last_success"] == 0.1
    assert a1["heuristics"]["mastery"] is True
    assert a2["heuristics"]["mastery"] is False


# --- behaviour metrics (measured from obs, idle agent) -----------------
def test_behaviour_metrics_from_idle_episode(env):
    from drl.train import evaluate

    class _Idle:
        def predict(self, obs, deterministic=True):
            return [0.0, 0.0], None

    m = evaluate(_Idle(), env, eps=1, seed0=42, level=1)
    for k in ("beh_progress", "beh_dist_travel", "beh_avg_speed",
              "beh_max_speed", "beh_frac_moving", "beh_frac_still",
              "beh_reversals", "beh_closing_frac"):
        assert k in m, k
    # an idle agent provably: no progress, no travel, essentially always still
    assert abs(m["beh_progress"]) < 1e-6, "idle must show zero progress"
    assert m["beh_dist_travel"] < 1e-6
    assert m["beh_frac_still"] > 0.9
    assert m["beh_frac_moving"] < 0.1
    assert m["beh_reversals"] == 0.0
    if m["beh_closing_frac"] is not None:
        assert 0.0 <= m["beh_closing_frac"] <= 1.0
    assert 0.0 <= m["beh_frac_moving"] <= 1.0


# --- HUD telemetry must not touch the environment ----------------------
def test_send_stats_leaves_env_untouched(env, mock_server):
    _obs, info = env.reset(seed=1, options={"level": 1})
    d0 = info["dist"]
    payload = {"mode": "TRAINING", "level": 1, "run_id": "r-x",
               "steps": 1, "success": 0.5, "success_hist": [0.5],
               "avg_ret": 0.0, "avg_dist": 1.0, "best_dist": 1.0,
               "mastery": 0.5, "eval_eps": 1, "level_name": "First Contact",
               "ckpt_at": "12:00:00", "trend": "stagnating"}
    env.send_stats(payload, text="x")
    assert mock_server.last_stats == payload
    # the HUD push must not have reset, stepped or moved anything: the
    # very next step is still step 1 of the same episode, same distance
    _obs, _r, term, trunc, info = env.step([0.0, 0.0])
    assert info["steps"] == 1, "send_stats must not consume a simulation step"
    assert info["dist"] == pytest.approx(d0, abs=1e-9), (
        "send_stats must not move the agent"
    )
    assert not term and not trunc
