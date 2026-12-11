"""Episode lifecycle guarantees (regression protection).

Covers, against the real Python stack + the Godot source:
- time-limit episodes are truncations, never successes;
- Python evaluation counts success using the genuine termination flag only;
- the HUD's episode_done signal is emitted only on term/trunc, with the
  same flag that travels to Python;
- the results overlay is wall-clock driven (>= 5 s, immune to
  time_scale), is written only from the genuine-end handler, and shows
  all required fields;
- the dashboard survives trainer disconnect and never gets wiped;
- live episode reward and evaluation reward stay separate.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from drl import proto
from drl.train import evaluate, make_stats

ROOT = Path(__file__).resolve().parent.parent
UI = (ROOT / "godot" / "ui.gd").read_text(encoding="utf-8")
ENVD = (ROOT / "godot" / "env.gd").read_text(encoding="utf-8")
MAIND = (ROOT / "godot" / "main.gd").read_text(encoding="utf-8")


# --- runtime: term/trunc semantics against the mock (same protocol) ----
def test_time_limit_is_trunc_not_term(env):
    """An idle agent must end by TIME LIMIT: trunc=True, term=False."""
    env.reset(seed=3, options={"level": 1})
    term = trunc = False
    n = 0
    while not (term or trunc):
        _obs, _r, term, trunc, info = env.step([0.0, 0.0])
        n += 1
        assert n <= proto.MAX_STEPS + 1
    assert term is False, "idle episode must never be counted as success"
    assert trunc is True, "idle episode must end by time limit"
    assert info["steps"] == proto.MAX_STEPS


def test_greedy_agent_reaches_goal(env):
    """A controller that follows the goal direction must terminate with
    a genuine goal detection (term=True, trunc=False) in the mock."""
    obs, info = env.reset(seed=11, options={"level": 1})
    term = trunc = False
    n = 0
    while not (term or trunc):
        a = np.clip(np.array([obs[0], obs[1]], dtype=np.float32) * 3.0, -1.0, 1.0)
        obs, _r, term, trunc, info = env.step(a)
        n += 1
        assert n <= proto.MAX_STEPS + 1
    assert term is True and trunc is False
    assert info["dist"] < proto.SUCCESS_R[1]


def test_evaluate_counts_only_genuine_termination(env):
    """train.evaluate() must count success from `term` alone: a full
    time-limit run scores 0%, a goal-reaching run scores 100%."""

    class _Greedy:
        def predict(self, obs, deterministic=True):
            a = np.clip(np.array([obs[0], obs[1]], dtype=np.float32) * 3.0, -1, 1)
            return a, None

    class _Idle:
        def predict(self, obs, deterministic=True):
            return np.zeros(proto.ACTION_DIM, dtype=np.float32), None

    m_ok = evaluate(_Greedy(), env, eps=2, seed0=500, level=1)
    assert m_ok["success"] == 1.0, "goal-reaching evals must count as success"
    m_no = evaluate(_Idle(), env, eps=2, seed0=900, level=1)
    assert m_no["success"] == 0.0, "time-limit episodes must NOT count as success"
    assert m_no["avg_len"] == proto.MAX_STEPS


# --- static: Godot emits only genuine outcomes, with the wire flag ------
def test_episode_done_emitted_once_behind_guard():
    assert ENVD.count("episode_done.emit") == 1
    assert re.search(
        r"if term or trunc:\s*\n\s*episode_done\.emit\(term,", ENVD
    ), "emit must be guarded AND must pass the same `term` that goes on the wire"


def test_reset_path_never_emits_results():
    """A reset must not display the previous episode's result."""
    rst = ENVD.split("func reset_sim")[1].split("\nfunc ")[0]
    assert "episode_done" not in rst, "reset must not emit episode_done"
    assert "level_changed.emit" in rst
    # main.gd's reset handler only resets env and replies
    mh = MAIND.split('"reset":')[1].split('"step":')[0]
    assert "result_" not in mh, "reset handler must not touch the results overlay"


def test_result_labels_written_only_in_genuine_end_handler():
    """Ordinary steps / any other code path can never fill or show the
    results overlay — only _on_episode_done may."""
    funcs = {}
    for part in re.split(r"(?m)^func ", UI)[1:]:
        funcs[part.split("(")[0].strip()] = part
    handler = funcs["_on_episode_done"]
    for pattern in (
        "result_dead_ms = Time.get_ticks_msec()",
        "r_title.text",
        "r_reward.text",
        "r_len.text",
        "r_dist.text",
        "r_goal.text",
        "r_foot.text",
        "EPISODE FAILED",
        "SUCCESS",
    ):
        where = [name for name, body in funcs.items() if pattern in body]
        assert where == ["_on_episode_done"], f"{pattern!r} written from {where}"


# --- static: overlay timing is wall-clock, >= 5 s, time_scale-proof -----
def test_overlay_wall_clock_deadline():
    assert "RESULT_MS := 5000" in UI, "results must stay >= 5 s"
    assert "Time.get_ticks_msec() + RESULT_MS" in UI
    assert "result_dead_ms - Time.get_ticks_msec()" in UI
    assert "flash_t" not in UI, "scaled-delta timer must not return"
    # no arithmetic on process delta anywhere except the _delta parameter
    # itself (Engine.time_scale scales process delta — it must not be used)
    assert UI.replace("_delta", "").count("delta") == 0
    # fade only in the last FADE_MS of the period
    assert "FADE_MS := 600" in UI
    assert "float(left) / float(FADE_MS)" in UI


def test_overlay_required_content():
    for s in (
        "SUCCESS",
        "EPISODE FAILED",
        "Level %d - %s",          # level + name
        "episode %d",             # episode number
        "Episode reward:",        # reward
        "Length: %d steps",       # length
        "Start distance:",
        "Final distance:",        # start -> final
        "Goal reached: YES",
        "Goal reached: NO",       # explicit goal flag
        "time limit reached - a normal training outcome",  # time-limit explanation
    ):
        assert s in UI, s
    # large enough to read while the sim runs (title >= 26 px)
    m = re.search(r'r_title = _lbl\("", (\d+)\)', UI)
    assert m and int(m.group(1)) >= 26, "result title must be large"


# --- static: dashboard persistence + freshness --------------------------
def test_dashboard_survives_disconnect():
    assert "set_stats({})" not in MAIND, "disconnect must not wipe the dashboard"
    assert "ui.set_stale()" in MAIND
    assert "IDLE (last data)" in UI, "badge must show stale-data state"
    assert "last received eval data (trainer disconnected)" in UI
    stale_body = UI.split("func set_stale")[1].split("\nfunc ")[0]
    assert "stats = {}" not in stale_body
    assert "stats_stale = true" in stale_body
    # a fresh push clears the stale marker
    fresh_body = UI.split("func set_stats")[1].split("\nfunc ")[0]
    assert "stats_stale = false" in fresh_body


# --- static + unit: live vs evaluation separation -----------------------
def test_live_and_eval_rewards_stay_separate():
    assert "Live episode reward" in UI, "live reward must be labelled live"
    assert "Avg eval reward" in UI, "evaluation reward must be labelled eval"
    # stats payload carries evaluation metrics only — never a live return
    m = {
        "episodes": 20, "success": 0.75, "avg_dist": 1.2,
        "min_dist": 0.4, "avg_ret": 12.0, "avg_len": 40.0,
    }
    s = make_stats("TRAINING", 1, m, 100, [0.5, 0.75], 0.4)
    assert set(s) == {
        "mode", "level", "level_name", "success", "success_hist",
        "avg_ret", "avg_dist", "best_dist", "steps", "mastery", "eval_eps",
        "run_id", "ckpt_at", "trend",
    }
    assert "ep_ret" not in s and "reward" not in s
    # mastery is the evaluation rate, identical to eval success — never training reward
    assert s["mastery"] == s["success"] == m["success"]


def test_research_section_is_display_only():
    """The RESEARCH HUD rows must only be written via _txt label updates —
    never through any path that could touch env or the policy."""
    import re as _re

    for var in ("res_run", "res_lvl", "res_eval"):
        direct = _re.findall(rf"{var}\.text\s*=", UI)
        assert not direct, f"{var} must be filled through _txt(), not raw .text"
    # research section exists and is sourced from the stats payload
    assert "-- RESEARCH --" in UI
    assert "run %s    state %s" in UI
    assert "trend %s" in UI
    # the HUD never writes into the simulation env (display-only)
    assert not _re.findall(r"env\.\w+\s*=[^=]", UI), "ui.gd must not assign to env"


# --- static: protocol + checkpoint compatibility guards ------------------
def test_protocol_and_interface_unchanged():
    # envelope contract intact
    assert "ok" in (ROOT / "godot" / "main.gd").read_text(encoding="utf-8")
    envpy = (ROOT / "drl" / "env.py").read_text(encoding="utf-8")
    assert 'expect="step"' in envpy and 'expect="reset"' in envpy
    # obs/action dims unchanged -> existing checkpoints stay loadable
    assert proto.OBS_DIM == 6 and proto.ACTION_DIM == 2
    # success criteria untouched
    assert proto.SUCCESS_R[1] == 0.55 and proto.SUCCESS_R[4] == 0.32
    assert proto.MAX_STEPS == 300
