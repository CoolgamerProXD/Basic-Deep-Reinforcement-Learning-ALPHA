"""HUD telemetry: transport, real-metrics-only mapping, checkpoint compat.

Python pushes evaluation statistics to the Godot HUD through the optional
"stats" object on the existing "hud" command (protocol stays compatible:
text-only hud messages still work). Every field must map 1:1 to a real
metric — this suite pins that mapping and the Godot-side wiring.
"""

import re
from pathlib import Path

import numpy as np
import pytest

from drl import proto
from drl.train import make_stats

ROOT = Path(__file__).resolve().parent.parent


def _fake_eval(**over) -> dict:
    m = {
        "episodes": 20,
        "success": 0.75,
        "avg_dist": 1.2,
        "min_dist": 0.4,
        "avg_ret": 12.0,
        "avg_len": 40.0,
    }
    m.update(over)
    return m


def test_make_stats_maps_real_values():
    m = _fake_eval()
    s = make_stats("TRAINING", 4, m, 12345, [0.1, 0.5, 0.75], 0.4)
    assert s["mode"] == "TRAINING"
    assert s["level"] == 4
    assert s["level_name"] == "Precision"
    # every field is the eval metric itself — no smoothing, no invention
    assert s["success"] == 0.75
    assert s["avg_ret"] == 12.0
    assert s["avg_dist"] == 1.2
    assert s["best_dist"] == 0.4
    assert s["steps"] == 12345
    assert s["eval_eps"] == 20
    # "mastery" is explicitly the latest evaluation success rate
    assert s["mastery"] == m["success"]
    assert s["success_hist"] == [0.1, 0.5, 0.75]


def test_make_stats_history_capped_at_30():
    hist = [i / 99.0 for i in range(100)]
    s = make_stats("TRAINING", 1, _fake_eval(), 1, hist, 1.0)
    assert len(s["success_hist"]) == 30
    assert s["success_hist"][-1] == pytest.approx(hist[-1])


def test_make_stats_inf_best_distance_is_zero():
    s = make_stats("EVALUATION", 1, _fake_eval(), 1, [], float("inf"))
    assert s["best_dist"] == 0.0
    for k, v in s.items():
        if isinstance(v, (str, list)):
            continue
        assert isinstance(v, (int, float)), f"{k} must be numeric"
        assert not (isinstance(v, float) and np.isnan(v)), f"{k} is NaN"


def test_send_stats_roundtrip(env, mock_server):
    env.reset(seed=1)
    payload = make_stats("TRAINING", 5, _fake_eval(), 999, [0.2, 0.4], 0.9)
    env.send_stats(payload, text="progress")
    assert mock_server.last_stats == payload, "stats must reach the server"
    # legacy text-only hud must still be accepted (backward compatible)
    env.send_hud("plain text")
    assert mock_server.last_stats is None
    env.close()


def test_godot_forwards_stats_to_hud():
    main = (ROOT / "godot" / "main.gd").read_text(encoding="utf-8")
    assert 'msg.get("stats")' in main
    assert "set_stats" in main
    ui = (ROOT / "godot" / "ui.gd").read_text(encoding="utf-8")
    assert "func set_stats" in ui
    assert "success_hist" in ui
    assert "LEARNING PROGRESS" in ui
    assert "LIVE EPISODE" in ui


def test_episode_signals_wired():
    """Real outcome/level events flow env -> HUD (no invented indicators)."""
    envgd = (ROOT / "godot" / "env.gd").read_text(encoding="utf-8")
    assert "episode_done.emit" in envgd
    assert "level_changed.emit" in envgd
    main = (ROOT / "godot" / "main.gd").read_text(encoding="utf-8")
    assert "level_changed.connect" in main
    ui = (ROOT / "godot" / "ui.gd").read_text(encoding="utf-8")
    assert "episode_done.connect" in ui
    assert "SUCCESS" in ui and "EPISODE FAILED" in ui


def test_episode_done_emitted_only_on_real_end():
    """REGRESSION: episode_done used to fire after EVERY env step, so the
    HUD showed FAILED continuously while the agent was still attempting
    the goal, and any real result was overwritten within one step."""
    envgd = (ROOT / "godot" / "env.gd").read_text(encoding="utf-8")
    # the emit must be guarded by a genuine episode end
    assert re.search(
        r"if term or trunc:\s*\n\s*episode_done\.emit\(", envgd
    ), "episode_done must only be emitted when term or trunc is true"
    # and _finish() must not emit unguarded anywhere
    assert envgd.count("episode_done.emit(") == 1


def test_results_overlay_wall_clock_and_content():
    """Results overlay: >=5 s of WALL-clock time (immune to --ts time
    scale), full required content, ordinary-outcome wording."""
    ui = (ROOT / "godot" / "ui.gd").read_text(encoding="utf-8")
    # wall-clock deadline, not scaled process delta
    assert "Time.get_ticks_msec()" in ui
    assert "RESULT_MS := 5000" in ui
    assert "flash_t" not in ui, "scaled-delta timer must be gone"
    # required content
    assert "SUCCESS" in ui and "EPISODE FAILED" in ui
    assert "Episode reward:" in ui
    assert "Length: %d steps" in ui
    assert "Start distance:" in ui and "Final distance:" in ui
    assert "Goal reached:" in ui
    # failure framed as an ordinary training outcome, not a fatal error
    assert "a normal training outcome" in ui
    assert "Status: FAILED" not in ui, "live status must not scream FAILED"


def test_dashboard_persists_after_disconnect():
    """REGRESSION: _on_dropped used to wipe stats with set_stats({}),
    emptying the evaluation dashboard exactly when the user reads it."""
    main = (ROOT / "godot" / "main.gd").read_text(encoding="utf-8")
    assert "set_stats({})" not in main, "dashboard must not be wiped"
    assert "ui.set_stale()" in main
    ui = (ROOT / "godot" / "ui.gd").read_text(encoding="utf-8")
    assert "func set_stale" in ui
    # set_stale only marks freshness; it must keep the data
    stale_body = ui.split("func set_stale")[1].split("func ")[0]
    assert "stats = {}" not in stale_body
    assert "stats_stale = true" in stale_body
    # and the dashboard still shows every required field
    for field in (
        "Mastery:", "Eval success:", "Avg eval reward:",
        "Avg final dist:", "Best eval dist:", "Timesteps:",
        "level", "LEVEL_NAMES",
    ):
        assert field in ui, field


def test_reward_and_physics_constants_untouched():
    """Visual/curriculum work must not touch the learning signal."""
    assert proto.R_PROGRESS == 4.0
    assert proto.R_TIME == -0.02
    assert proto.R_GOAL == 8.0
    assert proto.DECIM == 4
    assert proto.FORCE == 20.0
    assert proto.MAX_STEPS == 300
    assert proto.MAX_V == 6.0


def test_existing_checkpoint_loads():
    """A previously trained model must still load (architecture unchanged)."""
    models = ROOT / "models"
    zips = sorted(models.glob("*.zip")) if models.exists() else []
    if not zips:
        pytest.skip("no checkpoint on disk yet")
    from stable_baselines3 import PPO

    model = PPO.load(str(zips[0]), device="cpu")
    obs = np.zeros(proto.OBS_DIM, dtype=np.float32)
    action, _ = model.predict(obs, deterministic=True)
    assert action.shape == (proto.ACTION_DIM,)
