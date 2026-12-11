"""Curriculum expansion: 8 levels, baseline preservation, gradual difficulty.

The contract: levels 1-3 keep their exact original parameters (the working
baseline), new mechanics (precision radius, obstacles) only appear from
level 4/5 onward, and the same6-dim observation interface is untouched so
existing checkpoints keep loading.
"""

from pathlib import Path

from drl import proto

ROOT = Path(__file__).resolve().parent.parent


def test_eight_levels_defined():
    for d in (
        proto.LEVELS,
        proto.MIN_SEP,
        proto.SUCCESS_R,
        proto.OBSTACLE_COUNT,
        proto.LEVEL_NAMES,
    ):
        assert set(d) == set(range(1, 9)), f"bad level keys: {sorted(d)}"
    assert proto.NUM_LEVELS == 8
    assert set(proto.LEVEL_NAMES.values()) == {
        "First Contact",
        "Distance Training",
        "Directional Control",
        "Precision",
        "Navigation",
        "Obstacle Course",
        "Advanced Navigation",
        "Final Challenge",
    }


def test_levels_1_to_3_unchanged():
    """The working baseline must be preserved byte-for-byte."""
    assert proto.LEVELS[1] == 2.5
    assert proto.LEVELS[2] == 5.0
    assert proto.LEVELS[3] == 7.5
    assert proto.MIN_SEP[1] == 1.5
    assert proto.MIN_SEP[2] == 3.0
    assert proto.MIN_SEP[3] == 5.0
    for lv in (1, 2, 3):
        assert proto.SUCCESS_R[lv] == 0.55
        assert proto.OBSTACLE_COUNT[lv] == 0


def test_gradual_difficulty():
    # obstacles arrive only at level 5 and grow — never earlier
    for lv in (1, 2, 3, 4):
        assert proto.OBSTACLE_COUNT[lv] == 0
    assert proto.OBSTACLE_COUNT[5] == 1
    assert proto.OBSTACLE_COUNT[6] > proto.OBSTACLE_COUNT[5]
    assert proto.OBSTACLE_COUNT[8] >= proto.OBSTACLE_COUNT[6]
    # precision levels shrink the goal; never larger than the baseline
    for lv in range(1, 9):
        assert 0 < proto.SUCCESS_R[lv] <= 0.55
    for lv in (4, 7, 8):
        assert proto.SUCCESS_R[lv] < 0.55, f"level {lv} should be precision"
    # separation grows overall; level 4 stays moderate (it is precision, not range)
    assert proto.MIN_SEP[5] >= proto.MIN_SEP[1]
    assert proto.MIN_SEP[8] > proto.MIN_SEP[5]
    assert proto.LEVELS[4] <= proto.LEVELS[3]
    # every level's placement range fits inside the physical arena (+-8 m)
    for lv in range(1, 9):
        assert proto.LEVELS[lv] <= 7.5


def test_interface_unchanged_for_checkpoints():
    """Obs/action shapes must not change or old checkpoints stop working."""
    assert proto.OBS_DIM == 6
    assert proto.ACTION_DIM == 2


def test_start_goal_drawn_before_obstacles():
    """Levels 1-3 must produce identical seeded scenarios as the baseline:
    the start/goal loop has to run before any obstacle RNG draw."""
    text = (ROOT / "godot" / "env.gd").read_text(encoding="utf-8")
    loop_at = text.index("for i in 64:")
    obst_at = text.index("_place_obstacles(p1, p2)")
    assert loop_at < obst_at, "obstacles must be placed after start/goal draws"


def test_levels_5_to_8_reset(env):
    """New levels work end to end through the real env API (mock physics)."""
    for lv in (5, 6, 7, 8):
        obs, info = env.reset(seed=100 + lv, options={"level": lv})
        assert info["level"] == lv
        assert info["dist"] >= proto.MIN_SEP[lv]
        assert obs.shape == (proto.OBS_DIM,)
        # one step must still work on every new level
        obs, r, term, trunc, info = env.step([0.1, 0.1])
        assert abs(r) < 100.0 and not term
