"""Gymnasium environment tests against the mock Godot server."""

import numpy as np
import pytest

from drl import proto


def test_reset_obs(env):
    obs, info = env.reset(seed=7)
    assert obs.shape == (proto.OBS_DIM,)
    assert obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert info["dist"] >= proto.MIN_SEP[1]
    assert info["level"] == 1


def test_step_contract(env):
    env.reset(seed=1)
    obs, reward, term, trunc, info = env.step([0.5, -0.5])
    assert obs.shape == (proto.OBS_DIM,)
    assert env.observation_space.contains(obs)
    assert np.isfinite(reward)
    assert isinstance(term, bool) and isinstance(trunc, bool)
    assert not term and not trunc
    assert info["steps"] == 1
    assert info["dist"] > 0


def test_action_clipping(env):
    env.reset(seed=2)
    # out-of-range actions are clipped, not rejected
    obs, *_ = env.step([5.0, -5.0])
    assert env.observation_space.contains(obs)


def test_episode_truncates_at_max_steps(env):
    env.reset(seed=3)
    done = False
    n = 0
    trunc = term = False
    while not done:
        obs, r, term, trunc, info = env.step([0.0, 0.0])
        n += 1
        done = term or trunc
        assert n <= proto.MAX_STEPS + 1
    assert trunc and not term
    assert n == proto.MAX_STEPS
    assert info["steps"] == proto.MAX_STEPS


def test_seed_determinism(env):
    obs1, info1 = env.reset(seed=42)
    obs2, info2 = env.reset(seed=42)
    assert np.allclose(obs1, obs2)
    assert info1["dist"] == pytest.approx(info2["dist"])
    obs3, info3 = env.reset(seed=43)
    # different seeds must (essentially always) give a different layout
    assert not np.allclose(obs1, obs3)


def test_levels_scale_distance(env):
    _, info1 = env.reset(seed=5, options={"level": 1})
    assert proto.MIN_SEP[1] <= info1["dist"] <= 2 * proto.LEVELS[1] * 2**0.5 + 1e-6
    _, info3 = env.reset(seed=5, options={"level": 3})
    assert info3["dist"] >= proto.MIN_SEP[3]
    assert info3["level"] == 3


def test_reconnect_after_close(mock_server):
    from drl.env import GodotEnv

    e = GodotEnv(port=mock_server.port, connect_timeout=5.0)
    e.reset(seed=1)
    e.close()
    assert e._ls is None
    # fresh connection works
    e2 = GodotEnv(port=mock_server.port, connect_timeout=5.0)
    obs, _ = e2.reset(seed=1)
    assert obs.shape == (proto.OBS_DIM,)
    e2.close()


def test_gym_env_checker(env):
    from gymnasium.utils.env_checker import check_env

    check_env(env, skip_render_check=True)
