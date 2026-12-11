"""Training smoke tests: PPO learns on the mock server end to end."""

import json

from stable_baselines3 import PPO

from drl import proto
from drl.eval import main as eval_main
from drl.train import evaluate, main as train_main


def test_ppo_smoke_train_eval_saveload(env, tmp_path):
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=128,
        batch_size=64,
        n_epochs=4,
        seed=0,
        verbose=0,
        device="cpu",
    )
    model.learn(total_timesteps=512, progress_bar=False)
    path = tmp_path / "m.zip"
    model.save(str(path))
    assert path.exists()

    loaded = PPO.load(str(path), device="cpu")
    obs, _ = env.reset(seed=9)
    action, _ = loaded.predict(obs, deterministic=True)
    assert action.shape == (proto.ACTION_DIM,)

    m = evaluate(loaded, env, eps=3, seed0=100, level=1)
    assert m["episodes"] == 3
    assert 0.0 <= m["success"] <= 1.0
    assert m["avg_dist"] >= 0.0
    assert m["avg_len"] > 0


def test_train_cli_and_eval_cli(tmp_path):
    rc = train_main(
        [
            "--mock",
            "--chunk", "256",
            "--per-level", "512",
            "--eval-eps", "2",
            "--levels", "1",
            "--force-next",
            "--n-steps", "128",
            "--batch", "64",
            "--seed", "0",
            "--out", str(tmp_path),
            "--exps", str(tmp_path / "exps"),
        ]
    )
    assert rc in (0, 1), f"train exited with {rc}"
    hist = json.loads((tmp_path / "history.json").read_text())
    assert len(hist) >= 2, "expected at least two eval entries"
    assert hist[0]["steps"] > 0
    assert 0.0 <= hist[0]["success"] <= 1.0
    assert (tmp_path / "last.zip").exists()

    rc2 = eval_main(
        [
            "--mock",
            "--model", str(tmp_path / "last.zip"),
            "--eps", "2",
            "--level", "1",
            "--seed", "7",
            "--out", str(tmp_path),
        ]
    )
    assert rc2 == 0, f"eval exited with {rc2}"
    eh = json.loads((tmp_path / "eval_history.json").read_text())
    assert eh and eh[-1]["episodes"] == 2
