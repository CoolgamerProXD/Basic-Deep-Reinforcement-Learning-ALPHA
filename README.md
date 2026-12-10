# DRL MVP — a genuinely learning cube

A minimal but real Deep Reinforcement Learning project:

- **Godot 4.x** — 3D physics simulation, rendering, camera, HUD.
- **Python + Gymnasium + Stable-Baselines3 (PPO)** — the brain.
- The cube is a **RigidBody3D**: it only receives forces from the policy.
  Nothing in the Godot project scripts the cube toward the goal.

```
drl-mvp/
├── godot/            Godot 4 project (open project.godot here)
│   ├── project.godot
│   ├── main.tscn     scene: floor, walls, cube, goal, camera, HUD
│   ├── main.gd       wiring: net -> env -> physics ticks
│   ├── env.gd        reset / step / obs / reward (mirrors drl/proto.py)
│   ├── net.gd        TCP server (newline-delimited JSON)
│   └── ui.gd         status overlay
├── drl/              Python package
│   ├── proto.py      protocol + shared constants
│   ├── env.py        Gymnasium env (GodotEnv)
│   ├── mock.py       Python stand-in for Godot (tests / no-engine runs)
│   ├── gproc.py      find / launch / stop Godot
│   ├── train.py      PPO + curriculum + evaluation
│   └── eval.py       independent evaluation
├── tests/            automated tests
├── requirements.txt
├── drl.zip           archive of the complete Godot project
└── README.md
```

## Requirements

- Python 3.10+
- Godot 4.x (4.3 or newer recommended), from https://godotengine.org/download

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Open the Godot project

1. Start Godot → **Import** → select `godot/project.godot`.
2. Press **F5** (Run Project). You see the arena, the blue cube, the green
   goal pad and the HUD (`IDLE (no trainer)`).
3. The camera follows the cube. Nothing is scripted — the cube just sits
   there until a trainer connects.

Headless smoke check (optional):

```bash
godot --headless --path godot --quit-after 120
```

## Train

Headless training (spawns Godot itself; needs `godot` on PATH or `GODOT_BIN`):

```bash
export GODOT_BIN=/path/to/godot        # only if not on PATH
.venv/bin/python -m drl.train
```

Train while **watching** the sim (start Godot manually first):

```terminal 1
godot --path godot -- --port=8765
```
```terminal 2
.venv/bin/python -m drl.train --no-spawn
```

Engine-less run (Python mock server, useful for CI / quick checks):

```bash
.venv/bin/python -m drl.train --mock --chunk 512 --per-level 2048 --levels 1
```

Useful flags: `--chunk` (steps between evals), `--per-level` (step budget per
curriculum level), `--eval-eps`, `--thresh` (success rate to advance),
`--ts` (Godot time scale, headless speed-up), `--seed`, `--out`.

### Curriculum

| level | start/goal range | min separation |
|-------|------------------|----------------|
| 1     | ±2.5 m           | 1.5 m         |
| 2     | ±5.0 m           | 3.0 m         |
| 3     | ±7.5 m           | 5.0 m         |

Training pauses after each chunk, runs independent evaluation episodes on
**unseen seeds**, and only advances when eval success ≥ `--thresh`
(default 80%). No jumping, no parkour — walking to the goal only.

## Evaluate

```bash
.venv/bin/python -m drl.eval --model models/best.zip --level 1 --eps 50
```

## Models & statistics

Everything is written to `models/` (git-ignored):

- `best.zip` — best evaluation checkpoint
- `last.zip` — most recent checkpoint
- `l1.zip`, `l2.zip`, `l3.zip` — checkpoints at each curriculum promotion
- `final.zip` — end of training
- `history.json` — every in-training evaluation (steps, success %, avg
  distance, avg return, avg length)
- `eval_history.json` — runs of `drl.eval`
- `godot.log` — Godot output when spawned headless

## Tests

```bash
.venv/bin/pytest -q
```

Covers: protocol framing, observation math, Python↔Godot constant sync,
Gymnasium API compliance, reset/step/termination/seeding, reconnects,
structural checks of the Godot project (scene nodes, script wiring, no
hardcoded solution), the `drl.zip` deliverable, and a PPO smoke train +
save/load + CLI train/eval. If a Godot binary is present, a live headless
run of the main scene is also executed.

## Protocol (for the curious)

Godot listens on `127.0.0.1:8765` (override with `--port=`). Python sends
one JSON object per line: `{"cmd":"reset","level":1,"seed":42}`,
`{"cmd":"step","action":[a0,a1]}`, `{"cmd":"ping"}`, `{"cmd":"hud","text":"..."}`
`{"cmd":"bye"}`. Godot replies with `obs` (6 floats), `reward`, `term`,
`trunc`, `dist`. One env step = 4 physics ticks (15 Hz control). Constants
are mirrored between `godot/env.gd` and `drl/proto.py` (a test enforces it).

Observation: `[goal_dx, goal_dz, vel_x, vel_z, distance, speed]` (clipped).
Action: `[-1,1]²` force in world X/Z. Reward: dense progress toward goal,
small time penalty, +8 goal bonus.

## Failure recovery (how to debug a non-learning agent)

1. Look at `models/history.json` — is **eval** success flat, or only
   training reward moving?
2. Run `drl.eval` on `last.zip` with more episodes.
3. Split the cause before touching anything:
   - **Physics** — run `--no-spawn`, watch the cube: does it respond to
     forces at all? Slide too far (friction), not at all (force too small)?
   - **Observations** — add a temporary print in `env.gd::get_obs()`:
     does `goal_dx/dz` shrink when the cube moves toward the goal?
   - **Rewards** — check the reward sign in one episode by hand.
   - **Training** — only then adjust PPO (lr, `n_steps`, `ent_coef`),
     one change at a time, re-run the same seed and compare history files.
4. Never re-run a failing configuration unchanged and never tune by luck:
   change one justified thing, keep the old `history.json` for comparison.

## Known limitations

- `--ts > 1` speeds up headless physics; with the GUI open keep `--ts 1`.
- One trainer connection at a time (start a second `drl.train` only after
  the first exits).
- Level 4+ (obstacles / harder layouts) is the next milestone — not built yet.

## Next milestone

Obstacles + line-of-sight challenges (level 4), then a sparse-reward variant
to test whether the dense progress reward is masking weak exploration.
