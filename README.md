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
│   ├── main.tscn     scene: arena, agent, goal, obstacles, sky, camera, HUD
│   ├── main.gd       wiring: net -> env -> physics ticks, camera, theming
│   ├── env.gd        reset / step / obs / reward (mirrors drl/proto.py)
│   ├── net.gd        TCP server (newline-delimited JSON)
│   ├── ui.gd         HUD: live episode + evaluation progress + graph
│   └── deco.gd       visual layer: grid, glow, level themes, goal animation
├── drl/              Python package
│   ├── proto.py      protocol + shared constants (8-level curriculum)
│   ├── env.py        Gymnasium env (GodotEnv) + send_stats()
│   ├── mock.py       Python stand-in for Godot (tests / no-engine runs)
│   ├── gproc.py      find / launch / stop Godot
│   ├── train.py      PPO + 8-level curriculum + evaluation + HUD telemetry
│   └── eval.py       independent evaluation
├── tests/            automated tests (incl. curriculum + telemetry)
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
2. Press **F5** (Run Project). You see the dark training facility: grid
   floor, glowing boundary strips, the angular agent cube and the neon
   goal beacon, with the HUD in the top-left (`IDLE (no trainer)`).
3. The camera frames agent and goal together. Nothing is scripted — the
   cube just sits there until a trainer connects.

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

### Curriculum (8 levels)

| # | name                 | start/goal range | min sep | success radius | obstacles |
|---|----------------------|------------------|---------|----------------|-----------|
| 1 | First Contact        | ±2.5 m           | 1.5 m   | 0.55 m         | 0         |
| 2 | Distance Training    | ±5.0 m           | 3.0 m   | 0.55 m         | 0         |
| 3 | Directional Control  | ±7.5 m           | 5.0 m   | 0.55 m         | 0         |
| 4 | Precision            | ±5.0 m           | 3.0 m   | 0.32 m         | 0         |
| 5 | Navigation           | ±7.5 m           | 4.0 m   | 0.55 m         | 1         |
| 6 | Obstacle Course      | ±7.5 m           | 5.0 m   | 0.55 m         | 3         |
| 7 | Advanced Navigation  | ±7.5 m           | 6.0 m   | 0.40 m         | 2         |
| 8 | Final Challenge      | ±7.5 m           | 6.5 m   | 0.33 m         | 4         |

Levels 1–3 are byte-identical to the original working baseline. New
mechanics arrive gradually: tighter goal radius at 4, static obstacles
from 5 onward. Training pauses after each chunk, runs independent
evaluation episodes on **unseen seeds**, and only advances when eval
success ≥ `--thresh` (default 80%). One PPO model is reused across all
levels. No jumping, no parkour — walking to the goal only.

## Training HUD

The Godot overlay (`godot/ui.gd`, built in code) is split into two
clearly separated sections:

- **— LIVE EPISODE —** real data from the running simulation: level +
  name, episode and step counters, current distance, start distance,
  distance travelled, goal-proximity progress bar, live episode reward
  and the current status (`RUNNING` / `goal reached` / `goal not
  reached`). The status only changes on a **genuine episode end**
  (`episode_done` is emitted solely on goal-reached or time-limit) —
  mid-episode steps never display FAILED.
- **— LEARNING PROGRESS (evaluation) —** telemetry pushed by Python
  through the `hud` command's optional `stats` object: evaluation
  success rate, mastery status vs the 80 % promotion threshold,
  evaluation episode count, avg eval reward, avg final distance, best
  evaluated distance, total timesteps, and a graph of the last ~30
  **raw** evaluation success rates (one dot per evaluation, no
  smoothing) with the 80 % promotion line and an honest trend label
  computed from the last 3 vs previous 3 evals. History is scoped to
  the current level (a promotion must not look like a regression) and
  is seeded from `history.json`, so it survives restarts. This section
  stays visible between episodes **and after the trainer disconnects**
  (badge `IDLE (last data)` + `last received eval data (trainer
  disconnected)` — never wiped).

**Episode-results overlay** — when an episode genuinely ends, a panel
slides up at the bottom with `SUCCESS` / `EPISODE FAILED`, episode
reward, episode length, start → final distance, `Goal reached: YES/NO`
and a plain-language footer ("time limit reached — a normal training
outcome"). It is driven by wall-clock time (`Time.get_ticks_msec`),
stays for **≥ 5 s regardless of `--ts`**, fades out, and never pauses
or slows training — PPO keeps stepping behind it. A newer genuine
result supersedes an older one (latest-wins, never stale).

Every number comes either from the live episode or from recorded
evaluation runs — nothing is invented, and the badge at the top shows
whether you are looking at `TRAINING`, `EVALUATION`, `CONNECTED`,
`IDLE (last data)` or `SERVER FAILED`. Text-only `hud` messages still
work, so the wire format is backward compatible.

## Evaluate

```bash
.venv/bin/python -m drl.eval --model models/best.zip --level 1 --eps 50
```

## Models & statistics

Everything is written to `models/` (git-ignored):

- `best.zip` — best evaluation checkpoint
- `last.zip` — most recent checkpoint
- `l1.zip` … `l8.zip` — checkpoints at each curriculum promotion
- `final.zip` — end of training
- `history.json` — every in-training evaluation (level, level name,
  steps, success %, best/avg distance, avg return, avg length)
- `eval_history.json` — runs of `drl.eval`
- `godot.log` — Godot output when spawned headless

## Tests

```bash
.venv/bin/pytest -q
```

Covers: protocol framing, observation math, Python↔Godot constant sync
(including all 8 curriculum levels and level names), Gymnasium API
compliance, reset/step/termination/seeding, reconnects, structural
checks of the Godot project (scene nodes, obstacle pool hidden+disabled,
script wiring, no hardcoded solution), the `drl.zip` deliverable,
curriculum tests (8 levels, baseline preservation, gradual difficulty,
new-level resets), telemetry tests (stats transport roundtrip,
real-metrics-only mapping, HUD wiring, checkpoint load), and a PPO smoke
train + save/load + CLI train/eval. If a Godot binary is present, a live
headless run of the main scene is also executed.

## Protocol (for the curious)

Godot listens on `127.0.0.1:8765` (override with `--port=`). Python sends
one JSON object per line: `{"cmd":"reset","level":1,"seed":42}`,
`{"cmd":"step","action":[a0,a1]}`, `{"cmd":"ping"}`,
`{"cmd":"hud","text":"...","stats":{...}}` (the `stats` object is
optional and carries the HUD telemetry), `{"cmd":"bye"}`. Godot replies
with `obs` (6 floats), `reward`, `term`, `trunc`, `dist`. One env step =
4 physics ticks (15 Hz control). Constants are mirrored between
`godot/env.gd` and `drl/proto.py` (a test enforces it).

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

- **Steps/second:** one env step costs 4 physics ticks plus command
  pickup, so the simulation ceiling is ~15 steps/s at `--ts 1` and
  ~60 steps/s at `--ts 4`. A measured ~11 steps/s at `--ts 1` is
  therefore ~73 % of the hard ceiling — already reasonable; the rest is
  JSON/socket overhead. Overall training averages also include PPO
  gradient updates and evaluations, which produce no steps. Physics
  accuracy and decimation are deliberately NOT traded for FPS.
- `--ts > 1` speeds up headless physics; with the GUI open keep `--ts 1`.
- One trainer connection at a time (start a second `drl.train` only after
  the first exits).
- Obstacles are static props, **not** part of the 6-dim observation, so
  the policy must learn to avoid them reactively (a richer observation
  would break old checkpoints — kept out deliberately).
- No shadows and unshaded glow materials: performance first (Intel Iris
  Xe / integrated GPUs). The look is intentionally flat-neon.
- The Python mock approximates the cube as a damped point mass with
  circular obstacle contact — the real Godot physics is a box rigid body.
  Mock results are for tests/CI, not for claiming real-world performance.
- `success_hist` in the HUD shows at most the last 30 evaluations;
  `models/history.json` keeps the full record.

## Next milestone

Richer observations (obstacle-aware) behind a versioned observation
space, then a sparse-reward variant to test whether the dense progress
reward is masking weak exploration.
