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
│   ├── train.py      PPO + curriculum + eval + resume/checkpoint/records
│   ├── eval.py       independent evaluation
│   ├── exps.py       experiment records (JSON) + list/compare CLI
│   ├── analysis.py   evaluation analysis (facts vs heuristics)
│   └── stop.py       graceful-stop signal controller
├── tests/            automated tests
├── experiments/      one JSON record per training run (git-ignored)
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

## Train (PowerShell)

**Start a fresh experiment** (refuses to run over an existing session
unless you pass `--fresh`; a fresh start archives the old
`session.json` as `models/session-<runid>.json` — nothing is ever
deleted):

```powershell
.venv\Scripts\python -m drl.train --fresh --seed 1
```

**Resume the interrupted/stopped run** recorded in `models/session.json`
(restores model + optimizer, curriculum level, timesteps, seed, eval
history and torch/NumPy RNG state where practical):

```powershell
.venv\Scripts\python -m drl.train --resume
```

**Stop safely:** press **Ctrl+C once**. The trainer finishes its current
PPO update + evaluation, saves `last.zip`, `session.json` and the
experiment record with status `stopped`, then exits with code 0. There
is deliberately **no pause**: SB3 cannot suspend a gradient update
mid-flight, and freezing only the display while Python keeps training
would be a lie. Ctrl+C ends the run cleanly instead; `--resume`
continues it later.

Headless training (spawns Godot itself; needs `godot` on PATH or
`GODOT_BIN`; Linux/macOS syntax shown, PowerShell equivalent is
`$env:GODOT_BIN="C:\path\to\godot.exe"`):

```powershell
.venv\Scripts\python -m drl.train --fresh
```

Train while **watching** the sim (start Godot manually first):

```powershell
# terminal 1
godot --path godot -- --port=8765
# terminal 2
.venv\Scripts\python -m drl.train --no-spawn --resume
```

Engine-less run (Python mock server, useful for CI / quick checks):

```powershell
.venv\Scripts\python -m drl.train --fresh --mock --chunk 512 --per-level 2048 --levels 1
```

Controls:

| flag | purpose |
|------|---------|
| `--fresh` / `--resume` | start a new run / continue the recorded one |
| `--seed N` | random seed (fresh runs; resume keeps the recorded seed) |
| `--start-level N` | fresh run begins at curriculum level N |
| `--total N` | stop cleanly after N total timesteps (budget) |
| `--chunk N` | steps between evaluations **and automatic checkpoints** |
| `--eval-eps N` | evaluation episodes per evaluation |
| `--thresh X` | eval success rate required to advance a level |
| `--levels N`, `--per-level N`, `--force-next` | curriculum scope |
| `--exps DIR` | where experiment records are written (default `experiments/`) |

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

### How evaluation & mastery are calculated

- Every `--chunk` steps the trainer runs `--eval-eps` deterministic
  episodes on **unseen seeds** (never the training episodes).
- **Success** = the genuine `term` flag from Godot (`distance <
  SUCCESS_R[level]`); a time-limit truncation is never a success.
- **Promotion** requires one evaluation with success ≥ `--thresh`
  (default 80 %). This rule is unchanged.
- **Mastery** shown in the HUD is the *latest evaluation success rate* —
  never training reward, never a single lucky episode.
- Per-level analysis (`drl/analysis.py`) reports **facts** (measured
  rates, distances, counts, std-dev) separately from **heuristics**
  (trend = OLS slope over the last ≤10 evals, ±0.02/eval; consistency =
  std ≤ 0.10 "consistent", > 0.25 "variable"; `promotion_justified` is
  advisory only and never changes the actual promotion rule).

## Experiments: records & comparison

Every training run gets a unique run id
(`20261211-082259-s0007-828e` = time + seed + random) and a
**separate JSON record** in `experiments/` — never mixed with the
active state in `models/`. Records are written atomically (tmp +
rename), so a crash can never corrupt them, and a run id is **never
overwritten**. Each record stores: run id, timestamps, seed,
Python/SB3/PyTorch versions, full training config, timesteps, level
reached, latest evaluation metrics, best eval distance, duration,
checkpoint time, resume count, and status
(`running` / `completed` / `stopped` / `error` / `interrupted` — a
`running` record that stops being updated is flagged as
`INTERRUPTED?` by the list command).

```powershell
# list all experiments
.venv\Scripts\python -m drl.exps list

# compare two runs (side-by-side + EQUIVALENCE WARNINGS)
.venv\Scripts\python -m drl.exps compare 20261211-082259-s0007-828e 20261211-082603-s0003-b133
```

`compare` is deliberately honest: if the two runs used different eval
episode counts, promotion thresholds, curriculum coverage, PPO
configuration, durations or curriculum progress, it prints
**NOT DIRECTLY EQUIVALENT** warnings instead of pretending the numbers
are comparable. Nothing is ever auto-changed — hyperparameters are for
you to change deliberately.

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

**— RESEARCH —** (bottom of the panel) is a display-only block sourced
purely from the telemetry payload: experiment run id, current state,
curriculum level, total training timesteps, last checkpoint time,
latest evaluation success, number of evaluations and the evaluation
trend. It never writes to the simulation, the physics or the policy.

## Evaluate

```bash
.venv/bin/python -m drl.eval --model models/best.zip --level 1 --eps 50
```

## Models & statistics

Everything is written to `models/` (git-ignored):

- `session.json` — **the resumable session**: run id, seed, curriculum
  level, levels passed, timesteps, config, RNG state, status and
  `saved_at`. Only this file (not an ordinary `last.zip`) makes
  `--resume` possible.
- `session-<runid>.json` — previous sessions parked by `--fresh`
  (never deleted)
- `last.zip` — most recent checkpoint (saved after **every** evaluation,
  i.e. every `--chunk` steps, always between PPO updates, via
  tmp+replace so a failed save keeps the previous good file)
- `best.zip` — best evaluation checkpoint
- `l1.zip` … `l8.zip` — checkpoints at each curriculum promotion
- `final.zip` — end of training
- `history.json` — every in-training evaluation (level, level name,
  steps, success %, best/avg distance, avg return, avg length,
  behaviour metrics), **appended across runs, never truncated**
- `eval_history.json` — runs of `drl.eval`
- `godot.log` — Godot output when spawned headless

Experiment records live separately in `experiments/` (git-ignored,
one `<runid>.json` per run — see above).

**What resume restores / does not restore:** model + optimizer
weights, curriculum level and passed levels, total timesteps, seed,
config, evaluation history, checkpoint timestamp, and torch/NumPy RNG
state (best effort). **Not** restored: the exact Python-side
`gymnasium` env instance (episodes reseed deterministically from the
recorded seed + timestep formula instead) and any state inside a
half-finished `model.learn()` — checkpoints are only ever taken between
updates, so a resumed run always starts at a clean update boundary.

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
- **No pause button (by design):** SB3 cannot suspend a gradient update
  mid-flight, and pausing only the Godot display while Python keeps
  training would be misleading. Use Ctrl+C (clean stop + save) and
  `--resume` instead.
- **Resume is practical, not bit-exact:** weights/optimizer/RNG are
  restored, but an interrupted `learn()` chunk is discarded (checkpoints
  are only taken between updates) and the Godot-side physics RNG is
  reseeded per episode — a resumed run continues the experiment, it does
  not replay the exact same trajectory an uninterrupted run would have.
- The Godot scene/HUD (research section, results overlay) is validated
  by `gdparse` + static/structural tests only in the agent environment —
  no Godot binary is available there, so visual behaviour still needs a
  one-time eyeball pass on your machine.

## Next milestone

Richer observations (obstacle-aware) behind a versioned observation
space, then a sparse-reward variant to test whether the dense progress
reward is masking weak exploration.
