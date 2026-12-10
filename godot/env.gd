extends Node

# Simulation logic: reset, stepping, observations, rewards.
# Constants are mirrored in Python (drl/proto.py) — keep them in sync.

const DECIM := 4            # physics ticks per environment step (60 Hz / 4 = 15 Hz control)
const FORCE := 20.0         # newtons at full action
const MAX_V := 6.0          # m/s horizontal speed cap
var max_steps := 300        # episode length limit (var: readable from other nodes)
const SUCCESS := 0.55       # distance (m) at which the goal counts as reached
const OBS_SCALE := 8.0      # position normalization scale
const VEL_SCALE := 4.0      # velocity normalization scale
const R_PROGRESS := 4.0     # reward per meter of progress
const R_TIME := -0.02       # per-step time penalty
const R_GOAL := 8.0         # goal bonus
const LEVELS := {1: 2.5, 2: 5.0, 3: 7.5}      # half-range of start/goal placement
const MIN_SEP := {1: 1.5, 2: 3.0, 3: 5.0}     # min start-to-goal distance

var cube: RigidBody3D = null
var goal: Node3D = null
var rng := RandomNumberGenerator.new()
var level := 1
var steps := 0
var ep_ret := 0.0
var prev_dist := 0.0
var force := Vector3.ZERO
var ticks := 0
var stepping := false
var last: Dictionary = {}


func setup(c: RigidBody3D, g: Node3D) -> void:
	cube = c
	goal = g


func dist() -> float:
	if cube == null or goal == null:
		return 0.0
	var p := cube.global_transform.origin
	var q := goal.position
	return Vector2(p.x - q.x, p.z - q.z).length()


func get_obs() -> Array:
	var p := cube.global_transform.origin
	var q := goal.position
	var v := cube.linear_velocity
	var dx := clampf((q.x - p.x) / OBS_SCALE, -1.0, 1.0)
	var dz := clampf((q.z - p.z) / OBS_SCALE, -1.0, 1.0)
	var vx := clampf(v.x / VEL_SCALE, -1.0, 1.0)
	var vz := clampf(v.z / VEL_SCALE, -1.0, 1.0)
	var dd := clampf(dist() / OBS_SCALE, 0.0, 1.0)
	var sp := clampf(Vector2(v.x, v.z).length() / VEL_SCALE, 0.0, 1.0)
	return [dx, dz, vx, vz, dd, sp]


func reset_sim(lvl: int, sd: int) -> Dictionary:
	level = clampi(lvl, 1, 3)
	rng.seed = sd
	var half: float = float(LEVELS[level])
	var sep: float = float(MIN_SEP[level])
	var p1 := Vector3(0.0, 0.25, 0.0)
	var p2 := Vector3.ZERO
	for i in 64:
		p1 = Vector3(rng.randf_range(-half, half), 0.25, rng.randf_range(-half, half))
		p2 = Vector3(rng.randf_range(-half, half), 0.0, rng.randf_range(-half, half))
		if Vector2(p1.x - p2.x, p1.z - p2.z).length() >= sep:
			break
	cube.global_transform = Transform3D(Basis.IDENTITY, p1)
	cube.linear_velocity = Vector3.ZERO
	cube.angular_velocity = Vector3.ZERO
	cube.sleeping = false
	goal.position = p2
	steps = 0
	ep_ret = 0.0
	force = Vector3.ZERO
	ticks = 0
	stepping = false
	last = {}
	prev_dist = dist()
	return {"obs": get_obs(), "dist": prev_dist}


func start_step(a: Vector3) -> void:
	force = a * FORCE
	ticks = 0
	stepping = true


func tick() -> void:
	if not stepping or cube == null:
		return
	cube.apply_central_force(force)
	var v := cube.linear_velocity
	var h := Vector2(v.x, v.z)
	if h.length() > MAX_V:
		h = h.normalized() * MAX_V
		cube.linear_velocity = Vector3(h.x, v.y, h.y)
	ticks += 1
	if ticks >= DECIM:
		_finish()


func _finish() -> void:
	stepping = false
	steps += 1
	var d := dist()
	var r := R_PROGRESS * (prev_dist - d) + R_TIME
	var term := false
	if d < SUCCESS:
		r += R_GOAL
		term = true
	prev_dist = d
	ep_ret += r
	var trunc := false
	if steps >= max_steps and not term:
		trunc = true
	last = {
		"obs": get_obs(),
		"reward": r,
		"term": term,
		"trunc": trunc,
		"dist": d,
		"steps": steps,
		"ret": ep_ret,
	}
