extends Node

# Simulation logic: reset, stepping, observations, rewards.
# Constants are mirrored in Python (drl/proto.py) — keep them in sync.
# Visual-only side effects (goal scale, themes) are delegated via signals.

signal episode_done(success: bool, s: int, ret: float)
signal level_changed(lv: int)

const DECIM := 4            # physics ticks per environment step (60 Hz / 4 = 15 Hz control)
const FORCE := 20.0         # newtons at full action
const MAX_V := 6.0          # m/s horizontal speed cap
var max_steps := 300        # episode length limit (var: readable from other nodes)
const SUCCESS := 0.55       # default goal reach radius (m); per level: SUCCESS_R
const OBS_SCALE := 8.0      # position normalization scale
const VEL_SCALE := 4.0      # velocity normalization scale
const R_PROGRESS := 4.0     # reward per meter of progress
const R_TIME := -0.02       # per-step time penalty
const R_GOAL := 8.0         # goal bonus
# --- 8-level curriculum (mirrors drl/proto.py) ---
const LEVELS := {1: 2.5, 2: 5.0, 3: 7.5, 4: 5.0, 5: 7.5, 6: 7.5, 7: 7.5, 8: 7.5}
const MIN_SEP := {1: 1.5, 2: 3.0, 3: 5.0, 4: 3.0, 5: 4.0, 6: 5.0, 7: 6.0, 8: 6.5}
const SUCCESS_R := {1: 0.55, 2: 0.55, 3: 0.55, 4: 0.32, 5: 0.55, 6: 0.55, 7: 0.40, 8: 0.33}
const OBSTACLE_COUNT := {1: 0, 2: 0, 3: 0, 4: 0, 5: 1, 6: 3, 7: 2, 8: 4}
const LEVEL_NAMES := {1: "First Contact", 2: "Distance Training", 3: "Directional Control", 4: "Precision", 5: "Navigation", 6: "Obstacle Course", 7: "Advanced Navigation", 8: "Final Challenge"}

var cube: RigidBody3D = null
var goal: Node3D = null
var obstacles: Array = []   # pool of StaticBody3D (visual + physics), shown per level
var rng := RandomNumberGenerator.new()
var level := 1
var steps := 0
var episodes := 0           # resets this session (HUD "episode" counter)
var start_d := 0.0          # start-to-goal distance at reset (HUD progress)
var ep_ret := 0.0
var prev_dist := 0.0
var force := Vector3.ZERO
var ticks := 0
var stepping := false
var last: Dictionary = {}


func setup(c: RigidBody3D, g: Node3D, obs: Array = []) -> void:
	cube = c
	goal = g
	obstacles = obs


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
	level = clampi(lvl, 1, 8)
	rng.seed = sd
	var half: float = float(LEVELS[level])
	var sep: float = float(MIN_SEP[level])
	var p1 := Vector3(0.0, 0.25, 0.0)
	var p2 := Vector3.ZERO
	# NOTE: start/goal draw order is unchanged from the 3-level baseline so
	# levels 1-3 produce identical scenarios for a given seed.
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
	_place_obstacles(p1, p2)
	steps = 0
	episodes += 1
	ep_ret = 0.0
	force = Vector3.ZERO
	ticks = 0
	stepping = false
	last = {}
	prev_dist = dist()
	start_d = prev_dist
	level_changed.emit(level)
	return {"obs": get_obs(), "dist": prev_dist}


func _place_obstacles(p1: Vector3, p2: Vector3) -> void:
	# Obstacles are static props: shown/hidden + collision toggled. Levels 1-4
	# keep every obstacle disabled, so their physics is byte-identical baseline.
	var want: int = int(OBSTACLE_COUNT[level])
	var placed: Array = []
	for i in obstacles.size():
		var o: Node3D = obstacles[i]
		var shape: CollisionShape3D = o.get_node("Shape")
		if i >= want:
			o.visible = false
			shape.disabled = true
			continue
		var pos := Vector2.ZERO
		var ok := false
		for _try in 40:
			pos = Vector2(rng.randf_range(-6.4, 6.4), rng.randf_range(-6.4, 6.4))
			if _obstacle_ok(pos, p1, p2, placed):
				ok = true
				break
		if not ok:
			var slots := [
				Vector2(4.5, 4.5), Vector2(-4.5, 4.5),
				Vector2(-4.5, -4.5), Vector2(4.5, -4.5), Vector2(0.0, 4.5),
			]
			for s in slots:
				if _obstacle_ok(s, p1, p2, placed):
					pos = s
					ok = true
					break
		if not ok:
			# last resort: push straight away from the goal (never blocks it)
			var away := (pos - Vector2(p2.x, p2.z)).normalized()
			if away == Vector2.ZERO:
				away = Vector2(1.0, 0.0)
			pos = Vector2(p2.x, p2.z) + away * 2.2
		o.global_transform = Transform3D(Basis.IDENTITY, Vector3(pos.x, 0.6, pos.y))
		o.visible = true
		shape.disabled = false
		placed.append(pos)


func _obstacle_ok(pos: Vector2, p1: Vector3, p2: Vector3, placed: Array) -> bool:
	if Vector2(pos - Vector2(p1.x, p1.z)).length() < 1.7:
		return false
	if Vector2(pos - Vector2(p2.x, p2.z)).length() < 1.6:
		return false
	for q in placed:
		if Vector2(pos - q).length() < 1.8:
			return false
	return true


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
	if d < float(SUCCESS_R[level]):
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
	# Report to the HUD ONLY when the episode actually ends (goal reached
	# or time limit). Emitting on every step would make the UI treat each
	# mid-episode step as a failure and flash FAILED continuously.
	if term or trunc:
		episode_done.emit(term, steps, ep_ret)
