extends Node3D

# Purely visual layer: floor grid, boundary glow, level colour themes,
# goal animation and goal visual size. NEVER touches the agent transform
# or any physics state — rendering only.

const THEMES := {
	1: Color(0.2, 0.95, 1.0),    # cyan
	2: Color(0.3, 0.5, 1.0),     # deep blue
	3: Color(0.2, 1.0, 0.5),     # green
	4: Color(1.0, 0.6, 0.15),    # orange
	5: Color(0.15, 0.9, 0.75),   # teal
	6: Color(0.4, 0.72, 1.0),    # azure
	7: Color(0.6, 1.0, 0.25),    # lime
	8: Color(1.0, 0.35, 0.2),    # red-orange
}
# visual size of the goal per level (mirrors SUCCESS_R difficulty)
const GOAL_SCALE := {
	1: 1.0, 2: 1.0, 3: 1.0, 4: 0.7,
	5: 1.0, 6: 1.0, 7: 0.78, 8: 0.72,
}

var grid_mat: StandardMaterial3D
var glow_mat: StandardMaterial3D
var ring_mat: StandardMaterial3D
var beam_mat: StandardMaterial3D
var goal_ring: MeshInstance3D = null
var goal_beam: MeshInstance3D = null
var beam_base := Color(0.2, 1.0, 0.45)
var t := 0.0
var beam_t := 0.0
var applied_level := 0


func _ready() -> void:
	grid_mat = StandardMaterial3D.new()
	grid_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	grid_mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	grid_mat.albedo_color = Color(0.12, 0.5, 0.6, 0.55)

	glow_mat = StandardMaterial3D.new()
	glow_mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	glow_mat.albedo_color = THEMES[1]

	_build_grid()
	_build_border()

	# glow materials for agent/goal props (assigned in tscn without shading
	# mode so this code stays the single place that opts into unshaded)
	var main := get_parent()
	_set_unshaded(main.get_node("Agent/GlowTop"), Color(0.25, 0.95, 1.0))
	_set_unshaded(main.get_node("Agent/StripF"), Color(1.0, 0.6, 0.15))
	ring_mat = _make_unshaded(Color(0.15, 1.0, 0.4))
	beam_mat = _make_unshaded(beam_base)
	main.get_node("Goal/Ring").material_override = ring_mat
	main.get_node("Goal/Beam").material_override = beam_mat
	goal_ring = main.get_node("Goal/Ring")
	goal_beam = main.get_node("Goal/Beam")
	apply_level(1)


func _set_unshaded(mi: MeshInstance3D, c: Color) -> void:
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.albedo_color = c
	mi.material_override = m


func _make_unshaded(c: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.albedo_color = c
	return m


func _build_grid() -> void:
	# 1 m grid lines drawn just above the floor (shared meshes/materials)
	var mesh_z := BoxMesh.new()
	mesh_z.size = Vector3(0.03, 0.01, 16.0)
	var mesh_x := BoxMesh.new()
	mesh_x.size = Vector3(16.0, 0.01, 0.03)
	for i in 17:
		var c := -8.0 + float(i)
		var a := MeshInstance3D.new()
		a.mesh = mesh_z
		a.material_override = grid_mat
		a.position = Vector3(c, 0.011, 0.0)
		add_child(a)
		var b := MeshInstance3D.new()
		b.mesh = mesh_x
		b.material_override = grid_mat
		b.position = Vector3(0.0, 0.011, c)
		add_child(b)


func _build_border() -> void:
	# glowing wall-top strips + corner posts (visual only, no collision)
	var strip_h := BoxMesh.new()
	strip_h.size = Vector3(17.0, 0.06, 0.55)
	var strip_v := BoxMesh.new()
	strip_v.size = Vector3(0.55, 0.06, 17.0)
	var strips := [
		[Vector3(0, 0.53, -8.25), strip_h],
		[Vector3(0, 0.53, 8.25), strip_h],
		[Vector3(-8.25, 0.53, 0), strip_v],
		[Vector3(8.25, 0.53, 0), strip_v],
	]
	for s in strips:
		var m := MeshInstance3D.new()
		m.mesh = s[1]
		m.material_override = glow_mat
		m.position = s[0]
		add_child(m)
	var post := BoxMesh.new()
	post.size = Vector3(0.18, 1.3, 0.18)
	for sx in [-8.25, 8.25]:
		for sz in [-8.25, 8.25]:
			var p := MeshInstance3D.new()
			p.mesh = post
			p.material_override = glow_mat
			p.position = Vector3(sx, 0.65, sz)
			add_child(p)


func accent_for(lv: int) -> Color:
	return THEMES.get(lv, THEMES[1])


func apply_level(lv: int) -> void:
	# level theme (grid + boundary glow + goal tint source) and goal size
	if lv == applied_level:
		return
	applied_level = lv
	var c := accent_for(lv)
	glow_mat.albedo_color = c
	grid_mat.albedo_color = Color(c.r * 0.45, c.g * 0.45, c.b * 0.45, 0.55)
	var main := get_parent()
	var goal: Node3D = main.get_node("Goal")
	goal.scale = Vector3.ONE * float(GOAL_SCALE.get(lv, 1.0))


func _process(delta: float) -> void:
	# subtle goal animation — visual only, the agent is never touched
	if goal_ring != null:
		goal_ring.rotation.y += delta * 0.9
	t += delta
	# material colour refresh throttled to 10 Hz (the pulse period is
	# ~2 s, so this is visually identical and skips ~80% of the writes)
	beam_t += delta
	if beam_mat != null and beam_t >= 0.1:
		beam_t = 0.0
		var pulse := 0.75 + 0.25 * sin(t * 3.0)
		beam_mat.albedo_color = Color(
			beam_base.r * pulse, beam_base.g * pulse, beam_base.b * pulse, 1.0
		)
