extends Node3D

# Coordinates networking, simulation ticks, camera and UI.

@onready var env: Variant = $Env
@onready var net: Variant = $Net
@onready var ui: Variant = $UI
@onready var cube: RigidBody3D = $Agent
@onready var goal: Node3D = $Goal
@onready var cam: Camera3D = $Cam

const DEF_PORT := 8765

var busy := false


func _ready() -> void:
	env.setup(cube, goal)
	var port := DEF_PORT
	var ts := 1.0
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--port="):
			port = int(a.substr(7))
		elif a.begins_with("--ts="):
			ts = float(a.substr(5))
	if ts > 0.0:
		Engine.time_scale = ts
	net.dropped.connect(_on_dropped)
	net.start_listen(port)
	ui.init(self)


func _on_dropped() -> void:
	busy = false


func _physics_process(_delta: float) -> void:
	net.pump()
	while not net.queue.is_empty():
		var msg = net.queue.pop_front()
		_handle(msg)
	if busy:
		env.tick()
		if not env.stepping:
			busy = false
			net.send(env.last)


func _handle(msg) -> void:
	if typeof(msg) != TYPE_DICTIONARY:
		return
	match str(msg.get("cmd", "")):
		"ping":
			net.send({"ok": 1, "type": "pong"})
		"reset":
			busy = false
			var lvl := int(msg.get("level", 1))
			var sd := int(msg.get("seed", 0))
			var res: Dictionary = env.reset_sim(lvl, sd)
			net.send({"ok": 1, "type": "reset", "obs": res["obs"], "dist": res["dist"]})
		"step":
			if busy:
				net.send({"ok": 0, "type": "err", "msg": "busy"})
				return
			var a = msg.get("action", [0.0, 0.0])
			if typeof(a) != TYPE_ARRAY or a.size() < 2:
				net.send({"ok": 0, "type": "err", "msg": "bad action"})
				return
			env.start_step(Vector3(float(a[0]), 0.0, float(a[1])))
			busy = true
		"hud":
			ui.set_hud(str(msg.get("text", "")))
			net.send({"ok": 1, "type": "hud"})
		"bye":
			net.send({"ok": 1, "type": "bye"})
			net.drop()
		_:
			net.send({"ok": 0, "type": "err", "msg": "unknown cmd"})


func _process(delta: float) -> void:
	if cube == null or cam == null:
		return
	var p := cube.global_transform.origin
	var target := p + Vector3(0.0, 9.0, 9.0)
	cam.global_position = cam.global_position.lerp(target, 1.0 - pow(0.0015, delta))
	cam.look_at(p + Vector3(0.0, 0.5, 0.0), Vector3.UP)
