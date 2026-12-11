extends Node3D

# Coordinates networking, simulation ticks, camera and UI.

@onready var env: Variant = $Env
@onready var net: Variant = $Net
@onready var ui: Variant = $UI
@onready var cube: RigidBody3D = $Agent
@onready var goal: Node3D = $Goal
@onready var cam: Camera3D = $Cam

var busy := false


func _ready() -> void:
	# The TCP server starts itself in net.gd::_ready() (child _ready runs
	# first), so the trainer port is open no matter what happens below.
	net.dropped.connect(_on_dropped)
	var ts := 1.0
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--ts="):
			ts = float(a.substr(5))
	if ts > 0.0:
		Engine.time_scale = ts
	env.setup(cube, goal)
	ui.init(self)


func _on_dropped() -> void:
	busy = false


func _physics_process(_delta: float) -> void:
	# net.gd pumps the socket itself; here we only drain decoded messages.
	while not net.queue.is_empty():
		var msg = net.queue.pop_front()
		_handle(msg)
	if busy:
		env.tick()
		if not env.stepping:
			busy = false
			_send_step(env.last)


func _send_step(payload: Dictionary) -> void:
	# Every reply on the wire carries the ok+type envelope that
	# drl/env.py::_rpc validates. env.last is simulation payload only,
	# so wrap it here — sending it raw makes Python reject a valid step.
	var resp := {"ok": 1, "type": "step"}
	resp.merge(payload, true)
	net.send(resp)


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
