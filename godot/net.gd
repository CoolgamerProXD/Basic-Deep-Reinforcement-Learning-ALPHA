extends Node

# Newline-delimited JSON over TCP. Godot listens; Python connects.
# The server starts in THIS node's own _ready() — the earliest reliable hook —
# so it can never be skipped by a failure elsewhere in the scene.
# Incoming messages land in `queue`; main.gd drains it during physics.

signal dropped

const DEF_PORT := 8765
# Explicit IPv4 wildcard. Do NOT use the generic wildcard bind: on dual-stack
# systems it can bind IPv6-only — listen() still returns OK, but 127.0.0.1
# becomes unreachable.
const BIND := "0.0.0.0"

var server := TCPServer.new()
var peer: StreamPeerTCP = null
var rbuf := ""
var queue: Array = []
var port := DEF_PORT
var listening := false


func _ready() -> void:
	port = DEF_PORT
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--port="):
			var p := int(a.substr(7))
			if p >= 1 and p <= 65535:
				port = p
			else:
				push_error(
					"net: invalid --port='%s' (need 1-65535), using %d"
					% [a.substr(7), DEF_PORT]
				)
	start_listen(port)


func start_listen(p: int) -> bool:
	if listening:
		return true
	port = p
	var err := server.listen(port, BIND)
	listening = err == OK
	if listening:
		print("DRL TCP SERVER LISTENING ON PORT %d (bind %s)" % [port, BIND])
		return true
	var why := _err_name(err)
	var msg := (
		"DRL TCP SERVER FAILED TO START: cannot bind %s:%d — %s. "
		+ "Is another Godot window or trainer already using port %d? "
		+ "Close it, or pass a free port after '--' e.g. --port=8766."
	) % [BIND, port, why, port]
	push_error(msg)
	print(msg)
	return false


func _err_name(err: int) -> String:
	if err == ERR_ALREADY_IN_USE:
		return "ERR_ALREADY_IN_USE (port already in use)"
	if err == ERR_UNAVAILABLE:
		return "ERR_UNAVAILABLE (address not available on this machine)"
	return "Godot error code %d" % err


func _physics_process(_delta: float) -> void:
	pump()


func has_client() -> bool:
	return peer != null and peer.get_status() == StreamPeerTCP.STATUS_CONNECTED


func pump() -> void:
	if not listening:
		return
	if peer == null:
		if server.is_connection_available():
			peer = server.take_connection()
			peer.set_no_delay(true)
			rbuf = ""
		return
	peer.poll()
	var st := peer.get_status()
	if st == StreamPeerTCP.STATUS_ERROR or st == StreamPeerTCP.STATUS_NONE:
		drop()
		return
	var n := peer.get_available_bytes()
	if n <= 0:
		return
	var res := peer.get_data(n)
	if res[0] != OK:
		drop()
		return
	rbuf += (res[1] as PackedByteArray).get_string_from_utf8()
	while true:
		var idx := rbuf.find("\n")
		if idx < 0:
			break
		var line := rbuf.substr(0, idx)
		rbuf = rbuf.substr(idx + 1)
		line = line.strip_edges()
		if line.is_empty():
			continue
		var msg = JSON.parse_string(line)
		if msg == null:
			send({"ok": 0, "type": "err", "msg": "bad json"})
		else:
			queue.append(msg)


func send(obj: Dictionary) -> bool:
	if peer == null:
		return false
	var data := (JSON.stringify(obj) + "\n").to_utf8_buffer()
	return peer.put_data(data) == OK


func drop() -> void:
	if peer != null:
		peer.disconnect_from_host()
		peer = null
	rbuf = ""
	queue.clear()
	dropped.emit()
