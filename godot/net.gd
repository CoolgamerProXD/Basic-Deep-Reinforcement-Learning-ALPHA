extends Node

# Newline-delimited JSON over TCP. Godot listens; Python connects.
# Incoming messages land in `queue`; main.gd drains it during physics.

signal dropped

var server := TCPServer.new()
var peer: StreamPeerTCP = null
var rbuf := ""
var queue: Array = []
var port := 8765
var listening := false


func start_listen(p: int) -> bool:
	port = p
	var err := server.listen(port, "*")
	listening = err == OK
	if not listening:
		push_error("net: listen on %d failed: %d" % [port, err])
	return listening


func has_client() -> bool:
	return peer != null and peer.get_status() == StreamPeerTCP.STATUS_CONNECTED


func pump() -> void:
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
