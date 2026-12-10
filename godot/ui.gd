extends CanvasLayer

# Simple status overlay: mode, level, episode stats, trainer HUD text.

var main: Variant = null
var hud := ""


func init(m: Variant) -> void:
	main = m


func set_hud(t: String) -> void:
	hud = t


func _process(_delta: float) -> void:
	if main == null:
		return
	var mode := "IDLE (no trainer)"
	if not main.net.listening:
		mode = "SERVER FAILED - see Output"
	elif main.net.has_client():
		mode = "TRAINING"
	var txt := "DRL MVP   [%s]\nlevel %d    step %d / %d\nepisode return %.2f    dist %.2f\n%s" % [
		mode,
		main.env.level,
		main.env.steps,
		main.env.max_steps,
		main.env.ep_ret,
		main.env.dist(),
		hud,
	]
	$Label.text = txt
