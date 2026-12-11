extends CanvasLayer

# Training HUD, built in code (no scene nodes needed).
# LIVE section  = real data from the running episode (env.gd).
# PROGRESS section = real evaluation/training telemetry pushed by Python
# via the optional "stats" object on the "hud" command (drl/train.py).
# Nothing here is invented: every number comes from env or stats.

const LEVEL_NAMES := {1: "First Contact", 2: "Distance Training", 3: "Directional Control", 4: "Precision", 5: "Navigation", 6: "Obstacle Course", 7: "Advanced Navigation", 8: "Final Challenge"}

class Sparkline:
	extends Control
	var data: Array = []
	var accent := Color(0.2, 0.95, 1.0)
	const PROMOTE := 0.8   # promotion threshold (mirrors --thresh default)

	func _init() -> void:
		custom_minimum_size = Vector2(410, 88)

	func set_data(d: Array) -> void:
		data = d.duplicate()
		queue_redraw()

	# Real trend from RAW evaluation rates: mean of last 3 vs previous 3.
	# No smoothing is drawn — the polyline always shows the raw values.
	func _trend() -> String:
		var n := data.size()
		if n < 6:
			return "trend: n/a (need 6+ evals)"
		var recent := 0.0
		var prev := 0.0
		for i in range(3):
			recent += float(data[n - 1 - i])
			prev += float(data[n - 4 - i])
		recent /= 3.0
		prev /= 3.0
		var diff := recent - prev
		if diff >= 0.05:
			return "trend: improving (%d%% -> %d%%)" % [
				roundi(prev * 100.0), roundi(recent * 100.0)]
		if diff <= -0.05:
			return "trend: declining (%d%% -> %d%%)" % [
				roundi(prev * 100.0), roundi(recent * 100.0)]
		return "trend: steady (%d%% vs %d%%)" % [
			roundi(prev * 100.0), roundi(recent * 100.0)]

	func _trend_color(s: String) -> Color:
		if s.begins_with("trend: improving"):
			return Color(0.3, 1.0, 0.5)
		if s.begins_with("trend: declining"):
			return Color(1.0, 0.5, 0.4)
		return Color(0.6, 0.7, 0.75)

	func _y(v: float) -> float:
		return size.y - 14.0 - (size.y - 30.0) * clampf(v, 0.0, 1.0)

	func _x(i: int, n: int) -> float:
		return 46.0 + (size.x - 56.0) * float(i) / float(max(1, n - 1))

	func _draw() -> void:
		draw_rect(Rect2(Vector2.ZERO, size), Color(0.03, 0.04, 0.06, 0.9), true)
		draw_rect(Rect2(Vector2.ZERO, size), Color(0.3, 0.6, 0.7, 0.5), false, 1.0)
		var font := get_theme_default_font()
		if data.size() < 2:
			draw_string(
				font, Vector2(12, size.y * 0.55),
				"collecting evaluation results...", HORIZONTAL_ALIGNMENT_LEFT,
				-1, 12, Color(0.55, 0.65, 0.7)
			)
			draw_string(font, Vector2(8, size.y - 5), _trend(),
				HORIZONTAL_ALIGNMENT_LEFT, -1, 11, _trend_color(_trend()))
			return
		var n := data.size()

		# axis labels + half-way guide
		draw_string(font, Vector2(4, 16), "100%",
			HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color(0.5, 0.6, 0.65))
		draw_string(font, Vector2(4, size.y - 6), "0%",
			HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color(0.5, 0.6, 0.65))
		draw_line(Vector2(46, _y(0.5)), Vector2(size.x - 8, _y(0.5)),
			Color(1, 1, 1, 0.08), 1.0)

		# 80% promotion threshold (dashed) — matches the real --thresh rule
		var ty := _y(PROMOTE)
		var tx := 46.0
		while tx < size.x - 8.0:
			draw_line(Vector2(tx, ty), Vector2(minf(tx + 6.0, size.x - 8.0), ty),
				Color(1.0, 0.8, 0.3, 0.55), 1.0)
			tx += 12.0
		draw_string(font, Vector2(size.x - 108, ty - 3), "80% promote",
			HORIZONTAL_ALIGNMENT_LEFT, -1, 10, Color(1.0, 0.8, 0.3, 0.8))

		# RAW evaluation points: polyline + dot per eval + last value
		var pts := PackedVector2Array()
		for i in n:
			pts.append(Vector2(_x(i, n), _y(float(data[i]))))
		draw_polyline(pts, accent, 2.0, true)
		for i in n:
			var c := Color(accent.r, accent.g, accent.b, 0.55)
			draw_circle(pts[i], 2.5, c)
		draw_circle(pts[n - 1], 4.5, Color(1, 1, 1, 0.95))
		var lv := "%d%%" % roundi(clampf(float(data[n - 1]), 0.0, 1.0) * 100.0)
		var lw := font.get_string_size(lv, HORIZONTAL_ALIGNMENT_LEFT, -1, 11).x
		var lx: float = pts[n - 1].x - lw - 8.0
		if lx < 50.0:
			lx = pts[n - 1].x + 8.0
		draw_string(font, Vector2(lx, pts[n - 1].y - 7.0), lv,
			HORIZONTAL_ALIGNMENT_LEFT, -1, 11, Color(1, 1, 1, 0.9))

		# honest trend text from the same raw data (bottom right)
		var tr := _trend()
		var tw := font.get_string_size(tr, HORIZONTAL_ALIGNMENT_LEFT, -1, 11).x
		draw_string(font, Vector2(size.x - 8.0 - tw, size.y - 5), tr,
			HORIZONTAL_ALIGNMENT_LEFT, -1, 11, _trend_color(tr))


var main: Variant = null
var hud := ""
var stats: Dictionary = {}
var accent := Color(0.2, 0.95, 1.0)

var panel: PanelContainer
var mode_label: Label
var lv_label: Label
var ep_label: Label
var dist_label: Label
var bar: ProgressBar
var status_label: Label
var reward_label: Label
var m_label: Label
var a_label: Label
var b_label: Label
var hud_label: Label
var result_panel: PanelContainer
var r_title: Label
var r_meta: Label
var r_reward: Label
var r_len: Label
var r_dist: Label
var r_goal: Label
var r_foot: Label
var graph: Sparkline
var sec1: Label
var sec2: Label
var sec3: Label
var fresh_label: Label
var res_run: Label
var res_lvl: Label
var res_eval: Label

var prev_eps := 0
var result_dead_ms := 0   # wall-clock deadline for the results overlay
var stats_dirty := true
var stats_stale := false  # trainer disconnected; keep last data visible
var sb_ok: StyleBoxFlat    # cached overlay styleboxes (created once)
var sb_fail: StyleBoxFlat

# wall-clock display time (immune to Engine.time_scale / --ts)
const RESULT_MS := 5000
const FADE_MS := 600


func init(m: Variant) -> void:
	main = m
	_build()
	m.env.episode_done.connect(_on_episode_done)
	m.env.level_changed.connect(_on_level_live)


func set_hud(t: String) -> void:
	hud = t
	if hud_label != null:
		hud_label.text = t
		hud_label.visible = t != ""


func set_stats(s: Dictionary) -> void:
	stats = s
	stats_stale = false
	stats_dirty = true


func set_stale() -> void:
	# Trainer went away: KEEP the last evaluation dashboard on screen and
	# only mark it as historical — never wipe data the user is reading.
	stats_stale = true


func set_theme_color(c: Color) -> void:
	accent = c
	if graph != null:
		graph.accent = c
	if sec1 != null:
		sec1.add_theme_color_override("font_color", c)
	if sec2 != null:
		sec2.add_theme_color_override("font_color", c)
	if sec3 != null:
		sec3.add_theme_color_override("font_color", c)
	if panel != null:
		var sb := StyleBoxFlat.new()
		sb.bg_color = Color(0.045, 0.055, 0.08, 0.9)
		sb.border_color = Color(c.r * 0.6, c.g * 0.6, c.b * 0.6, 0.8)
		sb.set_border_width_all(1)
		sb.set_corner_radius_all(6)
		sb.content_margin_left = 12.0
		sb.content_margin_right = 12.0
		sb.content_margin_top = 8.0
		sb.content_margin_bottom = 8.0
		panel.add_theme_stylebox_override("panel", sb)


func _lbl(text: String, size: int = 14, color: Color = Color(0.9, 0.93, 0.96)) -> Label:
	var l := Label.new()
	l.text = text
	l.add_theme_font_size_override("font_size", size)
	l.add_theme_color_override("font_color", color)
	return l


func _txt(l: Label, t: String) -> void:
	# Skip identical writes: these labels are refreshed every frame and a
	# text change can trigger a container relayout of the whole panel.
	if l.text != t:
		l.text = t


func _build() -> void:
	panel = PanelContainer.new()
	panel.position = Vector2(12, 10)
	add_child(panel)

	var v := VBoxContainer.new()
	v.add_theme_constant_override("separation", 3)
	panel.add_child(v)

	var head := HBoxContainer.new()
	head.add_theme_constant_override("separation", 10)
	v.add_child(head)
	head.add_child(_lbl("DRL TRAINING SIM", 16))
	mode_label = _lbl("IDLE", 14, Color(1.0, 0.75, 0.3))
	head.add_child(mode_label)

	v.add_child(_sep())
	sec1 = _lbl("-- LIVE EPISODE --", 13, accent)
	v.add_child(sec1)
	lv_label = _lbl("Level 1 - First Contact", 15)
	v.add_child(lv_label)
	ep_label = _lbl("Episode 0    Step 0 / 300", 14)
	v.add_child(ep_label)
	dist_label = _lbl("dist -    start -    travelled -", 14)
	v.add_child(dist_label)

	bar = ProgressBar.new()
	bar.show_percentage = false
	bar.custom_minimum_size = Vector2(410, 14)
	var bbg := StyleBoxFlat.new()
	bbg.bg_color = Color(0.06, 0.07, 0.1, 1)
	bar.add_theme_stylebox_override("background", bbg)
	var bfill := StyleBoxFlat.new()
	bfill.bg_color = Color(0.2, 0.9, 0.4, 1)
	bar.add_theme_stylebox_override("fill", bfill)
	v.add_child(bar)

	status_label = _lbl("Status: RUNNING", 14, Color(0.7, 0.8, 0.85))
	v.add_child(status_label)
	reward_label = _lbl("Live episode reward: 0.00", 14)
	v.add_child(reward_label)

	v.add_child(_sep())
	sec2 = _lbl("-- LEARNING PROGRESS (evaluation) --", 13, accent)
	v.add_child(sec2)
	fresh_label = _lbl("live evaluation data from trainer", 11, Color(0.55, 0.65, 0.7))
	v.add_child(fresh_label)
	m_label = _lbl("Mastery: -    Eval success: -", 14)
	v.add_child(m_label)
	a_label = _lbl("Avg eval reward: -    Avg final dist: -", 14)
	v.add_child(a_label)
	b_label = _lbl("Best eval dist: -    Timesteps: -", 14)
	v.add_child(b_label)
	v.add_child(_lbl("eval success rate per evaluation (raw, no smoothing)", 11, Color(0.55, 0.65, 0.7)))
	graph = Sparkline.new()
	graph.accent = accent
	v.add_child(graph)

	# ---- RESEARCH section: display-only, fed exclusively from the stats
	# payload pushed by Python (never writes to env or the policy) ----
	v.add_child(_sep())
	sec3 = _lbl("-- RESEARCH --", 13, accent)
	v.add_child(sec3)
	res_run = _lbl("run -    state -", 12, Color(0.75, 0.85, 0.9))
	v.add_child(res_run)
	res_lvl = _lbl("steps -    ckpt -", 12, Color(0.75, 0.85, 0.9))
	v.add_child(res_lvl)
	res_eval = _lbl("eval -    trend -", 12, Color(0.75, 0.85, 0.9))
	v.add_child(res_eval)

	hud_label = _lbl("", 13, Color(0.75, 0.85, 0.9))
	hud_label.visible = false
	v.add_child(hud_label)

	# episode-results overlay (bottom centre): built once, filled on each
	# genuine episode end, kept up for RESULT_MS of wall-clock time
	result_panel = PanelContainer.new()
	result_panel.anchor_left = 0.5
	result_panel.anchor_right = 0.5
	result_panel.anchor_top = 1.0
	result_panel.anchor_bottom = 1.0
	result_panel.offset_left = -300.0
	result_panel.offset_right = 300.0
	result_panel.offset_top = -252.0
	result_panel.offset_bottom = -18.0
	result_panel.grow_horizontal = Control.GROW_DIRECTION_BOTH
	result_panel.grow_vertical = Control.GROW_DIRECTION_BEGIN
	result_panel.visible = false
	add_child(result_panel)

	var rv := VBoxContainer.new()
	rv.add_theme_constant_override("separation", 3)
	result_panel.add_child(rv)

	r_title = _lbl("", 30)
	r_title.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	rv.add_child(r_title)
	r_meta = _lbl("", 15, Color(0.8, 0.87, 0.92))
	r_meta.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	rv.add_child(r_meta)
	r_reward = _lbl("", 17)
	r_reward.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	rv.add_child(r_reward)
	r_len = _lbl("", 17)
	r_len.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	rv.add_child(r_len)
	r_dist = _lbl("", 17)
	r_dist.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	rv.add_child(r_dist)
	r_goal = _lbl("", 17)
	r_goal.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	rv.add_child(r_goal)
	r_foot = _lbl("", 13, Color(0.65, 0.75, 0.8))
	r_foot.horizontal_alignment = HORIZONTAL_ALIGNMENT_CENTER
	rv.add_child(r_foot)

	# two styleboxes built once and reused on every episode end
	sb_ok = _result_style(Color(0.25, 1.0, 0.45))
	sb_fail = _result_style(Color(1.0, 0.4, 0.35))

	set_theme_color(accent)


func _result_style(border: Color) -> StyleBoxFlat:
	var sb := StyleBoxFlat.new()
	sb.bg_color = Color(0.045, 0.055, 0.08, 0.94)
	sb.border_color = border
	sb.set_border_width_all(2)
	sb.set_corner_radius_all(8)
	sb.content_margin_left = 20.0
	sb.content_margin_right = 20.0
	sb.content_margin_top = 12.0
	sb.content_margin_bottom = 12.0
	return sb


func _sep() -> HSeparator:
	return HSeparator.new()


func _on_episode_done(success: bool, s: int, ret: float) -> void:
	# Called ONLY when env.gd reports a real episode end (goal reached or
	# time limit). All values are read synchronously from the finished
	# episode — nothing here is invented and training is never paused.
	var env = main.env
	result_dead_ms = Time.get_ticks_msec() + RESULT_MS
	result_panel.visible = true
	result_panel.modulate.a = 1.0

	r_meta.text = "Level %d - %s    episode %d" % [
		env.level, str(LEVEL_NAMES.get(env.level, "?")), env.episodes]
	r_reward.text = "Episode reward: %.2f" % ret
	r_len.text = "Length: %d steps" % s
	r_dist.text = "Start distance: %.2f m    Final distance: %.2f m" % [
		env.start_d, env.prev_dist]

	if success:
		var c := Color(0.25, 1.0, 0.45)
		r_title.text = "SUCCESS"
		r_title.add_theme_color_override("font_color", c)
		r_goal.text = "Goal reached: YES"
		r_goal.add_theme_color_override("font_color", c)
		r_foot.text = "goal reached - training continues"
		status_label.text = "Status: goal reached"
		status_label.add_theme_color_override("font_color", c)
		result_panel.add_theme_stylebox_override("panel", sb_ok)
	else:
		var c := Color(1.0, 0.4, 0.35)
		r_title.text = "EPISODE FAILED"
		r_title.add_theme_color_override("font_color", c)
		r_goal.text = "Goal reached: NO"
		r_goal.add_theme_color_override("font_color", c)
		r_foot.text = "time limit reached - a normal training outcome"
		status_label.text = "Status: goal not reached"
		status_label.add_theme_color_override("font_color", c)
		result_panel.add_theme_stylebox_override("panel", sb_fail)


func _on_level_live(_lv: int) -> void:
	pass  # level line is refreshed every frame from env; hook kept for clarity


func _process(_delta: float) -> void:
	if main == null:
		return
	var env = main.env

	# ---- mode badge (connection state + data freshness) ----
	var m := ""
	if not main.net.listening:
		m = "SERVER FAILED - see Output"
	elif not main.net.has_client():
		m = "IDLE (last data)" if not stats.is_empty() else "IDLE (no trainer)"
	else:
		m = str(stats.get("mode", ""))
		if m == "":
			m = "CONNECTED"
	_txt(mode_label, m)

	# ---- live episode (real env data) ----
	var lv: int = env.level
	_txt(lv_label, "Level %d - %s" % [lv, str(LEVEL_NAMES.get(lv, "?"))])
	_txt(ep_label, "Episode %d    Step %d / %d" % [
		env.episodes, env.steps, env.max_steps])
	var d: float = env.dist()
	var sd: float = env.start_d
	_txt(dist_label, "dist %.2f m    start %.2f m    travelled %+.2f m" % [
		d, sd, sd - d])
	var bv: float = 0.0
	if sd > 0.001:
		bv = clampf((1.0 - d / sd) * 100.0, 0.0, 100.0)
	if absf(bar.value - bv) >= 0.5:
		bar.value = bv
	_txt(reward_label, "Live episode reward: %.2f" % env.ep_ret)

	# new episode started -> status back to running
	if env.episodes != prev_eps:
		prev_eps = env.episodes
		_txt(status_label, "Status: RUNNING")
		status_label.add_theme_color_override("font_color", Color(0.7, 0.8, 0.85))

	# ---- evaluation telemetry (pushed by Python; never mixed with live) ----
	if stats.is_empty():
		_txt(fresh_label, "awaiting trainer stats")
		_txt(m_label, "Mastery: -    Eval success: -")
		_txt(a_label, "Avg eval reward: -    Avg final dist: -")
		_txt(b_label, "Best eval dist: -    Timesteps: -")
	else:
		_txt(fresh_label,
			"last received eval data (trainer disconnected)"
			if stats_stale
			else "current eval data from trainer")
		var mastery := float(stats.get("mastery", 0.0))
		var succ := float(stats.get("success", 0.0))
		var n_eps := int(stats.get("eval_eps", 0))
		# mastery status is the eval-rate vs the promotion threshold (80%)
		var mstat := "in progress (<80% eval)" if mastery < 0.8 else "MASTERED (>=80% eval)"
		_txt(m_label, "Mastery: %d%% - %s    Eval success: %d%% of %d eps" % [
			roundi(mastery * 100.0), mstat, roundi(succ * 100.0), n_eps])
		_txt(a_label, "Avg eval reward: %.2f    Avg final dist: %.2f m" % [
			float(stats.get("avg_ret", 0.0)), float(stats.get("avg_dist", 0.0))])
		_txt(b_label, "Best eval dist: %.2f m    Timesteps: %d" % [
			float(stats.get("best_dist", 0.0)), int(stats.get("steps", 0))])
		if stats_dirty:
			graph.set_data(stats.get("success_hist", []))
			stats_dirty = false

	# ---- RESEARCH section (display-only; all values from stats/env reads)
	var run_s := "-"
	var steps_s := "-"
	var ckpt_s := "-"
	var ev_s := "-"
	var ne_s := "0"
	var tr_s := "-"
	if not stats.is_empty():
		if str(stats.get("run_id", "")) != "":
			run_s = str(stats["run_id"])
		steps_s = str(int(stats.get("steps", 0)))
		if str(stats.get("ckpt_at", "")) != "":
			ckpt_s = str(stats["ckpt_at"])
		ev_s = "%d%%" % roundi(float(stats.get("success", 0.0)) * 100.0)
		ne_s = str(int(stats.get("eval_eps", 0)))
		if str(stats.get("trend", "")) != "":
			tr_s = str(stats["trend"])
	_txt(res_run, "run %s    state %s" % [run_s, m])
	_txt(res_lvl, "L%d %s    %s steps    ckpt %s" % [
		env.level, str(LEVEL_NAMES.get(env.level, "?")), steps_s, ckpt_s])
	_txt(res_eval, "eval %s of %s evals    trend %s" % [ev_s, ne_s, tr_s])

	# ---- episode-results overlay: wall-clock deadline, non-blocking ----
	if result_dead_ms > 0:
		var left := result_dead_ms - Time.get_ticks_msec()
		if left <= 0:
			result_dead_ms = 0
			result_panel.visible = false
			result_panel.modulate.a = 1.0
		else:
			result_panel.visible = true
			result_panel.modulate.a = clampf(float(left) / float(FADE_MS), 0.0, 1.0)
