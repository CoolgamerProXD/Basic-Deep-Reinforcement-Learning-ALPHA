"""Structural verification of the Godot project (no engine required),
plus a live headless run when a Godot binary is available."""

import re
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

from drl import gproc

ROOT = Path(__file__).resolve().parent.parent
GODOT = ROOT / "godot"


def test_project_godot_file():
    p = GODOT / "project.godot"
    assert p.exists()
    text = p.read_text(encoding="utf-8")
    assert "config_version=5" in text
    assert 'run/main_scene="res://main.tscn"' in text
    assert "config/name=" in text
    assert (GODOT / "main.tscn").exists()
    assert (GODOT / "icon.svg").exists()


def test_scene_references_exist():
    tscn = (GODOT / "main.tscn").read_text(encoding="utf-8")
    refs = re.findall(r'path="res://([^"]+)"', tscn)
    assert refs, "scene references no external resources"
    for r in refs:
        assert (GODOT / r).exists(), f"missing referenced file: {r}"


def test_scene_has_required_nodes():
    tscn = (GODOT / "main.tscn").read_text(encoding="utf-8")
    names = set(re.findall(r'\[node name="([^"]+)"', tscn))
    required = {
        "Main", "Floor", "Walls", "Agent", "Goal", "Sun",
        "WorldEnvironment", "Cam", "UI", "Env", "Net", "Deco",
        "Ring", "Beam", "GlowTop",
    }
    missing = required - names
    assert not missing, f"missing nodes: {missing}"
    # physics-based agent, not a scripted body
    assert 'type="RigidBody3D" parent="."' in tscn
    assert tscn.count('type="StaticBody3D"') >= 2  # floor + walls
    # obstacle pool exists, hidden and collision-disabled by default so
    # levels 1-4 keep baseline physics until env.gd enables them
    obst = [s for s in tscn.split("[node ") if s.startswith('name="Obstacle')]
    assert len(obst) == 5, f"expected 5 obstacle bodies, got {len(obst)}"
    for b in obst:
        assert "visible = false" in b, "obstacles must start hidden"
    assert tscn.count("disabled = true") == 5, "obstacle shapes start disabled"


def test_scripts_wired_and_sane():
    for f in sorted(GODOT.glob("*.gd")):
        text = f.read_text(encoding="utf-8")
        assert text.lstrip().startswith("extends"), f.name
        for a, b in (("(", ")"), ("{", "}"), ("[", "]")):
            assert text.count(a) == text.count(b), (
                f"{f.name}: unbalanced {a}{b}"
            )
        assert text.count('"') % 2 == 0, f"{f.name}: unbalanced quotes"
    main = (GODOT / "main.gd").read_text(encoding="utf-8")
    assert "_physics_process" in main
    env = (GODOT / "env.gd").read_text(encoding="utf-8")
    # physics-driven agent: forces, no scripted motion, real reward logic
    assert "apply_central_force" in env
    assert "reset_sim" in env
    assert "reward" in env
    net = (GODOT / "net.gd").read_text(encoding="utf-8")
    assert "TCPServer" in net
    ui = (GODOT / "ui.gd").read_text(encoding="utf-8")
    # HUD is built in code: live section + eval telemetry + graph
    assert "set_stats" in ui
    assert "Sparkline" in ui
    assert "episode_done" in ui
    deco = (GODOT / "deco.gd").read_text(encoding="utf-8")
    # visual layer only: builds grid/theme, never touches the agent body
    assert "_build_grid" in deco
    assert "apply_central_force" not in deco
    assert "global_transform" not in deco


def test_no_hardcoded_solution():
    """The agent must not be scripted to move toward the goal."""
    for f in GODOT.glob("*.gd"):
        text = f.read_text(encoding="utf-8")
        assert "move_toward" not in text, f.name
        assert "look_at_goal" not in text, f.name


def test_tcp_server_startup_path():
    """The trainer port must open on its own, on IPv4, with loud messages."""
    net = (GODOT / "net.gd").read_text(encoding="utf-8")
    tscn = (GODOT / "main.tscn").read_text(encoding="utf-8")
    main = (GODOT / "main.gd").read_text(encoding="utf-8")

    # 1) TCPServer created and listen() called inside net.gd
    assert "TCPServer.new()" in net
    assert "server.listen(port, BIND)" in net

    # 2) startup happens in net.gd's OWN _ready (child ready runs before the
    #    root script, so nothing else can skip it)
    ready_body = net.split("func _ready()")[1].split("\nfunc ")[0]
    assert "start_listen" in ready_body, "listen must run from net _ready"
    # main.gd must not be a second (or only) startup owner
    assert "start_listen" not in main

    # 3) explicit IPv4 bind — "*" can become IPv6-only on dual-stack systems,
    #    leaving 127.0.0.1 unreachable while listen() still reports OK
    assert 'const BIND := "0.0.0.0"' in net
    assert '"*"' not in net

    # 4) the socket is pumped by net.gd itself
    phys_body = net.split("func _physics_process")[1].split("\nfunc ")[0]
    assert "pump()" in phys_body
    assert "net.pump()" not in main

    # 5) scene wiring: Net node -> net.gd
    net_blocks = [s for s in tscn.split("[node ") if s.startswith('name="Net"')]
    assert len(net_blocks) == 1
    assert 'script = ExtResource("3_net")' in net_blocks[0]

    # 6) clear startup message + actionable failure messages
    assert "DRL TCP SERVER LISTENING ON PORT" in net
    assert "DRL TCP SERVER FAILED TO START" in net
    assert "ERR_ALREADY_IN_USE" in net
    assert "--port=" in net  # tells the user how to escape a busy port


def test_zip_archive():
    zpath = ROOT / "drl.zip"
    assert zpath.exists(), "drl.zip deliverable missing"
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
        tops = {n.split("/")[0] for n in names}
        assert tops == {"drl"}, f"zip should contain one top folder, got {tops}"
        assert "drl/project.godot" in names
        assert "drl/main.tscn" in names
        for script in ("main.gd", "env.gd", "net.gd", "ui.gd", "deco.gd"):
            assert f"drl/{script}" in names, script
        bad = [
            n for n in names
            if "__pycache__" in n or "/.godot/" in n or n.endswith(".tmp")
        ]
        assert not bad, f"junk in zip: {bad}"


@pytest.mark.skipif(
    gproc.find_godot() is None,
    reason="Godot binary not available in this environment",
)
def test_godot_headless_run():
    """Live check: project opens and the main scene runs."""
    binary = gproc.find_godot()
    r = subprocess.run(
        [binary, "--headless", "--path", str(GODOT), "--quit-after", "120"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    out = (r.stdout or "") + (r.stderr or "")
    assert r.returncode == 0, out
    assert "SCRIPT ERROR" not in out, out
    assert "ERROR: Cannot open file" not in out, out
