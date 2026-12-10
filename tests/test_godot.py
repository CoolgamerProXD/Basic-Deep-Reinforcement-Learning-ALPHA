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
        "WorldEnvironment", "Cam", "UI", "Label", "Env", "Net",
    }
    missing = required - names
    assert not missing, f"missing nodes: {missing}"
    # physics-based agent, not a scripted body
    assert 'type="RigidBody3D" parent="."' in tscn
    assert tscn.count('type="StaticBody3D"') >= 2  # floor + walls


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
    assert "$Label" in ui


def test_no_hardcoded_solution():
    """The agent must not be scripted to move toward the goal."""
    for f in GODOT.glob("*.gd"):
        text = f.read_text(encoding="utf-8")
        assert "move_toward" not in text, f.name
        assert "look_at_goal" not in text, f.name


def test_zip_archive():
    zpath = ROOT / "drl.zip"
    assert zpath.exists(), "drl.zip deliverable missing"
    with zipfile.ZipFile(zpath) as zf:
        names = zf.namelist()
        tops = {n.split("/")[0] for n in names}
        assert tops == {"drl"}, f"zip should contain one top folder, got {tops}"
        assert "drl/project.godot" in names
        assert "drl/main.tscn" in names
        for script in ("main.gd", "env.gd", "net.gd", "ui.gd"):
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
