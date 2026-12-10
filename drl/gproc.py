"""Find, launch and stop the Godot process for training."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GODOT_DIR = ROOT / "godot"


def find_godot() -> str | None:
    """Locate a Godot 4 binary: $GODOT_BIN first, then common names."""
    env = os.environ.get("GODOT_BIN")
    if env and Path(env).exists():
        return env
    for name in ("godot4", "godot", "Godot", "godot4.3", "godot4.2", "godot4.4"):
        p = shutil.which(name)
        if p:
            return p
    return None


def spawn_godot(
    port: int,
    ts: float = 1.0,
    headless: bool = True,
    log_path: str | Path | None = None,
) -> subprocess.Popen:
    """Start the Godot project listening for a trainer on `port`."""
    binary = find_godot()
    if binary is None:
        raise FileNotFoundError(
            "Godot 4 binary not found. Set GODOT_BIN=/path/to/godot "
            "or install Godot 4.x and add it to PATH."
        )
    cmd = [binary]
    if headless:
        cmd.append("--headless")
    cmd += ["--path", str(GODOT_DIR), "--", f"--port={port}", f"--ts={ts}"]
    log = open(log_path, "w") if log_path else subprocess.DEVNULL
    return subprocess.Popen(
        cmd,
        stdout=log,
        stderr=subprocess.STDOUT,
        cwd=str(ROOT),
    )


def stop_proc(proc: subprocess.Popen | None, timeout: float = 5.0) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)


def wait_port(host: str, port: int, timeout: float = 30.0, proc: subprocess.Popen | None = None) -> None:
    """Wait until a TCP port accepts connections (probe connection is closed
    immediately; Godot handles the disconnect and keeps listening)."""
    import socket

    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Godot exited early with code {proc.returncode}")
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except OSError:
            time.sleep(0.25)
    raise TimeoutError(f"port {host}:{port} did not open within {timeout}s")
