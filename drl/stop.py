"""Graceful-stop controller.

Installs signal handlers that only SET A FLAG — they never raise and never
interrupt an operation mid-flight. The training loop checks the flag at
safe boundaries (after a completed PPO update and evaluation, i.e. never
inside a gradient update) and then saves model + session + experiment
record before exiting cleanly.

This is NOT a pause: training never continues in the background while the
display freezes, and nothing is suspended — the run simply ends at the
next safe checkpoint, exactly as if it had reached its step budget.
"""

from __future__ import annotations

import signal


class Stopper:
    def __init__(self) -> None:
        self.requested = False
        self.how: str | None = None
        self._prev: dict = {}

    def _handler(self, signum, _frame) -> None:
        # flag only: the loop exits at its next safe boundary
        self.requested = True
        try:
            self.how = signal.Signals(signum).name
        except (ValueError, AttributeError):
            self.how = str(signum)

    def install(self) -> None:
        sigs = [signal.SIGINT]
        if hasattr(signal, "SIGBREAK"):      # Windows Ctrl+Break
            sigs.append(signal.SIGBREAK)
        if hasattr(signal, "SIGTERM"):       # settable on POSIX
            sigs.append(signal.SIGTERM)
        for sig in sigs:
            try:
                self._prev[sig] = signal.signal(sig, self._handler)
            except (ValueError, OSError, RuntimeError, TypeError):
                pass  # not the main thread / unsupported — skip quietly

    def restore(self) -> None:
        for sig, handler in self._prev.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError, RuntimeError, TypeError):
                pass
        self._prev.clear()
