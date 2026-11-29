from __future__ import annotations

import threading
import time
from contextlib import contextmanager


class StartupProgress:
    """Report completed startup phases and elapsed time even during blocking I/O.

    The bar counts phases, not estimated runtime; database queries have no
    reliable total until their results arrive. Periodic lines also work in
    container logs without terminal control sequences.
    """

    def __init__(self, name: str, total: int, interval_seconds: float = 10.0):
        self.name = name
        self.total = total
        self.interval_seconds = interval_seconds
        self.completed = 0
        self.started_at = time.monotonic()
        self.detail = ""

    def items(self, completed: int, total: int) -> None:
        percent = 100.0 * completed / total if total else 100.0
        self.detail = f" | {completed:,}/{total:,} Entities ({percent:.1f}%)"

    @contextmanager
    def phase(self, label: str):
        started_at = time.monotonic()
        self.detail = ""
        stopped = threading.Event()

        def report(state: str):
            bar = "#" * self.completed + "-" * (self.total - self.completed)
            print(
                f"{self.name} [{bar}] {self.completed}/{self.total} Phasen | "
                f"{label}: {state} | Phase {time.monotonic() - started_at:.1f}s, "
                f"gesamt {time.monotonic() - self.started_at:.1f}s{self.detail}",
                flush=True,
            )

        def heartbeat():
            while not stopped.wait(self.interval_seconds):
                report("laeuft")

        report("gestartet")
        reporter = threading.Thread(target=heartbeat, daemon=True)
        reporter.start()
        try:
            yield
        except BaseException:
            stopped.set()
            reporter.join()
            report("fehlgeschlagen")
            raise
        else:
            stopped.set()
            reporter.join()
            self.completed += 1
            report("fertig")
