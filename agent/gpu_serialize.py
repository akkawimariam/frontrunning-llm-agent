"""
gpu_serialize.py
================
Serialize Llama model calls on a single GPU, with a priority for the
verdict (label-first) lane.

WHY: concurrent generate() is measured ~0.86x slower and fights for VRAM.
The two-lane pipeline must not hold a lock across an entire escalation
window (propose + retrieve + regen + gate) -- only across each atomic
generate -- so a fast-lane batch can use the GPU in the CPU gaps
(retrieval / referee / report build).

PRIORITY (verdict-first design): the verdict lane must not wait behind
a 20-60 s report generation. ``during_verdict()`` announces itself via a
pending counter; report-side ``during_generate()`` callers (a) do not start
while a verdict is pending and (b) poll ``verdict_pending()`` from a
StoppingCriteria (classify_tool._generate_preemptible) so an in-flight
report generation stops within one decode step and is restarted from scratch
afterwards (identical outputs, only the wasted time is lost).

This is a threading.Lock (not asyncio.Lock) because classify_tool runs
generate() inside asyncio.to_thread worker threads.
"""

from __future__ import annotations
import sys as _sys, pathlib as _pl  # repository bootstrap: put paths.py and all section folders on sys.path
_sys.path.insert(0, str(next(p for p in _pl.Path(__file__).resolve().parents if (p / 'paths.py').exists())))
import paths as _paths; _paths.add_to_sys_path()

import threading
import time
from contextlib import contextmanager
from typing import Iterator

_GENERATE_LOCK = threading.Lock()
_PENDING_LOCK = threading.Lock()
_VERDICT_PENDING = 0
_VERDICT_BACKLOG = 0


def verdict_backlog_add(n: int = 1) -> None:
    """A window is waiting for its verdict (called when it is queued)."""
    global _VERDICT_BACKLOG
    with _PENDING_LOCK:
        _VERDICT_BACKLOG += n


def verdict_backlog_done(n: int = 1) -> None:
    global _VERDICT_BACKLOG
    with _PENDING_LOCK:
        _VERDICT_BACKLOG = max(0, _VERDICT_BACKLOG - n)


def verdict_pending() -> bool:
    """True while any window is waiting for its verdict OR a verdict call holds
    the GPU. Tied to the backlog (not just the current call) so the report lane
    cannot slip a long generate between two label windows."""
    return _VERDICT_PENDING > 0 or _VERDICT_BACKLOG > 0


@contextmanager
def during_verdict() -> Iterator[None]:
    """Hold the GPU for one verdict forward; report-side generation yields."""
    global _VERDICT_PENDING
    with _PENDING_LOCK:
        _VERDICT_PENDING += 1
    try:
        _GENERATE_LOCK.acquire()
        try:
            yield
        finally:
            _GENERATE_LOCK.release()
    finally:
        with _PENDING_LOCK:
            _VERDICT_PENDING -= 1


@contextmanager
def during_generate() -> Iterator[None]:
    """Hold the GPU serialize lock for one model.generate() (or stub).

    Report-side call: waits while a verdict is pending so the verdict lane
    always goes first.
    """
    while verdict_pending():
        time.sleep(0.02)
    _GENERATE_LOCK.acquire()
    try:
        yield
    finally:
        _GENERATE_LOCK.release()


def lock_held() -> bool:
    """True if some thread currently holds the generate lock (diagnostics)."""
    return _GENERATE_LOCK.locked()
