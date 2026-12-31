"""Cooperative cancellation and planning priority at planning boundaries, never inside device writes."""
from __future__ import annotations

from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar
import threading
import time

_cancel = ContextVar("cancel_plan", default=None)
_trace = ContextVar("diversion", default=None)


def checkpoint() -> None:
    """Abort cooperative planning cleanly when superseded."""
    cancel = _cancel.get()
    if cancel is not None and cancel():
        raise CancelledError("superseded motion plan")


@contextmanager
def cancellable(cancel):
    """Run a planning scope with cooperative cancellation predicate `cancel()`."""
    token = _cancel.set(cancel)
    try:
        checkpoint()
        yield
        checkpoint()
    finally:
        _cancel.reset(token)


def speculative(cancel, fn):
    with cancellable(cancel):
        return fn()


@contextmanager
def diversion(metrics):
    """Mark an urgent retargeting/diversion planning call for fast-path priority."""
    token = _trace.set(metrics)
    try:
        yield
    finally:
        _trace.reset(token)


def fast_path() -> bool:
    """True when running inside an urgent diversion planning scope."""
    return _trace.get() is not None


class PriorityLock:
    """Reentrant planning mutex giving queued urgent diversions priority over background plans."""

    def __init__(self):
        self.cv = threading.Condition()
        self.owner = None
        self.depth = 0
        self.urgent = 0

    def __enter__(self):
        me = threading.get_ident()
        trace = _trace.get()
        start = time.perf_counter()
        with self.cv:
            if self.owner == me:
                self.depth += 1
                return self
            priority = trace is not None
            self.urgent += int(priority)
            try:
                while self.owner is not None or (not priority and self.urgent):
                    checkpoint()
                    self.cv.wait(0.01)
                checkpoint()
                if priority and isinstance(trace, dict) and "lock_ms" in trace:
                    trace["lock_ms"] += (time.perf_counter() - start) * 1000.0
                self.owner, self.depth = me, 1
            finally:
                self.urgent -= int(priority)
                if self.owner is None:
                    self.cv.notify_all()
        return self

    def __exit__(self, *_):
        with self.cv:
            if self.owner != threading.get_ident():
                raise RuntimeError("planning lock owner mismatch")
            self.depth -= 1
            if not self.depth:
                self.owner = None
                self.cv.notify_all()


__all__ = [
    "PriorityLock",
    "cancellable",
    "checkpoint",
    "diversion",
    "fast_path",
    "speculative",
]
