"""Foreground I/O coordination across both end-effector channels of one Marvin controller."""
from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count
from threading import Lock, local

_ids = count(1)
_request = ContextVar("dm_request", default=None)


def trim_485_hex(tag, data) -> str:
    """Trim 256-byte SDK 485 hex string to the valid `tag` byte count."""
    try:
        n = int(tag)
    except (TypeError, ValueError):
        return str(data or "")
    s = str(data or "").strip()
    if n <= 0 or not s:
        return ""
    parts = s.split()
    if len(parts) <= n:
        return " ".join(parts)
    return " ".join(parts[:n])


class GripperIO:
    """Serializes foreground gripper CANFD transactions and aggregates idle empty-rx telemetry."""

    def __init__(self):
        self.lock = Lock()
        self.waiters = 0
        self.quiet_until = 0.0
        self.local = local()
        self.event = None
        self._agg_lock = Lock()
        self._pending_empty = {}

    @contextmanager
    def foreground(self, driver, source):
        current = _request.get()
        if current and current.get("driver") is driver:
            yield
            return
        with self.lock:
            self.waiters += 1
        try:
            with driver._probe_gate:
                driver._probe_epoch += 1
                token = _request.set(
                    {"driver": driver, "source": source, "request_id": next(_ids)}
                )
                self.local.last = None
                try:
                    yield
                finally:
                    _request.reset(token)
        finally:
            with self.lock:
                self.waiters -= 1
                self.quiet_until = time.monotonic() + 0.025

    def busy(self, now: float) -> bool:
        return bool(self.waiters or now < self.quiet_until)

    @contextmanager
    def probe(self, action, request_id):
        token = _request.set(
            {"source": "probe", "action_id": action, "request_id": request_id}
        )
        try:
            yield
        finally:
            _request.reset(token)

    @staticmethod
    def new_id() -> int:
        return next(_ids)

    def _emit_safe(self, record: dict) -> None:
        ev = self.event
        if ev is None:
            return
        try:
            ev("gripper_io", **record)
        except Exception:  # noqa: BLE001
            pass

    def flush(self, ch=None) -> None:
        """Emit any buffered consecutive empty-rx summary for `ch` (or all channels)."""
        pending = []
        with self._agg_lock:
            if ch is None:
                for _, rec in self._pending_empty.values():
                    pending.append(rec)
                self._pending_empty.clear()
            else:
                item = self._pending_empty.pop(ch, None)
                if item is not None:
                    pending.append(item[1])
        for rec in pending:
            self._emit_safe(rec)

    @contextmanager
    def trace(self, session, ch, operation, payload=None):
        req = dict(_request.get() or {"source": "direct", "request_id": next(_ids)})
        req.pop("driver", None)
        start = time.monotonic()
        req.update(
            channel=ch,
            operation=operation,
            payload=payload,
            start_s=start,
            raw=None,
            ok=False,
        )
        acquired = start
        try:
            with session.lock:
                acquired = time.monotonic()
                session._require_connected()
                yield req
        except Exception as exc:
            req["exception"] = type(exc).__name__
            raise
        finally:
            end = time.monotonic()
            raw = req.get("raw")
            if (
                operation == "rx"
                and isinstance(raw, (tuple, list))
                and len(raw) == 2
                and isinstance(raw[0], int)
                and isinstance(raw[1], str)
            ):
                req["raw"] = (raw[0], trim_485_hex(raw[0], raw[1]))
            req.update(
                lock_ms=(acquired - start) * 1000.0,
                elapsed_ms=(end - start) * 1000.0,
            )
            self.local.last = req
            if self.event:
                raw_norm = req.get("raw")
                is_empty_rx = (
                    operation == "rx"
                    and "exception" not in req
                    and req.get("ok") is True
                    and isinstance(raw_norm, (tuple, list))
                    and len(raw_norm) == 2
                    and raw_norm[0] == 0
                )
                to_emit = []
                with self._agg_lock:
                    if is_empty_rx:
                        key = (ch, req.get("source"), req.get("action_id"))
                        prev = self._pending_empty.get(ch)
                        if prev is not None and prev[0] == key:
                            agg = prev[1]
                            agg["empty_rx_count"] += 1
                            agg["end_s"] = end
                            dur_ms = max(0.0, (end - agg["start_s"]) * 1000.0)
                            agg["duration_ms"] = round(dur_ms, 3)
                            agg["elapsed_ms"] = agg["duration_ms"]
                            agg["lock_ms"] = round(agg["lock_ms"] + req["lock_ms"], 3)
                        else:
                            if prev is not None:
                                to_emit.append(prev[1])
                            agg = dict(
                                req,
                                raw=(0, ""),
                                empty_rx_count=1,
                                end_s=end,
                                duration_ms=round(max(0.0, req["elapsed_ms"]), 3),
                            )
                            self._pending_empty[ch] = (key, agg)
                    else:
                        prev = self._pending_empty.pop(ch, None)
                        if prev is not None:
                            to_emit.append(prev[1])
                        to_emit.append(req)
                for rec in to_emit:
                    self._emit_safe(rec)
            elif self._pending_empty:
                with self._agg_lock:
                    self._pending_empty.clear()


__all__ = ["GripperIO", "trim_485_hex"]
