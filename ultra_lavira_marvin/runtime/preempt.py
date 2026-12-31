"""Thread-safe cooperative preemption, mid-execution goal composition, and telemetry hooks."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
import os
import re
import threading
import time
from typing import Any, Callable, Iterator, Sequence

DEFAULT_STOP_FILE = "/tmp/marvin_stop"
ARMS: tuple[str, str] = ("left", "right")


def stop_file_path() -> str:
    return os.environ.get("MARVIN_STOP_FILE", DEFAULT_STOP_FILE)


def stop_file_exists() -> bool:
    return os.path.exists(stop_file_path())


_STOP_EXACT_RE = re.compile(
    r"^(?:please\s+)?(?:stop|halt|freeze|abort|e-?stop|emergency\s+stop|"
    r"停|停下|停一下|停止|别动|不要动|住手|急停|暂停)(?:[!！。.\s]*)$",
    re.IGNORECASE,
)
_HOME_BOTH_RE = re.compile(
    r"^(?:please\s+)?(?:go\s+home|return\s+home|home|reset\s+arms?|"
    r"(?:请|先)?(?:回\s*home|回家|回原位|回原点|归位|复位|收手)(?:一下|吧)?)(?:[!！。.\s]*)$",
    re.IGNORECASE,
)
_HOME_LEFT_RE = re.compile(
    r"^(?:please\s+)?(?:left\s+arm\s+(?:go\s+)?home|home\s+left(?:\s+arm)?|"
    r"(?:请|先)?(?:左臂|左手)(?:回\s*home|回家|回原位|归位|复位|收回去)(?:一下|吧)?)(?:[!！。.\s]*)$",
    re.IGNORECASE,
)
_HOME_RIGHT_RE = re.compile(
    r"^(?:please\s+)?(?:right\s+arm\s+(?:go\s+)?home|home\s+right(?:\s+arm)?|"
    r"(?:请|先)?(?:右臂|右手)(?:回\s*home|回家|回原位|归位|复位|收回去)(?:一下|吧)?)(?:[!！。.\s]*)$",
    re.IGNORECASE,
)


def is_stop_command(text: str) -> bool:
    """Fast local stop utterance matcher (EN + CN)."""
    s = str(text or "").strip()
    if not s:
        return False
    if _STOP_EXACT_RE.match(s):
        return True
    compact = re.sub(r"[\s,，。！!？?.、]+", "", s).lower()
    if "holder" in compact:
        return False
    return len(compact) <= 6 and any(k in compact for k in ("stop", "halt", "freeze", "abort", "停", "别动", "住手", "急停"))


def parse_home_command(text: str) -> tuple[bool, tuple[str, ...] | None]:
    """Parse a direct home utterance into `(is_home, arms_or_none)`."""
    s = str(text or "").strip()
    if not s:
        return False, None
    if _HOME_LEFT_RE.match(s):
        return True, ("left",)
    if _HOME_RIGHT_RE.match(s):
        return True, ("right",)
    if _HOME_BOTH_RE.match(s):
        return True, None
    return False, None


def is_home_command(text: str) -> bool:
    return parse_home_command(text)[0]


class PreemptReason(str, Enum):
    NONE = "none"
    STOP = "stop"
    STEER = "steer"
    RETARGET = "retarget"
    HAND_HOLD = "hand_hold"
    HOME = "home"


@dataclass
class PreemptOutcome:
    status: str
    reason: str = ""
    payload: Any = None
    preempt_reason: PreemptReason = PreemptReason.NONE


class PreemptToken:
    """Thread-safe cooperative preemption token (priority: STOP > HOME > STEER > RETARGET)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.stop_event = threading.Event()
        self.home_event = threading.Event()
        self.steer_event = threading.Event()
        self.retarget_event = threading.Event()
        self.hand_hold_event = threading.Event()
        self.generation: int = 0
        self.stop_reason: str = ""
        self.stop_lock_hold: bool = True
        self.hand_hold_reason: str = ""
        self._pending_steer: dict[str, Any] | None = None
        self._pending_retarget: dict[str, Any] | None = None
        self._pending_home_arms: tuple[str, ...] | None = None

    def check(self, *, check_stop_file: bool = True, include_hand_hold: bool = False) -> PreemptReason:
        if check_stop_file and stop_file_exists():
            with self._lock:
                self.stop_reason = f"stop_file:{stop_file_path()}"
                self.stop_event.set()
            return PreemptReason.STOP
        if self.stop_event.is_set():
            return PreemptReason.STOP
        if self.home_event.is_set():
            return PreemptReason.HOME
        if self.steer_event.is_set():
            return PreemptReason.STEER
        if self.retarget_event.is_set():
            return PreemptReason.RETARGET
        if include_hand_hold and self.hand_hold_event.is_set():
            return PreemptReason.HAND_HOLD
        return PreemptReason.NONE

    def should_interrupt(self, *, check_stop_file: bool = True) -> bool:
        return self.check(check_stop_file=check_stop_file, include_hand_hold=False) != PreemptReason.NONE

    def request_stop(self, reason: str = "user", *, lock_hold: bool = True) -> int:
        with self._lock:
            self.generation += 1
            self.stop_reason = str(reason or "user")
            self.stop_lock_hold = bool(lock_hold)
            self.stop_event.set()
            self.steer_event.clear()
            self.retarget_event.clear()
            self.home_event.clear()
            self._pending_steer = None
            self._pending_retarget = None
            self._pending_home_arms = None
            return self.generation

    def clear_stop(self) -> None:
        with self._lock:
            self.stop_event.clear()
            self.stop_reason = ""
            self.stop_lock_hold = True

    def request_home(self, reason: str = "user", arms: Sequence[str] | None = None) -> int:
        with self._lock:
            self.generation += 1
            self.stop_event.clear()
            self.steer_event.clear()
            self.retarget_event.clear()
            self.hand_hold_event.clear()
            self.hand_hold_reason = ""
            self._pending_steer = None
            self._pending_retarget = None
            norm_arms = tuple(a for a in (arms or ()) if a in ARMS)
            self._pending_home_arms = norm_arms if norm_arms else None
            self.home_event.set()
            return self.generation

    def consume_home(self) -> tuple[bool, tuple[str, ...] | None]:
        with self._lock:
            was = self.home_event.is_set()
            arms = self._pending_home_arms if was else None
            self.home_event.clear()
            self._pending_home_arms = None
            return was, arms

    def request_steer(
        self,
        text: str,
        *,
        source: str = "user",
        prior_active_task: str = "",
        prior_task_family: str = "",
        precomputed_decision: Any = None,
        metadata: dict[str, Any] | None = None,
        ts: float | None = None,
    ) -> int:
        with self._lock:
            self.generation += 1
            self.stop_event.clear()
            self.home_event.clear()
            self.retarget_event.clear()
            self._pending_retarget = None
            self._pending_steer = {
                "text": str(text),
                "source": str(source or "user"),
                "ts": time.perf_counter() if ts is None else float(ts),
                "generation": self.generation,
                "prior_active_task": str(prior_active_task or ""),
                "prior_task_family": str(prior_task_family or ""),
                "precomputed_decision": precomputed_decision,
                "metadata": dict(metadata) if metadata else {},
            }
            self.steer_event.set()
            return self.generation

    def consume_steer(self) -> dict[str, Any] | None:
        with self._lock:
            val = self._pending_steer
            self._pending_steer = None
            self.steer_event.clear()
            return val

    def has_new_utterance(self) -> bool:
        return self.steer_event.is_set()

    def request_retarget(
        self,
        target_update: Any,
        *,
        track_id: Any = None,
        som_id: int | None = None,
        shift_m: float = 0.0,
        kind: str = "retarget",
        ts: float | None = None,
    ) -> int:
        with self._lock:
            if self.stop_event.is_set() or self.home_event.is_set() or self.steer_event.is_set():
                return self.generation
            now = time.perf_counter() if ts is None else float(ts)
            started = min(now, float(self._pending_retarget["started_ts"])) if self._pending_retarget is not None else now

            if isinstance(target_update, dict):
                new_xyz = target_update.get("new_xyz") or target_update.get("center_xyz") or target_update.get("xyz")
                track_id = target_update.get("track_id", track_id)
                som_id = target_update.get("som_id", target_update.get("new_som_id", som_id))
                shift_m = float(target_update.get("shift_m", shift_m))
                kind = str(target_update.get("kind", kind))
            elif hasattr(target_update, "new_xyz") or hasattr(target_update, "center_xyz"):
                new_xyz = getattr(target_update, "new_xyz", None)
                if new_xyz is None:
                    new_xyz = getattr(target_update, "center_xyz", None)
                track_id = getattr(target_update, "track_id", track_id)
                som_id = getattr(target_update, "new_som_id", getattr(target_update, "som_id", som_id))
                shift_m = float(getattr(target_update, "shift_m", shift_m) or shift_m)
                kind = str(getattr(target_update, "kind", kind) or kind)
            else:
                new_xyz = target_update

            if new_xyz is not None:
                new_xyz = [float(v) for v in new_xyz][:3]

            self._pending_retarget = {
                "new_xyz": new_xyz, "track_id": track_id, "som_id": som_id,
                "shift_m": float(shift_m), "kind": str(kind),
                "started_ts": started, "updated_ts": now, "raw": target_update,
            }
            self.retarget_event.set()
            return self.generation

    def consume_retarget(self) -> dict[str, Any] | None:
        with self._lock:
            val = self._pending_retarget
            self._pending_retarget = None
            self.retarget_event.clear()
            return val

    def peek_retarget(self) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._pending_retarget) if self._pending_retarget is not None else None

    def set_hand_hold(self, active: bool, reason: str = "") -> None:
        with self._lock:
            if active:
                self.hand_hold_reason = str(reason or "hand_intrusion")
                self.hand_hold_event.set()
            else:
                self.hand_hold_reason = ""
                self.hand_hold_event.clear()

    def is_hand_hold(self) -> bool:
        return self.hand_hold_event.is_set()

    def wait_while_hand_hold(
        self, *, poll_s: float = 0.02, timeout_s: float | None = None, check_stop_file: bool = True
    ) -> PreemptReason:
        deadline = (time.monotonic() + float(timeout_s)) if timeout_s is not None else None
        step_s = max(0.002, float(poll_s))
        while self.hand_hold_event.is_set():
            reason = self.check(check_stop_file=check_stop_file, include_hand_hold=False)
            if reason != PreemptReason.NONE:
                return reason
            if deadline is not None and time.monotonic() >= deadline:
                return PreemptReason.HAND_HOLD
            time.sleep(step_s)
        return self.check(check_stop_file=check_stop_file, include_hand_hold=False)

    def clear_execution_flags(self) -> None:
        with self._lock:
            self.retarget_event.clear()
            self._pending_retarget = None
            self.hand_hold_event.clear()
            self.hand_hold_reason = ""


_CANCEL_OR_REPLACE_CUES: tuple[str, ...] = (
    "never mind", "nevermind", "cancel", "forget it", "forget the", "skip the rest",
    "stop doing", "don't finish", "do not finish", "instead of", "switch to",
    "change task", "new task", "that's enough", "that is enough", "only put",
    "just put", "only move", "just move",
    "算了", "不用了", "不用再", "不要做了", "别做了", "不要继续", "别继续",
    "取消", "换个任务", "改成", "改为", "只把", "只要", "就行了", "就可以了", "就够了", "不必",
)
_GENERIC_FAMILIES: frozenset[str] = frozenset({"", "generic", "free_atomic", "manipulation", "place_at", "pick_and_place", "unknown"})


def is_explicit_cancel_or_replace(utterance: str) -> bool:
    """Return True only when the user explicitly cancels or replaces the active goal."""
    s = str(utterance or "").strip().lower()
    return bool(s) and any(cue in s for cue in _CANCEL_OR_REPLACE_CUES)


def compose_mid_execution_goal(
    root_goal: str, steer_utterance: str, *, prior_family: str = "", new_family: str = ""
) -> tuple[str, bool]:
    """Compose an active multi-step goal with a mid-execution steering utterance."""
    pg, adj = str(root_goal or "").strip(), str(steer_utterance or "").strip()
    if not pg or not adj or pg == adj:
        return (adj or pg), False
    if is_explicit_cancel_or_replace(adj):
        return adj, False
    pf, nf = str(prior_family or "").strip().lower(), str(new_family or "").strip().lower()
    if pf and nf and (pf not in _GENERIC_FAMILIES) and (nf not in _GENERIC_FAMILIES) and pf != nf:
        return adj, False
    if adj in pg:
        return pg, True
    return f"{pg} (adjustment: {adj})", True


@dataclass
class NullTelemetryHooks:
    """Lightweight pluggable no-op / callback telemetry hook interface."""

    event_cb: Callable[[str, dict[str, Any]], None] | None = None
    decision_cb: Callable[[Any, dict[str, Any]], None] | None = None
    skill_start_cb: Callable[[str, str | None, dict[str, Any]], None] | None = None
    skill_end_cb: Callable[[str, bool, str, float, dict[str, Any]], None] | None = None
    state_change_cb: Callable[[str, str, str], None] | None = None
    records: list[dict[str, Any]] = field(default_factory=list, repr=False)
    record_events: bool = False

    def _store(self, kind: str, data: dict[str, Any]) -> None:
        if self.record_events:
            self.records.append({"ts": time.time(), "kind": kind, **data})

    def on_event(self, event_type: str, payload: dict[str, Any] | None = None) -> None:
        data = dict(payload or {})
        self._store("event", {"event_type": str(event_type), "payload": data})
        if self.event_cb is not None:
            self.event_cb(str(event_type), data)

    def on_decision(self, decision: Any, context: dict[str, Any] | None = None) -> None:
        ctx = dict(context or {})
        self._store("decision", {"decision": decision, "context": ctx})
        if self.decision_cb is not None:
            self.decision_cb(decision, ctx)

    def on_skill_start(self, skill: str, arm: str | None = None, metadata: dict[str, Any] | None = None) -> None:
        meta = dict(metadata or {})
        self._store("skill_start", {"skill": str(skill), "arm": arm, "metadata": meta})
        if self.skill_start_cb is not None:
            self.skill_start_cb(str(skill), arm, meta)

    def on_skill_end(self, skill: str, ok: bool, reason: str = "", duration_s: float = 0.0, metadata: dict[str, Any] | None = None) -> None:
        meta = dict(metadata or {})
        self._store("skill_end", {"skill": str(skill), "ok": bool(ok), "reason": str(reason or ""), "duration_s": float(duration_s), "metadata": meta})
        if self.skill_end_cb is not None:
            self.skill_end_cb(str(skill), bool(ok), str(reason or ""), float(duration_s), meta)

    def on_state_change(self, old_state: str, new_state: str, reason: str = "") -> None:
        self._store("state_change", {"old_state": str(old_state), "new_state": str(new_state), "reason": str(reason or "")})
        if self.state_change_cb is not None:
            self.state_change_cb(str(old_state), str(new_state), str(reason or ""))

    @contextmanager
    def span(self, name: str, **meta: Any) -> Iterator[None]:
        t0 = time.perf_counter()
        self._store("span_start", {"name": str(name), "meta": dict(meta)})
        try:
            yield
        finally:
            self._store("span_end", {"name": str(name), "duration_s": time.perf_counter() - t0, "meta": dict(meta)})

    def close(self) -> None:
        return None


__all__ = [
    "ARMS", "DEFAULT_STOP_FILE", "NullTelemetryHooks", "PreemptOutcome", "PreemptReason", "PreemptToken",
    "compose_mid_execution_goal", "is_explicit_cancel_or_replace", "is_home_command", "is_stop_command",
    "parse_home_command", "stop_file_exists", "stop_file_path",
]
