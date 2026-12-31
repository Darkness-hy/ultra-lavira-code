"""Non-locking grasp-load watchdog: logs soft load events; only hardware faults trigger stop."""
from __future__ import annotations

import time
from dataclasses import dataclass
from math import isfinite
from threading import Lock, Thread

from .gripper import GRIP_CLOSE_BELOW, OmniGripper

UNLOADED_NM = 0.08
UNLOADED_HELD_NM = 0.06
SOFT_MISSING = frozenset({
    "gripper_feedback_timeout", "gripper_group_incomplete", "gripper_feedback_ambiguous",
    "gripper_query_send_failed", "gripper_feedback_conflict",
})


@dataclass(frozen=True)
class Sample:
    stamp: float
    width: float
    torque: float

    @property
    def valid(self) -> bool:
        return all(map(isfinite, (self.stamp, self.width, self.torque))) and self.width >= 0.0


def assess(ref: Sample | None, sample: Sample) -> str:
    if not sample.valid or (ref and (not ref.valid or sample.stamp <= ref.stamp)):
        return "load_feedback_invalid"
    if ref is None:
        return "load_unverified" if abs(sample.torque) <= UNLOADED_NM else ""
    drift = abs(sample.width - ref.width)
    tol = max(0.002, 0.08 * ref.width)
    unloaded = abs(sample.torque) <= UNLOADED_HELD_NM
    if unloaded and drift >= tol:
        return "load_loss_suspected"
    return "load_changed" if (unloaded or drift >= tol) else ""


def assess_unverified(ref: Sample | None, sample: Sample) -> str:
    if not sample.valid or (ref and (not ref.valid or sample.stamp <= ref.stamp)):
        return "load_feedback_invalid"
    if ref is not None and abs(sample.width - ref.width) >= max(0.002, 0.08 * ref.width):
        return "load_loss_suspected"
    return ""


class LoadWatch:
    """Non-locking background grasp-load monitor."""

    MISS_GRACE_S = 1.0
    BUS_FAIL_S = 3.0
    CHANGED_SAMPLES = 3
    LOSS_SAMPLES = 2
    CLEARABLE = frozenset({"load_changed", "load_loss_suspected", "load_feedback_missing", "load_feedback_conflict"})
    SOFT_REASONS = frozenset({"load_changed", "load_loss_suspected", "load_unverified", "load_feedback_missing", "load_feedback_conflict", "load_feedback_invalid"})

    def __init__(self, env, claimed, tolerate_unverified: bool = False):
        self.env, self.claimed = env, claimed
        self.tolerate_unverified = bool(tolerate_unverified)
        self.close_below = GRIP_CLOSE_BELOW
        self.unverified: set[str] = set()
        self.refs: dict[str, Sample] = {}
        self.last: dict[str, float] = {}
        self.miss: dict[str, float] = {}
        self.pending: dict[str, int] = {}
        self.status: dict[str, dict] = {}
        self.events: list[tuple[float, str, str, dict]] = []
        self.lock = Lock()
        self.thread = Thread(target=self.run, name="marvin-load-watch", daemon=True)
        self.heartbeat = time.monotonic()

    def active(self, a: str) -> bool:
        return a not in self.env.locked and self.claimed(a) and 2.0 * self.env.spec.grip_half_open(self.env.grip[a]) < self.close_below

    def start(self) -> None:
        self.thread.start()

    def _forget(self, a: str) -> None:
        for d in (self.refs, self.miss, self.pending, self.last):
            d.pop(a, None)
        self.unverified.discard(a)

    def clear(self, arm: str | None = None) -> None:
        with self.lock:
            if arm:
                self._forget(arm)
                self.status.pop(arm, None)
            else:
                for d in (self.refs, self.last, self.miss, self.pending, self.status):
                    d.clear()
                self.unverified.clear()

    def note_grip(self, arm: str, width_m: float | None = None, torque_nm: float | None = None) -> None:
        with self.lock:
            self.miss.pop(arm, None)
            self.pending.pop(arm, None)
            if width_m is not None and torque_nm is not None and isfinite(float(width_m)) and isfinite(float(torque_nm)):
                now = time.monotonic()
                w, t = float(width_m), float(torque_nm)
                self.refs[arm] = Sample(now, w, t)
                (self.unverified.add if abs(t) <= UNLOADED_NM else self.unverified.discard)(arm)
                self.status[arm] = {"arm": arm, "reason": "", "ts": now, "width_m": w, "torque_nm": t}
                self.last[arm] = now

    def set_support_contact(self, arm: str, active: bool = True) -> None:
        sc = getattr(self.env, "_support_contact", None)
        if sc is None:
            sc = set()
            self.env._support_contact = sc
        (sc.add if active else sc.discard)(arm)

    def rearm(self, arm: str | None = None) -> bool:
        self.clear(arm)
        with self.lock:
            self.heartbeat = time.monotonic()
            if not self.thread.is_alive():
                self.thread = Thread(target=self.run, name="marvin-load-watch", daemon=True)
                return True
        return False

    def trip(self, a: str, reason: str, evidence: dict) -> None:
        now = time.monotonic()
        ev = dict(evidence or {})
        self.status[a] = {"arm": a, "reason": str(reason), "ts": now, **ev}
        self.events.append((now, a, str(reason), ev))
        del self.events[:-200]
        if reason in self.SOFT_REASONS:
            self.env._event("load_telemetry", reason=str(reason), status="telemetry", **ev)
            return
        gr = (getattr(self.env, "grippers", None) or {}).get(a)
        if gr is not None and hasattr(self.env, "_grip_fault"):
            self.env._grip_fault(gr, str(reason))
        else:
            self.env.fail_control(str(reason))

    def check(self, force: bool = False) -> bool:
        with self.lock:
            if self.env.load_issue or self.env._servo_inhibited():
                return False
            for a, g in self.env.grippers.items():
                if not isinstance(g, OmniGripper) or not self.active(a):
                    self._forget(a)
                    continue
                if not force and time.monotonic() - self.last.get(a, -1.0) < 0.10:
                    continue
                if not self._sample(a, g):
                    return False
            return not (self.env.load_issue or self.env._servo_inhibited())

    def _sample(self, a: str, g: OmniGripper) -> bool:
        with self.env._grip_io:
            if not self.active(a) or self.env._servo_inhibited():
                return True
            try:
                fb = g.verified_status()
            except Exception:
                self.env._grip_fault(g, "gripper_query_exception")
                return False
            now = self.heartbeat = time.monotonic()
            if g.io_fault:
                self.env._grip_fault(g, g.io_fault)
                return False
            if fb is None:
                if g.feedback_result == "gripper_feedback_mismatch":
                    self.trip(a, "gripper_feedback_mismatch", {"arm": a})
                    return False
                first = self.miss.setdefault(a, now)
                if now - first > self.BUS_FAIL_S:
                    self.trip(a, "gripper_bus_failure", {"arm": a, "silent_s": round(now - first, 3)})
                    return False
                if now - first >= self.MISS_GRACE_S:
                    self.trip(a, "load_feedback_missing", {"arm": a, "silent_s": round(now - first, 3)})
                self.last[a] = now
                return True
            if fb.get("err_code", 1) != 1:
                g.motor_error = fb.get("err_code")
                self.env._grip_fault(g, "gripper_controller_fault")
                return False
            self.miss.pop(a, None)
            s = Sample(now, g.pos_to_width(fb["q"]), fb["tau"])
            ref = self.refs.get(a)
            reason = assess_unverified(ref, s) if a in self.unverified else assess(ref, s)
            if reason == "load_unverified" and self.tolerate_unverified:
                self.unverified.add(a)
                reason = ""
            if reason in ("load_changed", "load_loss_suspected"):
                streak = self.pending.get(a, 0) + 1
                self.pending[a] = streak
                need = self.LOSS_SAMPLES if reason == "load_loss_suspected" else self.CHANGED_SAMPLES
                if streak < need:
                    self.last[a] = now
                    return True
            self.pending.pop(a, None)
            self.last[a] = now
            if not reason:
                self.refs.setdefault(a, s)
                self.status[a] = {"arm": a, "reason": "", "ts": now, "width_m": s.width, "torque_nm": s.torque}
            else:
                self.trip(a, reason, {"arm": a, "width_m": s.width, "torque_nm": s.torque})
            return True

    def run(self) -> None:
        while not self.env._stop.wait(0.02) and not self.env._servo_inhibited():
            self.heartbeat = time.monotonic()
            try:
                if not self.check():
                    return
            except Exception:
                if self.env._stop.wait(0.1):
                    return


__all__ = ["LoadWatch", "SOFT_MISSING", "Sample", "UNLOADED_HELD_NM", "UNLOADED_NM", "assess", "assess_unverified"]
