"""Feedback-based motion completion, contact confirmation, and per-joint tracking monitors.

Pure read-only observers over measured robot telemetry; never issue actuator commands.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


class Unverified(RuntimeError):
    """Raised when feedback cannot confirm safe completion or contact."""


@dataclass(frozen=True)
class SettleResult:
    """Structured outcome of a feedback-based trajectory settling check."""

    settled: bool
    reason: str
    elapsed_s: float
    tcp_error_m: float | None = None
    max_joint_speed: float | None = None
    frames: int = 0


@dataclass
class Settling:
    previous: tuple | None = None
    consecutive: int = 0
    tcp_error: float | None = None
    speed: float | None = None
    precision: bool = True
    soft_age_s: float = 0.060
    hard_age_s: float = 0.250
    max_jitter_frames: int = 6
    max_order_jitter: int = 3
    jitter_count: int = 0
    order_jitter_count: int = 0

    def observe(self, stamp, serial, q, target, tcp, now, *, contact_landed: bool = False) -> bool:
        q = np.asarray(q, dtype=float)
        target = np.asarray(target, dtype=float)
        if (
            serial is None
            or stamp is None
            or now is None
            or not np.isfinite([stamp, serial, now]).all()
            or q.shape != (7,)
            or target.shape != (7,)
            or not np.isfinite([q, target]).all()
        ):
            raise Unverified("settle_feedback")

        age = float(now - stamp)
        if age < -0.010 or age > self.hard_age_s:
            raise Unverified("settle_feedback")
        if age > self.soft_age_s:
            self.consecutive = 0
            self.jitter_count += 1
            if self.jitter_count >= self.max_jitter_frames:
                raise Unverified("settle_feedback")
            return False
        self.jitter_count = 0

        self.tcp_error = float(np.linalg.norm(tcp(q) - tcp(target)))
        if not np.isfinite(self.tcp_error):
            raise Unverified("settle_pose")

        max_dq = float(np.max(np.abs(q - target)))
        tcp_tol = 0.005 if self.precision else 0.025
        joint_tol = 0.012 if self.precision else 0.050
        speed_tol = (0.10 if contact_landed else 0.055) if self.precision else 0.30
        dt_tol = 0.120 if self.precision else 0.250
        req_frames = 3 if self.precision else 1

        if self.previous is not None:
            last, seq, old = self.previous
            if serial == seq:
                return False
            if serial < seq or stamp <= last:
                self.consecutive = 0
                self.order_jitter_count += 1
                if self.order_jitter_count >= self.max_order_jitter:
                    raise Unverified("settle_order")
                return False
            self.order_jitter_count = 0
            dt = float(stamp - last)
            self.speed = float(np.max(np.abs(q - old)) / dt)
            if contact_landed:
                good = dt <= dt_tol and self.speed <= speed_tol
            else:
                good = (
                    dt <= dt_tol
                    and self.tcp_error <= tcp_tol
                    and max_dq <= joint_tol
                    and self.speed <= speed_tol
                )
            self.consecutive = self.consecutive + 1 if good else 0
        elif not self.precision:
            self.speed = 0.0
            good = self.tcp_error <= tcp_tol and max_dq <= joint_tol
            self.consecutive = 1 if good else 0

        self.previous = (stamp, serial, q.copy())
        return self.consecutive >= req_frames


def supported(diag: dict | None, now: float, segment: str, max_age_s: float | None = None, *, stationary=None) -> bool:
    """Confirm whether a prior landing record provides verified physical support for release."""
    if not isinstance(diag, dict):
        return False
    if diag.get("segment") != segment:
        return False
    if diag.get("soft_landed") is not True:
        return False
    if int(diag.get("contact_frames", 0) or 0) < 3:
        return False
    if stationary is False:
        return False
    if diag.get("stationary") is False or diag.get("moved_since_contact") is True:
        return False

    contact_s = diag.get("contact_s")
    if contact_s is not None:
        try:
            cs = float(contact_s)
            now_f = float(now)
        except (TypeError, ValueError):
            return False
        if not (np.isfinite(cs) and np.isfinite(now_f)):
            return False
        age = now_f - cs
        if age < -1e-6:
            return False
        if max_age_s is not None and age > float(max_age_s):
            return False
    return True


@dataclass
class Contact:
    """Multi-frame contact confirmation with hysteresis against static holding noise."""

    count: int = 0
    serial: int | None = None
    sign: float = 0.0
    stamp: float = 0.0
    low: int = 0
    order_jitter_count: int = 0

    LOST_RATIO = 0.4
    LOST_FRAMES = 3
    FXY_EXCESS_N = 10.0
    HARD_GAP_S = 0.250
    MAX_ORDER_JITTER = 3

    @property
    def confirmed(self) -> bool:
        return self.count >= 3 and self.low == 0

    supported = staticmethod(supported)

    def check(self, serial, now, fz, fxy, wrist, shoulder, threshold, w_limit, near) -> bool:
        if (
            not np.isfinite([fz, fxy, wrist, shoulder, threshold]).all()
            or serial is None
            or not np.isfinite([serial, now, w_limit]).all()
            or threshold <= 0
            or w_limit <= 0
        ):
            raise Unverified("contact_feedback")
        if (
            abs(fz) >= min(18.0, 2.35 * threshold)
            or fxy >= self.FXY_EXCESS_N
            or wrist >= min(3.5, 1.75 * w_limit)
            or shoulder >= 14.0
        ):
            raise Unverified("contact_excess")
        if not near or abs(fz) < threshold:
            if self.count:
                if near and abs(fz) >= self.LOST_RATIO * threshold:
                    self.low = 0
                    if serial is not None and (self.serial is None or serial > self.serial):
                        self.serial, self.stamp = serial, now
                        if np.sign(fz) == self.sign:
                            self.count += 1
                    return self.confirmed
                self.low += 1
                if not near or self.low >= self.LOST_FRAMES:
                    raise Unverified("contact_lost")
                if serial is not None and (self.serial is None or serial > self.serial):
                    self.serial, self.stamp = serial, now
                return False
            return False
        self.low = 0
        if self.count:
            if serial == self.serial:
                return self.confirmed
            if self.sign != np.sign(fz):
                raise Unverified("contact_discontinuous")
            dt = float(now - self.stamp)
            if dt < -0.010 or dt > self.HARD_GAP_S:
                raise Unverified("contact_discontinuous")
            if serial < self.serial:
                self.order_jitter_count += 1
                if self.order_jitter_count >= self.MAX_ORDER_JITTER:
                    raise Unverified("contact_discontinuous")
                return self.confirmed
            self.order_jitter_count = 0
        self.serial, self.stamp, self.sign = serial, now, float(np.sign(fz))
        self.count += 1
        return self.count >= 3


class JointTrackingMonitor:
    """Track per-joint progress independently in radians and monotonic seconds."""

    window_s = 0.35
    min_progress = 0.004
    servo_tolerance = 0.08
    active_otg_servo_max = 0.20
    active_otg_raw_precision_limit = 0.65

    def __init__(self, n: int = 7):
        self.since = np.full(int(n), np.nan, dtype=float)
        self.origin = np.zeros(int(n), dtype=float)
        self.filtered_origin = np.zeros(int(n), dtype=float)
        self.prev_filtered = np.full(int(n), np.nan, dtype=float)
        self.direction = np.zeros(int(n), dtype=float)
        self.servo_mode = np.zeros(int(n), dtype=bool)

    def reset(self) -> None:
        self.since[:] = np.nan
        self.origin[:] = 0.0
        self.filtered_origin[:] = 0.0
        self.prev_filtered[:] = np.nan
        self.direction[:] = 0.0
        self.servo_mode[:] = False

    def check(self, q, cmd, filtered, *, now: float, precision: bool, max_dq: float) -> str | None:
        q = np.asarray(q, dtype=float)
        cmd = np.asarray(cmd, dtype=float)
        filtered = np.asarray(filtered, dtype=float)
        if (
            q.shape != self.origin.shape
            or cmd.shape != q.shape
            or filtered.shape != q.shape
            or not np.isfinite([q, cmd, filtered]).all()
        ):
            return "invalid_joint_feedback"
        raw = cmd - q
        servo = filtered - q
        base_limit = 0.45 if precision else 0.75
        abs_servo = np.abs(servo)
        abs_raw = np.abs(raw)
        if abs_servo.max() >= base_limit:
            j = int(abs_servo.argmax())
            return f"J{j + 1}:hard_limit:{abs_servo[j]:.3f}"
        if precision:
            df = filtered - self.prev_filtered
            gap = cmd - filtered
            filtered_advancing = (
                np.isfinite(self.prev_filtered)
                & (abs_servo <= self.active_otg_servo_max)
                & ((df * np.sign(gap)) >= self.min_progress)
            )
            raw_limits = np.where(filtered_advancing, self.active_otg_raw_precision_limit, base_limit)
        else:
            raw_limits = np.full_like(abs_raw, base_limit)
        over_raw = np.flatnonzero(abs_raw >= raw_limits)
        if over_raw.size:
            j = int(over_raw[int(np.argmax(abs_raw[over_raw] - raw_limits[over_raw]))])
            return f"J{j + 1}:hard_limit:{abs_raw[j]:.3f}"
        self.prev_filtered = filtered.copy()

        servo_bad = np.abs(servo) > self.servo_tolerance
        pending = servo_bad | (np.abs(raw) > max(self.servo_tolerance, 2.0 * float(max_dq)))
        sign = np.sign(np.where(servo_bad, servo, raw))
        q_advanced = (q - self.origin) * self.direction >= self.min_progress
        filtered_active = (~servo_bad) & (np.abs(filtered - self.filtered_origin) >= self.min_progress)
        advanced = q_advanced | filtered_active
        restart = pending & (
            np.isnan(self.since)
            | (sign != self.direction)
            | (servo_bad != self.servo_mode)
            | advanced
        )
        self.since[~pending] = np.nan
        self.since[restart] = now
        self.origin[restart] = q[restart]
        self.filtered_origin[restart] = filtered[restart]
        self.direction[restart] = sign[restart]
        self.servo_mode[restart] = servo_bad[restart]
        stalled = np.flatnonzero(now - self.since >= self.window_s)
        if stalled.size:
            j = int(stalled[0])
            if not servo_bad[j]:
                return f"J{j + 1}:no_progress:safety_clip:raw={raw[j]:.3f}:servo={servo[j]:.3f}"
            return f"J{j + 1}:no_progress:raw={raw[j]:.3f}:servo={servo[j]:.3f}"
        return None


def settle(
    driver,
    tcp: Callable[[np.ndarray], np.ndarray],
    target: Callable[[], np.ndarray],
    abort: Callable[[], bool],
    monitor: Callable[[], bool],
    report: Callable[[str, float, float | None, float | None], Any] | None = None,
    *,
    precision: bool = True,
    timeout_s: float | None = None,
    contact_landed=False,
    clock: Callable[[], float] = time.monotonic,
    pause: Callable[[float], None] = time.sleep,
) -> SettleResult:
    """Wait on measured joint feedback only; raises `Unverified` on timeout or anomaly."""
    start = clock()
    limit_s = float(timeout_s) if timeout_s is not None else (1.0 if precision else 0.35)
    tracker = Settling(precision=bool(precision))
    result = "settle_timeout"
    transient_reads = 0
    try:
        while clock() - start < limit_s:
            if abort():
                raise Unverified("settle_interrupted")
            try:
                q, stamp, serial = driver.read_motion_sample()
                transient_reads = 0
            except TimeoutError as exc:
                transient_reads += 1
                if transient_reads >= 3:
                    result = "settle_read_failed"
                    raise Unverified(result) from exc
                pause(0.006)
                continue
            if abort():
                raise Unverified("settle_interrupted")
            ready = monitor()
            landed_now = bool(contact_landed()) if callable(contact_landed) else bool(contact_landed)
            if tracker.observe(stamp, serial, q, target(), tcp, clock(), contact_landed=landed_now) and ready:
                if clock() - start >= limit_s or abort():
                    raise Unverified("settle_interrupted")
                result = "settled" if precision else "settled_light"
                return SettleResult(
                    settled=True,
                    reason=result,
                    elapsed_s=float(clock() - start),
                    tcp_error_m=tracker.tcp_error,
                    max_joint_speed=tracker.speed,
                    frames=tracker.consecutive,
                )
            pause(0.006)
        raise Unverified(result)
    except Unverified as exc:
        result = str(exc)
        raise
    except Exception as exc:
        result = "settle_read_failed"
        raise Unverified(result) from exc
    finally:
        if callable(report):
            report(result, clock() - start, tracker.tcp_error, tracker.speed)


class MotionFeedback:
    """High-level coordinator wrapping settling, contact confirmation, and joint tracking."""

    def __init__(self, ndof: int = 7):
        self.ndof = int(ndof)
        self.tracking = JointTrackingMonitor(self.ndof)

    def new_settling(self, *, precision: bool = True) -> Settling:
        return Settling(precision=precision)

    def new_contact(self) -> Contact:
        return Contact()

    def check_tracking(self, q, cmd, filtered, *, now: float | None = None, precision: bool = True, max_dq: float = 0.13) -> str | None:
        t = time.monotonic() if now is None else float(now)
        return self.tracking.check(q, cmd, filtered, now=t, precision=precision, max_dq=max_dq)

    def wait_settle(
        self,
        driver,
        tcp: Callable[[np.ndarray], np.ndarray],
        target,
        *,
        abort: Callable[[], bool] | None = None,
        monitor: Callable[[], bool] | None = None,
        precision: bool = True,
        timeout_s: float | None = None,
        contact_landed=False,
    ) -> SettleResult:
        tgt_fn = target if callable(target) else (lambda: np.asarray(target, dtype=float))
        abort_fn = abort or (lambda: False)
        mon_fn = monitor or (lambda: True)
        try:
            return settle(
                driver,
                tcp,
                tgt_fn,
                abort_fn,
                mon_fn,
                precision=precision,
                timeout_s=timeout_s,
                contact_landed=contact_landed,
            )
        except Unverified as exc:
            return SettleResult(settled=False, reason=str(exc), elapsed_s=0.0)


__all__ = [
    "Contact",
    "JointTrackingMonitor",
    "MotionFeedback",
    "SettleResult",
    "Settling",
    "Unverified",
    "settle",
    "supported",
]
