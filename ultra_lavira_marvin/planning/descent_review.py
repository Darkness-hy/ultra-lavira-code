"""Position-stream force-residual descent reviewer and smooth re-entry planner.

Provides a causal regularized model of free-motion external force along a 7-DoF descent
and classifies live samples into `DescentVerdict` (`TRACKING`, `HOLD`, `CLEAR`, `CONTACT`, `STOP`).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import count

import numpy as np

from .motion_feedback import Unverified


class DescentVerdict(str, Enum):
    """State classification emitted by `DescentReviewer`."""

    TRACKING = "tracking"
    HOLD = "hold"
    CLEAR = "clear"
    CONTACT = "contact"
    STOP = "stop"


@dataclass(frozen=True)
class Limits:
    threshold: float
    wrist: float
    zone: float
    target: float
    floor: float
    hard_z: float
    hard_wrist: float
    hard_shoulder: float
    hard_xy: float


LATERAL_N = 4.5
_RATES = (1.0, 0.65, 0.45)
MAX_RETRIES = len(_RATES) - 1
_REVIEW_IDS = count(1)


class Residual:
    """Causal regularized RLS fit of free-motion force (used strictly as a veto, never subtracted from hard limits)."""

    def __init__(self, baseline=None):
        self.load = np.zeros(7) if baseline is None else np.tanh(np.asarray(baseline, dtype=float) / 3.0)
        self.origin: np.ndarray | None = None
        self.weights = np.zeros((28, 3), dtype=float)
        self.prediction = np.zeros(3, dtype=float)
        self.cov = np.eye(28, dtype=float)
        self.velocity = np.zeros(7, dtype=float)
        self.accel = np.zeros(7, dtype=float)
        self.features: np.ndarray | None = None
        self.updates = 0

    def estimate(self, q: np.ndarray, previous: np.ndarray | None, dt: float, threshold: float) -> float:
        if self.origin is None:
            self.origin = q.copy()
        if previous is not None and dt > 0.0:
            alpha = dt / (dt + 0.035)
            dv = alpha * ((q - previous) / dt - self.velocity)
            self.velocity += dv
            self.accel += alpha * (dv / dt - self.accel)
        moment = self.load * (np.sin(q) - np.sin(self.origin)) / 0.15
        self.features = np.clip(
            np.concatenate(((q - self.origin) / 0.15, self.velocity / 0.3, self.accel / 3.0, moment)),
            -2.0,
            2.0,
        )
        self.prediction = self.features @ self.weights
        xy = float(np.hypot(*self.prediction[:2]))
        if xy > 0.5 * LATERAL_N:
            self.prediction[:2] *= 0.5 * LATERAL_N / xy
        self.prediction[2] = np.clip(self.prediction[2], -0.5 * threshold, 0.5 * threshold)
        return float(self.prediction[2])

    def learn(self, force) -> None:
        assert self.features is not None
        u = self.cov @ self.features
        gain = u / (1.0 + self.features @ u)
        if np.isscalar(force):
            force = (0.0, 0.0, float(force))
        error = np.asarray(force, dtype=float) - self.features @ self.weights
        self.weights += np.outer(gain, error)
        self.cov -= np.outer(gain, u)
        self.updates += 1


def project(chain, arm: str, q: np.ndarray, torque: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project 7-DoF external joint torque onto 3D TCP force via damped linear Jacobian."""
    joints, pose = chain.fk_all(arm, q)
    tcp = pose[:3, 3] + pose[:3, 0] * float(chain.spec.tcp_offset)
    origins, axes = zip(*joints)
    jt = np.cross(axes, tcp - np.asarray(origins))
    force, _, rank, _ = np.linalg.lstsq(jt, torque, rcond=0.06)
    if rank != 3:
        raise Unverified("review_singular")
    return tcp, force


class DescentReviewer:
    """One reviewer per vertical descent segment (serialized under environment lock)."""

    def __init__(self, chain, arm: str, baseline, limits: Limits):
        self.chain, self.arm, self.limits = chain, arm, limits
        self.baseline = np.asarray(baseline, dtype=float).copy()
        if (
            self.baseline.shape != (7,)
            or not np.isfinite(self.baseline).all()
            or not np.isfinite(list(vars(limits).values())).all()
            or min(limits.threshold, limits.wrist) <= 0.0
        ):
            raise Unverified("review_configuration")
        self.review_id = next(_REVIEW_IDS)
        self.model = Residual(self.baseline)
        self._verdict = DescentVerdict.TRACKING
        self.reason = ""
        self.serial = None
        self.last = None
        self.q = None
        self.count = 0
        self.retries = 0
        self.clear_count = 0
        self.since = None
        self.clear_since = None
        self.over_since = None
        self.metrics: dict = {}
        self.peak: dict = {}
        self.duplicates = 0
        self.tau = None
        self.freeze_tcp = None
        self.contact_sign = None
        self.confirmed = False
        self.peak_xy: dict = {}
        self.trigger = None

    @property
    def verdict(self) -> DescentVerdict:
        return self._verdict

    @property
    def state(self) -> str:
        return self._verdict.value

    @state.setter
    def state(self, val: str | DescentVerdict) -> None:
        self._verdict = val if isinstance(val, DescentVerdict) else DescentVerdict(str(val))

    @property
    def rate(self) -> float:
        return _RATES[min(self.retries, MAX_RETRIES)]

    @property
    def next_rate(self) -> float:
        return _RATES[min(self.retries + 1, MAX_RETRIES)]

    def stop(self, reason: str) -> str:
        self._verdict = DescentVerdict.STOP
        self.reason = str(reason)
        return self.state

    def observe(self, now: float, stamp: float, serial: int, q, tau) -> str:
        if self._verdict == DescentVerdict.STOP:
            return self.state
        q, tau = np.asarray(q, dtype=float), np.asarray(tau, dtype=float)
        if (
            q.shape != (7,)
            or tau.shape != (7,)
            or not np.isfinite([q, tau]).all()
            or serial is None
            or not np.isfinite([serial, stamp, now]).all()
            or not 0.0 <= now - stamp <= 0.060
        ):
            return self.stop("review_feedback")
        if self.last is not None:
            if serial == self.serial:
                self.duplicates += 1
                if now - self.last > 0.060:
                    return self.stop("review_stale")
                return self.state
            if serial < self.serial or not 0.0 < stamp - self.last <= 0.060:
                return self.stop("review_order")
        dt = stamp - self.last if self.last is not None else 0.0
        delta = tau - self.baseline
        try:
            tcp, force = project(self.chain, self.arm, q, delta)
        except (Unverified, np.linalg.LinAlgError):
            return self.stop("review_projection")
        if not np.isfinite(force).all() or not np.isfinite(tcp).all():
            return self.stop("review_projection")
        speed = float(np.max(np.abs(q - self.q)) / dt) if dt > 0.0 else None
        lim = self.limits
        self.model.estimate(q, self.q, dt, lim.threshold)
        self.last, self.serial, self.q = stamp, serial, q.copy()
        self.tau = tau.copy()
        self.count += 1
        z = float(tcp[2])
        fz = float(force[2])
        xy = float(np.linalg.norm(force[:2]))
        wrist, shoulder = float(np.max(np.abs(delta[3:]))), float(np.max(np.abs(delta[:3])))
        self.model.prediction *= min(1.0, (speed or 0.0) / 0.04)
        prediction = float(self.model.prediction[2])
        residual = fz - prediction
        diff = force - self.model.prediction
        lateral_residual = float(np.hypot(*diff[:2]))
        self.metrics = {
            "serial": int(serial),
            "feedback_s": stamp,
            "review_id": self.review_id,
            "fx_n": float(force[0]),
            "fy_n": float(force[1]),
            "fz_n": fz,
            "predicted_xyz_n": self.model.prediction.tolist(),
            "residual_xyz_n": diff.tolist(),
            "residual_xy_n": lateral_residual,
            "prior_retries": self.retries,
            "rate": self.rate,
            "fxy_n": xy,
            "wrist_nm": wrist,
            "shoulder_nm": shoulder,
            "predicted_n": prediction,
            "residual_n": residual,
            "speed": speed,
            "accel_rad_s2": float(np.max(np.abs(self.model.accel))),
            "load_feature_norm": float(np.linalg.norm(self.model.load)),
            "fit_samples": self.model.updates,
            "remaining_m": z - lim.target,
        }
        if self.freeze_tcp is not None and np.linalg.norm(tcp - self.freeze_tcp) > 0.005:
            return self.stop("review_drift")
        if abs(fz) > abs(self.peak.get("fz_n", 0.0)) or not self.peak:
            self.peak = self.metrics
        if xy > self.peak_xy.get("fxy_n", -1.0):
            self.peak_xy = self.metrics
        state = self.classify(
            stamp,
            z,
            fz,
            xy,
            wrist,
            shoulder,
            residual,
            speed,
            lateral_residual=lateral_residual,
            force=force,
        )
        if self.trigger is not None:
            self.metrics["trigger"] = self.trigger
            self.metrics["review_ms"] = (stamp - self.since) * 1000.0
            self.metrics["continuous_over_ms"] = (
                0.0 if self.over_since is None else (stamp - self.over_since) * 1000.0
            )
        if state in ("hold", "contact") and self.freeze_tcp is None:
            self.freeze_tcp = tcp.copy()
        return state

    def classify(
        self,
        t: float,
        z: float,
        fz: float,
        xy: float,
        wrist: float,
        shoulder: float,
        residual: float,
        speed: float | None,
        *,
        lateral_residual: float | None = None,
        force: np.ndarray | None = None,
    ) -> str:
        lim = self.limits
        if self._verdict == DescentVerdict.STOP:
            return self.state
        if not np.isfinite([t, z, fz, xy, wrist, shoulder, residual]).all():
            return self.stop("review_invalid")
        near = z - lim.target <= lim.zone or z <= lim.floor
        if (
            abs(fz) >= min(15.0, lim.hard_z)
            or xy >= lim.hard_xy
            or shoulder >= min(14.0, lim.hard_shoulder)
            or wrist >= min(2.8, lim.hard_wrist)
        ):
            return self.stop("review_impact")
        if near:
            if self._verdict in (DescentVerdict.HOLD, DescentVerdict.CLEAR):
                return self.stop("review_zone_crossed")
            if abs(fz) >= min(15.0, 2.35 * lim.threshold) or xy >= LATERAL_N or wrist >= 1.75 * lim.wrist:
                return self.stop("contact_excess")
            if self._verdict == DescentVerdict.CONTACT and (
                abs(fz) < lim.threshold or np.sign(fz) != self.contact_sign
            ):
                return self.stop("contact_lost")
            if abs(fz) >= lim.threshold:
                self.contact_sign = float(np.sign(fz))
                self._verdict = DescentVerdict.CONTACT
            elif wrist > lim.wrist:
                return self.stop("contact_wrist_only")
            return self.state
        if self._verdict == DescentVerdict.CONTACT:
            return self.stop("contact_lost")
        vertical = abs(fz) >= lim.threshold
        lateral = xy >= LATERAL_N
        wrist_over = wrist > lim.wrist
        over = vertical or lateral or wrist_over
        if lateral_residual is None:
            lateral_residual = xy
        if not np.isfinite(lateral_residual):
            return self.stop("review_invalid")
        if self._verdict == DescentVerdict.TRACKING:
            if not over:
                if (
                    self.retries == 0
                    and abs(fz) < 0.75 * lim.threshold
                    and wrist < 0.75 * lim.wrist
                    and xy < 0.75 * LATERAL_N
                    and shoulder < 0.75 * min(14.0, lim.hard_shoulder)
                ):
                    self.model.learn(fz if force is None else force)
                return self.state
            self.trigger = {
                "lateral": bool(lateral),
                "vertical": bool(vertical),
                "wrist": bool(wrist_over),
                "vertical_residual_over": bool(abs(residual) >= lim.threshold),
                "lateral_residual_over": bool(lateral_residual >= LATERAL_N),
            }
            self.since = t
            self._verdict = DescentVerdict.HOLD
        if t - self.since > 0.55:
            return self.stop("review_timeout")
        if over:
            if self.over_since is None:
                self.over_since = t
            if t - self.over_since >= 0.060:
                return self.stop("review_sustained")
        else:
            self.over_since = None
        quiet = (
            speed is not None
            and speed <= 0.04
            and max(abs(fz), abs(residual)) < 0.75 * lim.threshold
            and wrist < 0.75 * lim.wrist
            and max(xy, lateral_residual) < 0.75 * LATERAL_N
            and shoulder < 0.75 * min(14.0, lim.hard_shoulder)
        )
        if not quiet:
            self.clear_since = None
            self.clear_count = 0
            self._verdict = DescentVerdict.HOLD
        else:
            if self.clear_since is None:
                self.clear_since = t
            self.clear_count += 1
            if self.clear_count >= 3 and t - self.clear_since >= 0.04:
                if self.retries >= MAX_RETRIES:
                    return self.stop("review_transient_budget")
                self._verdict = DescentVerdict.CLEAR
        return self.state

    def acknowledge(self, now: float) -> None:
        if (
            self._verdict != DescentVerdict.CLEAR
            or self.retries >= MAX_RETRIES
            or self.last is None
            or not 0.0 <= now - self.last <= 0.060
            or self.since is None
            or now - self.since > 0.55
        ):
            raise Unverified("review_unverified")
        self._verdict = DescentVerdict.TRACKING
        self.freeze_tcp = None
        self.trigger = None
        self.retries += 1
        self.clear_count = 0
        self.since = self.clear_since = self.over_since = None


Review = DescentReviewer


def tracking_lead(goal, measured, goal_tcp, measured_tcp, max_joint: float, max_tcp: float, rate: float):
    dq = float(np.max(np.abs(goal - measured)))
    distance = float(np.linalg.norm(goal_tcp - measured_tcp))
    if (
        not np.isfinite([dq, distance, max_joint, max_tcp, rate]).all()
        or min(max_joint, max_tcp, rate) <= 0.0
        or rate > 1.0
    ):
        raise Unverified("review_invalid_lead")
    lead = max(dq / max_joint, distance / max_tcp)
    if lead > 4.0:
        raise Unverified("review_rebase_required")
    return lead, lead > 2.0 * rate


def reentry(start, goal, tcp, max_joint: float, max_tcp: float, *, rate: float = 1.0) -> list[np.ndarray]:
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    if (
        start.shape != (7,)
        or goal.shape != (7,)
        or not np.isfinite([start, goal]).all()
        or not np.isfinite([max_joint, max_tcp]).all()
        or min(max_joint, max_tcp) <= 0.0
    ):
        raise Unverified("review_invalid_waypoint")
    if not np.isfinite(rate) or not 0.0 < rate <= 1.0:
        raise Unverified("review_invalid_rate")
    origin, end = tcp(start), tcp(goal)
    delta = goal - start
    length = float(np.linalg.norm(end - origin))
    if not np.isfinite(length) or length > 4.0 * max_tcp or np.max(np.abs(delta)) > 4.0 * max_joint:
        raise Unverified("review_rebase_required")
    steps_list = (1, 2, 3, 4, 6, 8)
    if rate < 1.0:
        max_joint *= rate
        max_tcp *= rate
        steps_list = (4, 6, 8, 12, 16, 20)
    for steps in steps_list:
        if np.max(np.abs(delta)) > steps * max_joint or length > steps * max_tcp:
            continue
        u = np.arange(1, steps + 1) / steps
        if rate < 1.0:
            u = u ** 3 * (10.0 + u * (-15.0 + 6.0 * u))
        points = start + u[:, None] * delta
        points[-1] = goal
        last, previous = origin, start
        for fraction, point in zip(u, points):
            pos = tcp(point)
            expected = origin + (end - origin) * fraction
            if (
                not np.isfinite(pos).all()
                or np.max(np.abs(point - previous)) > max_joint
                or np.linalg.norm(pos - last) > max_tcp
                or np.linalg.norm(pos - expected) > 0.0025
            ):
                break
            last, previous = pos, point
        else:
            return list(points)
    raise Unverified("review_rebase_required")


__all__ = [
    "DescentReviewer",
    "DescentVerdict",
    "LATERAL_N",
    "Limits",
    "MAX_RETRIES",
    "Residual",
    "Review",
    "project",
    "reentry",
    "tracking_lead",
]
