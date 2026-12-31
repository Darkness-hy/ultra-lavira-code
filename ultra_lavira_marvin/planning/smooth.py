"""Self-contained joint-space trajectory resampling, velocity/accel ramping, and smoothing.

Pure NumPy implementation with zero external policy hooks:
  * Uniform L_inf arc-length resampling (`resample_joint_polyline`)
  * Endpoint-preserving 3-point low-pass smoothing (`smooth_joint_waypoints`)
  * Velocity-matched S-curve start & reversal ramping (`apply_velocity_ramp`)
  * Combined `resample_trajectory` and time-parameterized `SmoothTrajectory`
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

FLUID_FLY_TOL: dict[str, float] = {
    "pre_high": 0.055,
    "transit": 0.040,
    "raise": 0.040,
    "retreat": 0.050,
    "rest_rise": 0.050,
    "pre_grasp": 0.030,
    "lift": 0.030,
    "home_rise": 0.050,
    "home": 0.035,
}

PRECISION_MOVES = frozenset({
    "descend",
    "lower",
    "drop_hover",
    "drop_down",
    "insert",
    "place",
    "set_down",
    "align",
    "lay_down",
    "lower_probe",
})

APPROACH_SUBSTRINGS = (
    "pre_grasp",
    "lift",
    "turn",
    "reorient",
    "tilt",
    "level",
)

# Phase joint-step limits (rad per action step at nominal dt_action ~ 0.15 s)
FREE_MAX_DQ = 0.130
CARRY_BODY_DQ = 0.105
CARRY_RIM_DQ = 0.075
APPROACH_DQ = 0.050
PRECISION_DQ = 0.030
MAX_DDQ_PER_ACT = 0.055
DEFAULT_DT_ACTION = 0.152


def is_precision_move(name: str) -> bool:
    """True when `name` refers to a near-contact or precision placement phase."""
    low = str(name or "").lower()
    if low in PRECISION_MOVES:
        return True
    return any(k in low for k in PRECISION_MOVES)


def is_approach_move(name: str) -> bool:
    """True when `name` refers to an approach, initial lift, or in-hand reorientation phase."""
    low = str(name or "").lower()
    return any(k in low for k in APPROACH_SUBSTRINGS)


def step_limit_for_phase(
    name: str,
    *,
    carrying: bool = False,
    carry_scale: float | None = None,
    max_dq: float = FREE_MAX_DQ,
    dt_action: float = DEFAULT_DT_ACTION,
) -> float:
    """Select bounded joint-step limit (rad/step) for a manipulation phase."""
    if is_precision_move(name):
        lim = PRECISION_DQ
    elif is_approach_move(name):
        lim = APPROACH_DQ
    elif carrying:
        lim = CARRY_RIM_DQ if (carry_scale is not None and float(carry_scale) <= 0.52) else CARRY_BODY_DQ
    else:
        lim = FREE_MAX_DQ
    dt_cur = float(np.clip(dt_action, 0.04, 0.30))
    return float(min(float(max_dq), lim, 1.05 * dt_cur))


def _sample_polyline_at(pts: list[np.ndarray], cum: list[float], s: float) -> np.ndarray:
    total = cum[-1]
    if s <= 0.0:
        return pts[0].copy()
    if s >= total - 1e-12:
        return pts[-1].copy()
    for i in range(len(pts) - 1):
        if s <= cum[i + 1] + 1e-12:
            seg = cum[i + 1] - cum[i]
            if seg < 1e-12:
                return pts[i + 1].copy()
            f = float(np.clip((s - cum[i]) / seg, 0.0, 1.0))
            return pts[i] * (1.0 - f) + pts[i + 1] * f
    return pts[-1].copy()


def smooth_joint_waypoints(q0: np.ndarray, qs: Sequence[np.ndarray], alpha: float = 0.20) -> list[np.ndarray]:
    """Endpoint-preserving 3-point low-pass filter suppressing internal null-space wiggle."""
    qs_list = [np.asarray(q, dtype=float).reshape(-1) for q in qs]
    if len(qs_list) < 3 or alpha <= 0.0:
        return qs_list
    pts = [np.asarray(q0, dtype=float).reshape(-1)] + qs_list
    w_mid = 1.0 - 2.0 * float(alpha)
    out = []
    for i in range(1, len(pts) - 1):
        out.append(float(alpha) * pts[i - 1] + w_mid * pts[i] + float(alpha) * pts[i + 1])
    out.append(pts[-1].copy())
    return out


def resample_joint_polyline(q0: np.ndarray, qs: Sequence[np.ndarray], max_dq: float) -> list[np.ndarray]:
    """Arc-length resample joint polyline `[q0, *qs]` in L_inf norm into equal steps <= `max_dq`."""
    pts = [np.asarray(q0, dtype=float).reshape(-1)] + [
        np.asarray(q, dtype=float).reshape(-1) for q in qs
    ]
    if len(pts) < 2:
        return []
    segs = [float(np.max(np.abs(pts[i + 1] - pts[i]))) for i in range(len(pts) - 1)]
    cum = [0.0]
    for d in segs:
        cum.append(cum[-1] + d)
    total = cum[-1]
    if total < 1e-6:
        return []
    step_lim = max(float(max_dq), 1e-4)
    n_steps = max(1, int(math.ceil(total / step_lim - 1e-9)))
    out: list[np.ndarray] = []
    seg_idx = 0
    for k in range(1, n_steps + 1):
        s = total * (k / n_steps)
        while seg_idx < len(segs) - 1 and s > cum[seg_idx + 1] + 1e-12:
            seg_idx += 1
        seg_len = segs[seg_idx]
        if seg_len < 1e-12:
            q = pts[seg_idx + 1].copy()
        else:
            f = float(np.clip((s - cum[seg_idx]) / seg_len, 0.0, 1.0))
            q = pts[seg_idx] * (1.0 - f) + pts[seg_idx + 1] * f
        out.append(q)
    out[-1] = pts[-1].copy()
    return out


def apply_velocity_ramp(
    q0: np.ndarray,
    steps: Sequence[np.ndarray],
    dq_prev: np.ndarray | None = None,
    max_dq: float = FREE_MAX_DQ,
    dt_action: float = DEFAULT_DT_ACTION,
) -> list[np.ndarray]:
    """Velocity-matched S-curve start & direction-reversal ramp strictly along `[q0, *steps]`."""
    steps_list = [np.asarray(q, dtype=float).reshape(-1) for q in steps]
    dt_cur = float(np.clip(dt_action, 0.04, 0.30))
    eff_max_ddq = min(float(MAX_DDQ_PER_ACT), 2.50 * dt_cur * dt_cur)
    if len(steps_list) < 2 or float(max_dq) <= eff_max_ddq:
        return steps_list
    q0_a = np.asarray(q0, dtype=float).reshape(-1)
    dq0 = steps_list[0] - q0_a
    if dq_prev is None or np.asarray(dq_prev).shape != q0_a.shape:
        dq_p = np.zeros_like(q0_a)
    else:
        dq_p = np.asarray(dq_prev, dtype=float).reshape(-1)

    dv = float(np.max(np.abs(dq0 - dq_p)))
    rev_mask = (dq_p * dq0) < -0.0012
    rev_mag = float(np.max(np.abs(dq_p[rev_mask]))) if np.any(rev_mask) else 0.0
    if dv <= eff_max_ddq and rev_mag < 0.040:
        return steps_list

    pts = [q0_a] + steps_list
    cum = [0.0]
    for i in range(len(pts) - 1):
        cum.append(cum[-1] + float(np.max(np.abs(pts[i + 1] - pts[i]))))
    total = cum[-1]
    if total < 1e-6:
        return steps_list

    out: list[np.ndarray] = []
    if rev_mag >= 0.070:
        out.append(q0_a.copy())
        ramp_fracs = (0.22, 0.50, 0.78, 0.94)
    elif rev_mag >= 0.040:
        ramp_fracs = (0.25, 0.55, 0.82, 0.95)
    else:
        ramp_fracs = (0.18, 0.42, 0.70, 0.90)

    s = 0.0
    step_lim = max(float(max_dq), 1e-4)
    for frac in ramp_fracs:
        ds = step_lim * float(frac)
        if s + ds >= total - 1e-6:
            out.append(pts[-1].copy())
            return out
        s += ds
        out.append(_sample_polyline_at(pts, cum, s))

    rem = total - s
    n_rem = max(1, int(math.ceil(rem / step_lim - 1e-9)))
    for k in range(1, n_rem + 1):
        sk = s + rem * (k / n_rem)
        out.append(_sample_polyline_at(pts, cum, sk))
    out[-1] = pts[-1].copy()
    return out


def resample_trajectory(
    waypoints: Sequence[np.ndarray],
    max_dq: float = 0.10,
    *,
    q_start: np.ndarray | None = None,
    smooth_alpha: float = 0.15,
    velocity_ramp: bool = True,
    dq_prev: np.ndarray | None = None,
    dt_action: float = DEFAULT_DT_ACTION,
) -> list[np.ndarray]:
    """Smooth, arc-length resample, and optionally velocity-ramp a joint waypoint sequence."""
    raw = [np.asarray(q, dtype=float).reshape(-1) for q in waypoints]
    if not raw:
        return []
    if q_start is None:
        if len(raw) == 1:
            return [raw[0].copy()]
        q0 = raw[0]
        qs = raw[1:]
    else:
        q0 = np.asarray(q_start, dtype=float).reshape(-1)
        qs = raw
    qs_sm = smooth_joint_waypoints(q0, qs, alpha=smooth_alpha)
    steps = resample_joint_polyline(q0, qs_sm, max_dq=max_dq)
    if not steps:
        return [qs[-1].copy()]
    if velocity_ramp:
        steps = apply_velocity_ramp(q0, steps, dq_prev=dq_prev, max_dq=max_dq, dt_action=dt_action)
    return steps


@dataclass
class SmoothTrajectory:
    """Time-parameterized joint trajectory with bounded joint velocity and acceleration."""

    waypoints: np.ndarray      # (N, ndof)
    timestamps: np.ndarray     # (N,) monotonic seconds starting at 0.0
    dt: float = DEFAULT_DT_ACTION

    @classmethod
    def from_waypoints(
        cls,
        waypoints: Sequence[np.ndarray],
        *,
        max_dq: float = 0.10,
        dt: float = DEFAULT_DT_ACTION,
        smooth_alpha: float = 0.15,
        velocity_ramp: bool = True,
        dq_prev: np.ndarray | None = None,
    ) -> "SmoothTrajectory":
        raw = [np.asarray(q, dtype=float).reshape(-1) for q in waypoints]
        if not raw:
            raise ValueError("SmoothTrajectory requires at least one waypoint")
        if len(raw) == 1:
            arr = raw[0].reshape(1, -1).copy()
            return cls(waypoints=arr, timestamps=np.array([0.0], dtype=float), dt=float(dt))
        q0 = raw[0].copy()
        steps = resample_trajectory(
            raw[1:],
            max_dq=max_dq,
            q_start=q0,
            smooth_alpha=smooth_alpha,
            velocity_ramp=velocity_ramp,
            dq_prev=dq_prev,
            dt_action=dt,
        )
        full = np.vstack([q0] + steps)
        ts = np.arange(len(full), dtype=float) * float(dt)
        return cls(waypoints=full, timestamps=ts, dt=float(dt))

    @property
    def duration(self) -> float:
        return float(self.timestamps[-1]) if len(self.timestamps) else 0.0

    @property
    def velocities(self) -> np.ndarray:
        if len(self.waypoints) < 2:
            return np.zeros_like(self.waypoints)
        dt_arr = np.maximum(np.diff(self.timestamps)[:, None], 1e-6)
        v = np.diff(self.waypoints, axis=0) / dt_arr
        return np.vstack([v, np.zeros((1, self.waypoints.shape[1]), dtype=float)])

    def at(self, t: float) -> np.ndarray:
        """Linearly interpolate joint configuration at time `t` (seconds)."""
        if t <= 0.0 or len(self.waypoints) == 1:
            return self.waypoints[0].copy()
        if t >= self.timestamps[-1]:
            return self.waypoints[-1].copy()
        idx = int(np.searchsorted(self.timestamps, t, side="right")) - 1
        idx = max(0, min(idx, len(self.waypoints) - 2))
        t0, t1 = float(self.timestamps[idx]), float(self.timestamps[idx + 1])
        f = float(np.clip((t - t0) / max(t1 - t0, 1e-9), 0.0, 1.0))
        return self.waypoints[idx] * (1.0 - f) + self.waypoints[idx + 1] * f

    def __len__(self) -> int:
        return int(len(self.waypoints))


__all__ = [
    "APPROACH_DQ",
    "APPROACH_SUBSTRINGS",
    "CARRY_BODY_DQ",
    "CARRY_RIM_DQ",
    "DEFAULT_DT_ACTION",
    "FLUID_FLY_TOL",
    "FREE_MAX_DQ",
    "MAX_DDQ_PER_ACT",
    "PRECISION_DQ",
    "PRECISION_MOVES",
    "SmoothTrajectory",
    "apply_velocity_ramp",
    "is_approach_move",
    "is_precision_move",
    "resample_joint_polyline",
    "resample_trajectory",
    "smooth_joint_waypoints",
    "step_limit_for_phase",
]
