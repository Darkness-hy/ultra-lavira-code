"""Real-robot safety filter: every joint command passes through SafetyLayer.filter() before execution.

Checks performed in the policy world frame (FK of commanded `q`, virtual flange):
  - non-finite targets -> reject (hold last safe target)
  - joint limits with configurable margin (default 5 deg) -> clip inward
  - per-tick |dq| speed limit -> clip
  - workspace box, TCP floor, fingertip floor, and Franka Hand + wrist camera sphere table floors -> reject
  - inter-arm capsule clearance check when two arms are active
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ultra_lavira.franka.kin_franka import Chain


@dataclass
class SafetyCfg:
    joint_margin: float = np.radians(5)
    max_dq_tick: float = np.radians(1.5)
    min_tcp_clear: float = 0.01
    fingertip_past_tcp: float | None = None
    min_tip_clear: float = 0.0
    box_lo: tuple = (-0.75, -0.75, 0.0)
    box_hi: tuple = (0.75, 0.45, 1.45)
    min_arm_dist: float = 0.08
    link_radius: float = 0.035
    tool_radius: float = 0.055
    tool_extra: list | None = None
    use_body_spheres: bool = True
    body_table_clear: float = 0.0
    use_tip_slack: bool = True
    log: list = field(default_factory=list)


def _seg_dist(p0, p1, q0, q1):
    """Minimum distance between 3D line segments p0-p1 and q0-q1."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-12 and e < 1e-12:
        return float(np.linalg.norm(r))
    if a < 1e-12:
        s, t = 0.0, np.clip(f / e, 0, 1)
    else:
        c = d1 @ r
        if e < 1e-12:
            s, t = np.clip(-c / a, 0, 1), 0.0
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0, 1) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0:
                s, t = np.clip(-c / a, 0, 1), 0.0
            elif t > 1:
                s, t = np.clip((b - c) / a, 0, 1), 1.0
    return float(np.linalg.norm((p0 + d1 * s) - (q0 + d2 * t)))


def _seg_dist_v(p0, p1, q0, q1):
    """Vectorized segment-segment distance for N segment pairs (N, 3)."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = (d1 * d1).sum(1), (d2 * d2).sum(1), (d2 * r).sum(1)
    c, b = (d1 * r).sum(1), (d1 * d2).sum(1)
    sa, se = np.maximum(a, 1e-12), np.maximum(e, 1e-12)
    den = a * e - b * b
    s = np.where(den > 1e-12, np.clip((b * f - c * e) / np.maximum(den, 1e-12), 0, 1), 0.0)
    s = np.where(a < 1e-12, 0.0, np.where(e < 1e-12, np.clip(-c / sa, 0, 1), s))
    t = np.where(e < 1e-12, 0.0, (b * s + f) / se)
    lo, hi = (t < 0) & (a >= 1e-12), (t > 1) & (a >= 1e-12)
    s = np.where(lo, np.clip(-c / sa, 0, 1), np.where(hi, np.clip((b - c) / sa, 0, 1), s))
    t = np.clip(t, 0, 1)
    return np.linalg.norm((p0 + d1 * s[:, None]) - (q0 + d2 * t[:, None]), axis=1)


HANDOVER_MIN_ARM_DIST = None
HANDOVER_GAP_FN = None


def arm_dist_limit(cfg) -> float:
    return cfg.min_arm_dist if HANDOVER_MIN_ARM_DIST is None else min(cfg.min_arm_dist, float(HANDOVER_MIN_ARM_DIST))


class SafetyLayer:
    def __init__(self, spec, cfg: SafetyCfg | None = None):
        self.spec = spec
        self.cfg = cfg or SafetyCfg()
        self.chain = Chain(spec)
        self.n_clip = 0
        self.n_reject = 0
        fpt = self.cfg.fingertip_past_tcp
        self.tip_past_tcp = float(fpt if fpt is not None else (getattr(spec, "fingertip_past_tcp", None) or 0.010))
        ex = self.cfg.tool_extra
        if ex is None:
            ex = []
            if getattr(spec, "gripper", "") == "franka_hand":
                ex = [
                    ((0.035, -0.085, 0.0), (0.035, 0.085, 0.0), 0.023),        # Franka Hand body rail
                    ((0.0, 0.008, 0.055), (0.015, 0.008, 0.085), 0.030),       # Wrist D405 housing
                ]
        self.tool_extra = [(np.r_[p0, 1.0], np.r_[p1, 1.0], float(r)) for p0, p1, r in ex]
        self.body_c, self.body_r, self.body_slack, self.body_dx = self._load_body_spheres()

    def _load_body_spheres(self):
        c = self.cfg
        g = getattr(self.spec, "gripper", "")
        if not c.use_body_spheres or g != "franka_hand":
            return None, None, None, 0.0
        # Franka Hand collision spheres mapped into vlink6 (+x = hand +z, +y = hand -y)
        # plus dual-side wrist D405 camera & bracket envelopes.
        sph = [
            ([0.010, -0.075, 0.0], 0.023), ([0.010, -0.045, 0.0], 0.023), ([0.010, -0.015, 0.0], 0.023),
            ([0.010,  0.015, 0.0], 0.023), ([0.010,  0.045, 0.0], 0.023), ([0.010,  0.075, 0.0], 0.023),
            ([0.030, -0.080, 0.0], 0.022), ([0.030, -0.045, 0.0], 0.022), ([0.030, -0.015, 0.0], 0.022),
            ([0.030,  0.015, 0.0], 0.022), ([0.030,  0.045, 0.0], 0.022), ([0.030,  0.080, 0.0], 0.022),
            ([0.045, -0.080, 0.0], 0.022), ([0.045, -0.045, 0.0], 0.022), ([0.045, -0.015, 0.0], 0.022),
            ([0.045,  0.015, 0.0], 0.022), ([0.045,  0.045, 0.0], 0.022), ([0.045,  0.080, 0.0], 0.022),
            # Outer hand-slider wing corners
            ([0.008, -0.096, 0.0], 0.028), ([0.008,  0.096, 0.0], 0.028),
            ([0.052, -0.096, 0.0], 0.028), ([0.052,  0.096, 0.0], 0.028),
            ([0.0734, -0.020, 0.0], 0.011), ([0.0734, 0.020, 0.0], 0.011),
            ([0.1014, -0.015, 0.0], 0.011), ([0.1014, 0.015, 0.0], 0.011),
            # Full 80 mm open-finger outer envelope
            ([0.0754, -0.048, 0.0], 0.014), ([0.0754, 0.048, 0.0], 0.014),
            ([0.1024, -0.052, 0.0], 0.011), ([0.1024, 0.052, 0.0], 0.011),
            ([0.1024, -0.050, -0.006], 0.011), ([0.1024, -0.050, 0.006], 0.011),
            ([0.1024,  0.050, -0.006], 0.011), ([0.1024,  0.050, 0.006], 0.011),
            # Wrist D405 camera & bracket clearance envelopes on +z and -z faces of panda_hand
            ([-0.012, 0.008,  0.088], 0.042), ([0.022, 0.008,  0.088], 0.042),
            ([ 0.005, 0.008,  0.068], 0.038),
            ([-0.012, 0.007, -0.086], 0.042), ([0.022, 0.007, -0.086], 0.042),
            ([ 0.005, 0.007, -0.066], 0.038),
        ]
        C = np.array([p for p, _ in sph], float)
        R = np.array([r for _, r in sph], float)
        tip_x = float(self.spec.tcp_offset) + self.tip_past_tcp
        slack = np.maximum(0.0, R - (tip_x - C[:, 0])) if c.use_tip_slack else np.zeros(len(R))
        return np.c_[C, np.ones(len(R))], R, slack, 0.0

    def points(self, arm, q):
        joints, T = self.chain.fk_all(arm, q)
        tcp = T[:3, 3] + T[:3, 0] * self.spec.tcp_offset
        return [o for o, _ in joints] + [T[:3, 3], tcp], tcp

    def tool_points(self, arm, q):
        joints, T = self.chain.fk_all(arm, q)
        tcp = T[:3, 3] + T[:3, 0] * self.spec.tcp_offset
        tip = tcp + T[:3, 0] * self.tip_past_tcp
        pts = [o for o, _ in joints] + [T[:3, 3]]
        caps = [(a, b, self.cfg.link_radius) for a, b in zip(pts[:-1], pts[1:])]
        caps.append((T[:3, 3], tip, self.cfg.tool_radius))
        caps += [((T @ p0)[:3], (T @ p1)[:3], r) for p0, p1, r in self.tool_extra]
        return caps, tcp, tip

    def arm_dist(self, qd: dict) -> float:
        pl, _ = self.points("left", qd["left"])
        pr, _ = self.points("right", qd["right"])
        return min(_seg_dist(a0, a1, b0, b1) for a0, a1 in zip(pl[:-1], pl[1:]) for b0, b1 in zip(pr[:-1], pr[1:]))

    def arm_clear(self, qd: dict) -> float:
        cl = self.tool_points("left", qd["left"])[0]
        cr = self.tool_points("right", qd["right"])[0]
        nl, nr = len(cl), len(cr)
        A0, A1, RA = (np.repeat(np.array([c[i] for c in cl], float), nr, axis=0) for i in range(3))
        B0, B1, RB = (np.tile(np.array([c[i] for c in cr], float), (nl, 1) if i < 2 else nl) for i in range(3))
        return float((_seg_dist_v(A0, A1, B0, B1) - RA.ravel() - RB.ravel()).min())

    def body_clearance(self, arm, q, T=None, raw=False) -> float:
        if self.body_c is None:
            return float("inf")
        T = self.chain.fk(arm, q) if T is None else T
        h = (self.body_c @ T[2]) - self.body_r - self.spec.table_z
        return float(h.min() if raw else (h + self.body_slack).min())

    def tip_clear(self, arm, q) -> float:
        return float(self.tool_points(arm, q)[2][2] - self.spec.table_z)

    def table_clearance_margin(self, arm, q) -> float:
        """Signed clearance margin (m) to the strictest active tabletop floor (TCP, fingertip, body spheres)."""
        c, s = self.cfg, self.spec
        T = self.chain.fk(arm, q)
        tcp_z = float(T[2, 3] + T[2, 0] * s.tcp_offset)
        tip_z = float(tcp_z + T[2, 0] * self.tip_past_tcp)
        m = min(tcp_z - (s.table_z + c.min_tcp_clear), tip_z - (s.table_z + c.min_tip_clear))
        if self.body_c is not None:
            bc = self.body_clearance(arm, q, T=T)
            m = min(m, bc - c.body_table_clear)
        return float(m)

    def _lims(self):
        m = self.cfg.joint_margin
        return np.asarray(self.spec.q_lo, float) + m, np.asarray(self.spec.q_hi, float) - m

    def margin_violations(self, arm, q) -> list:
        lo, hi = self._lims()
        q = np.asarray(q, float)
        return [(int(i), float(q[i]), float(lo[i]), float(hi[i])) for i in np.flatnonzero((q < lo) | (q > hi))]

    def inward_ok(self, arm, q_from, q_to) -> bool:
        lo, hi = self._lims()
        q0, q1 = np.asarray(q_from, float), np.asarray(q_to, float)
        for i in range(len(q1)):
            if lo[i] <= q1[i] <= hi[i]:
                continue
            if q1[i] < lo[i] and q0[i] < q1[i]:
                continue
            if q1[i] > hi[i] and q0[i] > q1[i]:
                continue
            return False
        return True

    def filter(self, q_target: dict, q_last: dict) -> tuple[dict, list]:
        c, s = self.cfg, self.spec
        lo0, hi0 = self._lims()
        out, why = {}, []
        for arm, q in q_target.items():
            q = np.asarray(q, float)
            ql = np.asarray(q_last[arm], float)
            if not np.all(np.isfinite(q)):
                why.append(f"{arm}:nonfinite")
                out[arm] = ql.copy()
                continue
            qc = np.clip(q, np.minimum(ql, lo0), np.maximum(ql, hi0))
            qc = ql + np.clip(qc - ql, -c.max_dq_tick, c.max_dq_tick)
            if not np.allclose(qc, q):
                self.n_clip += 1
            _, tcp, tip = self.tool_points(arm, qc)
            zmin = s.table_z + c.min_tcp_clear
            xy_hi_bad = (
                tcp[0] < c.box_lo[0] or tcp[1] < c.box_lo[1]
                or tcp[0] > c.box_hi[0] or tcp[1] > c.box_hi[1] or tcp[2] > c.box_hi[2]
            )
            if xy_hi_bad:
                why.append(f"{arm}:tcp_out {np.round(tcp, 3).tolist()}")
                qc = ql.copy()
            elif tcp[2] < zmin and tcp[2] <= self.tool_points(arm, ql)[1][2] + 1e-6:
                why.append(f"{arm}:tcp_low {tcp[2] - s.table_z:.4f}")
                qc = ql.copy()
            elif tip[2] < s.table_z + c.min_tip_clear and tip[2] <= self.tool_points(arm, ql)[2][2] + 1e-6:
                why.append(f"{arm}:tip_low {tip[2] - s.table_z:.4f}")
                qc = ql.copy()
            elif ((bc := self.body_clearance(arm, qc)) < c.body_table_clear
                  and bc <= self.body_clearance(arm, ql) + 1e-6):
                why.append(f"{arm}:body_low {bc:.4f}")
                qc = ql.copy()
            out[arm] = qc
        if len(out) == 2:
            gap = HANDOVER_GAP_FN if (HANDOVER_GAP_FN is not None and HANDOVER_MIN_ARM_DIST is not None) else None
            d = gap(out) if gap else self.arm_clear(out)
            if d < arm_dist_limit(c):
                why.append(f"arm_dist {d:.3f}")
                d_last = gap(q_last) if gap else self.arm_clear(q_last)
                if d < d_last:
                    out = {a: np.asarray(q_last[a], float) for a in out}
        if why:
            self.n_reject += 1
            c.log.append(why)
            del c.log[:-200]
        return out, why
