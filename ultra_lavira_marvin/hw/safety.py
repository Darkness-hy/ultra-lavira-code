"""Real-robot 7-DoF safety layer for Tianji Marvin Pro + Omni-Gripper DM.

Every joint target passes through `SafetyLayer.filter()` before reaching the arm hardware:
  * Non-finite targets -> reject (hold last safe pose).
  * Per-joint limits with margin (default 5 deg) -> inward-only clip.
  * Coupled bevel wrist diamond (J6/J7): `1.025*|J6| + |J7| <= fw_rad - joint_margin` -> inward-only clip.
  * Per-tick |dq| velocity bound (default 1.5 deg per 200 Hz tick) -> clip.
  * TCP height >= table_z + min_tcp_clear & workspace box `[box_lo, box_hi]` -> reject.
  * Fingertip height >= table_z + min_tip_clear -> reject.
  * Optional gripper body collision spheres >= table_z + body_table_clear -> reject.
  * Central pedestal/torso clearance >= pedestal_clear -> reject motions moving closer.
  * Dual-arm surface clearance >= min_arm_dist -> reject motions moving arms closer.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .kin_marvin import Chain
from .robot_spec import (
    MARVIN_M6_CCS_40,
    OMNI_DM_TIP,
    RobotSpec,
    project_wrist_coupled,
    resolve_asset_path,
    wrist_coupled_margin_rad,
    wrist_coupled_val,
)

HANDOVER_MIN_ARM_DIST: float | None = None
HANDOVER_GAP_FN: Any = None


@dataclass
class SafetyCfg:
    joint_margin: float = np.radians(5.0)
    max_dq_tick: float = np.radians(1.5)      # per 200 Hz tick (5 ms)
    min_tcp_clear: float = 0.01
    fingertip_past_tcp: float | None = None   # None -> spec.fingertip_past_tcp (0.015)
    min_tip_clear: float = 0.0
    box_lo: tuple = (-0.95, -0.85, 0.0)
    box_hi: tuple = (0.95, 0.70, 1.65)
    min_arm_dist: float = 0.08
    link_radius: float = 0.045
    tool_radius: float = 0.050
    tool_extra: list | None = None
    use_body_spheres: bool = True
    body_table_clear: float = 0.0
    body_spheres_yml: str | None = None
    use_tip_slack: bool = True
    pedestal_clear: float = 0.03
    pedestal_center_xy: tuple = (0.0, -0.62)
    pedestal_half_xy: tuple = (0.16, 0.16)
    pedestal_z_max: float = 1.30
    log: list = field(default_factory=list)


def _seg_dist(p0, p1, q0, q1) -> float:
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = d1 @ d1, d2 @ d2, d2 @ r
    if a < 1e-12 and e < 1e-12:
        return float(np.linalg.norm(r))
    if a < 1e-12:
        s, t = 0.0, np.clip(f / e, 0.0, 1.0)
    else:
        c = d1 @ r
        if e < 1e-12:
            s, t = np.clip(-c / a, 0.0, 1.0), 0.0
        else:
            b = d1 @ d2
            den = a * e - b * b
            s = np.clip((b * f - c * e) / den, 0.0, 1.0) if den > 1e-12 else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                s, t = np.clip(-c / a, 0.0, 1.0), 0.0
            elif t > 1.0:
                s, t = np.clip((b - c) / a, 0.0, 1.0), 1.0
    return float(np.linalg.norm((p0 + d1 * s) - (q0 + d2 * t)))


def _seg_dist_v(p0, p1, q0, q1) -> np.ndarray:
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = (d1 * d1).sum(1), (d2 * d2).sum(1), (d2 * r).sum(1)
    c, b = (d1 * r).sum(1), (d1 * d2).sum(1)
    sa, se = np.maximum(a, 1e-12), np.maximum(e, 1e-12)
    den = a * e - b * b
    s = np.where(den > 1e-12, np.clip((b * f - c * e) / np.maximum(den, 1e-12), 0.0, 1.0), 0.0)
    s = np.where(a < 1e-12, 0.0, np.where(e < 1e-12, np.clip(-c / sa, 0.0, 1.0), s))
    t = np.where(e < 1e-12, 0.0, (b * s + f) / se)
    lo, hi = (t < 0.0) & (a >= 1e-12), (t > 1.0) & (a >= 1e-12)
    s = np.where(lo, np.clip(-c / sa, 0.0, 1.0), np.where(hi, np.clip((b - c) / sa, 0.0, 1.0), s))
    t = np.clip(t, 0.0, 1.0)
    return np.linalg.norm((p0 + d1 * s[:, None]) - (q0 + d2 * t[:, None]), axis=1)


def _segs_box_dist(P0: np.ndarray, P1: np.ndarray, lo: np.ndarray, hi: np.ndarray, n: int = 17) -> np.ndarray:
    u = np.linspace(0.0, 1.0, n, dtype=float)[None, :, None]
    pts = P0[:, None, :] + (P1 - P0)[:, None, :] * u
    cl = np.clip(pts, lo, hi)
    out = np.linalg.norm(pts - cl, axis=2)
    inside = out == 0.0
    if np.any(inside):
        ins = -np.minimum(np.min(pts - lo, axis=2), np.min(hi - pts, axis=2))
        out = np.where(inside, ins, out)
    return out.min(axis=1)


def _effective_handover() -> tuple[float | None, Any]:
    return (None if HANDOVER_MIN_ARM_DIST is None else float(HANDOVER_MIN_ARM_DIST)), HANDOVER_GAP_FN


def arm_dist_limit(cfg: SafetyCfg) -> float:
    d_eff, _ = _effective_handover()
    return cfg.min_arm_dist if d_eff is None else min(cfg.min_arm_dist, d_eff)


class SafetyLayer:
    """7-DoF kinematic and workspace safety filter."""

    def __init__(
        self,
        spec: RobotSpec | None = None,
        cfg: SafetyCfg | None = None,
        *,
        table_z: float | None = None,
    ):
        base_spec = spec or MARVIN_M6_CCS_40
        if table_z is not None:
            base_spec = replace(base_spec, table_z=float(table_z))
        self.spec = base_spec
        self.table_z = float(self.spec.table_z)
        self.cfg = cfg or SafetyCfg()
        self.chain = Chain(self.spec)
        self.n_clip = 0
        self.n_reject = 0
        self.last_clip_reasons: list[str] = []
        self.last_reject_reasons: list[str] = []

        fpt = self.cfg.fingertip_past_tcp
        self.tip_past_tcp = float(
            fpt if fpt is not None else (getattr(self.spec, "fingertip_past_tcp", None) or 0.015)
        )
        ex = self.cfg.tool_extra
        if ex is None:
            ex = []
            if getattr(self.spec, "gripper", "") == "omni_dm":
                # Omni-Gripper DM finger linkage rail across +-y and D405GA camera housing on +z
                ex = [
                    ((0.0683, -0.054, 0.0), (0.0683, 0.054, 0.0), 0.022),
                    ((0.027, 0.0, 0.060), (0.058, 0.0, 0.060), 0.025),
                ]
        self.tool_extra = [(np.r_[p0, 1.0], np.r_[p1, 1.0], float(r)) for p0, p1, r in ex]
        self.body_c, self.body_r, self.body_slack, self.body_dx = self._load_body_spheres()

    def _load_body_spheres(self):
        c = self.cfg
        if not c.use_body_spheres:
            return None, None, None, 0.0
        path = c.body_spheres_yml
        if not path:
            path = self.spec.curobo_yml_for("left")
        if not path or not os.path.isfile(path):
            path = resolve_asset_path("marvin_left_curobo.yml")
        if not os.path.isfile(path):
            return None, None, None, 0.0
        try:
            import yaml

            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            cs = data["robot_cfg"]["kinematics"]["collision_spheres"]
            if isinstance(cs, str):
                with open(os.path.join(os.path.dirname(path), cs), "r", encoding="utf-8") as sf:
                    cs = yaml.safe_load(sf)
                if isinstance(cs, dict) and "collision_spheres" in cs:
                    cs = cs["collision_spheres"]
            sph = cs["vlink6"]
            C = np.array([s_["center"] for s_ in sph], dtype=float).reshape(-1, 3)
            R = np.array([s_["radius"] for s_ in sph], dtype=float)
        except Exception:  # noqa: BLE001
            return None, None, None, 0.0
        tip_x = float(self.spec.tcp_offset) + self.tip_past_tcp
        dx = tip_x - OMNI_DM_TIP
        C = C + np.array([dx, 0.0, 0.0], dtype=float)
        slack = np.maximum(0.0, R - (tip_x - C[:, 0])) if c.use_tip_slack else np.zeros(len(R), dtype=float)
        return np.c_[C, np.ones(len(R))], R, slack, float(dx)

    # ---------------------------------------------------------------- geometry
    def points(self, arm: str, q):
        joints, T = self.chain.fk_all(arm, q)
        tcp = T[:3, 3] + T[:3, 0] * float(self.spec.tcp_offset)
        return [o for o, _ in joints] + [T[:3, 3], tcp], tcp

    def tool_points(self, arm: str, q):
        joints, T = self.chain.fk_all(arm, q)
        tcp = T[:3, 3] + T[:3, 0] * float(self.spec.tcp_offset)
        tip = tcp + T[:3, 0] * self.tip_past_tcp
        pts = [o for o, _ in joints] + [T[:3, 3]]
        caps = [(a, b, self.cfg.link_radius) for a, b in zip(pts[:-1], pts[1:])]
        caps.append((T[:3, 3], tip, self.cfg.tool_radius))
        caps += [((T @ p0)[:3], (T @ p1)[:3], r) for p0, p1, r in self.tool_extra]
        return caps, tcp, tip

    def arm_dist(self, qd: dict) -> float:
        pl, _ = self.points("left", qd["left"])
        pr, _ = self.points("right", qd["right"])
        return min(
            _seg_dist(a0, a1, b0, b1)
            for a0, a1 in zip(pl[:-1], pl[1:])
            for b0, b1 in zip(pr[:-1], pr[1:])
        )

    def arm_clear(self, qd: dict) -> float:
        """Minimum surface-to-surface clearance between left and right arm capsules."""
        cl = self.tool_points("left", qd["left"])[0]
        cr = self.tool_points("right", qd["right"])[0]
        nl, nr = len(cl), len(cr)
        A0, A1, RA = (np.repeat(np.array([c[i] for c in cl], float), nr, axis=0) for i in range(3))
        B0, B1, RB = (np.tile(np.array([c[i] for c in cr], float), (nl, 1) if i < 2 else nl) for i in range(3))
        return float((_seg_dist_v(A0, A1, B0, B1) - RA.ravel() - RB.ravel()).min())

    def body_clearance(self, arm: str, q, T=None, raw: bool = False) -> float:
        if self.body_c is None:
            return float("inf")
        T = self.chain.fk(arm, q) if T is None else T
        h = (self.body_c @ T[2]) - self.body_r - self.table_z
        return float(h.min() if raw else (h + self.body_slack).min())

    def tip_clear(self, arm: str, q) -> float:
        return float(self.tool_points(arm, q)[2][2] - self.table_z)

    def torso_clear(self, arm: str, q) -> float:
        """Minimum clearance (m) from non-shoulder links and tool to the central pedestal box."""
        c = self.cfg
        if c.pedestal_half_xy is None or c.pedestal_center_xy is None:
            return float("inf")
        cx, cy = float(c.pedestal_center_xy[0]), float(c.pedestal_center_xy[1])
        hx, hy = float(c.pedestal_half_xy[0]), float(c.pedestal_half_xy[1])
        lo = np.array([cx - hx, cy - hy, 0.0], float)
        hi = np.array([cx + hx, cy + hy, float(c.pedestal_z_max)], float)
        caps = self.tool_points(arm, q)[0]
        ndof = len(self.spec.joints)
        checked = caps[2:] if len(caps) > 2 else caps
        if not checked:
            return float("inf")
        P0 = np.array([cap[0] for cap in checked], float)
        P1 = np.array([cap[1] for cap in checked], float)
        R = np.array([cap[2] for cap in checked], float)
        if ndof >= 7 and len(R) > 1:
            R[1] = 0.0
        return float((_segs_box_dist(P0, P1, lo, hi) - R).min())

    # ---------------------------------------------------------------- joint margins
    def _lims(self):
        m = self.cfg.joint_margin
        return np.asarray(self.spec.q_lo, float) + m, np.asarray(self.spec.q_hi, float) - m

    def joint_margin(self, q) -> np.ndarray:
        lo, hi = self._lims()
        n = int(lo.shape[0])
        qq = np.asarray(q, dtype=float).reshape(-1)
        m = min(n, int(qq.size))
        jm = np.full(n, np.inf, dtype=float)
        if m:
            jm[:m] = np.minimum(qq[:m] - lo[:m], hi[:m] - qq[:m])
        k = float(getattr(self.spec, "wrist_couple_k", 0.0) or 0.0)
        fw = float(getattr(self.spec, "wrist_couple_fw_rad", 0.0) or 0.0)
        if k > 0.0 and fw > 0.0 and m >= 7:
            clearance = wrist_coupled_margin_rad(qq, margin_rad=float(self.cfg.joint_margin), k=k, fw_rad=fw)
            jm[5] = min(float(jm[5]), float(clearance))
            jm[6] = min(float(jm[6]), float(clearance))
        return jm

    def _wrist_limit(self):
        k = float(getattr(self.spec, "wrist_couple_k", 0.0) or 0.0)
        fw = float(getattr(self.spec, "wrist_couple_fw_rad", 0.0) or 0.0)
        if k <= 0.0 or fw <= 0.0:
            return 0.0, 0.0
        return k, float(fw - float(self.cfg.joint_margin))

    def _clip_wrist(self, qc, ql):
        k, lim = self._wrist_limit()
        qc = np.asarray(qc, dtype=float)
        if k <= 0.0 or qc.size < 7:
            return qc, False
        val_c = wrist_coupled_val(qc, k)
        if val_c <= lim + 1e-8:
            return qc, False
        val_l = wrist_coupled_val(ql, k)
        if val_l > lim + 1e-8 and val_c <= val_l + 1e-12:
            return qc, False
        cap = lim if val_l <= lim + 1e-8 else min(lim, val_l)
        return project_wrist_coupled(qc, cap, k=k), True

    def margin_violations(self, arm: str, q) -> list:
        lo, hi = self._lims()
        q = np.asarray(q, float).reshape(-1)
        viol = [(int(i), float(q[i]), float(lo[i]), float(hi[i])) for i in np.flatnonzero((q < lo) | (q > hi))]
        jm = self.joint_margin(q)
        seen = {v[0] for v in viol}
        for i in (5, 6):
            if i < len(jm) and i < len(q) and float(jm[i]) < -1e-8 and i not in seen:
                viol.append((int(i), float(q[i]), float(lo[i]), float(hi[i])))
        return viol

    def inward_ok(self, arm: str, q_from, q_to) -> bool:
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
        k, lim = self._wrist_limit()
        if k > 0.0 and q1.size >= 7:
            v1 = wrist_coupled_val(q1, k)
            if v1 > lim + 1e-8 and v1 > wrist_coupled_val(q0, k) + 1e-12:
                return False
        return True

    def check_pose(self, arm: str, q, *, q_other=None) -> tuple[bool, str]:
        """Validate a single configuration against limits, bevel diamond, table, box, torso, and dual-arm clearance."""
        c = self.cfg
        qq = np.asarray(q, dtype=float).reshape(-1)
        if qq.shape != (self.chain.ndof,) or not np.all(np.isfinite(qq)):
            return False, f"{arm}:nonfinite"
        lo0, hi0 = self._lims()
        bad_j = np.flatnonzero((qq < lo0 - 1e-8) | (qq > hi0 + 1e-8))
        if bad_j.size:
            j = int(bad_j[0])
            return False, f"{arm}:joint_limit:J{j + 1}"
        k, lim = self._wrist_limit()
        if k > 0.0 and qq.size >= 7 and wrist_coupled_val(qq, k) > lim + 1e-8:
            return False, f"{arm}:wrist_couple"
        _, tcp, tip = self.tool_points(arm, qq)
        zmin = self.table_z + c.min_tcp_clear
        if tcp[2] < zmin or np.any(tcp < np.r_[c.box_lo[:2], zmin]) or np.any(tcp > np.array(c.box_hi)):
            return False, f"{arm}:tcp_out {np.round(tcp, 3).tolist()}"
        if tip[2] < self.table_z + c.min_tip_clear:
            return False, f"{arm}:tip_low {tip[2] - self.table_z:.4f}"
        bc = self.body_clearance(arm, qq)
        if bc < c.body_table_clear:
            return False, f"{arm}:body_low {bc:.4f}"
        if c.pedestal_clear is not None and c.pedestal_clear >= 0.0:
            tc = self.torso_clear(arm, qq)
            if tc < c.pedestal_clear:
                return False, f"{arm}:torso_close {tc:.4f}"
        if q_other is not None:
            other = "right" if arm == "left" else "left"
            d = self.arm_clear({arm: qq, other: np.asarray(q_other, dtype=float)})
            if d < arm_dist_limit(c):
                return False, f"arm_dist {d:.3f}"
        return True, "ok"

    # ---------------------------------------------------------------- filter
    def _filter_dict(self, q_target: dict, q_last: dict, step_limit: float) -> tuple[dict, list[str]]:
        c = self.cfg
        lo0, hi0 = self._lims()
        self.last_clip_reasons = []
        out: dict[str, np.ndarray] = {}
        why: list[str] = []
        for arm, q in q_target.items():
            q = np.asarray(q, dtype=float).reshape(-1)
            ql = np.asarray(q_last[arm], dtype=float).reshape(-1)
            if not np.all(np.isfinite(q)) or q.shape != ql.shape:
                why.append(f"{arm}:nonfinite")
                out[arm] = ql.copy()
                continue
            qc = np.clip(q, np.minimum(ql, lo0), np.maximum(ql, hi0))
            qc, wrist_hit = self._clip_wrist(qc, ql)
            qc = ql + np.clip(qc - ql, -step_limit, step_limit)
            qc, wrist_hit2 = self._clip_wrist(qc, ql)
            if wrist_hit or wrist_hit2:
                self.last_clip_reasons.append(f"{arm}:wrist_couple")
            if not np.allclose(qc, q):
                self.n_clip += 1
            _, tcp, tip = self.tool_points(arm, qc)
            zmin = self.table_z + c.min_tcp_clear
            if tcp[2] < zmin or np.any(tcp < np.r_[c.box_lo[:2], zmin]) or np.any(tcp > np.array(c.box_hi)):
                why.append(f"{arm}:tcp_out {np.round(tcp, 3).tolist()}")
                qc = ql.copy()
            elif tip[2] < self.table_z + c.min_tip_clear:
                why.append(f"{arm}:tip_low {tip[2] - self.table_z:.4f}")
                qc = ql.copy()
            elif ((bc := self.body_clearance(arm, qc)) < c.body_table_clear
                  and bc < self.body_clearance(arm, ql)):
                why.append(f"{arm}:body_low {bc:.4f}")
                qc = ql.copy()
            elif (c.pedestal_clear is not None and c.pedestal_clear >= 0.0
                  and (tc := self.torso_clear(arm, qc)) < c.pedestal_clear
                  and tc < self.torso_clear(arm, ql)):
                why.append(f"{arm}:torso_close {tc:.4f}")
                qc = ql.copy()
            out[arm] = qc
        if len(out) == 2:
            d_ho, fn_ho = _effective_handover()
            gap = fn_ho if (fn_ho is not None and d_ho is not None) else None
            d = gap(out) if gap else self.arm_clear(out)
            if d < arm_dist_limit(c):
                d_last = gap(q_last) if gap else self.arm_clear(q_last)
                if d < d_last - 1e-6:
                    why.append(f"arm_dist {d:.3f}")
                    out = {a: np.asarray(q_last[a], float).copy() for a in out}
        self.last_reject_reasons = list(why)
        if why:
            self.n_reject += 1
            c.log.append(list(why))
            del c.log[:-200]
        return out, why

    def filter(self, *args, dt: float | None = None):
        """Filter joint targets safely.

        Supports two calling forms:
          1. Dual-arm dict form (used by 200 Hz servo loop):
             `filter(q_target_dict, q_last_dict) -> (q_safe_dict, reject_reasons_list)`
          2. Single-arm form:
             `filter(arm, q_cmd, q_cur, dt=None) -> q_safe_ndarray`
        """
        if len(args) == 2 and isinstance(args[0], dict):
            q_target, q_last = args
            step_lim = self.cfg.max_dq_tick if (dt is None or dt <= 0.0) else self.cfg.max_dq_tick * (float(dt) / 0.005)
            return self._filter_dict(q_target, q_last, step_limit=float(step_lim))
        if len(args) in (3, 4) and isinstance(args[0], str):
            arm = args[0]
            q_cmd = args[1]
            q_cur = args[2]
            dt_eff = args[3] if len(args) == 4 else dt
            step_lim = (
                self.cfg.max_dq_tick
                if (dt_eff is None or float(dt_eff) <= 0.0)
                else self.cfg.max_dq_tick * (float(dt_eff) / 0.005)
            )
            out, _why = self._filter_dict({arm: q_cmd}, {arm: q_cur}, step_limit=float(step_lim))
            return out[arm]
        raise TypeError(
            "SafetyLayer.filter expects either (q_target: dict, q_last: dict) "
            "or (arm: str, q_cmd, q_cur, dt=None)"
        )


__all__ = [
    "HANDOVER_GAP_FN",
    "HANDOVER_MIN_ARM_DIST",
    "OMNI_DM_TIP",
    "SafetyCfg",
    "SafetyLayer",
    "arm_dist_limit",
]
