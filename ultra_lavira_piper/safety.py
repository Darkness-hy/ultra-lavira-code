"""Real-robot safety layer: every joint target goes through SafetyLayer.filter() before it reaches the arm.

Checks (advice doc step 6), in the policy's env frame (FK of the commanded q, virtual flange):
  * non-finite targets -> reject (hold the last safe target)
  * joint limits with a margin (default 5 deg) -> clip. A joint whose last safe value is already outside the margin
    (e.g. the folded Piper pose J2 = J3 = 0, ON the URDF limits) is clipped to [min(q_last, lo+m), max(q_last, hi-m)]:
    the filter never moves it by itself (the old [lo+m, hi-m] clip jumped J2/J3 by 5 deg at the first tick); it may
    stay or move inward, never further out
  * per-tick |dq| limit (rad / control tick) -> clip
  * TCP height >= table_z + min_tcp_clear, fingertip point (TCP + fingertip_past_tcp along the approach axis)
    >= table_z + min_tip_clear, TCP inside the workspace box -> reject
  * arm-arm clearance: min SURFACE distance between the two capsule chains >= min_arm_dist -> reject (only motion
    that brings the arms closer). Capsules: arm links (joint origins -> link6) with link_radius, tool segment
    (virtual link6 -> fingertip) with tool_radius, plus the Pika finger rail / camera housing (tool_extra)
  * gripper BODY vs table (gripper "pika" only): min over the cuRobo vlink6 collision spheres (assets/piper_pika/
    curobo.yml, tools/build_curobo_piper.pika_spheres) of centre_z - radius >= table_z + body_table_clear -> reject
    ('body_low'). The TCP / fingertip checks alone let the body / camera housing reach 2.6 cm above the table on
    wrist hand-eye views (2026-10-20) and a tilted tool could put it below. The last finger pair reaches 2 mm past
    the fingertip and gets that much slack (see SafetyCfg); the model is shifted along x to the spec's (calibrated)
    fingertip. A pose already below the floor may only move so that the body does not get lower (recovery, as the
    joint-margin rule)
Rejections are counted and logged; the caller holds the last safe target (never disables the motors: Piper arms
drop when de-energised while extended).
The policy itself is time-scaled by the real env, so MAX_DQ / STEP_P keep their sim meaning.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from ultra_lavira_piper.kin_piper import Chain


@dataclass
class SafetyCfg:
    joint_margin: float = np.radians(5)
    max_dq_tick: float = np.radians(1.5)      # per 200 Hz tick -> 5.2 rad/s ceiling; time scaling keeps it far lower
    min_tcp_clear: float = 0.01
    # fingertip floor: tip = TCP + fingertip_past_tcp * approach; None -> spec.fingertip_past_tcp (or 0.015).
    # min_tip_clear 0: the policy's own MIN_TCP_Z puts a vertical tool's tips 2 mm above the table (flat tiles), so
    # anything > ~1 mm would reject intended grasps; the tips may touch but not go through the table.
    fingertip_past_tcp: float | None = None
    min_tip_clear: float = 0.0
    box_lo: tuple = (-0.75, -0.75, 0.0)       # env frame; z bound is table_z + min_tcp_clear (below)
    box_hi: tuple = (0.75, 0.45, 1.45)
    min_arm_dist: float = 0.08                # surface-to-surface
    link_radius: float = 0.035                # arm link capsules
    # tool capsule (virtual link6 -> fingertip) from tools/build_curobo_piper.pika_spheres (vlink6 frame, off-axis
    # extent |yz| + r): fingers x 0.10..0.20 -> 0.037; body core (z -0.015..0.025) -> 0.057-0.064; camera housing
    # (z +0.065) -> 0.10; 216 mm finger rail ends (y +-0.095) -> 0.112. 0.055 covers fingers + body core; the housing
    # and the rail stick out further on one side only -> extra tool capsules below. MEASURE the real envelope.
    tool_radius: float = 0.055
    # extra capsules fixed to the virtual link6 [(p0 xyz, p1 xyz, radius)]; None -> Pika defaults (gripper "pika":
    # finger rail across y and D405 / fisheye housing on +z, same spheres as above), [] -> none
    tool_extra: list | None = None
    # gripper body vs table (Pika only): the 31 vlink6 spheres of the cuRobo model (centre in the virtual link6 frame
    # = Chain.fk frame, radius) must stay >= table_z + body_table_clear (0: may touch, never penetrate). Loaded once
    # from body_spheres_yml (None -> assets/piper_pika/curobo.yml next to this file); a missing / unreadable file
    # disables the check with a printed warning (the TCP / fingertip / capsule checks still run).
    use_body_spheres: bool = True
    body_table_clear: float = 0.0
    body_spheres_yml: str | None = None
    # finger spheres (x 0.101 .. 0.190, r 0.012, y +-0.025): the last pair (centre x 0.1903, 10 mm behind the
    # fingertip x 0.2003) reaches r - 10 mm = 2 mm PAST the tip (a sphere-model artefact: the real finger ends at the
    # tip). Every sphere gets its own floor table_z + body_table_clear - slack, slack = max(0, r - (tip_x - centre_x))
    # = how far it pokes past the tip plane: 2 mm for that pair, 0 for all others (the x 0.168 pair ends 20 mm short).
    # Vertical tool, tips at the fingertip floor (tip >= table): the pair's bottom is 2 mm below the tips -> passes;
    # MIN_TCP_Z flat-tile grasp (tips 2 mm up) has it at the table plane. The pair is NOT dropped: the fingertip rule
    # checks the on-axis tip only, and a tool tilted about its camera (z) axis lowers one finger (y +-25 mm) by
    # 25 mm * sin(tilt) (~12 mm at 30 deg) - this pair catches that. (Roll about the approach axis x keeps the y
    # offsets horizontal for a vertical tool.) Pitch about y: pair bottom - tip = 10 mm * cos(pitch) - 12 mm, i.e.
    # tips AT the table and 20 deg pitch -> -2.6 mm (rejected; the real 6.6 mm-half-width finger end digs 2.3 mm);
    # with the policy's TCP >= MIN_TCP_Z (table + 17 mm) the pair bottom = TCP_z - 5 mm * cos - 12 mm >= table.
    use_tip_slack: bool = True                # False: no slack, every sphere's floor is table_z + body_table_clear
    log: list = field(default_factory=list)


def _seg_dist(p0, p1, q0, q1):
    """minimum distance between segments p0p1 and q0q1"""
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
    """_seg_dist for N segment pairs at once (arrays (N, 3)); same clamping logic"""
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


HANDOVER_MIN_ARM_DIST = None   # set by recovery's two-arm upright while BOTH grippers hold one cup (user 2026-11-06:
#                                1.5 cm); None = the normal cfg.min_arm_dist


HANDOVER_GAP_FN = None         # set with HANDOVER_MIN_ARM_DIST: fn(qd) -> clearance with the fine Pika-sphere model
#                                (the capsule arm_clear reads two hands on one cup as overlapping: -7 cm)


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
        self.tip_past_tcp = float(fpt if fpt is not None else (getattr(spec, "fingertip_past_tcp", None) or 0.015))
        ex = self.cfg.tool_extra
        if ex is None:
            ex = []
            if getattr(spec, "gripper", "") == "pika":
                from ultra_lavira_piper.robot_spec import PIKA_ADAPTER as a
                ex = [((a + 0.072, -0.095, 0.0), (a + 0.072, 0.095, 0.0), 0.017),    # 216 mm finger rail
                      ((a + 0.02, 0.0, 0.065), (a + 0.05, 0.0, 0.065), 0.052)]      # camera housing
        self.tool_extra = [(np.r_[p0, 1.0], np.r_[p1, 1.0], float(r)) for p0, p1, r in ex]
        self.body_c, self.body_r, self.body_slack, self.body_dx = self._load_body_spheres()

    def _load_body_spheres(self):
        """(centres (N, 4) homogeneous in vlink6, radii (N,), per-sphere floor slack (N,), x shift) or
        (None, None, None, 0.0) when the check is off (cfg, non-Pika gripper) or the sphere file is missing (warning)"""
        c = self.cfg
        if not c.use_body_spheres or getattr(self.spec, "gripper", "") != "pika":
            return None, None, None, 0.0
        path = c.body_spheres_yml or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                   "assets", "piper_pika", "curobo.yml")
        try:
            import yaml
            sph = yaml.safe_load(open(path))["robot_cfg"]["kinematics"]["collision_spheres"]["vlink6"]
            C = np.array([s_["center"] for s_ in sph], float).reshape(-1, 3)
            R = np.array([s_["radius"] for s_ in sph], float)
        except Exception as e:   # noqa: BLE001 - any failure: run without the body check, loudly
            print(f"[safety] WARNING body-sphere table check DISABLED: cannot load vlink6 spheres from {path}: {e}")
            return None, None, None, 0.0
        # curobo.yml is built (tools/build_curobo_piper.pika_spheres) at the NOMINAL adapter: fingertip at PIKA_TIP.
        # calib/check_touch.py fits tcp_offset on the robot (adapter thickness error) -> shift the whole model along
        # virtual x so its fingertip sits at the spec's tip (tcp_offset + fingertip_past_tcp); printed when > 0.5 mm
        from ultra_lavira_piper.robot_spec import PIKA_TIP
        tip_x = float(self.spec.tcp_offset) + self.tip_past_tcp           # fingertip along virtual +x
        dx = tip_x - PIKA_TIP
        if abs(dx) > 5e-4:
            print(f"[safety] body spheres shifted {dx * 1000:+.1f} mm along the tool axis (spec fingertip x "
                  f"{tip_x:.4f} vs nominal PIKA_TIP {PIKA_TIP:.4f})")
        C = C + [dx, 0.0, 0.0]
        slack = np.maximum(0.0, R - (tip_x - C[:, 0])) if c.use_tip_slack else np.zeros(len(R))
        return np.c_[C, np.ones(len(R))], R, slack, float(dx)

    # ---------------------------------------------------------------- geometry
    def points(self, arm, q):
        """(joint origins + virtual link6 origin + TCP, TCP) - unchanged legacy interface (tools/trace_report.py)"""
        joints, T = self.chain.fk_all(arm, q)
        tcp = T[:3, 3] + T[:3, 0] * self.spec.tcp_offset
        return [o for o, _ in joints] + [T[:3, 3], tcp], tcp

    def tool_points(self, arm, q):
        """(capsules [(p0, p1, radius)], tcp, fingertip): arm links, tool segment link6 -> fingertip, tool_extra"""
        joints, T = self.chain.fk_all(arm, q)
        tcp = T[:3, 3] + T[:3, 0] * self.spec.tcp_offset
        tip = tcp + T[:3, 0] * self.tip_past_tcp
        pts = [o for o, _ in joints] + [T[:3, 3]]
        caps = [(a, b, self.cfg.link_radius) for a, b in zip(pts[:-1], pts[1:])]
        caps.append((T[:3, 3], tip, self.cfg.tool_radius))
        caps += [((T @ p0)[:3], (T @ p1)[:3], r) for p0, p1, r in self.tool_extra]
        return caps, tcp, tip

    def arm_dist(self, qd: dict) -> float:
        """legacy: centre-line distance of the link chains up to the TCP (callers subtract 2 * link_radius)"""
        pl, _ = self.points("left", qd["left"])
        pr, _ = self.points("right", qd["right"])
        return min(_seg_dist(a0, a1, b0, b1) for a0, a1 in zip(pl[:-1], pl[1:]) for b0, b1 in zip(pr[:-1], pr[1:]))

    def arm_clear(self, qd: dict) -> float:
        """min surface distance between the two arms (per-segment radii, tool to the fingertip)"""
        cl = self.tool_points("left", qd["left"])[0]
        cr = self.tool_points("right", qd["right"])[0]
        nl, nr = len(cl), len(cr)
        A0, A1, RA = (np.repeat(np.array([c[i] for c in cl], float), nr, axis=0) for i in range(3))
        B0, B1, RB = (np.tile(np.array([c[i] for c in cr], float), (nl, 1) if i < 2 else nl) for i in range(3))
        return float((_seg_dist_v(A0, A1, B0, B1) - RA.ravel() - RB.ravel()).min())

    def body_clearance(self, arm, q, T=None, raw=False) -> float:
        """min over the gripper body spheres of (bottom - table_z + slack), metres, i.e. the clearance against each
        sphere's own floor (filter rejects < body_table_clear); raw=True: plain bottom - table_z (no tip slack).
        +inf when the check is off; T: the virtual link6 pose if already known. For tools / planning (gen_views)."""
        if self.body_c is None:
            return float("inf")
        T = self.chain.fk(arm, q) if T is None else T
        h = (self.body_c @ T[2]) - self.body_r - self.spec.table_z
        return float(h.min() if raw else (h + self.body_slack).min())

    def tip_clear(self, arm, q) -> float:
        """fingertip height above the table (m)"""
        return float(self.tool_points(arm, q)[2][2] - self.spec.table_z)

    # ---------------------------------------------------------------- joint margins
    def _lims(self):
        m = self.cfg.joint_margin
        return np.asarray(self.spec.q_lo, float) + m, np.asarray(self.spec.q_hi, float) - m

    def margin_violations(self, arm, q) -> list:
        """[(joint index, q, lo + margin, hi - margin)] for the joints of q outside the margin band"""
        lo, hi = self._lims()
        q = np.asarray(q, float)
        return [(int(i), float(q[i]), float(lo[i]), float(hi[i])) for i in np.flatnonzero((q < lo) | (q > hi))]

    def inward_ok(self, arm, q_from, q_to) -> bool:
        """every joint is inside the margins at q_to, or moves strictly towards the interior (from outside) without
        passing the far margin"""
        lo, hi = self._lims()
        q0, q1 = np.asarray(q_from, float), np.asarray(q_to, float)
        for i in range(len(q1)):
            if lo[i] <= q1[i] <= hi[i]:
                continue
            if q1[i] < lo[i] and q0[i] < q1[i]:          # below, rising
                continue
            if q1[i] > hi[i] and q0[i] > q1[i]:          # above, falling
                continue
            return False
        return True

    # ---------------------------------------------------------------- filter
    def filter(self, q_target: dict, q_last: dict) -> tuple[dict, list]:
        """q_target / q_last: {arm: q(6)}. Returns (safe targets, reasons). On rejection an arm keeps q_last."""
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
            qc = np.clip(q, np.minimum(ql, lo0), np.maximum(ql, hi0))   # never pushes an outside joint by itself
            qc = ql + np.clip(qc - ql, -c.max_dq_tick, c.max_dq_tick)
            if not np.allclose(qc, q):
                self.n_clip += 1
            _, tcp, tip = self.tool_points(arm, qc)
            zmin = s.table_z + c.min_tcp_clear
            if tcp[2] < zmin or np.any(tcp < np.r_[c.box_lo[:2], zmin]) or np.any(tcp > np.array(c.box_hi)):
                why.append(f"{arm}:tcp_out {np.round(tcp, 3).tolist()}")
                qc = ql.copy()
            elif tip[2] < s.table_z + c.min_tip_clear:
                why.append(f"{arm}:tip_low {tip[2] - s.table_z:.4f}")
                qc = ql.copy()
            elif ((bc := self.body_clearance(arm, qc)) < c.body_table_clear
                  and bc < self.body_clearance(arm, ql)):     # already below: may stay / rise, never go lower
                why.append(f"{arm}:body_low {bc:.4f}")
                qc = ql.copy()
            out[arm] = qc
        if len(out) == 2:
            gap = HANDOVER_GAP_FN if (HANDOVER_GAP_FN is not None and HANDOVER_MIN_ARM_DIST is not None) else None
            d = gap(out) if gap else self.arm_clear(out)
            if d < arm_dist_limit(c):
                why.append(f"arm_dist {d:.3f}")
                d_last = gap(q_last) if gap else self.arm_clear(q_last)
                if d < d_last:   # only block motion that brings the arms closer
                    out = {a: np.asarray(q_last[a], float) for a in out}
        if why:
            self.n_reject += 1
            c.log.append(why)
            del c.log[:-200]
        return out, why
