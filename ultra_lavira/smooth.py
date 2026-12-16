"""Robot Action (RA) execution overlay: smooth joint-space motion, basket drop, and Wrist D405 holding."""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation as Ro, Slerp

FLUID_FLY_TOL = {
    "pre_high": 0.060,
    "transit": 0.045,
    "basket_transit": 0.028,
    "raise": 0.045,
    "retreat": 0.055,
    "ul_clear_rise": 0.055,
    "pre_grasp": 0.035,
    "lift": 0.035,
    "home_rise": 0.055,
    "home": 0.040,
}

PRECISION_MOVES = frozenset({"descend", "lower", "drop_down", "insert"})

FREE_MAX_DQ = 0.125
CARRY_BODY_DQ = 0.110
CARRY_RIM_DQ = 0.100
PRECISION_DQ = 0.068


def resample_joint_polyline(q0: np.ndarray, qs: list[np.ndarray], lim: float) -> list[np.ndarray]:
    """Arc-length resample joint polyline `[q0, *qs]` in L_inf norm into equal steps <= `lim`."""
    pts = [np.asarray(q0, float)] + [np.asarray(q, float) for q in qs]
    segs = [float(np.max(np.abs(pts[i + 1] - pts[i]))) for i in range(len(pts) - 1)]
    cum = [0.0]
    for d in segs:
        cum.append(cum[-1] + d)
    total = cum[-1]
    if total < 1e-6:
        return []
    n_steps = max(1, int(math.ceil(total / max(float(lim), 1e-4))))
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


def _step_limit(ctl, name: str) -> float:
    nm = str(name)
    if nm in PRECISION_MOVES:
        return min(PRECISION_DQ, float(ctl.MAX_DQ))
    if ctl.carrying:
        if ctl.carry_scale is not None and float(ctl.carry_scale) <= 0.52:
            return CARRY_RIM_DQ
        return CARRY_BODY_DQ
    return FREE_MAX_DQ


def install_smooth_goto(ra) -> bool:
    """Install Ultra-LaViRA runtime overlays: uniform-speed `goto_T`, fast `_drive_q`, fast basket `place`."""
    if getattr(ra.ArmCtl, "_ul_smooth_goto", False):
        return False
    kin = ra.kin

    ra.CLOSE_N = 1
    ra.OPEN_N = 2
    ra.ArmCtl.MAX_DQ = FREE_MAX_DQ

    def set_grip_fast(self, g, n):
        was_carrying = bool(self.carrying)
        self.grip = float(g)
        self.carrying = self.grip <= 0.01
        if not self.carrying:
            self.carry_scale = None
        if (not self.carrying) and (not was_carrying) and self.grip > 0.05:
            return
        for _ in range(n):
            yield

    def _drive_q(self, q_goal, name):
        lim = _step_limit(self, name)
        steps = resample_joint_polyline(self.q_cmd, [np.asarray(q_goal, float)], lim)
        self._cur_move = name
        for q_step in steps:
            self.q_cmd = q_step
            yield
            if self.track_bad >= ra.STALL_N:
                self.events.append(f"stall:{name}")
                raise ra.Stall(name)

    def goto_T(self, T_goal, tol_p=ra.TOL_P, max_extra=10, name="move", mode="line", partial=False):
        start = self.cmd
        qs = []
        if mode in ("line", "line_or_joint"):
            dp = np.linalg.norm(T_goal[:3, 3] - start[:3, 3])
            dr = np.linalg.norm(Ro.from_matrix(T_goal[:3, :3] @ start[:3, :3].T).as_rotvec())
            sc = 1.0 if str(name) in PRECISION_MOVES else (2.0 if self.carrying else 2.5)
            n = max(1, int(np.ceil(dp / (ra.STEP_P * sc))), int(np.ceil(dr / (ra.STEP_R * sc))))
            sl = Slerp([0, 1], Ro.from_matrix([start[:3, :3], T_goal[:3, :3]]))
            Ts_way = [
                kin._T(start[:3, 3] * (1 - i / n) + T_goal[:3, 3] * (i / n), sl(i / n).as_matrix())
                for i in range(1, n + 1)
            ]
            ik = ra.get_ik()
            batched_ok = False
            if n >= 2 and hasattr(ik, "solve_many"):
                try:
                    q_batch = ik.solve_many(self.arm, np.asarray(Ts_way, float), self.q_cmd)
                    if q_batch and all(q is not None for q in q_batch):
                        prev_q = self.q_cmd
                        cont_ok = True
                        for q in q_batch:
                            if float(np.max(np.abs(q - prev_q))) > 0.70:
                                cont_ok = False
                                break
                            prev_q = q
                        if cont_ok:
                            qs = list(q_batch)
                            batched_ok = True
                except Exception:   # noqa: BLE001
                    batched_ok = False
            if not batched_ok:
                seed = self.q_cmd.copy()
                for i, T_w in enumerate(Ts_way, 1):
                    q = self.solve(T_w, seed)
                    if q is None:
                        self.events.append(f"ik_fail:{name}:{i}/{n}")
                        if partial:
                            if not qs:
                                return
                            T_goal = kin.fk(self.arm, qs[-1])
                            break
                        if mode == "line_or_joint":
                            qs = None
                            break
                        raise ra.Stall(f"ik:{name}")
                    qs.append(q)
                    seed = q
        if qs is None or mode == "joint":
            q1 = self.solve_any(T_goal)
            if q1 is None:
                self.events.append(f"ik_fail:{name}:joint")
                raise ra.Stall(f"ik:{name}")
            z_floor = max(
                min(
                    (start[:3, 3] + start[:3, 0] * kin.TCP_OFFSET)[2],
                    (T_goal[:3, 3] + T_goal[:3, 0] * kin.TCP_OFFSET)[2],
                ) - 0.03,
                float(ra.MIN_TCP_Z),
            )
            if not self._joint_path_ok(self.q_cmd, q1, z_floor):
                self.events.append(f"dip:{name}")
                raise ra.Stall(f"dip:{name}")
            qs = [q1]

        q_before = self.q_cmd.copy()
        lim = _step_limit(self, name)
        steps = resample_joint_polyline(self.q_cmd, qs, lim)
        nm_s = str(name)
        if nm_s in PRECISION_MOVES and steps:
            q_prev = steps[-2] if len(steps) >= 2 else q_before
            if float(np.max(np.abs(steps[-1] - q_prev))) > 0.035:
                q_mid = q_prev * 0.45 + steps[-1] * 0.55
                steps = steps[:-1] + [q_mid, steps[-1]]
        elif nm_s == "lift" and steps:
            if float(np.max(np.abs(steps[0] - q_before))) > 0.050:
                q_ramp = q_before * 0.60 + steps[0] * 0.40
                steps = [q_ramp] + steps
        self._cur_move = name
        for q_step in steps:
            self.q_cmd = q_step
            yield
            if self.track_bad >= ra.STALL_N:
                self.events.append(f"stall:{name}")
                raise ra.Stall(name)

        self._trace(name, T_goal, float(np.max(np.abs(self.q_cmd - q_before))))

        if str(name) in PRECISION_MOVES:
            fly_tol = min(float(tol_p), 0.004)
        else:
            fly_tol = max(float(tol_p), FLUID_FLY_TOL.get(str(name), 0.0))
        for _ in range(max_extra):
            if np.linalg.norm(self.T()[:3, 3] - T_goal[:3, 3]) < fly_tol:
                if str(name) in PRECISION_MOVES:
                    yield
                return
            yield
        if np.linalg.norm(self.T()[:3, 3] - T_goal[:3, 3]) > 3 * fly_tol:
            self.events.append(f"track:{name}:{np.linalg.norm(self.T()[:3, 3] - T_goal[:3, 3]):.3f}")
            raise ra.Stall(name)

    place0 = ra.place

    def fast_place(ctl, gp, xy, support_top_z, clearance=0.006, carry_z=None, dpsi_target=None, drop_ok=False):
        """Fast open-basket/bin drop with stuck-object wrist-camera detach recovery."""
        if not drop_ok:
            return (yield from place0(
                ctl, gp, xy, support_top_z, clearance=clearance, carry_z=carry_z,
                dpsi_target=dpsi_target, drop_ok=False,
            ))
        tz = float(support_top_z) + float(gp["hold_dz"]) + float(clearance)
        cz = max(float(carry_z or 0.0), tz + 0.060)
        from ultra_lavira.grasp_geom import batch_place_plan

        xy_use = np.asarray(xy, float)[:2]
        cache = gp.get("_place_plan_cache") if dpsi_target is None else None
        ckey = (round(float(xy_use[0]), 4), round(float(xy_use[1]), 4), round(float(support_top_z), 4), round(cz, 4))
        if cache and cache.get("key") == ckey:
            pp = cache["pp"]
        else:
            pp = batch_place_plan(ctl, gp, xy_use, float(support_top_z), cz, float(clearance), dpsi_target=dpsi_target)
        if pp is None:
            raise ra.Stall("no_feasible_place")

        R, dxy, _dpsi = pp
        txy = xy_use + dxy
        cur = ctl.cmd
        lift_tcp = cur[:3, 3] + cur[:3, 0] * kin.TCP_OFFSET
        if lift_tcp[2] < cz - 0.015:
            yield from ctl.goto_tcp(np.r_[lift_tcp[:2], cz], gp["R"], name="raise", partial=True)
        yield from ctl.goto_tcp(np.r_[txy, cz], R, tol_p=0.025, name="basket_transit", mode="line_or_joint")

        floor_safe = float(ra.MIN_TCP_Z) + 0.004
        z_low = max(float(ra.TABLE_Z) + 0.010 + float(gp["hold_dz"]), floor_safe)
        z_drop = max(min(tz, z_low), floor_safe)
        ctl.events.append(f"fast_drop_mode:empty[{xy_use[0]:.3f},{xy_use[1]:.3f}]z={z_drop:.3f}")
        p_drop_ok = None
        if z_drop < cz - 0.010:
            p_drop = np.r_[txy, z_drop]
            if not ctl.reach(p_drop, R):
                p_drop = np.r_[txy, max(min(tz, cz), floor_safe)]
            if ctl.reach(p_drop, R):
                p_drop_ok = p_drop
                try:
                    yield from ctl.goto_tcp(p_drop, R, tol_p=0.012, name="lower", mode="line_or_joint")
                except ra.Stall:
                    ctl.events.append("fast_drop_lower_stall_release")
        yield from ctl.set_grip(1.0, max(int(ra.OPEN_N), 4))

        cur_after = ctl.cmd
        p_after = cur_after[:3, 3] + cur_after[:3, 0] * kin.TCP_OFFSET
        if p_after[2] < cz - 0.015:
            yield from ctl.goto_tcp(np.r_[p_after[:2], cz], R, tol_p=0.025, name="retreat", mode="line_or_joint")

        # Stuck-object detach guard via Wrist D405 3D depth check
        try:
            _T_v6_cam = getattr(type(ctl), "_ul_T_v6_cam", None)
            if _T_v6_cam is None:
                from ultra_lavira.franka import robot_spec as _RS
                _cell = getattr(ctl, "_franka_cell", None)
                _T_v6_cam = _RS.wrist_T_vlink6_cam_cv(_cell, "right") if isinstance(_cell, dict) else None
            if _T_v6_cam is not None and str(getattr(ctl, "arm", "")) == "right" and p_drop_ok is not None:
                _tcp_hi = ctl.tcp()
                _held_s, _n_s, _med_x = wrist_d405_holding_score(
                    ctl.obs, float(_tcp_hi[2]), float(ra.TABLE_Z), _T_v6_cam, min_pts=22
                )
                if _held_s and np.isfinite(_med_x) and _med_x <= 0.165:
                    ctl.events.append(f"fast_drop_stuck_detach:pts={_n_s}:x={_med_x:.3f}")
                    yield from ctl.goto_tcp(p_drop_ok, R, tol_p=0.015, name="detach_lower", mode="line_or_joint")
                    for _ang in (24.0, -24.0, 0.0):
                        _Rt = ra.Rz(_ang) @ R
                        if ctl.reach(p_drop_ok, _Rt):
                            yield from ctl.goto_tcp(p_drop_ok, _Rt, tol_p=0.018, name="detach_twist", mode="line_or_joint")
                    yield from ctl.set_grip(1.0, 3)
                    yield from ctl.goto_tcp(np.r_[txy, cz], R, tol_p=0.025, name="detach_retreat", mode="line_or_joint")
        except Exception:   # noqa: BLE001
            pass
        ctl.events.append(f"fast_basket_drop:[{xy_use[0]:.3f},{xy_use[1]:.3f}]")

    ra.ArmCtl.set_grip = set_grip_fast
    ra.ArmCtl._drive_q = _drive_q
    ra.ArmCtl.goto_T = goto_T
    ra.place = fast_place
    ra.ArmCtl._ul_smooth_goto = True
    return True


def wrist_d405_holding_score(
    obs: dict | None,
    tcp_z: float,
    table_z: float,
    T_v6_cam: np.ndarray,
    *,
    min_pts: int = 18,
) -> tuple[bool, int, float]:
    """3D calibrated Wrist D405 held-object verification in gripper `vlink6` frame (<1.5 ms)."""
    if not obs:
        return False, 0, float("nan")
    vis = obs.get("vision") or {}
    v = vis.get("cam_right_wrist")
    if not v or v.get("depth") is None or v.get("intrinsic_matrix") is None:
        return False, 0, float("nan")
    D_full = np.asarray(v["depth"], np.float32)
    if D_full.ndim != 2 or D_full.size == 0:
        return False, 0, float("nan")
    H, W = D_full.shape
    stride = 4 if W >= 480 else 2
    D = D_full[::stride, ::stride]
    ok = np.isfinite(D) & (D >= 0.065) & (D <= 0.30)
    if int(ok.sum()) < int(min_pts):
        return False, 0, float("nan")

    K = np.asarray(v["intrinsic_matrix"], np.float32)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    if fx <= 1e-3 or fy <= 1e-3:
        return False, 0, float("nan")
    ys, xs = np.nonzero(ok)
    z_c = D[ys, xs]
    u = xs.astype(np.float32) * float(stride)
    vv = ys.astype(np.float32) * float(stride)
    x_c = (u - cx) * (z_c / fx)
    y_c = (vv - cy) * (z_c / fy)

    T = np.asarray(T_v6_cam, np.float32)
    x_v6 = T[0, 0] * x_c + T[0, 1] * y_c + T[0, 2] * z_c + T[0, 3]
    y_v6 = T[1, 0] * x_c + T[1, 1] * y_c + T[1, 2] * z_c + T[1, 3]
    z_v6 = T[2, 0] * x_c + T[2, 1] * y_c + T[2, 2] * z_c + T[2, 3]

    x_lo = 0.118
    x_hi = min(0.245, max(0.140, float(tcp_z - table_z) + 0.1034 - 0.055))
    if x_hi <= x_lo + 0.010:
        return False, 0, float("nan")
    in_box = (x_v6 >= x_lo) & (x_v6 <= x_hi) & (np.abs(y_v6) <= 0.085) & (np.abs(z_v6) <= 0.085)
    n_pts = int(in_box.sum())
    if n_pts == 0:
        return False, 0, float("nan")
    med_x = float(np.median(x_v6[in_box]))
    return (n_pts >= int(min_pts)), n_pts, med_x


def install_wrist_holding(ra, cell: dict) -> bool:
    """Fuse Franka Hand gripper width (> hold_min_width_m) with calibrated Wrist D405 3D held-object check."""
    if getattr(ra.ArmCtl.holding, "_ul_wrist_holding", False):
        return False
    from ultra_lavira.core.env_base import GRIP_CONTACT, GRIP_FEEDBACK
    from ultra_lavira.franka import env as FE, robot_spec as RS

    try:
        T_v6_cam = RS.wrist_T_vlink6_cam_cv(cell, "right")
    except Exception:   # noqa: BLE001
        T_v6_cam = None
    ra.ArmCtl._ul_T_v6_cam = T_v6_cam
    orig = ra.ArmCtl.holding

    def holding_dual(self):
        if self.grip > 0.25:
            return orig(self)
        w = GRIP_FEEDBACK.get(self.arm)
        c = GRIP_CONTACT.get(self.arm)
        w_min = float(FE.HOLD_MIN_WIDTH_ARM.get(self.arm, FE.HOLD_MIN_WIDTH))
        held_contact = (c is not None) and (w is None or float(w) > w_min)
        held_width = (w is not None) and (float(w) > w_min)

        held_d405 = False
        n_pts = 0
        med_x = float("nan")
        has_wrist = bool((self.obs or {}).get("vision", {}).get("cam_right_wrist"))
        if T_v6_cam is not None and has_wrist and self.arm == "right":
            try:
                held_d405, n_pts, med_x = wrist_d405_holding_score(
                    self.obs, float(self.tcp()[2]), float(RS.TABLE_Z), T_v6_cam
                )
            except Exception:   # noqa: BLE001
                held_d405, n_pts = False, 0

        if w is None and not has_wrist:
            return orig(self)
        held = bool(held_contact or held_width or held_d405)
        w_mm = -1.0 if w is None else float(w) * 1000.0
        self.events.append(f"hold_dual:w={w_mm:.2f}mm:d405={n_pts}:ok={int(held)}")
        if held_d405 and not held_width:
            print(
                f"[ultra_lavira] Wrist D405 rescued thin-rim grasp: "
                f"w={w_mm:.2f}mm <= {w_min * 1000:.2f}mm, d405_pts={n_pts} (x={med_x * 100:.1f}cm)",
                flush=True,
            )
        return float(held)

    holding_dual._ul_wrist_holding = True
    holding_dual._grip_overlay = True
    ra.ArmCtl.holding = holding_dual
    return True
