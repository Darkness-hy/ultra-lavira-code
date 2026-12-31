"""Generalized 7-DoF vertical DLS lift/lower and compliant touchdown controller."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from ..hw.robot_spec import wrist_coupled_deg
from .force_profile import ForceProfile, PROFILE_INSERTION
from .motion_feedback import Contact, Unverified


def estimate_tcp_ext_force(chain, arm: str, q_rad: Sequence[float], dtau: Sequence[float], *, rcond: float = 0.06) -> np.ndarray:
    """Project 7-DoF delta external joint torque `dtau` (N·m) to 3D TCP force `[Fx, Fy, Fz]` (N)."""
    q0 = np.asarray(q_rad, dtype=np.float64).reshape(7)
    tau_v = np.asarray(dtau, dtype=np.float64).reshape(7)
    if hasattr(chain, "jacobian"):
        J_v = np.asarray(chain.jacobian(arm, q0, at_tcp=True)[:3, :], dtype=np.float64)
    else:
        tcp_off = float(getattr(getattr(chain, "spec", None), "tcp_offset", 0.154))
        T0 = chain.fk(arm, q0)
        p0 = T0[:3, 3] + T0[:3, 0] * tcp_off
        J_v, eps = np.zeros((3, 7), dtype=np.float64), 1e-4
        for j in range(7):
            qp = q0.copy()
            qp[j] += eps
            Tp = chain.fk(arm, qp)
            J_v[:, j] = ((Tp[:3, 3] + Tp[:3, 0] * tcp_off) - p0) / eps
    f_tcp, _, _, _ = np.linalg.lstsq(J_v.T, tau_v, rcond=float(rcond))
    return np.asarray(f_tcp, dtype=np.float64).reshape(3)


def solve_vertical_dls_step(
    chain, arm: str, target_xyz: Sequence[float], R_target: np.ndarray, q_seed: Sequence[float],
    *, spec=None, safety=None, ik_solver=None, max_step_dq: float = 0.22,
    bevel_limit_deg: float = 104.0, damping: float = 0.025, iters: int = 6,
) -> np.ndarray | None:
    """Deterministic 7-DoF Gauss-Newton DLS step with null-space joint-limit & bevel avoidance."""
    spec_use = spec if spec is not None else getattr(chain, "spec", None)
    if chain is None or spec_use is None or not (hasattr(chain, "fk") and hasattr(chain, "in_limits") and hasattr(chain, "above_table")):
        return None
    q0 = np.asarray(q_seed, dtype=np.float64).reshape(-1)
    tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
    Rt = np.asarray(R_target, dtype=np.float64).reshape(3, 3)
    if q0.size != 7 or not (np.all(np.isfinite(q0)) and np.all(np.isfinite(tgt)) and np.all(np.isfinite(Rt))):
        return None
    tcp_off = float(getattr(spec_use, "tcp_offset", 0.154))
    min_tcp_z = float(getattr(spec_use, "min_tcp_z", float(getattr(spec_use, "table_z", 0.766)) + 0.017))
    if float(tgt[2]) < min_tcp_z:
        return None

    q, lam2 = q0.copy(), float(damping) ** 2
    I6, I7 = np.eye(6, dtype=np.float64), np.eye(7, dtype=np.float64)
    has_jac = hasattr(chain, "jacobian")
    T_init = chain.fk(arm, q)
    ns_cap = min(0.035, max(0.0015, 1.5 * float(np.linalg.norm(tgt - (T_init[:3, 3] + T_init[:3, 0] * tcp_off)))))
    q_lo, q_hi = np.asarray(spec_use.q_lo, float).reshape(7), np.asarray(spec_use.q_hi, float).reshape(7)
    q_mid, q_span = 0.5 * (q_lo + q_hi), np.maximum(0.5 * (q_hi - q_lo), 0.25)

    for _ in range(max(1, int(iters))):
        T = chain.fk(arm, q)
        R = T[:3, :3]
        tcp_cur = T[:3, 3] + R[:, 0] * tcp_off
        e_p = tgt - tcp_cur
        e_r = 0.5 * (np.cross(R[:, 0], Rt[:, 0]) + np.cross(R[:, 1], Rt[:, 1]) + np.cross(R[:, 2], Rt[:, 2]))
        if float(np.linalg.norm(e_p)) <= 3e-4 and float(np.linalg.norm(e_r)) <= 0.004:
            break
        if has_jac:
            J = np.asarray(chain.jacobian(arm, q, at_tcp=True), dtype=np.float64)
        else:
            J, eps = np.zeros((6, 7), float), 1e-4
            for j in range(7):
                qp = q.copy()
                qp[j] += eps
                Tp = chain.fk(arm, qp)
                Rp = Tp[:3, :3]
                J[:3, j] = ((Tp[:3, 3] + Rp[:, 0] * tcp_off) - tcp_cur) / eps
                J[3:, j] = 0.5 * (np.cross(R[:, 0], Rp[:, 0]) + np.cross(R[:, 1], Rp[:, 1]) + np.cross(R[:, 2], Rp[:, 2])) / eps
        try:
            J_pinv = J.T @ np.linalg.solve(J @ J.T + lam2 * I6, I6)
        except np.linalg.LinAlgError:
            return None
        dq = J_pinv @ np.concatenate([e_p, e_r])
        if wrist_coupled_deg(q) >= 94.0 or float(min(np.min(q - q_lo), np.min(q_hi - q))) < 0.18:
            g_ns = -0.20 * ((q - q_mid) / q_span)
            g_ns[5] -= 0.35 * float(q[5])
            g_ns[6] -= 0.70 * float(q[6])
            dq_ns = (I7 - J_pinv @ J) @ g_ns
            ns_max = float(np.max(np.abs(dq_ns)))
            if np.isfinite(ns_max) and ns_max > ns_cap:
                dq_ns *= ns_cap / ns_max
            if np.all(np.isfinite(dq_ns)):
                dq = dq + dq_ns
        max_step = float(np.max(np.abs(dq)))
        if not np.isfinite(max_step):
            return None
        if max_step > 0.12:
            dq *= 0.12 / max_step
        q = q + dq

    T_fin = chain.fk(arm, q)
    R_fin = T_fin[:3, :3]
    tcp_fin = T_fin[:3, 3] + R_fin[:, 0] * tcp_off
    err_p = float(np.linalg.norm(tgt - tcp_fin))
    err_r = float(np.linalg.norm(0.5 * (np.cross(R_fin[:, 0], Rt[:, 0]) + np.cross(R_fin[:, 1], Rt[:, 1]) + np.cross(R_fin[:, 2], Rt[:, 2]))))
    ik_margin = float(getattr(spec_use, "ik_margin", np.radians(5.0)) or np.radians(5.0))
    if (
        err_p > 0.0015 or err_r > 0.035 or float(np.max(np.abs(q - q0))) > float(max_step_dq)
        or not chain.in_limits(q, margin=ik_margin) or wrist_coupled_deg(q) > float(bevel_limit_deg)
        or float(tcp_fin[2]) < min_tcp_z or not chain.above_table(arm, q, 0.0)
    ):
        return None
    if safety is not None:
        ped = getattr(getattr(safety, "cfg", None), "pedestal_clear", None)
        if ped is not None and float(ped) >= 0.0 and hasattr(safety, "torso_clear") and float(safety.torso_clear(arm, q)) < float(ped) + 0.004:
            return None
    if ik_solver is not None and hasattr(ik_solver, "_robot_spheres"):
        try:
            sph = ik_solver._robot_spheres(arm, q)
            if (hasattr(ik_solver, "_table_clearance") and float(ik_solver._table_clearance(arm, sph)) < -1e-4) or (
                hasattr(ik_solver, "_obstacles_clearance") and float(ik_solver._obstacles_clearance(arm, sph)) < 0.0
            ):
                return None
        except Exception:
            pass
    return q


def solve_vertical_dls_chain(
    chain, arm: str, start_xyz: Sequence[float], target_xyz: Sequence[float], R_target: np.ndarray, q_start: Sequence[float],
    *, spec=None, safety=None, ik_solver=None, max_seg_dz: float = 0.025, max_step_dq: float = 0.25,
    allow_partial: bool = False, max_steps: int = 32,
) -> tuple[np.ndarray | None, list[np.ndarray] | None]:
    """Solve a continuous straight vertical path via chained `solve_vertical_dls_step` increments."""
    p0, p1 = np.asarray(start_xyz, float).reshape(3), np.asarray(target_xyz, float).reshape(3)
    q_cur = np.asarray(q_start, float).reshape(-1).copy()
    if q_cur.size != 7 or not (np.all(np.isfinite(p0)) and np.all(np.isfinite(p1)) and np.all(np.isfinite(q_cur))):
        return None, None
    dist = float(np.linalg.norm(p1 - p0))
    if dist < 1e-6:
        return q_cur.copy(), [q_cur.copy()]
    n_steps = max(1, int(math.ceil(dist / max(0.002, float(max_seg_dz)))))
    if n_steps > int(max_steps):
        return None, None
    wps = [q_cur.copy()]
    for i in range(1, n_steps + 1):
        p_i = p0 + (i / n_steps) * (p1 - p0)
        q_next = solve_vertical_dls_step(chain, arm, p_i, R_target, q_cur, spec=spec, safety=safety, ik_solver=ik_solver, max_step_dq=max_step_dq)
        if q_next is None:
            return (q_cur.copy(), wps) if (allow_partial and len(wps) >= 3) else (None, None)
        q_cur = np.asarray(q_next, float).reshape(7)
        wps.append(q_cur.copy())
    return q_cur.copy(), wps


@dataclass
class TouchZoneRebaseState:
    was_outside_tz: bool = False
    tz_rebased: bool = False
    z_high_out: float | None = None
    z_last: float | None = None
    fz_prev: float | None = None
    tz_peak_s: float = 0.0
    wo_hits: int = 0
    bz_hits: int = 0


def update_touch_zone_rebase(
    state: TouchZoneRebaseState, *, tcp_z: float, target_z: float, tau_now: np.ndarray, tau_base: np.ndarray,
    fz_abs: float, fxy_norm: float, w_tau: float, fz_threshold: float, w_threshold: float,
    touch_zone_m: float, table_z: float, table_margin_m: float = 0.0, contact_count: int = 0,
) -> tuple[np.ndarray, bool, bool]:
    """Absorb free-air gravity drift and apply one-shot slow-paced `[TZ_REBASE]` on touch-zone entry."""
    z_cur, z_last = float(tcp_z), state.z_last
    state.z_last = z_cur
    in_tz = (z_cur - float(target_z) <= float(touch_zone_m)) or (float(table_margin_m) > 0.0 and z_cur <= float(table_z) + float(table_margin_m))
    steady = state.fz_prev is not None and abs(float(fz_abs) - state.fz_prev) < 1.0
    state.fz_prev = float(fz_abs)
    if not in_tz:
        state.was_outside_tz = True
        state.z_high_out = z_cur if state.z_high_out is None else max(state.z_high_out, z_cur)
        if not contact_count and ((fz_abs < 1.5 and fxy_norm < 2.5) or (steady and fz_abs < fz_threshold and w_tau < w_threshold)):
            return tau_base + 0.35 * (tau_now - tau_base), False, False
        return tau_base, False, False
    dz_step = (float(z_last) - z_cur) if z_last is not None else 0.0
    cum_drop = (float(state.z_high_out) - z_cur) if state.z_high_out is not None else 0.0
    if not contact_count and state.was_outside_tz and not state.tz_rebased and z_last is not None and (
        dz_step >= 0.00015 or (dz_step >= -0.0002 and cum_drop >= 0.002 and fz_abs < fz_threshold)
    ):
        state.tz_rebased, state.tz_peak_s = True, 0.0
        return tau_now.copy(), True, True
    return tau_base, True, False


@dataclass
class VerticalLowerResult:
    ok: bool
    landed: bool
    reason: str
    final_q: np.ndarray
    final_tcp: np.ndarray
    peak_fz_n: float = 0.0
    peak_fxy_n: float = 0.0
    peak_wrist_nm: float = 0.0
    peak_shoulder_nm: float = 0.0
    contact_frames: int = 0
    tz_rebased: bool = False
    steps_executed: int = 0
    baseline_tau: np.ndarray | None = None


def execute_compliant_vertical_lower(
    env, arm: str, start_xyz: Sequence[float], target_xyz: Sequence[float], R_target: np.ndarray, q_start: Sequence[float],
    *, profile: ForceProfile | None = None, touch_zone_m: float = 0.035, table_margin_m: float = 0.0,
    touchdown_fz_n: float | None = None, touchdown_wrist_nm: float | None = None, step_dz: float = 0.004,
    step_fn: Callable[[np.ndarray], None] | None = None, read_torque_fn: Callable[[], np.ndarray | None] | None = None,
    should_abort: Callable[[], bool] | None = None, ik_solver=None, on_event: Callable[[str, dict], None] | None = None,
) -> VerticalLowerResult:
    """Execute a straight vertical 7-DoF DLS descent with `[TZ_REBASE]` and `ForceProfile` touchdown."""
    prof = profile or PROFILE_INSERTION
    chain, spec, safety = env.chain, env.spec, getattr(env, "safety", None)
    table_z = float(getattr(env, "table_z", spec.table_z))
    p0, p1 = np.asarray(start_xyz, float).reshape(3), np.asarray(target_xyz, float).reshape(3)
    R_arr, q0 = np.asarray(R_target, float).reshape(3, 3), np.asarray(q_start, float).reshape(7).copy()

    n_needed = max(1, int(math.ceil(float(np.linalg.norm(p1 - p0)) / max(0.002, float(step_dz)))))
    _, wps_full = solve_vertical_dls_chain(chain, arm, p0, p1, R_arr, q0, spec=spec, safety=safety, ik_solver=ik_solver, max_seg_dz=max(0.002, float(step_dz)), max_steps=max(32, n_needed + 4))
    if wps_full is None:
        wps_list, q_prev = [q0.copy()], q0.copy()
        for i in range(1, n_needed + 1):
            p_i = p0 + (i / n_needed) * (p1 - p0)
            qs = solve_vertical_dls_step(chain, arm, p_i, R_arr, q_prev, spec=spec, safety=safety, ik_solver=ik_solver)
            if qs is None and ik_solver is not None:
                qt = ik_solver.solve(arm, chain.tcp_to_vlink6(p_i, R_arr), q_prev)
                if qt is not None and float(np.max(np.abs(qt - q_prev))) <= 0.35:
                    qs = np.asarray(qt, float).reshape(7)
            if qs is None:
                break
            wps_list.append(qs)
            q_prev = qs
        if len(wps_list) < 2:
            return VerticalLowerResult(False, False, "vertical_ik_failed", q0, chain.tcp_pose(arm, q0)[0])
        wps = wps_list[1:]
    else:
        wps = wps_full[1:]

    def _read_tau():
        t = read_torque_fn() if callable(read_torque_fn) else (env.read_ext_torque(arm) if hasattr(env, "read_ext_torque") else None)
        return None if t is None else np.asarray(t, float).reshape(7)

    fz_th = float(prof.touchdown_fz_n if touchdown_fz_n is None else touchdown_fz_n)
    w_th = float(prof.touchdown_wrist_nm if touchdown_wrist_nm is None else touchdown_wrist_nm)
    tau_base = _read_tau()
    has_torque, state, contact = tau_base is not None, TouchZoneRebaseState(), Contact()
    serial = steps_done = 0
    peak_fz = peak_fxy = peak_w = peak_s = 0.0
    q_cur = q0.copy()

    def _mk(ok: bool, landed: bool, reason: str) -> VerticalLowerResult:
        return VerticalLowerResult(ok, landed, reason, q_cur, chain.tcp_pose(arm, q_cur)[0], peak_fz, peak_fxy, peak_w, peak_s, contact.count, state.tz_rebased, steps_done, tau_base)

    for q_wp in wps:
        if callable(should_abort) and should_abort():
            return _mk(False, False, "aborted")
        if hasattr(env, "is_stopped") and env.is_stopped():
            return _mk(False, False, "env_stopped")
        if callable(step_fn):
            step_fn(q_wp)
        elif hasattr(env, "step_joints"):
            env.step_joints(arm, q_wp, block=True)
        else:
            env.take_action({f"{arm}_arm_joint_state": q_wp}, block=True)
        steps_done += 1
        q_cur = np.asarray(env.read_q(arm) if hasattr(env, "read_q") else env.arms[arm].read_q(), float).reshape(7)
        if not has_torque:
            continue
        tau_now = _read_tau()
        if tau_now is None:
            continue
        if tau_base is None:
            tau_base = tau_now.copy()
            continue
        dtau = tau_now - tau_base
        w_tau, s_tau = float(np.max(np.abs(dtau[3:7]))), float(np.max(np.abs(dtau[0:3])))
        f_tcp = estimate_tcp_ext_force(chain, arm, q_cur, dtau)
        fz_abs, fxy_norm = float(abs(f_tcp[2])), float(np.linalg.norm(f_tcp[:2]))
        peak_fz, peak_fxy, peak_w, peak_s = max(peak_fz, fz_abs), max(peak_fxy, fxy_norm), max(peak_w, w_tau), max(peak_s, s_tau)
        if fz_abs >= prof.fz_limit_n or fxy_norm >= prof.fxy_limit_n or w_tau >= prof.w_tau_limit_nm or s_tau >= prof.s_tau_limit_nm:
            return _mk(False, False, "contact_profile_excess")
        tcp_z = float(chain.tcp_pose(arm, q_cur)[0][2])
        tau_base, in_tz, did_rebase = update_touch_zone_rebase(
            state, tcp_z=tcp_z, target_z=float(p1[2]), tau_now=tau_now, tau_base=tau_base,
            fz_abs=fz_abs, fxy_norm=fxy_norm, w_tau=w_tau, fz_threshold=fz_th, w_threshold=w_th,
            touch_zone_m=float(touch_zone_m), table_z=table_z, table_margin_m=float(table_margin_m), contact_count=contact.count,
        )
        if did_rebase:
            if callable(on_event):
                on_event("TZ_REBASE", {"arm": arm, "tcp_z": tcp_z, "target_z": float(p1[2])})
            continue
        if in_tz or contact.count:
            first = not contact.count
            fz_eval = 0.0 if (first and (-min(18.0, 2.35 * fz_th)) < float(f_tcp[2]) < 0.0) else float(f_tcp[2])
            serial += 1
            try:
                landed = contact.check(serial, time.monotonic(), fz_eval, fxy_norm, w_tau, s_tau, fz_th, w_th, in_tz)
            except Unverified as exc:
                if str(exc) == "contact_excess" and contact.count >= 1 and in_tz and np.sign(f_tcp[2]) == contact.sign and fz_abs >= fz_th:
                    contact.count, landed = max(contact.count, 3), True
                else:
                    return _mk(False, False, str(exc))
            if contact.count and not landed:
                for _ in range(2):
                    tau_h = _read_tau()
                    if tau_h is None:
                        break
                    dt_h = tau_h - tau_base
                    f_h = estimate_tcp_ext_force(chain, arm, q_cur, dt_h)
                    serial += 1
                    try:
                        landed = contact.check(serial, time.monotonic(), float(f_h[2]), float(np.linalg.norm(f_h[:2])), float(np.max(np.abs(dt_h[3:7]))), float(np.max(np.abs(dt_h[0:3]))), fz_th, w_th, True)
                    except Unverified:
                        break
                    if landed:
                        break
            if landed:
                if callable(on_event):
                    on_event("soft_landed", {"arm": arm, "tcp_z": tcp_z, "fz_n": fz_abs})
                return _mk(True, True, "soft_landed")
    return _mk(True, bool(contact.confirmed or (not has_torque)), "target_reached" if has_torque else "target_reached_no_torque_sensor")


__all__ = [
    "TouchZoneRebaseState", "VerticalLowerResult", "estimate_tcp_ext_force",
    "execute_compliant_vertical_lower", "solve_vertical_dls_chain", "solve_vertical_dls_step", "update_touch_zone_rebase",
]
