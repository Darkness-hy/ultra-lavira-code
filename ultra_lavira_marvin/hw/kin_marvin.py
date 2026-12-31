"""7-DoF serial kinematics, analytic Jacobian, and CPU DLS IK for Tianji Marvin Pro.

`Chain.fk(arm, q)` returns the 4x4 virtual flange (`vlink6`) pose in the environment frame:
  +x = approach toward fingertips, +y = finger opening axis, +z = wrist camera side.
`Chain.tcp_pose(arm, q)` returns `(pos3, R3x3)` at the TCP (`T[:3, 3] + T[:3, 0] * spec.tcp_offset`).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Ro

from .robot_spec import (
    MARVIN_M6_CCS_40,
    RobotSpec,
    project_wrist_coupled,
    wrist_coupled_margin_rad,
    wrist_coupled_val,
)


def _T(xyz, R) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.asarray(R, dtype=float)
    T[:3, 3] = np.asarray(xyz, dtype=float)
    return T


def _rotvec(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = float(np.arccos(c))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=float)
    if th < 1e-6:
        return 0.5 * v
    if th > np.pi - 1e-4:
        ax = np.sqrt(np.clip((np.diag(R) + 1.0) / 2.0, 0.0, None))
        i = int(np.argmax(ax))
        ax[np.arange(3) != i] = (R[i] + R[:, i])[np.arange(3) != i] / (4.0 * ax[i])
        nrm = float(np.linalg.norm(ax))
        return th * ax / (nrm if nrm > 1e-12 else 1.0)
    return (th / (2.0 * np.sin(th))) * v


def _rodrigues(ax: np.ndarray, q: float) -> np.ndarray:
    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=float)
    return np.eye(3, dtype=float) + np.sin(q) * K + (1.0 - np.cos(q)) * (K @ K)


def tool_R(pitch_deg: float, yaw_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Virtual flange rotation: approach +x pitched `pitch_deg` below horizontal (90 = down),
    env XY heading `yaw_deg` (0 = +x, 90 = +y), and optional roll `roll_deg` about +x."""
    rot = Ro.from_euler("z", float(yaw_deg), degrees=True) * Ro.from_euler("y", float(pitch_deg), degrees=True)
    if abs(float(roll_deg)) > 1e-12:
        rot = rot * Ro.from_euler("x", float(roll_deg), degrees=True)
    return rot.as_matrix()


def rot_to_pitch_yaw_deg(R: np.ndarray) -> tuple[float, float]:
    """Extract approximate `(pitch_deg, yaw_deg)` from a virtual flange rotation matrix."""
    R_arr = np.asarray(R, dtype=float).reshape(3, 3)
    app = R_arr[:, 0]
    pitch_deg = float(np.degrees(np.arcsin(np.clip(-app[2], -1.0, 1.0))))
    if float(np.hypot(app[0], app[1])) > 1e-4:
        yaw_deg = float(np.degrees(np.arctan2(app[1], app[0])))
    else:
        fy = R_arr[:, 1]
        yaw_deg = float(np.degrees(np.arctan2(-fy[0], fy[1])))
    return pitch_deg, yaw_deg


def human_posture_seeds(spec: RobotSpec, arm: str, seed=None) -> list[np.ndarray]:
    """Mirror-symmetric natural tabletop 7-DoF seeds (J2 < 0, elbow-down, wrist-neutral)."""
    m = float(getattr(spec, "ik_margin", 0.0) or 0.0)
    lo = np.asarray(spec.q_lo, dtype=float) + m
    hi = np.asarray(spec.q_hi, dtype=float) - m
    if lo.size < 7:
        return []
    sx = 1.0 if arm == "left" else -1.0
    templates = (
        (0.25 * sx, -0.55, -0.35 * sx, -1.55, -0.45 * sx, 0.0, 0.0),
        (-0.20 * sx, -0.75, 0.35 * sx, -1.65, -0.40 * sx, 0.0, 0.0),
        (-0.45 * sx, -1.15, 0.70 * sx, -1.60, -0.60 * sx, 0.0, 0.0),
        (0.70 * sx, -0.95, -0.80 * sx, -1.75, -0.35 * sx, 0.0, 0.0),
        (0.15 * sx, -0.40, -0.20 * sx, -1.40, 1.40 * sx, 0.0, 0.0),
        (-0.35 * sx, -0.95, 0.55 * sx, -1.65, 2.30 * sx, 0.0, 0.0),
        (1.30 * sx, -1.05, -1.15 * sx, -1.90, -0.35 * sx, 0.0, 0.0),
        (-0.10 * sx, -1.25, 0.25 * sx, -1.50, -1.40 * sx, 0.0, 0.0),
    )
    return [np.clip(np.asarray(t, dtype=float), lo, hi) for t in templates]


class Chain:
    """7-DoF serial-chain kinematics, analytic Jacobian, and CPU damped least-squares IK."""

    def __init__(self, spec: RobotSpec | None = None):
        self.spec = spec or MARVIN_M6_CCS_40
        self.ndof = len(self.spec.joints)
        self.fixed = [_T(np.array(x, float), Ro.from_euler("xyz", r).as_matrix()) for x, r, _ in self.spec.joints]
        self.axes = [np.array(a, float) / np.linalg.norm(a) for _, _, a in self.spec.joints]
        self.F = np.asarray(self.spec.flange, dtype=float)

    def base_T(self, arm: str) -> np.ndarray:
        bT = getattr(self.spec, "base_T_world", None)
        if bT is not None:
            return np.asarray(bT[arm], dtype=float)
        return _T(self.spec.bases[arm], Ro.from_euler("z", self.spec.base_yaw).as_matrix())

    def fk_link7(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.shape != (self.ndof,):
            raise ValueError(f"Expected q shape ({self.ndof},), got {q.shape}")
        T = np.eye(4, dtype=float)
        for Tf, ax, qi in zip(self.fixed, self.axes, q):
            T = (T @ Tf).copy()
            T[:3, :3] = T[:3, :3] @ _rodrigues(ax, float(qi))
        return T

    def fk_all(self, arm: str, q):
        q = np.asarray(q, dtype=float).reshape(-1)
        if q.shape != (self.ndof,):
            raise ValueError(f"Expected q shape ({self.ndof},), got {q.shape}")
        T = self.base_T(arm)
        out = []
        for Tf, ax, qi in zip(self.fixed, self.axes, q):
            T = T @ Tf
            out.append((T[:3, 3].copy(), T[:3, :3] @ ax))
            T = T.copy()
            T[:3, :3] = T[:3, :3] @ _rodrigues(ax, float(qi))
        return out, T @ self.F

    def fk(self, arm: str, q) -> np.ndarray:
        return self.fk_all(arm, q)[1]

    def tcp_pose(self, arm: str, q) -> tuple[np.ndarray, np.ndarray]:
        T = self.fk(arm, q)
        R = T[:3, :3].copy()
        return (T[:3, 3] + R[:, 0] * float(self.spec.tcp_offset)).astype(float), R

    def tcp_to_vlink6(self, pos, R) -> np.ndarray:
        p = np.asarray(pos, dtype=float).reshape(3)
        R_arr = np.asarray(R, dtype=float).reshape(3, 3)
        T = np.eye(4, dtype=float)
        T[:3, :3] = R_arr
        T[:3, 3] = p - R_arr[:, 0] * float(self.spec.tcp_offset)
        return T

    def jacobian(self, arm: str, q, *, at_tcp: bool = True) -> np.ndarray:
        """6xN geometric Jacobian `[J_v; J_w]` in env frame (at TCP by default)."""
        J_info, T = self.fk_all(arm, q)
        p_ref = (T[:3, 3] + T[:3, 0] * float(self.spec.tcp_offset)) if at_tcp else T[:3, 3]
        J = np.zeros((6, self.ndof), dtype=float)
        for i, (o, a) in enumerate(J_info):
            J[:3, i] = np.cross(a, p_ref - o)
            J[3:, i] = a
        return J

    def canonical_seeds(self, arm: str | None = None) -> list[np.ndarray]:
        """Mirror-symmetric deterministic in-limit seeds prioritizing natural tabletop branches."""
        m = float(getattr(self.spec, "ik_margin", 0.0))
        lo = np.asarray(self.spec.q_lo, dtype=float) + m
        hi = np.asarray(self.spec.q_hi, dtype=float) - m
        mid = 0.5 * (lo + hi)
        span = 0.5 * (hi - lo)
        arm_eff = arm if arm in ("left", "right") else "left"
        sx = 1.0 if arm_eff == "left" else -1.0
        out: list[np.ndarray] = []

        if self.ndof == 7:
            # Diverse mirror-symmetric tabletop branches first so both left & right converge fast.
            out.extend(human_posture_seeds(self.spec, arm_eff))
        out.append(mid)

        q_home_map = getattr(self.spec, "q_home_default", None) or {}
        if arm_eff in q_home_map:
            qh = np.clip(np.asarray(q_home_map[arm_eff], dtype=float), lo, hi)
            out.append(qh)
            if self.ndof == 7:
                for dq in (
                    (0.0, 0.25, 0.35 * sx, 0.15, -0.25 * sx, 0.0, 0.0),
                    (0.0, -0.25, -0.35 * sx, 0.15, 0.25 * sx, 0.0, 0.0),
                    (0.30 * sx, 0.15, -0.25 * sx, 0.20, 0.20 * sx, 0.15, 0.0),
                    (-0.30 * sx, 0.15, 0.25 * sx, 0.20, -0.20 * sx, -0.15, 0.0),
                ):
                    out.append(np.clip(qh + np.asarray(dq, dtype=float), lo, hi))
        if self.ndof == 7:
            for d in (
                (0.3 * sx, -0.3, -0.3 * sx, -0.4, 0.0, 0.0, 0.0),
                (-0.3 * sx, -0.3, 0.3 * sx, -0.4, 0.0, 0.0, 0.0),
            ):
                out.append(np.clip(mid + np.asarray(d, dtype=float) * span, lo, hi))
        return out

    def in_limits(self, q, margin: float = 0.0) -> bool:
        q = np.asarray(q, dtype=float).reshape(-1)
        return bool(
            q.shape == (self.ndof,)
            and np.all(np.isfinite(q))
            and np.all(q >= self.spec.q_lo + margin)
            and np.all(q <= self.spec.q_hi - margin)
        )

    def above_table(self, arm: str, q, clear: float = 0.0) -> bool:
        joints, T = self.fk_all(arm, q)
        zt = float(self.spec.table_z) + float(clear)
        tcp = T[:3, 3] + T[:3, 0] * float(self.spec.tcp_offset)
        return bool(all(o[2] >= zt for o, _ in joints[1:]) and tcp[2] >= zt)

    def ik(
        self,
        arm: str,
        T_target,
        q_seed=None,
        iters: int = 200,
        tol_p: float = 1e-3,
        tol_r: float = 1e-2,
        seeds: int = 6,
        rng=None,
        wrist_project: bool = True,
    ):
        """Damped least-squares IK targeting 4x4 `vlink6` pose `T_target` -> `(q, ok, pos_err, rot_err)`."""
        rng = rng or np.random.default_rng(0)
        T_target = np.asarray(T_target, dtype=float)
        n = self.ndof
        m = float(getattr(self.spec, "ik_margin", 0.0))
        lo = np.asarray(self.spec.q_lo, dtype=float) + m
        hi = np.asarray(self.spec.q_hi, dtype=float) - m
        q_home_map = getattr(self.spec, "q_home_default", None) or {}
        q_pref = (
            np.clip(np.asarray(q_home_map[arm], dtype=float), lo, hi)
            if arm in q_home_map
            else 0.5 * (lo + hi)
        )

        best = (None, False, 1e9, 1e9)
        start0 = q_pref.copy() if q_seed is None else np.clip(np.asarray(q_seed, dtype=float).reshape(-1), lo, hi)
        cands = [start0]
        if seeds > 1:
            extra = [s for s in self.canonical_seeds(arm) if float(np.max(np.abs(s - start0))) > 1e-3]
            cands.extend(extra[: max(0, seeds - 1)])
            while len(cands) < seeds:
                cands.append(rng.uniform(lo, hi))

        I6, In = np.eye(6, dtype=float), np.eye(n, dtype=float)
        k_c = float(getattr(self.spec, "wrist_couple_k", 0.0) or 0.0)
        fw_c = float(getattr(self.spec, "wrist_couple_fw_rad", 0.0) or 0.0)
        lim_c = float(fw_c - np.radians(5.0)) if (wrist_project and k_c > 0.0 and fw_c > 0.0 and n >= 7) else None

        def _proj(qv):
            if lim_c is None or k_c * abs(float(qv[5])) + abs(float(qv[6])) <= lim_c:
                return qv
            return project_wrist_coupled(qv, lim_c, k=k_c, q_lo=lo, q_hi=hi)

        for q0 in cands:
            q_ns = _proj(q0)
            q = q_ns.copy()
            lam, prev = 0.02, None
            ep, er = np.zeros(3), np.zeros(3)
            for _ in range(iters):
                J_info, T = self.fk_all(arm, q)
                ep = T_target[:3, 3] - T[:3, 3]
                er = _rotvec(T_target[:3, :3] @ T[:3, :3].T)
                pe, re = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
                if pe < tol_p and re < tol_r:
                    return q, True, pe, re
                e = pe + 0.1 * re
                if prev is not None:
                    lam = max(1e-3, lam * 0.7) if e < prev else min(0.5, lam * 2.0)
                prev = e
                J = np.zeros((6, n), dtype=float)
                for i, (o, a) in enumerate(J_info):
                    J[:3, i] = np.cross(a, T[:3, 3] - o)
                    J[3:, i] = a
                J_pinv = J.T @ np.linalg.solve(J @ J.T + (lam ** 2) * I6, I6)
                dq = J_pinv @ np.r_[ep, er]
                if n > 6:
                    dq = dq + 0.02 * ((In - J_pinv @ J) @ (q_ns - q))
                q = _proj(np.clip(q + np.clip(dq, -0.25, 0.25), lo, hi))
            pe, re = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            if pe + 0.1 * re < best[2] + 0.1 * best[3]:
                best = (q, False, pe, re)
        return best

    def dls_ik(
        self,
        arm: str,
        pos,
        R,
        q0=None,
        *,
        iters: int = 200,
        tol_p: float = 5e-4,
        tol_r: float = 3e-3,
        seeds: int = 8,
        wrist_project: bool = True,
        rng=None,
    ) -> tuple[np.ndarray | None, float]:
        """Solve 7-DoF DLS IK for TCP pose `(pos3, R3x3)` -> `(q, err)`."""
        q, _ok, pe, re = self.ik(
            arm,
            self.tcp_to_vlink6(pos, R),
            q_seed=q0,
            iters=iters,
            tol_p=tol_p,
            tol_r=tol_r,
            seeds=seeds,
            rng=rng,
            wrist_project=wrist_project,
        )
        return q, float(pe + 0.1 * re)


def human_posture_penalty(chain: Chain, arm: str, q: np.ndarray) -> float:
    """Soft humanoid posture cost for side-mounted 7-DoF Marvin arms (lower = more natural)."""
    qq = np.asarray(q, dtype=float).reshape(-1)
    if qq.size < 7:
        return 0.0
    pen = 0.0
    if qq[1] > 0.0:
        pen += 3.0 + 6.0 * float(qq[1])
    if qq[3] > 0.0:
        pen += 3.0 + 6.0 * float(qq[3])
    pen += 2.5 * max(0.0, abs(float(qq[0])) - np.radians(115.0))
    pen += 2.0 * max(0.0, abs(float(qq[2])) - np.radians(115.0))
    pen += 0.5 * max(0.0, abs(float(qq[4])) - np.radians(125.0))
    pen += 0.8 * max(0.0, abs(float(qq[4])) - np.radians(145.0))
    js, _ = chain.fk_all(arm, qq)
    p_sh, p_el = js[0][0], js[3][0]
    pen += 15.0 * max(0.0, float(p_el[2]) - (float(p_sh[2]) - 0.08))
    pen += 2.5 * max(0.0, (float(p_sh[1]) - 0.12) - float(p_el[1]))
    pen += 3.0 * max(0.0, (float(p_el[0]) + 0.14) if arm == "left" else (0.14 - float(p_el[0])))
    return float(pen)


def human_branch_score(chain: Chain, arm: str, q: np.ndarray, seed: np.ndarray) -> float:
    q_arr = np.asarray(q, dtype=float).reshape(-1)
    s_arr = np.asarray(seed, dtype=float).reshape(-1)
    diff = q_arr - s_arr
    flip = 0.0
    if diff.size >= 7:
        flip += 0.60 * max(0.0, abs(float(diff[0])) - np.radians(90.0))
        flip += 0.50 * max(0.0, abs(float(diff[2])) - np.radians(90.0))
    return float(
        human_posture_penalty(chain, arm, q_arr)
        + 1.10 * float(np.max(np.abs(diff)))
        + 0.15 * float(np.linalg.norm(diff))
        + flip
    )


class DlsIK:
    """CPU 7-DoF IK solver sharing the `solve` / `solve_batch` / `solve_many` interface."""

    def __init__(self, spec: RobotSpec | None = None, n_random: int = 5, table_clear: float = 0.0):
        self.spec = spec or MARVIN_M6_CCS_40
        self.chain = Chain(self.spec)
        self.n_random = int(n_random)
        self.table_clear = float(table_clear)
        self.calls = 0
        self.rng = np.random.default_rng(0)

    def _ok(self, arm: str, q: np.ndarray) -> bool:
        m = float(getattr(self.chain.spec, "ik_margin", 0.0))
        return self.chain.in_limits(q, m - 1e-9) and self.chain.above_table(arm, q, self.table_clear)

    def _wrist_params(self):
        k = float(getattr(self.spec, "wrist_couple_k", 0.0) or 0.0)
        fw = float(getattr(self.spec, "wrist_couple_fw_rad", 0.0) or 0.0)
        return (0.0, 0.0, None) if (k <= 0.0 or fw <= 0.0) else (k, fw, float(fw - np.radians(5.0)))

    def _wrist_accept(self, q, k: float, fw: float) -> bool:
        return True if (k <= 0.0 or fw <= 0.0) else wrist_coupled_margin_rad(q, np.radians(4.5), k, fw) >= -1e-9

    def _on_wrist_face(self, q, k: float, lim) -> bool:
        return False if (lim is None or k <= 0.0) else wrist_coupled_val(q, k) >= float(lim) - 1e-4

    def _wrist_restart_seeds(self, seed, lo, hi) -> list[np.ndarray]:
        seed = np.asarray(seed, dtype=float).reshape(-1)
        if seed.size < 7:
            return []
        base = np.clip(seed, lo, hi)
        out = []
        for d in ((0, 0, 0, 0, 0), (0, 0, 0, 0, np.pi), (0, 0, 0, 0, -np.pi), (0.25, -0.2, 0.3, -0.15, 0), (-0.25, -0.2, -0.3, -0.15, 0)):
            q = base.copy()
            q[:5] += np.asarray(d, dtype=float)
            q[5] = q[6] = 0.0
            out.append(np.clip(q, lo, hi))
        return out

    def solve(self, arm: str, T_env, seed) -> np.ndarray | None:
        self.calls += 1
        seed = np.asarray(seed, dtype=float).reshape(-1)
        k, fw, lim = self._wrist_params()
        q, ok, _, _ = self.chain.ik(arm, T_env, seed, seeds=1)
        if ok and self._ok(arm, q) and self._wrist_accept(q, k, fw) and not self._on_wrist_face(q, k, lim) and human_posture_penalty(self.chain, arm, q) < 2.0:
            return q
        sols = [q] if (ok and self._ok(arm, q) and self._wrist_accept(q, k, fw)) else []
        m = float(getattr(self.chain.spec, "ik_margin", 0.0))
        lo, hi = np.asarray(self.chain.spec.q_lo, float) + m, np.asarray(self.chain.spec.q_hi, float) - m
        starts = list(self.chain.canonical_seeds(arm))
        if lim is not None:
            starts.extend(self._wrist_restart_seeds(seed, lo, hi))
        starts.extend(self.rng.uniform(lo, hi) for _ in range(self.n_random))
        n_good = 0
        for s0 in starts:
            q2, ok2, _, _ = self.chain.ik(arm, T_env, s0, seeds=1)
            if not (ok2 and self._ok(arm, q2) and self._wrist_accept(q2, k, fw)):
                continue
            sols.append(q2)
            if not self._on_wrist_face(q2, k, lim) and human_posture_penalty(self.chain, arm, q2) < 2.0:
                n_good += 1
                if n_good >= 3:
                    break
        if not sols:
            return None
        pool = [s for s in sols if not self._on_wrist_face(s, k, lim)] or sols
        return min(pool, key=lambda s: human_branch_score(self.chain, arm, s, seed))

    def solve_batch(self, arm: str, Ts_env, seed) -> list[np.ndarray | None]:
        Ts = np.asarray(Ts_env, dtype=float).reshape(-1, 4, 4)
        s = np.asarray(seed, dtype=float)
        return [self.solve(arm, T, s) for T in Ts] if s.ndim == 1 else [self.solve(arm, T, si) for T, si in zip(Ts, s)]

    solve_many = solve_batch


__all__ = [
    "Chain",
    "DlsIK",
    "human_branch_score",
    "human_posture_penalty",
    "human_posture_seeds",
    "rot_to_pitch_yaw_deg",
    "tool_R",
]
