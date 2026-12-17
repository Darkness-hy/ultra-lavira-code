"""Kinematics + CPU IK for a RobotSpec (used for Piper; also runs the X5 spec for cross-checks against frozen kin.py).

Same interface as frozen kin.py (fk / fk_all / ik) plus DlsIK.solve(arm, T_env, seed), the CuroboIK.solve signature.
fk() returns the VIRTUAL link6 (real link6 @ spec.flange), so the frozen policy's "x = approach, y = fingers"
convention holds. Pure numpy (Rodrigues), no cuRobo / GPU: runs on the robot PC.
DlsIK checks joint limits and a table plane (joint origins + TCP above the table), NOT self-collision or arm-arm
collision; the real-env safety layer (safety.py) must check those before sending commands.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Ro


def _T(xyz, R):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = xyz
    return T


def _rotvec(R):
    """matrix log (rotation vector) without scipy (inner IK loop)"""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-6:
        return 0.5 * v
    if th > np.pi - 1e-4:   # near pi: axis from the symmetric part
        ax = np.sqrt(np.clip((np.diag(R) + 1) / 2, 0, None))
        i = int(np.argmax(ax))
        ax[np.arange(3) != i] = (R[i] + R[:, i])[np.arange(3) != i] / (4 * ax[i])
        return th * ax / np.linalg.norm(ax)
    return th / (2 * np.sin(th)) * v


def _rodrigues(ax, q):
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * (K @ K)


class Chain:
    def __init__(self, spec):
        self.spec = spec
        self.fixed = [_T(np.array(x, float), Ro.from_euler("xyz", r).as_matrix()) for x, r, _ in spec.joints]
        self.axes = [np.array(a, float) / np.linalg.norm(a) for _, _, a in spec.joints]
        self.F = np.asarray(spec.flange, float)

    def base_T(self, arm):
        bT = getattr(self.spec, "base_T_world", None)
        if bT is not None:
            return np.asarray(bT[arm], float)          # calibrated (calib/solve_world.py)
        return _T(self.spec.bases[arm], Ro.from_euler("z", self.spec.base_yaw).as_matrix())

    def fk_all(self, arm, q):
        """[(joint origin, joint axis) in env frame], virtual link6 4x4 (same as frozen kin.fk_all)"""
        T = self.base_T(arm)
        out = []
        for Tf, ax, qi in zip(self.fixed, self.axes, q):
            T = T @ Tf
            out.append((T[:3, 3].copy(), T[:3, :3] @ ax))
            T = T.copy()
            T[:3, :3] = T[:3, :3] @ _rodrigues(ax, qi)
        return out, T @ self.F

    def fk(self, arm, q):
        return self.fk_all(arm, q)[1]

    def canonical_seeds(self):
        """deterministic in-limit seeds: limit mid-point and elbow / wrist variations around it"""
        lo, hi = self.spec.q_lo, self.spec.q_hi
        mid = (lo + hi) / 2
        span = (hi - lo) / 2
        out = [mid]
        for d in ((0, .4, .4, 0, .5, 0), (0, -.4, -.4, 0, -.5, 0), (0, .4, -.4, 0, .5, 0), (0, -.4, .4, 0, -.5, 0)):
            out.append(np.clip(mid + np.array(d) * span, lo, hi))
        return out

    def in_limits(self, q, margin=0.0):
        return bool(np.all(q >= self.spec.q_lo + margin) and np.all(q <= self.spec.q_hi - margin))

    def above_table(self, arm, q, clear=0.0):
        joints, T = self.fk_all(arm, q)
        zt = self.spec.table_z + clear
        tcp = T[:3, 3] + T[:3, 0] * self.spec.tcp_offset
        return bool(all(o[2] >= zt for o, _ in joints[1:]) and tcp[2] >= zt)

    def ik(self, arm, T_target, q_seed=None, iters=200, tol_p=1e-3, tol_r=1e-2, seeds=6, rng=None):
        """damped least squares with joint-limit clipping; (q, ok, pos_err, rot_err) of the best attempt
        (frozen kin.ik semantics + limits). First attempt from q_seed, then random in-limit configurations."""
        rng = rng or np.random.default_rng(0)
        lo, hi = self.spec.q_lo + self.spec.ik_margin, self.spec.q_hi - self.spec.ik_margin
        best = (None, False, 1e9, 1e9)
        mid = np.clip(np.zeros(6), lo, hi)
        cands = [mid if q_seed is None else np.clip(np.asarray(q_seed, float), lo, hi)]
        cands += [rng.uniform(lo, hi) for _ in range(seeds - 1)]
        for q in cands:
            q = q.copy()
            lam, prev = 0.02, None
            for _ in range(iters):
                J_info, T = self.fk_all(arm, q)
                ep = T_target[:3, 3] - T[:3, 3]
                er = _rotvec(T_target[:3, :3] @ T[:3, :3].T)
                if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                    return q, True, float(np.linalg.norm(ep)), float(np.linalg.norm(er))
                e = np.linalg.norm(ep) + 0.1 * np.linalg.norm(er)
                if prev is not None:
                    lam = max(1e-3, lam * 0.7) if e < prev else min(0.5, lam * 2.0)
                prev = e
                J = np.zeros((6, 6))
                for i, (o, a) in enumerate(J_info):
                    J[:3, i] = np.cross(a, T[:3, 3] - o)
                    J[3:, i] = a
                dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), np.r_[ep, er])
                q = np.clip(q + np.clip(dq, -0.25, 0.25), lo, hi)
            pe, re = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            if pe + 0.1 * re < best[2] + 0.1 * best[3]:
                best = (q, False, pe, re)
        return best


class DlsIK:
    """drop-in for frozen curobo_ik.CuroboIK: solve(arm, T_env, seed) -> q closest to seed among successes, or None"""

    def __init__(self, spec, n_random=3, table_clear=0.0):
        self.chain = Chain(spec)
        self.n_random = n_random
        self.table_clear = table_clear
        self.calls = 0
        self.rng = np.random.default_rng(0)

    def _ok(self, arm, q):
        return self.chain.in_limits(q, self.chain.spec.ik_margin - 1e-9) and self.chain.above_table(arm, q, self.table_clear)

    def solve(self, arm, T_env, seed):
        self.calls += 1
        seed = np.asarray(seed, float)
        q, ok, _, _ = self.chain.ik(arm, T_env, seed, seeds=1)
        if ok and self._ok(arm, q):
            return q   # converged from the seed: the continuous branch (what cuRobo's closest-to-seed pick returns)
        sols = []
        starts = self.chain.canonical_seeds() + [self.rng.uniform(self.chain.spec.q_lo + self.chain.spec.ik_margin,
                                                                  self.chain.spec.q_hi - self.chain.spec.ik_margin)
                                                 for _ in range(self.n_random)]
        for s0 in starts:
            q, ok, _, _ = self.chain.ik(arm, T_env, s0, seeds=1)
            if ok and self._ok(arm, q):
                sols.append(q)
                if len(sols) >= 2:
                    break
        if not sols:
            return None
        return min(sols, key=lambda s: float(np.max(np.abs(s - seed))))
