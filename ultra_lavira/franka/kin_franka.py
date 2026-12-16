"""Franka Panda 7-DOF kinematics, CPU damped-least-squares IK, and safe homing planner.

Frames:
  - `panda_link0`: Franka Panda base frame.
  - `panda_link8`: Physical flange (0.107 m past joint 7).
  - Franka Hand: mounted at -45 deg about flange +z; approach = hand +z, fingers slide along hand +y.
  - Virtual link6: `vlink = link8 @ Rz(-45 deg) @ Ry(-90 deg) @ Rx(180 deg)` so `+x` is the approach axis
    and `+y` is the finger opening axis.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Ro

D2R = np.pi / 180.0
# franka_description panda_arm.urdf (xyz, rpy, axis) per revolute joint, panda_link0 -> panda_link7
PANDA_JOINTS = [
    ((0, 0, 0.333), (0, 0, 0), (0, 0, 1)),
    ((0, 0, 0), (-np.pi / 2, 0, 0), (0, 0, 1)),
    ((0, -0.316, 0), (np.pi / 2, 0, 0), (0, 0, 1)),
    ((0.0825, 0, 0), (np.pi / 2, 0, 0), (0, 0, 1)),
    ((-0.0825, 0.384, 0), (-np.pi / 2, 0, 0), (0, 0, 1)),
    ((0, 0, 0), (np.pi / 2, 0, 0), (0, 0, 1)),
    ((0.088, 0, 0), (np.pi / 2, 0, 0), (0, 0, 1)),
]
PANDA_Q_LO = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
PANDA_Q_HI = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
Q_READY = np.array([0.0, -np.pi / 4, 0.0, -3 * np.pi / 4, 0.0, np.pi / 2, np.pi / 4])
FLANGE_D = 0.107


def _T(xyz, R) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = xyz
    return T


def _Tz(d: float) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[2, 3] = d
    return T


def _Rz(a: float) -> np.ndarray:
    T = np.eye(4, dtype=float)
    c, s = np.cos(a), np.sin(a)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def _Ry(a: float) -> np.ndarray:
    T = np.eye(4, dtype=float)
    c, s = np.cos(a), np.sin(a)
    T[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
    return T


def _Rx(a: float) -> np.ndarray:
    T = np.eye(4, dtype=float)
    c, s = np.cos(a), np.sin(a)
    T[1:3, 1:3] = [[c, -s], [s, c]]
    return T


def _rotvec(R: np.ndarray) -> np.ndarray:
    """Matrix logarithm (rotation vector) without SciPy overhead for inner IK loops."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-6:
        return 0.5 * v
    if th > np.pi - 1e-4:
        ax = np.sqrt(np.clip((np.diag(R) + 1.0) / 2.0, 0.0, None))
        i = int(np.argmax(ax))
        ax[np.arange(3) != i] = (R[i] + R[:, i])[np.arange(3) != i] / (4.0 * ax[i])
        return th * ax / np.linalg.norm(ax)
    return th / (2.0 * np.sin(th)) * v


def _rodrigues(ax: np.ndarray, q: float) -> np.ndarray:
    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
    return np.eye(3) + np.sin(q) * K + (1.0 - np.cos(q)) * (K @ K)


# link7 -> link8 (flange) -> hand (-45 deg) -> virtual link6 (x = approach, y = finger axis).
# Final Rx(180) aligns the preferred radial grasp heading with Panda's natural J7 ~ +45 deg posture.
HAND_YAW = -np.pi / 4
LINK8_T_VLINK = _Rz(HAND_YAW) @ _Ry(-np.pi / 2) @ _Rx(np.pi)
VFLANGE = _Tz(FLANGE_D) @ LINK8_T_VLINK


def vlink_from_link8(T_link8: np.ndarray) -> np.ndarray:
    return T_link8 @ LINK8_T_VLINK


def link8_from_vlink(T_v: np.ndarray) -> np.ndarray:
    return T_v @ np.linalg.inv(LINK8_T_VLINK)


class Chain:
    """General serial revolute kinematic chain returning virtual-link6 poses."""

    def __init__(self, spec):
        self.spec = spec
        self.fixed = [_T(np.array(x, float), Ro.from_euler("xyz", r).as_matrix()) for x, r, _ in spec.joints]
        self.axes = [np.array(a, float) / np.linalg.norm(a) for _, _, a in spec.joints]
        self.F = np.asarray(spec.flange, float)

    def base_T(self, arm: str) -> np.ndarray:
        bT = getattr(self.spec, "base_T_world", None)
        if bT is not None:
            return np.asarray(bT[arm], float)
        return _T(self.spec.bases[arm], Ro.from_euler("z", self.spec.base_yaw).as_matrix())

    def fk_all(self, arm: str, q):
        T = self.base_T(arm)
        out = []
        for Tf, ax, qi in zip(self.fixed, self.axes, q):
            T = T @ Tf
            out.append((T[:3, 3].copy(), T[:3, :3] @ ax))
            T = T.copy()
            T[:3, :3] = T[:3, :3] @ _rodrigues(ax, qi)
        return out, T @ self.F

    def fk(self, arm: str, q) -> np.ndarray:
        return self.fk_all(arm, q)[1]

    def in_limits(self, q, margin: float = 0.0) -> bool:
        q = np.asarray(q, float)
        return bool(np.all(q >= self.spec.q_lo + margin) and np.all(q <= self.spec.q_hi - margin))

    def above_table(self, arm: str, q, clear: float = 0.0) -> bool:
        joints, T = self.fk_all(arm, q)
        zt = self.spec.table_z + clear
        tcp = T[:3, 3] + T[:3, 0] * self.spec.tcp_offset
        return bool(all(o[2] >= zt for o, _ in joints[1:]) and tcp[2] >= zt)


class Chain7(Chain):
    """7-DOF Franka Panda kinematic chain with null-space posture bias toward `q_rest`."""

    def __init__(self, spec, q_rest=None):
        super().__init__(spec)
        self.n = len(spec.joints)
        self.q_rest = np.asarray(Q_READY if q_rest is None else q_rest, float)

    def canonical_seeds(self) -> list[np.ndarray]:
        lo, hi = self.spec.q_lo + self.spec.ik_margin, self.spec.q_hi - self.spec.ik_margin
        out = [np.clip(self.q_rest, lo, hi)]
        for d in (
            (0.6, 0, 0, 0, 0, 0, 0),
            (-0.6, 0, 0, 0, 0, 0, 0),
            (0, 0.3, 0, 0.4, 0, -0.3, 0),
            (0, -0.3, 0, -0.4, 0, 0.3, 0),
            (0, 0, 0, 0, 0, 0, 1.2),
            (0, 0, 0, 0, 0, 0, -1.2),
        ):
            out.append(np.clip(self.q_rest + np.array(d), lo, hi))
        return out

    def jacobian(self, arm: str, q):
        J_info, T = self.fk_all(arm, q)
        J = np.zeros((6, self.n))
        for i, (o, a) in enumerate(J_info):
            J[:3, i] = np.cross(a, T[:3, 3] - o)
            J[3:, i] = a
        return J, T

    def ik(self, arm: str, T_target, q_seed=None, iters=300, tol_p=1e-3, tol_r=1e-2, seeds=6, rng=None, null_gain=0.05):
        """Damped least squares IK with joint-limit clipping and null-space posture pull."""
        rng = rng or np.random.default_rng(0)
        lo, hi = self.spec.q_lo + self.spec.ik_margin, self.spec.q_hi - self.spec.ik_margin
        best = (None, False, 1e9, 1e9)
        first = np.clip(self.q_rest if q_seed is None else np.asarray(q_seed, float), lo, hi)
        cands = [first] + [rng.uniform(lo, hi) for _ in range(seeds - 1)]
        for q in cands:
            q = q.copy()
            lam, prev = 0.02, None
            for _ in range(iters):
                J, T = self.jacobian(arm, q)
                ep = T_target[:3, 3] - T[:3, 3]
                er = _rotvec(T_target[:3, :3] @ T[:3, :3].T)
                if np.linalg.norm(ep) < tol_p and np.linalg.norm(er) < tol_r:
                    return q, True, float(np.linalg.norm(ep)), float(np.linalg.norm(er))
                e = np.linalg.norm(ep) + 0.1 * np.linalg.norm(er)
                if prev is not None:
                    lam = max(1e-3, lam * 0.7) if e < prev else min(0.5, lam * 2.0)
                prev = e
                JJt = J @ J.T + lam ** 2 * np.eye(6)
                Jp = J.T @ np.linalg.inv(JJt)
                dq = Jp @ np.r_[ep, er]
                dq += (np.eye(self.n) - Jp @ J) @ (null_gain * (self.q_rest - q))
                q = np.clip(q + np.clip(dq, -0.25, 0.25), lo, hi)
            pe, re = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            if pe + 0.1 * re < best[2] + 0.1 * best[3]:
                best = (q, False, pe, re)
        return best


class DlsIK7:
    """CPU damped-least-squares IK solver implementing `solve(arm, T_env, seed) -> q | None`."""

    def __init__(self, spec, n_random: int = 3, table_clear: float = 0.0):
        self.chain = Chain7(spec)
        self.n_random = n_random
        self.table_clear = table_clear
        self.calls = 0
        self.rng = np.random.default_rng(0)

    def _ok(self, arm: str, q) -> bool:
        return (
            self.chain.in_limits(q, self.chain.spec.ik_margin - 1e-9)
            and self.chain.above_table(arm, q, self.table_clear)
        )

    def solve(self, arm: str, T_env, seed):
        self.calls += 1
        seed = np.asarray(seed, float)
        if seed.shape != (self.chain.n,):
            seed = self.chain.q_rest
        q, ok, _, _ = self.chain.ik(arm, T_env, seed, seeds=1)
        if ok and self._ok(arm, q):
            return q
        sols = []
        m = self.chain.spec.ik_margin
        starts = self.chain.canonical_seeds() + [
            self.rng.uniform(self.chain.spec.q_lo + m, self.chain.spec.q_hi - m)
            for _ in range(self.n_random)
        ]
        for s0 in starts:
            q, ok, _, _ = self.chain.ik(arm, T_env, s0, seeds=1)
            if ok and self._ok(arm, q):
                sols.append(q)
                if len(sols) >= 2:
                    break
        if not sols:
            return None
        return min(sols, key=lambda s: float(np.max(np.abs(s - seed))))


class SafeHomePlanner:
    """Minimal safe lift & homing waypoint checker used by Web UI recovery."""

    LINK_CLEAR = 0.04
    TIP_CLEAR = 0.004

    def __init__(self, cell: dict, spec):
        from ultra_lavira.franka import robot_spec as RS
        self.cell = cell
        self.spec = spec
        self.chain = Chain7(spec)
        self.ik = DlsIK7(spec)
        self.Tb = RS.T_world_base(cell)
        self.Tb_inv = np.linalg.inv(self.Tb)
        self.table_z = float(RS.TABLE_Z)
        self.tip = float(spec.tcp_offset) + float(spec.fingertip_past_tcp)
        self.m = float(np.radians(5.0))

    def vlink_base(self, q) -> np.ndarray:
        return self.Tb_inv @ self.chain.fk("right", q)

    def tcp_base(self, q) -> np.ndarray:
        T = self.vlink_base(q)
        return T[:3, 3] + T[:3, 0] * self.spec.tcp_offset

    def tool_T(self, tcp, yaw: float) -> np.ndarray:
        xv = np.array([0.0, 0.0, -1.0])
        yv = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        T = np.eye(4)
        T[:3, :3] = np.c_[xv, yv, np.cross(xv, yv)]
        T[:3, 3] = np.asarray(tcp, float) - xv * self.spec.tcp_offset
        return T

    def solve(self, tcp, yaw: float, seed):
        sols = [
            q for q in (self.ik.solve("right", self.Tb @ self.tool_T(tcp, y), seed) for y in (yaw, yaw + np.pi))
            if q is not None
        ]
        return min(sols, key=lambda q: float(np.max(np.abs(q - seed)))) if sols else None

    def check_q(self, q, what: str):
        bad = []
        lo, hi = self.spec.q_lo + self.m - 1e-6, self.spec.q_hi - self.m + 1e-6
        if not (np.all(q >= lo) and np.all(q <= hi)):
            bad.append("joint limit (5 deg margin)")
        joints, Tw = self.chain.fk_all("right", q)
        if min(o[2] for o, _ in joints[1:]) < self.table_z + self.LINK_CLEAR:
            bad.append("link origin near table")
        tip = Tw[:3, 3] + Tw[:3, 0] * self.tip
        if tip[2] < self.table_z + self.TIP_CLEAR:
            bad.append(f"fingertips {1000.0 * (tip[2] - self.table_z):.1f} mm above table")
        if bad:
            raise RuntimeError(f"{what}: " + ", ".join(bad))

    def check_path(self, qs, q_from, what: str, n: int = 20):
        prev = np.asarray(q_from, float)
        for q in qs:
            for k in range(1, n + 1):
                self.check_q(prev + (q - prev) * k / n, what)
            prev = q


def panda_link8_fk_dh(q) -> np.ndarray:
    """Independent forward kinematics cross-check to `panda_link8` from Craig DH parameters."""
    a = [0, 0, 0, 0.0825, -0.0825, 0, 0.088, 0]
    d = [0.333, 0, 0.316, 0, 0.384, 0, 0, 0.107]
    al = [0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2, 0]
    th = list(q) + [0.0]
    T = np.eye(4)
    for i in range(8):
        ca, sa, ct, st = np.cos(al[i]), np.sin(al[i]), np.cos(th[i]), np.sin(th[i])
        T = T @ np.array([
            [ct, -st, 0, a[i]],
            [st * ca, ct * ca, -sa, -d[i] * sa],
            [st * sa, ct * sa, ca, d[i] * ca],
            [0, 0, 0, 1],
        ])
    return T
