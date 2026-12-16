"""Robot Action (RA): Blindfolded Geometric Code Policy reading only the 3D Geometry Contract and RobotSpec.

Conventions:
  - TCP = virtual link6 + TCP_OFFSET * link6_x (approach axis)
  - Fingers open along virtual link6_y; gripper command 1.0 = open, 0.0 = closed
  - Every motion primitive is a Python generator yielding once per policy action tick
"""
from __future__ import annotations

import os

import numpy as np
from scipy.spatial.transform import Rotation as Ro, Slerp

from ultra_lavira.core import kin

STEP_P = 0.03            # m per action (TCP)
STEP_R = np.radians(8)   # rad per action
TOL_P, TOL_R = 0.006, np.radians(3)
STALL_ERR = 0.012
STALL_N = 4
TABLE_Z = 0.766
MIN_TCP_Z = TABLE_Z + 0.028
CLOSE_N, OPEN_N = 8, 6
MAX_BODY_GRASP = 0.068
RIM_DEPTH = 0.02
LUT_PATH = os.path.realpath(os.path.join(os.path.dirname(__file__), "../../data/franka_ik_lut.npz"))


class Stall(Exception):
    pass


_IK = None


def get_ik():
    """Return the active IK solver (set by `ultra_lavira.franka.env.install()`; defaults to CPU DlsIK7)."""
    global _IK
    if _IK is None:
        from ultra_lavira.franka.kin_franka import DlsIK7
        from ultra_lavira.franka.robot_spec import FRANKA
        _IK = DlsIK7(FRANKA)
    return _IK


class Lut:
    def __init__(self, path=LUT_PATH):
        d = np.load(path)
        self.ok, self.xs, self.ys, self.zs, self.pitch, self.off = (
            d["ok"], d["xs"], d["ys"], d["zs"], d["pitch"], d["off"]
        )

    def _idx(self, grid, v):
        return int(np.argmin(np.abs(grid - v)))

    def feasible(self, arm, tcp, pitch, off) -> bool:
        a = 0 if arm == "left" else 1
        x, y, z = tcp
        if not (self.xs[0] - 0.03 <= x <= self.xs[-1] + 0.03 and self.ys[0] - 0.03 <= y <= self.ys[-1] + 0.03):
            return False
        i, j, k = self._idx(self.xs, x), self._idx(self.ys, y), self._idx(self.zs, z)
        m = self._idx(self.pitch, pitch)
        n = int(np.argmin(np.abs(((self.off - off + 180) % 360) - 180)))
        ii = [i] + ([i + (1 if x > self.xs[i] else -1)] if 0 < i < len(self.xs) - 1 else [])
        jj = [j] + ([j + (1 if y > self.ys[j] else -1)] if 0 < j < len(self.ys) - 1 else [])
        return bool(all(self.ok[a, p, q, k, m, n] for p in ii for q in jj))

    def score(self, arm, tcp) -> float:
        a = 0 if arm == "left" else 1
        i, j, k = self._idx(self.xs, tcp[0]), self._idx(self.ys, tcp[1]), self._idx(self.zs, tcp[2])
        return float(self.ok[a, i, j, k].mean())


def radial_deg(arm, xy) -> float:
    b = kin.BASES[arm]
    return float(np.degrees(np.arctan2(xy[1] - b[1], xy[0] - b[0])))


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def finger_axis(R) -> np.ndarray:
    return R[:, 1]


class ArmCtl:
    """Single-arm joint-space & Cartesian motion controller with continuous IK seeding."""

    MAX_DQ = 0.12
    CARRY_SCALE = 0.5
    MAX_BRANCH_JUMP = 1.2
    REST_Q = {"left": np.zeros(7), "right": np.zeros(7)}

    def __init__(self, arm: str, lut: Lut):
        self.arm = arm
        self.lut = lut
        self.q_cmd = None
        self.q_home = None
        self.grip = 1.0
        self.obs = None
        self.track_bad = 0
        self.events = []
        self.trace = []
        self.carrying = False
        self.carry_scale = None

    def update(self, obs):
        self.obs = obs
        q = self.q()
        if self.q_cmd is None:
            self.q_cmd = q.copy()
            self.q_home = q.copy()
        err = float(np.max(np.abs(q - self.q_cmd)))
        self.track_bad = self.track_bad + 1 if err > max(0.08, 2.0 * self.MAX_DQ) else 0
        self.n_act = getattr(self, "n_act", 0) + 1

    def q(self) -> np.ndarray:
        return np.asarray(self.obs["state"][f"{self.arm}_arm_joint_state"], float)

    @property
    def cmd(self) -> np.ndarray:
        return kin.fk(self.arm, self.q_cmd)

    def T(self) -> np.ndarray:
        return kin.pose_to_T(self.obs["state"][f"{self.arm}_ee_pose"])

    def tcp(self) -> np.ndarray:
        T = self.T()
        return T[:3, 3] + T[:3, 0] * kin.TCP_OFFSET

    def action(self) -> dict:
        return {
            f"{self.arm}_arm_joint_state": self.q_cmd.astype(np.float32),
            f"{self.arm}_ee_joint_state": np.array([self.grip], np.float32),
        }

    def solve(self, T_goal, seed):
        q = get_ik().solve(self.arm, T_goal, np.asarray(seed, float))
        if q is not None and np.max(np.abs(q - seed)) < self.MAX_BRANCH_JUMP:
            return q
        return None

    def _drive_q(self, q_goal, name):
        while True:
            d = q_goal - self.q_cmd
            if np.max(np.abs(d)) < 1e-6:
                return
            lim = self.MAX_DQ * ((self.carry_scale or self.CARRY_SCALE) if self.carrying else 1.0)
            self.q_cmd = self.q_cmd + np.clip(d, -lim, lim)
            yield
            if self.track_bad >= STALL_N:
                self.events.append(f"stall:{name}")
                raise Stall(name)

    def solve_any(self, T_goal):
        return get_ik().solve(self.arm, T_goal, self.q_cmd)

    def _joint_path_ok(self, q0, q1, z_floor):
        for f in np.linspace(0, 1, 9)[1:-1]:
            T = kin.fk(self.arm, q0 * (1 - f) + q1 * f)
            if (T[:3, 3] + T[:3, 0] * kin.TCP_OFFSET)[2] < z_floor:
                return False
        return True

    def goto_T(self, T_goal, tol_p=TOL_P, max_extra=10, name="move", mode="line", partial=False):
        start = self.cmd
        qs = []
        if mode in ("line", "line_or_joint"):
            dp = np.linalg.norm(T_goal[:3, 3] - start[:3, 3])
            dr = np.linalg.norm(Ro.from_matrix(T_goal[:3, :3] @ start[:3, :3].T).as_rotvec())
            sc = (self.carry_scale or self.CARRY_SCALE) if self.carrying else 1.33
            n = max(1, int(np.ceil(dp / (STEP_P * sc))), int(np.ceil(dr / (STEP_R * sc))))
            sl = Slerp([0, 1], Ro.from_matrix([start[:3, :3], T_goal[:3, :3]]))
            seed = self.q_cmd.copy()
            for i in range(1, n + 1):
                f = i / n
                q = self.solve(kin._T(start[:3, 3] * (1 - f) + T_goal[:3, 3] * f, sl(f).as_matrix()), seed)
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
                    raise Stall(f"ik:{name}")
                qs.append(q)
                seed = q
        if qs is None or mode == "joint":
            q1 = self.solve_any(T_goal)
            if q1 is None:
                self.events.append(f"ik_fail:{name}:joint")
                raise Stall(f"ik:{name}")
            z_floor = min(
                (start[:3, 3] + start[:3, 0] * kin.TCP_OFFSET)[2],
                (T_goal[:3, 3] + T_goal[:3, 0] * kin.TCP_OFFSET)[2],
            ) - 0.03
            if not self._joint_path_ok(self.q_cmd, q1, z_floor):
                self.events.append(f"dip:{name}")
            qs = [q1]
        q_before = self.q_cmd.copy()
        for q in qs:
            yield from self._drive_q(q, name)
        self._trace(name, T_goal, float(np.max(np.abs(self.q_cmd - q_before))))
        for _ in range(max_extra):
            if np.linalg.norm(self.T()[:3, 3] - T_goal[:3, 3]) < tol_p:
                return
            yield
        if np.linalg.norm(self.T()[:3, 3] - T_goal[:3, 3]) > 3 * tol_p:
            self.events.append(f"track:{name}:{np.linalg.norm(self.T()[:3, 3] - T_goal[:3, 3]):.3f}")
            raise Stall(name)

    def _trace(self, name, T_goal, dq):
        tcp = lambda T: np.round(T[:3, 3] + T[:3, 0] * kin.TCP_OFFSET, 3).tolist()  # noqa: E731
        self.trace.append([name, tcp(T_goal), tcp(self.cmd), tcp(self.T()), round(dq, 2), getattr(self, "n_act", 0)])

    def goto_tcp(self, tcp, R, **kw):
        tcp = np.asarray(tcp, float).copy()
        tcp[2] = max(tcp[2], MIN_TCP_Z)
        return self.goto_T(kin._T(kin.tcp_to_link6(tcp, R), R), **kw)

    def set_grip(self, g, n):
        self.grip = float(g)
        self.carrying = self.grip <= 0.01
        if not self.carrying:
            self.carry_scale = None
        for _ in range(n):
            yield

    def go_home(self):
        up = self.cmd.copy()
        up[2, 3] = max(up[2, 3], kin.fk(self.arm, self.q_home)[2, 3] + 0.05)
        try:
            yield from self.goto_T(up, name="home_rise", max_extra=0, partial=True)
        except Stall:
            pass
        try:
            yield from self._drive_q(self.q_home, "home")
        except Stall:
            pass
        for _ in range(4):
            yield

    def go_rest(self):
        if self.q_home is not None and self.q_cmd is not None:
            rest = self.q_home + self.REST_Q[self.arm]
            if np.max(np.abs(np.asarray(self.q_cmd, float) - rest)) < np.radians(1.0):
                yield
                return
            T, Th = kin.fk(self.arm, self.q_cmd), kin.fk(self.arm, self.q_home)
            if T[2, 3] >= Th[2, 3] + 0.03:
                try:
                    yield from self._drive_q(rest, "rest")
                except Stall:
                    pass
                return
        up = self.cmd.copy()
        up[2, 3] = max(up[2, 3], kin.fk(self.arm, self.q_home)[2, 3] + 0.05)
        try:
            yield from self.goto_T(up, name="rest_rise", max_extra=0, partial=True)
        except Stall:
            pass
        try:
            yield from self._drive_q(self.q_home + self.REST_Q[self.arm], "rest")
        except Stall:
            pass
        for _ in range(2):
            yield
        err = float(np.max(np.abs(self.q() - self.q_cmd)))
        if err > 0.03:
            self.events.append(f"rest_q_err:{err:.3f}")
            self.q_cmd = self.q().copy()
            self.track_bad = 0

    def hold(self):
        while True:
            yield

    def reach(self, tcp, R) -> bool:
        key = (self.arm, *np.round(tcp, 3), *np.round(R.ravel(), 3))
        cache = self.__dict__.setdefault("_reach_cache", {})
        if key not in cache:
            T = kin._T(kin.tcp_to_link6(np.asarray(tcp, float), R), R)
            seed = self.q_home if self.q_home is not None else np.zeros(7)
            cache[key] = get_ik().solve(self.arm, T, seed) is not None
        return cache[key]

    def grasp_R(self, tcp, finger_dir_deg=None, pitches=(90, 75, 60, 45), up=0.08, square=False):
        rad = radial_deg(self.arm, tcp)
        for p in pitches:
            if finger_dir_deg is not None:
                heads = [finger_dir_deg - 90, finger_dir_deg + 90] + (
                    [finger_dir_deg, finger_dir_deg + 180] if square else []
                )
                if p < 89:
                    heads = heads + [rad, rad + 45, rad - 45, rad + 90]
            else:
                heads = [rad, rad + 45, rad - 45, rad + 90]
            n_al = len(heads) if finger_dir_deg is None else (4 if square else 2)
            heads = sorted(
                heads[:n_al],
                key=lambda h: (not self.lut.feasible(self.arm, tcp, p, wrap180(h - rad)), abs(wrap180(h - rad))),
            ) + heads[n_al:]
            for h in heads:
                R = kin.tool_R(p, h)
                if self.reach(tcp, R) and self.reach(np.r_[tcp[:2], tcp[2] + up], R):
                    return R, p, h
        return None

    def holding(self) -> float:
        cam = self.obs["vision"].get(f"cam_{self.arm}_wrist")
        if cam is None or "depth" not in cam:
            return float("nan")
        d = np.asarray(cam["depth"], float)
        h, w = d.shape
        roi = d[int(0.62 * h):, int(0.30 * w):int(0.70 * w)]
        roi = roi[np.isfinite(roi)]
        if roi.size:
            self.events.append("hold_feat:" + ",".join(f"{v:.3f}" for v in (
                np.mean(roi < 0.06), np.mean(roi < 0.09), np.mean(roi < 0.12), float(np.median(roi)))))
        return float(np.median(roi) < 0.15) if roi.size else float("nan")


def open_frac(half_max: float) -> float:
    need = 1.42 * half_max + 0.02
    return float(np.clip((need - 0.0249 + 0.01) / 0.054, 0.5, 1.0))


def plan_grasp(ctl: ArmCtl, obj: dict, pitches=(90, 75, 60, 45)):
    c = np.asarray(obj["center"], float)
    half = np.asarray(obj["half"], float)
    top = float(obj["top_z"])
    yaw = float(obj.get("yaw_deg", 0.0))
    if 2 * min(half[0], half[1]) <= MAX_BODY_GRASP:
        depth = 0.055 if 2 * half[2] > 0.12 else 0.25 * 2 * half[2]
        tcp = np.r_[c[:2], max(top - depth, MIN_TCP_Z)]
        g = ctl.grasp_R(
            tcp,
            finger_dir_deg=yaw if half[0] <= half[1] else yaw + 90,
            pitches=pitches,
            square=abs(half[0] - half[1]) < 0.004,
        )
        mode = "body"
    elif obj.get("hollow"):
        b = kin.BASES[ctl.arm][:2]
        d = (b - c[:2]) / max(1e-6, np.linalg.norm(b - c[:2]))
        tcp = np.r_[c[:2] + d * (max(half[0], half[1]) - 0.006), max(top - RIM_DEPTH, MIN_TCP_Z)]
        g = ctl.grasp_R(
            tcp,
            finger_dir_deg=float(np.degrees(np.arctan2(d[1], d[0]))),
            pitches=tuple(p for p in pitches if p >= 60) or (60,),
        )
        mode = "rim"
    else:
        return None
    if g is None:
        return None
    R, pitch, _head = g
    if pitch < 89:
        tcp = np.r_[tcp[:2], max(tcp[2], MIN_TCP_Z + 0.012)]
    return {
        "tcp": tcp,
        "R": R,
        "pitch": pitch,
        "mode": mode,
        "hold_dxy": tcp[:2] - c[:2],
        "hold_dz": tcp[2] - (top - 2 * half[2]),
        "open": 1.0,
    }


def Rz(deg):
    return Ro.from_euler("z", deg, degrees=True).as_matrix()


def place_plan(ctl: ArmCtl, gp: dict, xy, support_top_z, carry_z, clearance=0.006, dpsi_target=None, dpsi_tol=None):
    if dpsi_target is None:
        cands = (0, 30, -30, 60, -60, 90, -90, 135, -135, 180)
    else:
        tol = 10 if dpsi_tol is None else dpsi_tol
        cands = [dpsi_target + d for d in (0, tol / 2, -tol / 2, tol, -tol)]
    for dpsi in cands:
        R = Rz(dpsi) @ gp["R"]
        dxy = Rz(dpsi)[:2, :2] @ np.asarray(gp["hold_dxy"], float)
        tcp = np.r_[np.asarray(xy, float) + dxy, support_top_z + gp["hold_dz"] + clearance]
        if ctl.reach(tcp, R) and ctl.reach(np.r_[tcp[:2], carry_z], R):
            return R, dxy, dpsi
    return None


def place_feasible(ctl: ArmCtl, gp: dict, xy, support_top_z, carry_z=None, dpsi_target=None, clearance=0.006) -> bool:
    cz = carry_z if carry_z is not None else support_top_z + gp["hold_dz"] + 0.06
    return place_plan(ctl, gp, xy, support_top_z, cz, clearance, dpsi_target=dpsi_target) is not None


def pick(ctl: ArmCtl, obj: dict, carry_z=None, lift=0.10, gp=None, safe_z=None):
    gp = gp or plan_grasp(ctl, obj)
    if gp is None:
        raise Stall("no_feasible_grasp")
    top = float(obj["top_z"])
    tcp, R, pitch = gp["tcp"], gp["R"], gp["pitch"]
    gz = tcp[2]
    above = np.r_[tcp[:2], max(top + 0.08, gz + 0.08)]
    if pitch < 89:
        above = tcp - R[:, 0] * 0.08
    yield from ctl.set_grip(gp.get("open", 1.0), 2)
    high = np.r_[above[:2], max(above[2], float(safe_z) if safe_z else 0.0, ctl.tcp()[2])]
    if np.linalg.norm(high - above) > 0.01:
        try:
            yield from ctl.goto_tcp(high, R, name="pre_high", mode="line_or_joint")
        except Stall:
            ctl.track_bad = 0
    yield from ctl.goto_tcp(above, R, name="pre_grasp", mode="line_or_joint")
    yield from ctl.goto_tcp(tcp, R, name="descend", mode="line_or_joint")
    yield from ctl.set_grip(0.0, CLOSE_N)
    ctl.carry_scale = 0.5 if gp["mode"] == "rim" else 0.6
    up = np.r_[tcp[:2], (carry_z if carry_z is not None else top + lift)]
    yield from ctl.goto_tcp(up, R, name="lift", partial=True)
    return dict(gp, holding=ctl.holding())


def place(ctl: ArmCtl, gp: dict, xy, support_top_z, clearance=0.006, carry_z=None, dpsi_target=None, drop_ok=False):
    tz = support_top_z + gp["hold_dz"] + clearance
    cz = max(carry_z or 0.0, tz + 0.05)
    pp = place_plan(ctl, gp, xy, support_top_z, cz, clearance, dpsi_target=dpsi_target)
    if pp is None:
        raise Stall("no_feasible_place")
    R, dxy, _dpsi = pp
    xy = np.asarray(xy, float) + dxy
    cur = ctl.cmd
    lift_tcp = cur[:3, 3] + cur[:3, 0] * kin.TCP_OFFSET
    if lift_tcp[2] < cz - 1e-3:
        yield from ctl.goto_tcp(np.r_[lift_tcp[:2], cz], gp["R"], name="raise", partial=True)
    yield from ctl.goto_tcp(np.r_[xy, cz], R, name="transit", mode="line_or_joint")
    if drop_ok and cz - tz <= 0.08:
        yield from ctl.set_grip(gp.get("open", 1.0), OPEN_N)
        return
    try:
        yield from ctl.goto_tcp(np.r_[xy, tz], R, name="lower", mode="line_or_joint")
    except Stall:
        if not drop_ok:
            raise
        ctl.events.append("lower_blocked_drop")
        ctl.q_cmd = ctl.q().copy()
        ctl.track_bad = 0
    yield from ctl.set_grip(1.0, OPEN_N)
    yield from ctl.goto_tcp(np.r_[xy, cz], R, name="retreat", partial=True)
