"""End-effector frame and kinematic helpers in virtual-flange convention.

Conventions:
  - Virtual link6 origin sits at the flange (`panda_link8`);
  - `+x` is the approach (tool) axis;
  - `+y` is the finger opening axis;
  - TCP lies at `link6 + TCP_OFFSET * link6_x`.

`ultra_lavira.franka.env.install()` binds `fk`, `fk_all`, `ik`, `base_T`, and robot
constants to the calibrated 7-DOF Franka Panda `Chain7` instance.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as Ro

JOINTS: list = []
TCP_OFFSET: float = 0.1034
FINGER_X: float = 0.0584
BASES: dict[str, np.ndarray] = {
    "left": np.array([-3.0, -0.45, 0.766], dtype=float),
    "right": np.array([0.0, -0.65, 0.766], dtype=float),
}
BASE_YAW: float = float(np.pi / 2.0)


def _T(xyz, R) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = xyz
    return T


def base_T(arm: str) -> np.ndarray:
    return _T(BASES[arm], Ro.from_euler("z", BASE_YAW).as_matrix())


def fk(arm: str, q) -> np.ndarray:
    raise RuntimeError("Kinematics backend not initialized; call ultra_lavira.franka.env.install() first")


def fk_all(arm: str, q):
    raise RuntimeError("Kinematics backend not initialized; call ultra_lavira.franka.env.install() first")


def ik(arm: str, T_target, q_seed=None, **kw):
    raise RuntimeError("Kinematics backend not initialized; call ultra_lavira.franka.env.install() first")


def pose_to_T(p) -> np.ndarray:
    p = np.asarray(p, float)
    return _T(p[:3], Ro.from_quat([p[4], p[5], p[6], p[3]]).as_matrix())


def T_to_pose(T) -> np.ndarray:
    x, y, z, w = Ro.from_matrix(T[:3, :3]).as_quat()
    return np.r_[T[:3, 3], w, x, y, z]


def tool_R(pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Virtual link6 orientation pitched `pitch_deg` below horizontal (90 = top-down) along `yaw_deg`."""
    return (Ro.from_euler("z", yaw_deg, degrees=True) * Ro.from_euler("y", pitch_deg, degrees=True)).as_matrix()


def tcp_to_link6(tcp, R) -> np.ndarray:
    return np.asarray(tcp, float) - np.asarray(R, float)[:, 0] * TCP_OFFSET
