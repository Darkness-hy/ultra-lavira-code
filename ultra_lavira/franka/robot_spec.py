"""Franka Panda + Franka Hand RobotSpec and calibrated tabletop cell loader.

Single-arm mapping:
  - The physical Franka Panda arm is mapped to the `"right"` arm slot.
  - `"left"` is a locked phantom arm placed 3 m away (never commanded).

World frame convention:
  - Tabletop sits at `TABLE_Z = 0.766` m.
  - `T_world_base = Trans(0.0, -0.65, 0.766 - table_z_in_base) @ Rz(+90 deg)` (base +x -> world +y).
  - Head camera extrinsic `T_base_cam` (OpenCV optical -> `panda_link0`) maps to world via
    `head_T_cam2world_cv = T_world_base @ T_base_cam`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import os

import numpy as np

from ultra_lavira.franka.kin_franka import (
    LINK8_T_VLINK,
    PANDA_JOINTS,
    PANDA_Q_HI,
    PANDA_Q_LO,
    Q_READY,
    VFLANGE,
    _Rz,
)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.realpath(os.path.join(HERE, "../.."))
TABLE_Z = 0.766
BASE_XY = np.array([0.0, -0.65])
PHANTOM_XY = np.array([-3.0, -0.45])


@dataclass
class RobotSpec:
    name: str
    joints: list
    q_lo: np.ndarray
    q_hi: np.ndarray
    flange: np.ndarray
    tcp_offset: float
    finger_x: float
    fingertip_past_tcp: float
    bases: dict
    base_yaw: float
    rest_q: dict
    max_dq: float = 0.12
    max_branch_jump: float = 1.2
    table_z: float = TABLE_Z
    max_body_grasp: float = 0.068
    close_n: int = 8
    open_n: int = 6
    grip_half_min: float = 0.0149
    grip_half_gain: float = 0.054
    grip_half_max_hw: float = 0.040
    lut_path: str = ""
    ik: str = "dls"
    ik_margin: float = np.radians(5)
    gripper: str = "franka_hand"
    wrist_cam_T_vlink6_cv: np.ndarray | None = None
    wrist_cam_T_vlink6_cv_arm: dict | None = None
    wrist_cam_model: str = ""
    holding: str = "gripper"
    base_T_world: dict | None = None
    pitch_relax: tuple | None = None
    notes: list = field(default_factory=list)

    @property
    def min_tcp_z(self) -> float:
        return self.table_z + self.fingertip_past_tcp + 0.002

    def wrist_cam(self, arm: str) -> np.ndarray | None:
        T = (self.wrist_cam_T_vlink6_cv_arm or {}).get(arm)
        return np.asarray(T, float) if T is not None else self.wrist_cam_T_vlink6_cv

    def grip_half_open(self, g: float) -> float:
        """Map normalized gripper command `g in [0, 1]` to physical half-opening (m)."""
        if g < 0.25:
            return 0.0
        return float(np.clip(self.grip_half_min + self.grip_half_gain * g, 0.0, self.grip_half_max_hw))


# Franka Hand (franka_description hand.urdf / libfranka default NE_T_EE):
# pad centre 0.1034 m past flange, finger joint origin 0.0584 m, stroke 0..0.08 m (0.04 m per finger).
HAND_TIP = 0.1034
FRANKA = RobotSpec(
    name="franka_panda",
    joints=PANDA_JOINTS,
    q_lo=PANDA_Q_LO.copy(),
    q_hi=PANDA_Q_HI.copy(),
    flange=VFLANGE,
    tcp_offset=HAND_TIP - 0.010,
    finger_x=0.0584,
    fingertip_past_tcp=0.010,
    bases={"left": np.r_[PHANTOM_XY, TABLE_Z], "right": np.r_[BASE_XY, TABLE_Z]},
    base_yaw=np.pi / 2,
    rest_q={"left": np.zeros(7), "right": np.zeros(7)},
    max_dq=0.12,
    table_z=TABLE_Z,
    max_body_grasp=0.068,
    grip_half_min=0.0149,
    grip_half_gain=0.054,
    grip_half_max_hw=0.040,
    lut_path=os.path.join(REPO, "data", "franka_ik_lut.npz"),
    ik="dls",
    ik_margin=np.radians(5),
    gripper="franka_hand",
    holding="gripper",
    pitch_relax=None,
    notes=[
        "Panda chain/limits: franka_description panda_arm URDF; Franka Hand -45 deg about flange",
        "single arm = 'right'; 'left' is a locked phantom 3 m away",
    ],
)


def load_cell(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resolve(path: str) -> str:
    p = os.path.expanduser(path)
    return p if os.path.isabs(p) else os.path.join(REPO, p)


def T_world_base(cell: dict) -> np.ndarray:
    zb = float(cell.get("table_z_in_base", 0.0))
    T = _Rz(np.pi / 2)
    T[:3, 3] = [BASE_XY[0], BASE_XY[1], TABLE_Z - zb]
    return T


def extrinsic_file(cell: dict) -> str:
    c = cell["cameras"]["cam_head"]
    p = resolve(c["extrinsic_path"])
    if os.path.exists(p):
        return p
    fb = c.get("extrinsic_fallback")
    if fb and os.path.exists(resolve(fb)):
        print(f"[franka] WARNING {p} not found -> using fallback {resolve(fb)}")
        return resolve(fb)
    raise FileNotFoundError(p)


def _validate_T(T: np.ndarray, label: str) -> np.ndarray:
    T = np.asarray(T, float)
    if T.shape != (4, 4) or not np.allclose(T[3], [0, 0, 0, 1]):
        raise ValueError(f"{label} is not a 4x4 homogeneous matrix: {T}")
    R = T[:3, :3]
    if abs(np.linalg.det(R) - 1.0) > 1e-3 or np.abs(R.T @ R - np.eye(3)).max() > 1e-3:
        raise ValueError(f"{label} rotation is not orthonormal")
    return T


def T_base_cam(cell: dict) -> np.ndarray:
    return _validate_T(np.loadtxt(extrinsic_file(cell)), "T_base_cam")


def wrist_T_vlink6_cam_cv(cell: dict, arm: str = "right") -> np.ndarray | None:
    """OpenCV optical wrist camera pose in virtual link6: `inv(LINK8_T_VLINK) @ T_flange_cam`."""
    c = (cell.get("cameras") or {}).get(f"cam_{arm}_wrist")
    if not c:
        return None
    if c.get("T_vlink6_cam_cv") is not None:
        return _validate_T(c["T_vlink6_cam_cv"], f"cam_{arm}_wrist T_vlink6_cam_cv")
    hp = c.get("handeye_path")
    fb = c.get("handeye_fallback")
    path = None
    if hp and os.path.exists(resolve(hp)):
        path = resolve(hp)
    elif fb and os.path.exists(resolve(fb)):
        if hp:
            print(f"[franka] WARNING {resolve(hp)} not found -> using fallback {resolve(fb)}")
        path = resolve(fb)
    if path is None:
        return None
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        serial = str(c.get("serial") or "")
        entry = (data.get("calibrations") or {}).get(serial)
        if entry is None:
            raise KeyError(f"wrist calibration for serial {serial!r} not found in {path}")
        T_F_cam = _validate_T(entry["matrix"], f"wrist {serial} T_F_camera")
    else:
        T_F_cam = _validate_T(np.loadtxt(path), f"wrist {path}")
    return np.linalg.inv(LINK8_T_VLINK) @ T_F_cam


def spec_from_cell(cell: dict, spec: RobotSpec = FRANKA) -> RobotSpec:
    Tb = T_world_base(cell)
    Tl = Tb.copy()
    Tl[:2, 3] = PHANTOM_XY
    kw = dict(
        base_T_world={"left": Tl, "right": Tb},
        bases={"left": Tl[:3, 3].copy(), "right": Tb[:3, 3].copy()},
    )
    Tw = wrist_T_vlink6_cam_cv(cell, "right")
    if Tw is not None:
        kw["wrist_cam_T_vlink6_cv"] = Tw
        kw["wrist_cam_T_vlink6_cv_arm"] = {"right": Tw}
    for k in ("tcp_offset", "fingertip_past_tcp", "max_body_grasp"):
        if cell.get(k) is not None:
            kw[k] = float(cell[k])
    return replace(spec, name=spec.name + "+cell", **kw)


def env_cell_dict(cell: dict) -> dict:
    """Build environment camera extrinsic dictionary (`head_T_cam2world_cv`, `wrist_T_vlink6_cam_cv`, `table_z`)."""
    out = dict(cell)
    out["head_T_cam2world_cv"] = (T_world_base(cell) @ T_base_cam(cell)).tolist()
    Tw = wrist_T_vlink6_cam_cv(cell, "right")
    out["wrist_T_vlink6_cam_cv"] = {"left": None, "right": None if Tw is None else Tw.tolist()}
    out["table_z"] = TABLE_Z
    return out


def world_to_base(cell: dict, p_world) -> np.ndarray:
    Tb = T_world_base(cell)
    return (np.linalg.inv(Tb) @ np.r_[np.asarray(p_world, float)[:3], 1.0])[:3]


def base_to_world(cell: dict, p_base) -> np.ndarray:
    return (T_world_base(cell) @ np.r_[np.asarray(p_base, float)[:3], 1.0])[:3]


def q_ready() -> np.ndarray:
    return Q_READY.copy()
