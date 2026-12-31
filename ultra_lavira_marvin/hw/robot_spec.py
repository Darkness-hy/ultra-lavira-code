"""Self-contained robot specification for Tianji Marvin Pro (M6-CCS-696 V4.0) + Omni-Gripper DM.

Kinematics and geometry conventions:
  * 7-DoF serial chain and joint limits derived from the official M6-CCS-40 kinematic model.
  * Virtual flange (`vlink6`): +x = approach toward fingertips, +y = finger opening axis,
    +z = wrist camera mounting side.
  * Differential wrist coupling (J6/J7 bevel diamond):
      1.025 * |J6| + |J7| <= 110.5 deg (hardware) / 109.0 deg (firmware clamp).
  * Z-up single-arm mount frames (`arm_mount_T_env`) keep table and torso cuboids axis-aligned
    in CuRobo planning frames.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation as Ro

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
_REPO_ROOT = os.path.abspath(os.path.join(_PKG_ROOT, ".."))


def resolve_asset_path(filename: str) -> str:
    """Resolve a robot model asset dynamically relative to `ultra_lavira_marvin/assets/`."""
    candidates = (
        os.path.join(_PKG_ROOT, "assets", "marvin_m6", filename),
        os.path.join(_PKG_ROOT, "assets", filename),
        os.path.join(_REPO_ROOT, "assets", "marvin_m6", filename),
        os.path.join(_REPO_ROOT, "assets", filename),
    )
    for path in candidates:
        if os.path.isfile(path):
            return path
    return candidates[0]


def _T_rpy(xyz, rpy) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = Ro.from_euler("xyz", rpy).as_matrix()
    T[:3, 3] = np.asarray(xyz, dtype=float)
    return T


def _T_mat(xyz, R) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.asarray(R, dtype=float)
    T[:3, 3] = np.asarray(xyz, dtype=float)
    return T


# ---------------------------------------------------------------------------- 7-DoF Kinematics
# Joint1 -> Link7 fixed offsets and revolute axes (each axis = local +Z).
MARVIN_JOINTS = [
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0, 0, 1)),
    ((0.0, 0.0, 0.0), (np.pi / 2, 0.0, 0.0), (0, 0, 1)),
    ((0.0, 0.287, 0.0), (-np.pi / 2, 0.0, 0.0), (0, 0, 1)),
    ((0.018, 0.0, 0.0), (-np.pi / 2, 0.0, np.pi), (0, 0, 1)),
    ((0.018, -0.314, 0.0), (-np.pi / 2, 0.0, np.pi), (0, 0, 1)),
    ((0.0, 0.0, 0.0), (np.pi / 2, -np.pi / 2, 0.0), (0, 0, 1)),
    ((0.0, 0.0, 0.0), (np.pi / 2, -np.pi / 2, 0.0), (0, 0, 1)),
]

MARVIN_Q_LO = np.radians([-170.0, -120.0, -170.0, -145.0, -170.0, -60.0, -90.0])
MARVIN_Q_HI = np.radians([170.0, 120.0, 170.0, 60.0, 170.0, 60.0, 90.0])
MARVIN_IK_MARGIN = float(np.radians(5.0))

# Differential bevel wrist constraint on J6 (index 5) and J7 (index 6):
#   1.025 * |J6| + |J7| <= 110.5 deg (hardware), 109.0 deg (firmware soft clamp).
MARVIN_WRIST_COUPLE_K = 1.025
MARVIN_WRIST_COUPLE_HARD_DEG = 110.5
MARVIN_WRIST_COUPLE_FW_DEG = 109.0

# Flange transform: Link7 -> TCP_Link -> vlink6 (+x approach, +y finger opening, +z camera side).
T_J7_TO_TCP = _T_rpy((0.0, -0.095, 0.0), (np.pi / 2, -np.pi / 2, 0.0))
T_TCP_TO_VLINK6 = _T_mat((0.0, 0.0, 0.0), [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])
MARVIN_FLANGE = T_J7_TO_TCP @ T_TCP_TO_VLINK6
LIBKINE_BASE_Z_OFFSET = 0.1745

# ---------------------------------------------------------------------------- Omni-Gripper DM & D405GA
OMNI_DM_TCP_OFFSET = 0.154          # TCP along virtual +x (between finger pads)
OMNI_DM_FINGERTIP_PAST_TCP = 0.015  # fingertip past TCP -> tip at 0.169 m
OMNI_DM_TIP = OMNI_DM_TCP_OFFSET + OMNI_DM_FINGERTIP_PAST_TCP
OMNI_DM_FINGER_X = 0.074            # finger blades begin at x = 0.074 m in vlink6
OMNI_DM_MAX_WIDTH = 0.072           # 72 mm physical inner tip-to-tip opening at rail stop

_URDF_WRIST_XYZ_TCP = np.array([0.06, 0.0, 0.057822, 1.0], dtype=float)
OMNI_DM_D405GA_XYZ_VLINK6 = tuple(
    float(v) for v in (np.linalg.inv(T_TCP_TO_VLINK6) @ _URDF_WRIST_XYZ_TCP)[:3]
)


def omni_dm_d405ga_T_vlink6_cv(
    x: float = OMNI_DM_D405GA_XYZ_VLINK6[0],
    y: float = OMNI_DM_D405GA_XYZ_VLINK6[1],
    z: float = OMNI_DM_D405GA_XYZ_VLINK6[2],
    pitch_deg: float = 0.0,
) -> np.ndarray:
    """D405GA wrist camera optical frame (OpenCV: +z forward along +x_v approach,
    +y image down = -z_v, +x image right = -y_v) in virtual link6 coordinates.
    """
    T = np.eye(4, dtype=float)
    R = np.column_stack([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    if float(pitch_deg) != 0.0:
        R = R @ Ro.from_euler("x", np.radians(float(pitch_deg))).as_matrix()
    T[:3, :3] = R
    T[:3, 3] = [float(x), float(y), float(z)]
    return T


# ---------------------------------------------------------------------------- Pedestal & Shoulder Poses
MARVIN_TABLE_Z = 0.766
T_ENV_PEDESTAL = _T_rpy((0.0, -0.62, 0.0), (0.0, 0.0, np.pi))
T_PEDESTAL_J1_L = _T_rpy((+0.2005, 0.0, 1.121), (-np.pi / 2, 0.0, -np.pi / 2))
T_PEDESTAL_J1_R = _T_rpy((-0.2005, 0.0, 1.121), (+np.pi / 2, 0.0, -np.pi / 2))

MARVIN_BASE_T_WORLD = {
    "left": T_ENV_PEDESTAL @ T_PEDESTAL_J1_L,
    "right": T_ENV_PEDESTAL @ T_PEDESTAL_J1_R,
}
MOUNT_TO_J1_T = {
    a: _T_mat((0.0, 0.0, 0.0), MARVIN_BASE_T_WORLD[a][:3, :3])
    for a in ("left", "right")
}
MARVIN_ARM_MOUNT_T_ENV = {
    "left": _T_mat((-0.2005, -0.62, 1.121), np.eye(3)),
    "right": _T_mat((+0.2005, -0.62, 1.121), np.eye(3)),
}
MARVIN_BASES = {
    "left": np.array([-0.2005, -0.62, 1.121], dtype=float),
    "right": np.array([+0.2005, -0.62, 1.121], dtype=float),
}

# Verified tabletop-focused humanoid ready posture (clear of head camera FOV, elbows below shoulders).
FIXED_HOME_DEG = {
    "left": [120.0, -15.0, -115.0, -68.0, -45.0, 0.0, -75.0],
    "right": [-120.0, -15.0, 115.0, -68.0, 45.0, 0.0, 75.0],
}
MARVIN_Q_HOME_DEFAULT = {
    a: np.radians(FIXED_HOME_DEG[a]).astype(float)
    for a in ("left", "right")
}
MARVIN_REST_Q = {
    "left": np.zeros(7, dtype=float),
    "right": np.zeros(7, dtype=float),
}
MARVIN_CUROBO_YML_ARM = {
    "left": resolve_asset_path("marvin_left_curobo.yml"),
    "right": resolve_asset_path("marvin_right_curobo.yml"),
}


# ---------------------------------------------------------------------------- RobotSpec Dataclass
@dataclass
class RobotSpec:
    """Self-contained dual-arm kinematic, geometric, and calibration specification."""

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
    max_dq: float = 0.13
    max_branch_jump: float = 1.2
    table_z: float = MARVIN_TABLE_Z
    max_body_grasp: float = 0.060
    close_n: int = 1
    open_n: int = 2
    grip_half_min: float = 0.0149
    grip_half_gain: float = 0.054
    grip_half_max_hw: float = 0.5 * OMNI_DM_MAX_WIDTH
    ik: str = "curobo"
    curobo_yml: str = ""
    table_below_base: float = float(1.121 - MARVIN_TABLE_Z)
    ik_margin: float = MARVIN_IK_MARGIN
    gripper: str = "omni_dm"
    wrist_cam_T_vlink6_cv: np.ndarray | None = None
    wrist_cam_T_vlink6_cv_arm: dict | None = None
    wrist_cam_model: str = ""
    holding: str = "gripper"
    base_T_world: dict | None = None
    pitch_relax: tuple | None = None
    notes: list = field(default_factory=list)
    wrist_couple_k: float = 0.0
    wrist_couple_fw_rad: float = 0.0
    arm_mount_T_env: dict | None = None
    q_home_default: dict | None = None
    curobo_yml_arm: dict | None = None

    @property
    def ndof(self) -> int:
        return int(len(self.q_lo))

    @property
    def min_tcp_z(self) -> float:
        return float(self.table_z) + float(self.fingertip_past_tcp) + 0.002

    def wrist_cam(self, arm: str) -> np.ndarray | None:
        """Per-arm calibrated wrist camera pose in vlink6, falling back to CAD default."""
        T = (self.wrist_cam_T_vlink6_cv_arm or {}).get(arm)
        return np.asarray(T, dtype=float) if T is not None else self.wrist_cam_T_vlink6_cv

    def grip_half_open(self, g: float) -> float:
        """Normalized gripper command g in [0, 1] -> physical half opening (m)."""
        if g < 0.25:
            return 0.0
        return float(np.clip(self.grip_half_min + self.grip_half_gain * g, 0.0, self.grip_half_max_hw))

    def curobo_yml_for(self, arm: str) -> str:
        if self.curobo_yml_arm and arm in self.curobo_yml_arm:
            cand = str(self.curobo_yml_arm[arm])
            if os.path.isfile(cand):
                return cand
            return resolve_asset_path(os.path.basename(cand))
        if self.curobo_yml and os.path.isfile(self.curobo_yml):
            return str(self.curobo_yml)
        return resolve_asset_path(f"marvin_{arm}_curobo.yml")

    def arm_mount_T(self, arm: str) -> np.ndarray:
        if self.arm_mount_T_env and arm in self.arm_mount_T_env:
            return np.asarray(self.arm_mount_T_env[arm], dtype=float)
        if self.base_T_world and arm in self.base_T_world:
            return np.asarray(self.base_T_world[arm], dtype=float) @ np.linalg.inv(MOUNT_TO_J1_T[arm])
        return _T_mat(self.bases[arm], np.eye(3))


MarvinRobotSpec = RobotSpec

MARVIN_M6_CCS_40 = RobotSpec(
    name="marvin_m6_ccs_40",
    joints=list(MARVIN_JOINTS),
    q_lo=MARVIN_Q_LO.copy(),
    q_hi=MARVIN_Q_HI.copy(),
    flange=MARVIN_FLANGE.copy(),
    tcp_offset=OMNI_DM_TCP_OFFSET,
    finger_x=OMNI_DM_FINGER_X,
    fingertip_past_tcp=OMNI_DM_FINGERTIP_PAST_TCP,
    bases={a: v.copy() for a, v in MARVIN_BASES.items()},
    base_yaw=np.pi / 2,
    rest_q={a: v.copy() for a, v in MARVIN_REST_Q.items()},
    max_dq=0.13,
    max_branch_jump=1.2,
    table_z=MARVIN_TABLE_Z,
    max_body_grasp=0.060,
    close_n=1,
    open_n=2,
    grip_half_min=0.0149,
    grip_half_gain=0.054,
    grip_half_max_hw=0.5 * OMNI_DM_MAX_WIDTH,
    ik="curobo",
    curobo_yml=MARVIN_CUROBO_YML_ARM["left"],
    table_below_base=float(1.121 - MARVIN_TABLE_Z),
    ik_margin=MARVIN_IK_MARGIN,
    gripper="omni_dm",
    wrist_cam_T_vlink6_cv=omni_dm_d405ga_T_vlink6_cv(),
    wrist_cam_model="realsense_d405ga (Omni-Gripper DM wrist camera)",
    holding="gripper",
    base_T_world={a: v.copy() for a, v in MARVIN_BASE_T_WORLD.items()},
    pitch_relax=None,
    notes=[
        "Tianji Marvin Pro M6-CCS-696 V4.0 (7-DoF dual arm)",
        "Omni-Gripper DM (tcp_offset=0.154, fingertip_past_tcp=0.015, finger_x=0.074)",
        "RealSense D405GA wrist camera nominal extrinsics (~(0.058, 0, 0.060) in vlink6)",
    ],
    arm_mount_T_env={a: v.copy() for a, v in MARVIN_ARM_MOUNT_T_ENV.items()},
    q_home_default={a: v.copy() for a, v in MARVIN_Q_HOME_DEFAULT.items()},
    curobo_yml_arm=dict(MARVIN_CUROBO_YML_ARM),
    wrist_couple_k=MARVIN_WRIST_COUPLE_K,
    wrist_couple_fw_rad=float(np.radians(MARVIN_WRIST_COUPLE_FW_DEG)),
)


# ---------------------------------------------------------------------------- Coupled Wrist Diamond Helpers
def wrist_coupled_val(q, k: float = MARVIN_WRIST_COUPLE_K) -> float:
    """Return ``k * |q[5]| + |q[6]|`` in radians (0.0 for chains with < 7 DoF)."""
    qq = np.asarray(q, dtype=float).reshape(-1)
    if qq.size < 7:
        return 0.0
    return float(k) * abs(float(qq[5])) + abs(float(qq[6]))


def wrist_coupled_deg(q, k: float = MARVIN_WRIST_COUPLE_K) -> float:
    """Return ``k * |J6| + |J7|`` in degrees."""
    return float(np.degrees(wrist_coupled_val(q, k=k)))


def wrist_coupled_margin_rad(
    q,
    margin_rad: float = np.radians(5.0),
    k: float = MARVIN_WRIST_COUPLE_K,
    fw_rad: float = np.radians(MARVIN_WRIST_COUPLE_FW_DEG),
) -> float:
    """Signed clearance to the firmware diamond after ``margin_rad`` (positive = inside)."""
    return float((float(fw_rad) - float(margin_rad)) - wrist_coupled_val(q, k))


def project_wrist_coupled(
    q,
    lim_rad: float,
    k: float = MARVIN_WRIST_COUPLE_K,
    q_lo=None,
    q_hi=None,
) -> np.ndarray:
    """Orthogonally project ``(q[5], q[6])`` onto ``k * |J6| + |J7| <= lim_rad`` without sign flips."""
    out = np.asarray(q, dtype=float).copy()
    if out.ndim != 1 or out.size < 7:
        return out
    kk = float(k)
    lim = float(lim_rad)
    x = float(out[5])
    y = float(out[6])
    ax, ay = abs(x), abs(y)
    if not np.isfinite(kk) or not np.isfinite(lim) or kk * ax + ay <= lim:
        return out
    sx = 0.0 if x == 0.0 else (1.0 if x > 0.0 else -1.0)
    sy = 0.0 if y == 0.0 else (1.0 if y > 0.0 else -1.0)
    if lim <= 0.0 or kk < 0.0:
        u, v = 0.0, 0.0
    else:
        excess = kk * ax + ay - lim
        denom = kk * kk + 1.0
        u = ax - kk * excess / denom
        v = ay - excess / denom
        if u < 0.0 or v < 0.0:
            u_axis = lim / kk if kk > 1e-15 else 0.0
            d_v = ax * ax + (ay - lim) * (ay - lim)
            d_u = (ax - u_axis) * (ax - u_axis) + ay * ay
            if d_v <= d_u:
                u, v = 0.0, lim
            else:
                u, v = u_axis, 0.0
        u = max(0.0, float(u))
        v = max(0.0, float(v))
        val = kk * u + v
        if val > lim + 1e-12 and val > 0.0:
            scale = lim / val
            u *= scale
            v *= scale
    out[5] = sx * u
    out[6] = sy * v
    if q_lo is not None and q_hi is not None:
        lo = np.asarray(q_lo, dtype=float).reshape(-1)
        hi = np.asarray(q_hi, dtype=float).reshape(-1)
        if lo.size == out.size and hi.size == out.size:
            out = np.clip(out, lo, hi)
            if x * float(out[5]) < 0.0:
                out[5] = 0.0
            if y * float(out[6]) < 0.0:
                out[6] = 0.0
            val = kk * abs(float(out[5])) + abs(float(out[6]))
            if lim > 0.0 and val > lim + 1e-12 and val > 0.0:
                scale = lim / val
                out[5] *= scale
                out[6] *= scale
                out = np.clip(out, lo, hi)
    val = kk * abs(float(out[5])) + abs(float(out[6]))
    if lim <= 0.0:
        out[5] = 0.0
        out[6] = 0.0
    elif val > lim + 1e-12 and val > 0.0:
        scale = lim / val
        out[5] *= scale
        out[6] *= scale
    return out


# ---------------------------------------------------------------------------- Cell Calibration Loader
CALIB_STEP_GROUPS = (
    ("world_bases_table_head", ("world",)),
    ("touch_world", ("world", "tcp")),
    ("touch_left", ("tcp",)),
    ("touch_right", ("tcp",)),
    ("wrist_handeye_left", ("wrist_left",)),
    ("wrist_handeye_right", ("wrist_right",)),
)


def _calib_rejected(cell: dict[str, Any], groups: list[str]) -> list[tuple[str, Any, Any]]:
    """Return [(group, step, time)] whose latest provenance entry has accepted == False."""
    last: dict[str, dict[str, Any]] = {}
    for rec in cell.get("_calib_log") or []:
        if not isinstance(rec, dict):
            continue
        for step, gs in CALIB_STEP_GROUPS:
            if rec.get("step") == step:
                for g in gs:
                    last[g] = rec
    return [
        (g, last[g].get("step"), last[g].get("time"))
        for g in groups
        if g in last and last[g].get("accepted") is False
    ]


def load_cell(path: str) -> dict[str, Any]:
    """Load a JSON robot cell calibration file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def from_cell(
    spec: RobotSpec,
    cell: dict[str, Any],
    allow_unaccepted: bool = False,
) -> RobotSpec:
    """Apply a calibrated cell dict to a RobotSpec, returning an updated copy."""
    kw: dict[str, Any] = {}
    groups: list[str] = []

    bT = cell.get("base_T_world") or {}
    if all(bT.get(a) is not None for a in ("left", "right")):
        kw["base_T_world"] = {a: np.asarray(bT[a], dtype=float) for a in ("left", "right")}
        kw["bases"] = {a: kw["base_T_world"][a][:3, 3].copy() for a in ("left", "right")}
        kw["base_yaw"] = float(np.mean([
            np.arctan2(kw["base_T_world"][a][1, 0], kw["base_T_world"][a][0, 0])
            for a in ("left", "right")
        ]))
        amT = cell.get("arm_mount_T_env") or {}
        if all(amT.get(a) is not None for a in ("left", "right")):
            kw["arm_mount_T_env"] = {a: np.asarray(amT[a], dtype=float) for a in ("left", "right")}
        else:
            kw["arm_mount_T_env"] = {
                a: kw["base_T_world"][a] @ np.linalg.inv(MOUNT_TO_J1_T[a])
                for a in ("left", "right")
            }
        groups.append("world")

    if cell.get("table_z") is not None:
        kw["table_z"] = float(cell["table_z"])
        groups.append("world")

    if "bases" in kw or "table_z" in kw:
        bases_eff = kw.get("bases", spec.bases)
        table_eff = kw.get("table_z", spec.table_z)
        kw["table_below_base"] = float(np.mean([bases_eff[a][2] for a in ("left", "right")]) - table_eff)

    if cell.get("tcp_offset") is not None:
        kw["tcp_offset"] = float(cell["tcp_offset"])
        groups.append("tcp")

    if cell.get("fingertip_past_tcp") is not None:
        kw["fingertip_past_tcp"] = float(cell["fingertip_past_tcp"])

    w = cell.get("wrist_T_vlink6_cam_cv") or {}
    arm_T = {
        a: (np.asarray(w[a], dtype=float) if w.get(a) is not None else None)
        for a in ("left", "right")
    }
    if any(v is not None for v in arm_T.values()):
        kw["wrist_cam_T_vlink6_cv_arm"] = arm_T
        groups += [f"wrist_{a}" for a in ("left", "right") if arm_T[a] is not None]

    qh = cell.get("q_home_deg") or {}
    if all(qh.get(a) is not None for a in ("left", "right")):
        kw["q_home_default"] = {a: np.radians(np.asarray(qh[a], dtype=float)) for a in ("left", "right")}

    gcfg = cell.get("grippers") or {}
    g_widths = [
        float(gcfg[a]["max_width_m"])
        for a in ("left", "right")
        if isinstance(gcfg.get(a), dict) and gcfg[a].get("max_width_m") is not None
    ]
    if g_widths:
        min_w = min(g_widths)
        if min_w > 0.02:
            kw["grip_half_max_hw"] = 0.5 * min_w
            kw["max_body_grasp"] = min(float(spec.max_body_grasp), max(0.02, min_w - 0.012))

    bad = _calib_rejected(cell, list(dict.fromkeys(groups)))
    if bad and not allow_unaccepted:
        raise ValueError(
            "cell calibration contains unaccepted steps (accepted=false): "
            + "; ".join(f"{g} <- {st} @ {t}" for g, st, t in bad)
            + " -> re-run calibration or pass allow_unaccepted=True"
        )
    return replace(spec, name=spec.name + "+cell", **kw)


SPECS = {
    "marvin": MARVIN_M6_CCS_40,
    "marvin_m6": MARVIN_M6_CCS_40,
    "marvin_m6_ccs_40": MARVIN_M6_CCS_40,
}

__all__ = [
    "CALIB_STEP_GROUPS",
    "FIXED_HOME_DEG",
    "LIBKINE_BASE_Z_OFFSET",
    "MARVIN_ARM_MOUNT_T_ENV",
    "MARVIN_BASES",
    "MARVIN_BASE_T_WORLD",
    "MARVIN_CUROBO_YML_ARM",
    "MARVIN_FLANGE",
    "MARVIN_IK_MARGIN",
    "MARVIN_JOINTS",
    "MARVIN_M6_CCS_40",
    "MARVIN_Q_HI",
    "MARVIN_Q_HOME_DEFAULT",
    "MARVIN_Q_LO",
    "MARVIN_REST_Q",
    "MARVIN_TABLE_Z",
    "MARVIN_WRIST_COUPLE_FW_DEG",
    "MARVIN_WRIST_COUPLE_HARD_DEG",
    "MARVIN_WRIST_COUPLE_K",
    "MOUNT_TO_J1_T",
    "MarvinRobotSpec",
    "OMNI_DM_D405GA_XYZ_VLINK6",
    "OMNI_DM_FINGERTIP_PAST_TCP",
    "OMNI_DM_FINGER_X",
    "OMNI_DM_MAX_WIDTH",
    "OMNI_DM_TCP_OFFSET",
    "OMNI_DM_TIP",
    "RobotSpec",
    "SPECS",
    "T_ENV_PEDESTAL",
    "T_J7_TO_TCP",
    "T_PEDESTAL_J1_L",
    "T_PEDESTAL_J1_R",
    "T_TCP_TO_VLINK6",
    "from_cell",
    "load_cell",
    "omni_dm_d405ga_T_vlink6_cv",
    "project_wrist_coupled",
    "resolve_asset_path",
    "wrist_coupled_deg",
    "wrist_coupled_margin_rad",
    "wrist_coupled_val",
]
