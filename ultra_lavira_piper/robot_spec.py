"""Robot specifications for dual AgileX PiPER + Pika Gripper.

Everything the frozen policy assumes about the arm, in one place. Pass a spec to Chain / SafetyLayer / PiperRealEnv.
  * X5    : the values hard-coded in the frozen kin.py / ra.py / curobo_ik.py (sim robot). Installing it is a no-op;
            tools/check_spec_x5.py asserts these literals still equal the frozen modules.
  * PIPER : AgileX PiPER, standard (NOT v100) + AgileX **Pika Gripper** with its built-in RealSense
            D405 (wrist depth) and fisheye camera. Chain / limits: piper_ros piper_description.urdf (ac41fcb). Gripper /
            camera geometry: Pika Gripper doc https://agilexsupport.yuque.com/staff-hso6mo/peoot3/ikpluvz30nxwcnkx
            (sec 1.5 drawing, copy in assets/pika_gripper_doc/). Values marked MEASURE must be measured on the real
            gripper / cell before any real-robot motion.
  * PIPER_STOCKGRIP : the earlier draft with Piper's own 70 mm gripper (kept for comparison only).

Virtual flange: the policy assumes "link6 +x = approach (tool) axis, link6 +y = finger opening axis" (X5).
`flange` is the fixed 4x4 transform real_link6 -> virtual_link6. fk() returns the virtual link6 pose; ik() targets it.
The real-env adapter must report `{arm}_ee_pose` as this virtual pose (from our FK), never the SDK end pose.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


@dataclass
class RobotSpec:
    name: str
    joints: list                     # URDF (xyz, rpy, axis) per revolute joint, base_link -> real link6
    q_lo: np.ndarray                 # joint limits (rad), URDF
    q_hi: np.ndarray
    flange: np.ndarray               # 4x4 real link6 -> virtual link6 (x = approach, y = finger axis)
    tcp_offset: float                # TCP along virtual +x from the virtual link6 origin (between the fingertips)
    finger_x: float                  # finger link origin along virtual +x (robot_mask in va.py)
    fingertip_past_tcp: float        # fingertips extend this far past the TCP (sets MIN_TCP_Z)
    bases: dict                      # env-frame base positions (calibrated so the real cell == the sim frame)
    base_yaw: float                  # base +x heading in the env frame (pi/2: base +x -> env +y)
    rest_q: dict                     # rest pose as an offset from q_home (ArmCtl.REST_Q semantics)
    max_dq: float = 0.12             # rad per policy action (ArmCtl.MAX_DQ)
    max_branch_jump: float = 1.2     # rad (ArmCtl.MAX_BRANCH_JUMP)
    table_z: float = 0.766           # table top in the env frame
    max_body_grasp: float = 0.115    # widest span grasped across the body
    close_n: int = 8
    open_n: int = 6
    # gripper: policy command g in [0, 1] -> half opening (m) from the centre line; see grip_half_open()
    grip_half_min: float = 0.0149    # X5: finger link 0.0249 off centre + joint -0.01
    grip_half_gain: float = 0.054    # X5: joint range 0.054 m over g in [0, 1]
    grip_half_max_hw: float = 0.069  # hardware max half opening
    lut_path: str = ""
    ik: str = "curobo"               # "curobo" (frozen CuroboIK, X5 yml) | "dls" (CPU damped least squares + limits)
    curobo_yml: str = ""
    table_below_base: float = 0.025
    ik_margin: float = 0.0           # DlsIK solves inside [q_lo + m, q_hi - m] (match safety.SafetyCfg.joint_margin)
    gripper: str = "x5"              # "x5" | "piper_stock" | "pika"
    # wrist depth camera pose in the VIRTUAL link6 frame (OpenCV optical convention), None = sim-provided extrinsics
    wrist_cam_T_vlink6_cv: np.ndarray | None = None
    # calibrated per-arm hand-eye {"left": 4x4 | None, "right": 4x4 | None} (from_cell); None -> wrist_cam_T_vlink6_cv
    wrist_cam_T_vlink6_cv_arm: dict | None = None
    wrist_cam_model: str = ""
    holding: str = "wrist_depth"     # frozen ra.ArmCtl.holding() | "gripper" (measured finger distance, real_env)
    base_T_world: dict | None = None  # calibrated full base poses {arm: 4x4} (config/cell.json); overrides bases/yaw
    # (contact_deg, transit_deg, contact_h): backend pitch-relax overlay - if the exact tool pose has no IK, tilt the
    # tool (TCP fixed) up to contact_deg when the TCP is < contact_h above the table, else up to transit_deg
    pitch_relax: tuple | None = None
    notes: list = field(default_factory=list)

    @property
    def min_tcp_z(self) -> float:
        # frozen ra.py: MIN_TCP_Z = TABLE_Z + 0.017 (fingertips ~1.5 cm past the TCP + 0.2 cm)
        return self.table_z + self.fingertip_past_tcp + 0.002

    def wrist_cam(self, arm) -> np.ndarray | None:
        """wrist camera pose in the virtual link6 frame for one arm: calibrated value, else the drawing default
        (never the other arm's calibration)"""
        T = (self.wrist_cam_T_vlink6_cv_arm or {}).get(arm)
        return np.asarray(T, float) if T is not None else self.wrist_cam_T_vlink6_cv

    def grip_half_open(self, g: float) -> float:
        """policy gripper command -> physical half opening (m). The frozen open_frac() computes g so that the X5 half
        opening equals the wanted one, so g has X5 semantics; other robots clip to their own stroke.
        g < 0.25 is a close command (the policy only sends 0, open_frac() >= 0.5, or 1)."""
        if g < 0.25:
            return 0.0
        return float(np.clip(self.grip_half_min + self.grip_half_gain * g, 0.0, self.grip_half_max_hw))


def _Ry(deg):
    a = np.radians(deg)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    return T


# ------------------------------------------------------------------------------------------------ X5 (frozen values)
X5 = RobotSpec(
    name="x5",
    joints=[
        ((0, 0, 0.0605), (0, 0, 0), (0, 0, 1)),
        ((0.02, 0, 0.04), (0, 0, 0), (0, 1, 0)),
        ((-0.264, 0, 0), (3.1416, 0, 0), (0, 1, 0)),
        ((0.245, 0, -0.056), (0, 0, 0), (0, 1, 0)),
        ((0.06775, 0.0005, -0.0865), (0, 0, 0), (0, 0, 1)),
        ((0.02895, 0, 0.0865), (-3.1416, 0, 0), (1, 0, 0)),
    ],
    q_lo=np.full(6, -np.pi), q_hi=np.full(6, np.pi),   # not used by the frozen policy (cuRobo yml holds the limits)
    flange=np.eye(4),
    tcp_offset=0.145, finger_x=0.0866, fingertip_past_tcp=0.015,
    bases={"left": np.array([-0.3, -0.45, 0.765]), "right": np.array([0.3, -0.45, 0.765])},
    base_yaw=np.pi / 2,
    rest_q={"left": np.array([1.0, -0.4, 0, 0, 0, 0]), "right": np.array([-1.0, -0.4, 0, 0, 0, 0])},
    lut_path=None,
    ik="dls",
    curobo_yml=None,
)

# ------------------------------------------------------------------------------------------------ Piper (stock gripper)
PIPER_URDF = os.path.join(HERE, "assets/piper_description/piper_description.urdf")
PIPER_STOCKGRIP = RobotSpec(
    name="piper_stockgrip",
    joints=[   # piper_description.urdf (standard Piper; v100 hardware has a different chain + 50 mm fingers)
        ((0, 0, 0.123), (0, 0, 0), (0, 0, 1)),
        ((0, 0, 0), (1.5708, -0.1359, -3.1416), (0, 0, 1)),
        ((0.28503, 0, 0), (0, 0, -1.7939), (0, 0, 1)),
        ((-0.021984, -0.25075, 0), (1.5708, 0, 0), (0, 0, 1)),
        ((0, 0, 0), (-1.5708, 0, 0), (0, 0, 1)),
        ((8.8259e-05, -0.091, 0), (1.5708, 0, 0), (0, 0, 1)),
    ],
    q_lo=np.array([-2.618, 0.0, -2.967, -1.745, -1.22, -2.0944]),
    q_hi=np.array([2.618, 3.14, 0.0, 1.745, 1.22, 2.0944]),
    # Piper link6: approach = +z, fingers (joint7/8, prismatic) slide along +-y -> virtual x = z, virtual y = y
    flange=_Ry(-90),
    tcp_offset=0.1358 + 0.02,     # stock gripper: finger joint origin 0.1358 (URDF) + ~2 cm to the pad centre
    finger_x=0.1358,
    fingertip_past_tcp=0.015,
    bases={"left": np.array([-0.3, -0.45, 0.766]), "right": np.array([0.3, -0.45, 0.766])},   # CALIBRATE
    base_yaw=np.pi / 2,           # base +x -> env +y (checked against the URDF zero pose in tools/check_piper_fk.py)
    # rest = home + J1 swing (X5 signs). Piper folds with the elbow ~0.28 m BEHIND the base, so J1 trades
    # rest-vs-rest clearance against working-arm-vs-resting-arm clearance; 0.8 rad: 12.5 cm / >= 8.3 cm over all C4c
    # riser traces (rest = home gave 2 cm, stack_blocks layout 3). X5's J2 -0.4 would violate J2 >= 0.
    # J2 +0.10 / J3 -0.10: from the folded home (J2 = J3 = 0, ON the URDF limits) the rest pose lies inside the
    # 5 deg (0.087 rad) safety margin, so the real env never parks an arm where safety.filter / start() refuse it.
    rest_q={"left": np.array([0.8, 0.10, -0.10, 0, 0, 0]), "right": np.array([-0.8, 0.10, -0.10, 0, 0, 0])},
    max_dq=0.12,                  # same policy semantics; the real env time-scales (4x slower) instead
    max_body_grasp=0.055,         # 70 mm stroke minus clearance
    grip_half_min=0.0149, grip_half_gain=0.054, grip_half_max_hw=0.035,
    lut_path=os.path.join(HERE, "data", "piper_stockgrip_ik_lut.npz"),
    ik="dls",
    ik_margin=np.radians(5),
    gripper="piper_stock",
    notes=["chain/limits from piper_ros piper_description.urdf (ac41fcb); J5 only +-70 deg"],
)
PIPER_STOCKGRIP_RISER15 = replace(
    PIPER_STOCKGRIP, name="piper_stockgrip_riser15",
    bases={a: PIPER_STOCKGRIP.bases[a] + np.array([0, 0, 0.15]) for a in PIPER_STOCKGRIP.bases},
    lut_path=os.path.join(HERE, "data", "piper_stockgrip_riser15_ik_lut.npz"))

# ------------------------------------------------------------------------------------------------ Pika Gripper
# Pika Gripper doc sec 1.5 drawing (assets/pika_gripper_doc/img13.png), mm, "no rotation" between cameras and gripper:
#   gripper mounting face -> fingertip end 194.3 (side view); fisheye ("单目") 122 and D405 ("双目") 132 behind the
#   gripper centre / fingertip plane; fisheye 73.5 and D405 46 above the finger plane; D405 baseline 18
#   (depth + colour origin = left imager, 9 mm off the centre line). Opening ("distance") 0 .. 0.09 m (both fingers).
# Adapter flange + gripper are AgileX official standard parts (verify on real cell). The Pika doc gives no
# adapter thickness -> 6 mm nominal (any error lands in tcp_offset, which calib/check_touch.py fits on the robot).
PIKA_ADAPTER = 0.006          # official Piper->Pika adapter flange, thickness not published (nominal)
PIKA_MASS = 0.69              # kg, retailer listings 0.617-0.69 (conservative); Piper payload 1.5 kg -> ~0.8 kg left
# Pika cameras: D405 = the Pika's built-in stereo depth camera ("双目", 132 mm behind the tip,
# 46 mm above the finger plane) = the policy's cam_{arm}_wrist; DECXIN = the Pika's fisheye ("单目", 122 mm / 73.5 mm)
# -> NOT used by this stack (the frozen harness whitelist only passes cam_head / cam_left_wrist / cam_right_wrist).
PIKA_TIP = PIKA_ADAPTER + 0.1943
PIKA_D405_X = PIKA_TIP - 0.132      # along the approach axis (virtual x)
PIKA_D405_Z = 0.046                 # sign (camera side of the finger plane) is fixed by the official adapter;
PIKA_D405_Y = +0.009       # 2026-10-20 hand-eye (left wrist, estimators A and B independently): camera at y = +7.6 / +7.8 mm, i.e. the drawing's -0.009 had the wrong side


def pika_d405_T_vlink6_cv(x=PIKA_D405_X, y=PIKA_D405_Y, z=PIKA_D405_Z):
    """D405 optical frame (OpenCV: +z forward, +y image down, +x image right) in the virtual link6 frame
    (x approach, y fingers). Optical axis parallel to the approach axis (doc: no rotation); the camera body is on +z
    so the fingers appear in the lower half of the image (image down = -z_v, image right = -y_v)."""
    T = np.eye(4)
    T[:3, :3] = np.column_stack([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    T[:3, 3] = [x, y, z]
    return T


PIPER = replace(
    PIPER_STOCKGRIP, name="piper",
    tcp_offset=PIKA_TIP - 0.015,   # TCP = between the finger pads, 1.5 cm behind the tips (X5 convention) -> 0.1853
    finger_x=PIKA_ADAPTER + 0.082,  # MEASURE: finger blades start ~82 mm past the mounting face (drawing, scaled)
    fingertip_past_tcp=0.015,       # MEASURE
    max_body_grasp=0.070,           # 90 mm opening minus 2 cm clearance (X5: 0.115 of ~0.138)
    grip_half_min=0.0149, grip_half_gain=0.054, grip_half_max_hw=0.045,
    lut_path=os.path.join(HERE, "data", "piper_ik_lut.npz"),
    gripper="pika",
    wrist_cam_T_vlink6_cv=pika_d405_T_vlink6_cv(),
    wrist_cam_model="realsense_d405 (Pika Gripper built-in)",
    holding="gripper",
    curobo_yml=os.path.join(HERE, "assets/piper_pika/curobo.yml"),   # tools/build_curobo_piper.py (GPU, 4090)
    notes=["standard PiPER (NOT v100); chain/limits from piper_description.urdf (ac41fcb)",
           "Pika Gripper geometry from https://agilexsupport.yuque.com/staff-hso6mo/peoot3/ikpluvz30nxwcnkx sec 1.5",
           "official adapter + Pika; TCP / D405 pose refined by cell calibration",
           "Pika control: USB serial 460800 (pika_sdk protocol; robot PC: ROS2 humble, no ROS1), distance 0..0.09 m, "
           "not the Piper CAN gripper (real_env.PikaGripperSerial)"],
)

# Piper on a riser (same x/y as the sim, so the env frame / STRIP / executor constants are unchanged).
# Stock gripper: tools/mount_study.py -> worst STRIP top-down 90 / 90 / 89 deg at z 0.80 / 0.85 / 0.92 with +0.15 m.
# Pika (3 cm longer tool): re-run in logs/hw_mount_study_pika.log.
PIPER_RISER15 = replace(
    PIPER, name="piper_riser15",
    bases={a: PIPER.bases[a] + np.array([0, 0, 0.15]) for a in PIPER.bases},
    lut_path=os.path.join(HERE, "data", "piper_riser15_ik_lut.npz"),
    notes=PIPER.notes + ["bases raised 0.15 m above the table (riser); calibrate the real height"])


def riser(spec, dz, name=None):
    return replace(spec, name=name or f"{spec.name.split('_riser')[0]}_riser{int(round(dz * 100))}",
                   bases={a: np.r_[spec.bases[a][:2], spec.table_z + dz] for a in spec.bases},
                   lut_path=os.path.join(HERE, "data", f"{name or spec.name.split('_riser')[0]}_riser"
                                                         f"{int(round(dz * 100))}_ik_lut.npz"))


PIPER_RISER20 = riser(PIPER, 0.20)
# Real cell: base mounting face ~1 cm above the table top -> no riser possible.
# J5 +-70 deg + 0.20 m Pika tool: no top-down above z ~0.85 / at STRIP (logs/d5_mount_study_riser01.log) -> pitch relax
PIPER_RISER01 = replace(riser(PIPER, 0.01), pitch_relax=(12.0, 25.0, 0.08))

# calib steps (calibration provenance "step") -> the cell key groups they write
CALIB_STEP_GROUPS = (("world_bases_table_head", ("world",)), ("touch_world", ("world", "tcp")),
                     ("touch_left", ("tcp",)), ("touch_right", ("tcp",)),
                     ("wrist_handeye_left", ("wrist_left",)), ("wrist_handeye_right", ("wrist_right",)))


def _calib_rejected(cell, groups):
    """[(group, step, time)] whose LATEST writer in cell["_calib_log"] has accepted == False"""
    last = {}
    for rec in cell.get("_calib_log") or []:
        for step, gs in CALIB_STEP_GROUPS:
            if isinstance(rec, dict) and rec.get("step") == step:
                for g in gs:
                    last[g] = rec
    return [(g, last[g].get("step"), last[g].get("time")) for g in groups
            if g in last and last[g].get("accepted") is False]


def from_cell(spec, cell: dict, allow_unaccepted: bool = False):
    """spec with the calibrated cell applied (config/cell.json): full per-arm base poses,
    table height, TCP / fingertip, per-arm wrist hand-eye. Fields that are null in the cell keep the spec value.
    Raises ValueError if the latest calib step that wrote an applied key group was not accepted (its own checks
    failed), unless allow_unaccepted."""
    kw, groups = {}, []
    bT = cell.get("base_T_world") or {}
    if all(bT.get(a) is not None for a in ("left", "right")):
        kw["base_T_world"] = {a: np.asarray(bT[a], float) for a in ("left", "right")}
        kw["bases"] = {a: kw["base_T_world"][a][:3, 3].copy() for a in ("left", "right")}
        kw["base_yaw"] = float(np.mean([np.arctan2(kw["base_T_world"][a][1, 0], kw["base_T_world"][a][0, 0])
                                        for a in ("left", "right")]))
        groups.append("world")
    if cell.get("table_z") is not None:
        kw["table_z"] = float(cell["table_z"])
        groups.append("world")
    if cell.get("tcp_offset") is not None:
        kw["tcp_offset"] = float(cell["tcp_offset"])
        groups.append("tcp")
    if cell.get("fingertip_past_tcp") is not None:
        kw["fingertip_past_tcp"] = float(cell["fingertip_past_tcp"])
    w = cell.get("wrist_T_vlink6_cam_cv") or {}
    arm_T = {a: (np.asarray(w[a], float) if w.get(a) is not None else None) for a in ("left", "right")}
    if any(v is not None for v in arm_T.values()):
        kw["wrist_cam_T_vlink6_cv_arm"] = arm_T     # per arm; spec.wrist_cam_T_vlink6_cv stays the drawing default
        groups += [f"wrist_{a}" for a in ("left", "right") if arm_T[a] is not None]
    bad = _calib_rejected(cell, list(dict.fromkeys(groups)))
    if bad and not allow_unaccepted:
        raise ValueError("cell.json holds calibration results that FAILED their checks (accepted=false): "
                         + "; ".join(f"{g} <- {st} @ {t}" for g, st, t in bad)
                         + " -> redo that step, or pass allow_unaccepted=True to use them anyway")
    return replace(spec, name=spec.name + "+cell", **kw)


SPECS = {"x5": X5, "piper": PIPER, "piper_riser01": PIPER_RISER01,
         "piper_riser01_norelax": replace(PIPER_RISER01, name="piper_riser01_norelax", pitch_relax=None),
         "piper_riser15": PIPER_RISER15,
         "piper_riser20": PIPER_RISER20,
         "piper_stockgrip": PIPER_STOCKGRIP, "piper_stockgrip_riser15": PIPER_STOCKGRIP_RISER15}
