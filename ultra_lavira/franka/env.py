"""Wire the calibrated Franka Panda cell into `ultra_lavira.core` kinematics, IK, and safety floors."""
from __future__ import annotations

import os

import numpy as np

from ultra_lavira.core import env_base, geom, kin, ra
from ultra_lavira.franka import robot_spec as RS
from ultra_lavira.franka.kin_franka import Chain7, DlsIK7, Q_READY

DEFAULT_CELL = (
    "config/franka_cell.json"
    if os.path.exists(RS.resolve("config/franka_cell.json"))
    else "config/franka_cell.example.json"
)
DEFAULT_STOP_FILE = "/tmp/franka_stop"

IK_USED: str | None = None
BATCH_IK = None
HOLD_MIN_WIDTH: float = 0.004
HOLD_MIN_WIDTH_ARM: dict[str, float] = {}
FIXED_HOME_DEG: dict[str, list[float]] = {
    "left": np.degrees(Q_READY).tolist(),
    "right": np.degrees(Q_READY).tolist(),
}


def configure_stop_file(cell: dict | None = None) -> str:
    """Ensure `FRANKA_STOP_FILE` defaults to the cell stop file (`/tmp/franka_stop`)."""
    stop_path = (cell or {}).get("stop_file") or DEFAULT_STOP_FILE
    return os.environ.setdefault("FRANKA_STOP_FILE", str(stop_path))


def enforce_min_tcp_z(ra_mod, spec, cell: dict | None = None) -> float:
    """Enforce Franka's strict tabletop no-touch TCP floor."""
    c_cfg = cell
    if c_cfg is None:
        try:
            c_cfg = RS.load_cell(RS.resolve(DEFAULT_CELL))
        except Exception:   # noqa: BLE001
            c_cfg = {}
    sc = (c_cfg or {}).get("safety") or {}
    fpt = float(getattr(spec, "fingertip_past_tcp", 0.010))
    min_tip_c = float(sc.get("min_tip_clear", 0.018))
    min_tcp_c = max(float(sc.get("min_tcp_clear", min_tip_c + fpt)), min_tip_c + fpt)
    floor_z = float(spec.table_z) + min_tcp_c
    ra_mod.MIN_TCP_Z = max(float(ra_mod.MIN_TCP_Z), floor_z)
    return float(ra_mod.MIN_TCP_Z)


def make_ik(spec, ik: str = "curobo", strict: bool = False):
    """Return `("curobo", CuroboIKClient)` or `("dls", DlsIK7)`."""
    if ik == "curobo":
        try:
            from ultra_lavira.services.curobo_client import CuroboIKClient
            c = CuroboIKClient(spec, require_curobo=True)
            return "curobo", c
        except Exception as e:   # noqa: BLE001
            if strict:
                raise
            print(
                "\n" + "!" * 90
                + f"\n[franka] cuRobo IK UNAVAILABLE ({type(e).__name__}: {e}) -> FALLING BACK TO "
                "DlsIK7 (CPU, no self-collision)\n"
                + "!" * 90 + "\n",
                flush=True,
            )
    return "dls", DlsIK7(spec)


def _install_fixed_home(ra_mod):
    upd0 = ra_mod.ArmCtl.update
    if getattr(upd0, "_fixed_home", False):
        return

    def update(self, obs):
        first = self.q_cmd is None
        upd0(self, obs)
        if first and self.arm in FIXED_HOME_DEG:
            self.q_home = np.radians(FIXED_HOME_DEG[self.arm])

    update._fixed_home = True
    ra_mod.ArmCtl.update = update


def _install_gripper_holding(ra_mod):
    orig = ra_mod.ArmCtl.holding
    if getattr(orig, "_grip_overlay", False):
        return

    def holding(self):
        w = env_base.GRIP_FEEDBACK.get(self.arm)
        if w is None or self.grip > 0.25:
            return orig(self)
        c = env_base.GRIP_CONTACT.get(self.arm)
        if c is not None:
            self.events.append(f"hold_contact:{c:.4f}:{w:.4f}")
            return 1.0
        held = float(w > HOLD_MIN_WIDTH_ARM.get(self.arm, HOLD_MIN_WIDTH))
        self.events.append(f"hold_grip:{w:.4f}")
        return held

    holding._grip_overlay = True
    ra_mod.ArmCtl.holding = holding


def install(spec, ik: str = "dls", strict: bool = False, cell: dict | None = None) -> list[str]:
    """Bind 7-DOF Franka kinematics, IK solver, gripper feedback holding, and tabletop floors."""
    global IK_USED, BATCH_IK

    env_base.SLOW_CLOSE = False
    env_base.SLOW_OPEN = False
    q_deg = np.degrees(Q_READY).tolist()
    FIXED_HOME_DEG["left"] = list(q_deg)
    FIXED_HOME_DEG["right"] = list(q_deg)

    chain = Chain7(spec)
    kin.JOINTS = spec.joints
    kin.fk, kin.fk_all, kin.ik, kin.base_T = chain.fk, chain.fk_all, chain.ik, chain.base_T
    kin.TCP_OFFSET = float(spec.tcp_offset)
    kin.FINGER_X = float(spec.finger_x)
    for a in ("left", "right"):
        kin.BASES[a] = np.asarray(spec.bases[a], float)
    kin.BASE_YAW = float(spec.base_yaw)

    ra.TABLE_Z = float(spec.table_z)
    ra.MIN_TCP_Z = float(spec.min_tcp_z)
    enforce_min_tcp_z(ra, spec, cell)
    ra.MAX_BODY_GRASP = float(spec.max_body_grasp)
    ra.CLOSE_N = int(spec.close_n)
    ra.OPEN_N = int(spec.open_n)
    if spec.lut_path and ra.LUT_PATH != spec.lut_path:
        ra.LUT_PATH = spec.lut_path
        ra.Lut.__init__.__defaults__ = (spec.lut_path,)
    ra.ArmCtl.MAX_DQ = float(spec.max_dq)
    ra.ArmCtl.MAX_BRANCH_JUMP = float(spec.max_branch_jump)
    ra.ArmCtl.REST_Q = {a: np.asarray(spec.rest_q[a], float) for a in ("left", "right")}
    geom.TABLE_Z_DEFAULT = float(spec.table_z)

    _install_fixed_home(ra)
    if getattr(spec, "holding", "gripper") == "gripper":
        _install_gripper_holding(ra)

    IK_USED, ra._IK = make_ik(spec, ik=ik, strict=strict)
    BATCH_IK = (
        ra._IK
        if (getattr(ra._IK, "batch", None) is not None or getattr(ra._IK, "solve_many", None) is not None)
        else None
    )
    return [
        "kin.fk/fk_all/ik/base_T=Chain7",
        f"ra._IK={type(ra._IK).__name__}",
        f"ra.MIN_TCP_Z={ra.MIN_TCP_Z:.4f}",
    ]


def setup(cell_path: str = DEFAULT_CELL, do_install: bool = True, ik: str = "dls", strict: bool = False):
    cell = RS.load_cell(RS.resolve(cell_path))
    spec = RS.spec_from_cell(cell)
    if do_install:
        install(spec, ik=ik, strict=strict, cell=cell)
        hm = (cell.get("gripper") or {}).get("hold_min_width_m")
        if hm is not None:
            HOLD_MIN_WIDTH_ARM["right"] = float(hm)
    return cell, spec


class StaticArm:
    """Fixed read-only joint reading (offline / camera-only inspection)."""

    def __init__(self, q):
        self.q = np.asarray(q, float).copy()

    def read_q(self) -> np.ndarray:
        return self.q.copy()

    def send_q(self, q):
        raise RuntimeError("StaticArm cannot move")

    def estop(self):
        pass

    def resume(self):
        pass
