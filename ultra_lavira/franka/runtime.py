"""Franka runtime helpers: camera opening, safety configuration, and environment factory."""
from __future__ import annotations

import os

import numpy as np

from ultra_lavira.core.env_base import NpzCam, TabletopRealEnv
from ultra_lavira.core.safety import SafetyCfg
from ultra_lavira.franka import robot_spec as RS
from ultra_lavira.franka.real_env import FrankaRealEnv

LOG_ROOT = os.path.join(RS.REPO, "logs", "runs")
LOCKED = ("left",)
SHADOW_HELD_W = 0.040
MAX_BODY_GRASP_FRANKA = 0.078


def cams_for(a, cell: dict) -> dict:
    """Open head (+ optional wrist) cameras from an offline `.npz` dump or live RealSense devices."""
    include_wrist = not getattr(a, "no_wrist", False)
    if a.npz:
        class CellExtrinsicNpzCam(NpzCam):
            def read(self):
                fr = super().read()
                fr.pop("extrinsic_matrix", None)
                return fr

        d = np.load(a.npz)
        cams = {"cam_head": CellExtrinsicNpzCam(a.npz, "cam_head")}
        if include_wrist and ("cam_right_wrist__color" in d or "cam_right_wrist_color" in d):
            cams["cam_right_wrist"] = CellExtrinsicNpzCam(a.npz, "cam_right_wrist")
        return cams

    from ultra_lavira.franka.hw import AsyncCam, close_cam, open_cams
    cams = open_cams(cell, include_wrist=include_wrist, async_read=False, wrist_optional=True)
    head_health = getattr(cams.get("cam_head"), "health_report", None)
    if getattr(a, "real", False) and isinstance(head_health, dict) and not head_health.get("ok", True):
        for c_ in list(cams.values()):
            close_cam(c_)
        raise RuntimeError(
            f"[cam_head] ABORT --real: head depth unhealthy after reset ({head_health.get('reasons')}); "
            "refusing to move real robot on corrupted depth"
        )
    for cname in list(cams.keys()):
        try:
            for _ in range(10):
                cams[cname].read()
        except Exception as e:   # noqa: BLE001
            if cname == "cam_right_wrist":
                print(
                    f"[wrist_d405] WARNING: warmup failed ({type(e).__name__}: {e}); "
                    "dropping cam_right_wrist for this run",
                    flush=True,
                )
                close_cam(cams.pop(cname))
            else:
                raise
    if getattr(a, "real", False):
        cams = {k: AsyncCam(v) for k, v in cams.items()}
    return cams


def safety_cfg(cell: dict) -> SafetyCfg:
    """Construct `SafetyCfg` from cell workspace box and strict tabletop clearance floors."""
    sc = cell.get("safety") or {}
    kw = {
        "box_lo": tuple(sc.get("box_lo_world", (-0.75, -0.75, 0.0))),
        "box_hi": tuple(sc.get("box_hi_world", (0.75, 0.45, 1.70))),
    }
    fpt = float(cell.get("fingertip_past_tcp", 0.010))
    if sc.get("min_tip_clear") is not None:
        kw["min_tip_clear"] = float(sc["min_tip_clear"])
    if sc.get("min_tcp_clear") is not None:
        kw["min_tcp_clear"] = max(float(sc["min_tcp_clear"]), float(kw.get("min_tip_clear", 0.0)) + fpt)
    elif "min_tip_clear" in kw:
        kw["min_tcp_clear"] = max(0.01, kw["min_tip_clear"] + fpt)
    if sc.get("body_table_clear") is not None:
        kw["body_table_clear"] = float(sc["body_table_clear"])
    if sc.get("use_tip_slack") is not None:
        kw["use_tip_slack"] = bool(sc["use_tip_slack"])
    if sc.get("max_dq_tick_deg") is not None:
        kw["max_dq_tick"] = float(np.radians(sc["max_dq_tick_deg"]))
    return SafetyCfg(**kw)


def make_env(a, cell: dict, spec, arms: dict, cams: dict, grippers: dict):
    """Build `FrankaRealEnv` for `--real` streaming or `TabletopRealEnv` for `--shadow` dry-runs."""
    st = cell.get("stream") or {}
    sc = cell.get("safety") or {}
    kw = dict(
        time_scale=a.time_scale,
        safety=safety_cfg(cell),
        instruction=a.instruction,
        grippers=grippers,
        locked_arms=a.locked,
    )
    if a.real and not st.get("legacy", False):
        return FrankaRealEnv(
            spec,
            arms,
            cams,
            RS.env_cell_dict(cell),
            lookahead=st.get("lookahead_s", 0.06),
            adapt_period=st.get("adapt_period", True),
            control=st.get("control", "velocity"),
            kp=st.get("kp", 4.0),
            vmax=st.get("vmax", 1.0),
            vff_tau=st.get("vff_tau", 0.06),
            smooth_tau=st.get("smooth_tau", 0.16),
            ramp_k=st.get("ramp_k", 1.15),
            n_stages=st.get("n_stages", 3),
            duration_ms=st.get("duration_ms", 120),
            vel_brake_band=sc.get("vel_brake_band", 0.035),
            vel_brake_gain=sc.get("vel_brake_gain", 5.0),
            vel_horizon_s=sc.get("vel_horizon_s", 0.12),
            **kw,
        )
    return TabletopRealEnv(spec, arms, cams, RS.env_cell_dict(cell), **kw)
