"""Comprehensive offline unit & end-to-end `--shadow` test suite for `ultra_lavira_marvin`.

Requires ZERO GPU, ZERO real robot hardware, ZERO live cameras, and ZERO network access.

Run with:
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest -v tests/test_offline.py
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
import unittest
from unittest import mock
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

import numpy as np

from ultra_lavira_marvin.hw import (
    MARVIN_M6_CCS_40,
    Chain,
    RealMarvinEnv,
    SafetyCfg,
    SafetyLayer,
    decode_dm_mit_payload,
    encode_dm_mit_payload,
    from_cell,
    load_cell,
    nv12_to_rgb,
    project_wrist_coupled,
    resolve_asset_path,
    rgb_to_nv12,
    rot_to_pitch_yaw_deg,
    tool_R,
    wrist_coupled_deg,
    wrist_coupled_val,
)
from ultra_lavira_marvin.perception import (
    SceneIdentityTracker,
    SoMTracker,
    TrackTarget,
    VoxelGeom,
    WorkspaceConfig,
    annotate_som,
    classify_vertical_hollow_3d,
    estimate_thin_object_on_table,
    extract_object_geometry,
    fit_table_plane_points,
    select_grasp_slice,
)
from ultra_lavira_marvin.planning import (
    PROFILE_COMPLIANT,
    PROFILE_FRAGILE,
    PROFILE_INSERTION,
    PROFILE_RIGID,
    CollisionWorldManager,
    ContactMode,
    CuRoboMarvinIK,
    DescentReviewer,
    JointTrackingMonitor,
    Limits,
    SmoothTrajectory,
    TouchZoneRebaseState,
    estimate_tcp_ext_force,
    execute_compliant_vertical_lower,
    resample_trajectory,
    select_force_profile,
    solve_vertical_dls_chain,
    solve_vertical_dls_step,
    update_touch_zone_rebase,
)
from ultra_lavira_marvin.planning.curobo_ik import _load_robot_dict
from ultra_lavira_marvin.runtime import (
    FailureCode,
    ManipSkillExecutor,
    MarvinRuntime,
    NullTelemetryHooks,
    PreemptToken,
    RecoveryAction,
    RecoveryPolicy,
    RuntimeState,
    ShadowMarvinEnv,
    SkillContext,
    StubVLMPlanner,
    classify_failure,
    compose_mid_execution_goal,
    is_explicit_cancel_or_replace,
)
from ultra_lavira_marvin.ui import (
    BrowserTTSBackend,
    LocalASREngine,
    MarvinHUDServer,
    SpeechSegmenter,
    is_stop_command,
)
from ultra_lavira_marvin.vlm import (
    DEFAULT_SKILL_SPECS,
    GENERIC_SKILLS,
    UNIFIED_SYSTEM_PROMPT,
    Decision,
    HandState,
    LedgerStep,
    OpenAIVLMClient,
    OutputGate,
    SceneStateContract,
    TaskLedger,
    UnifiedVLMPlanner,
    compute_height_above_table_cm,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_CELL_PATH = REPO_ROOT / "config" / "marvin_cell.example.json"


def _make_hollow_cup_points(
    center_xy: tuple[float, float],
    table_z: float,
    *,
    r_bot: float = 0.028,
    r_top: float = 0.042,
    height: float = 0.095,
    upside_down: bool = False,
    n_z: int = 24,
    n_theta: int = 40,
) -> np.ndarray:
    cx, cy = float(center_xy[0]), float(center_xy[1])
    pts: list[np.ndarray] = []
    thetas = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    for z_rel in np.linspace(0.0, height, n_z):
        frac = z_rel / max(height, 1e-6)
        r = (r_top * (1.0 - frac) + r_bot * frac) if upside_down else (r_bot * (1.0 - frac) + r_top * frac)
        pts.append(np.column_stack([cx + r * np.cos(thetas), cy + r * np.sin(thetas), np.full(n_theta, table_z + z_rel)]))
    z_disc = (table_z + height) if upside_down else (table_z + 0.005)
    grid = np.linspace(-r_bot, r_bot, 20)
    gx, gy = np.meshgrid(grid, grid)
    m = (gx * gx + gy * gy) <= (r_bot * 0.96) ** 2
    pts.append(np.column_stack([cx + gx[m], cy + gy[m], np.full(int(m.sum()), z_disc)]))
    return np.vstack(pts)


def _make_lying_cylinder_points(
    center_xy: tuple[float, float], table_z: float, *, length: float = 0.14, radius: float = 0.016, yaw_rad: float = 0.3
) -> np.ndarray:
    cx, cy = float(center_xy[0]), float(center_xy[1])
    ux, uy = math.cos(yaw_rad), math.sin(yaw_rad)
    vx, vy = -uy, ux
    pts = [
        [cx + s * ux + radius * math.cos(phi) * vx, cy + s * uy + radius * math.cos(phi) * vy, table_z + radius * (1.0 + math.sin(phi))]
        for s in np.linspace(-0.5 * length, 0.5 * length, 24)
        for phi in np.linspace(0.0, 2.0 * math.pi, 18, endpoint=False)
    ]
    return np.asarray(pts, dtype=np.float64)


def _make_shadow_runtime(*, objects=None, vision_hz: float = 20.0):
    env = ShadowMarvinEnv(objects=objects)
    ws = WorkspaceConfig(table_z=env.table_z)
    tracker = SoMTracker(workspace=ws, table_z=env.table_z, hand_hold_static_timeout_s=0.35)
    vlm = StubVLMPlanner()
    ik = CuRoboMarvinIK(env.spec, use_curobo=False)
    hooks = NullTelemetryHooks(record_events=True)
    rt = MarvinRuntime(
        env=env, vlm=vlm, tracker=tracker, ik_solver=ik, hooks=hooks,
        workspace=ws, vision_hz=vision_hz, step_sleep_s=0.0,
    )
    return env, tracker, vlm, ik, hooks, rt


def _http_json(url: str, *, method: str = "GET", payload: dict | None = None, timeout: float = 5.0):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    with urlopen(Request(url, data=data, headers=headers, method=method), timeout=timeout) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


# =============================================================================
# 1. Kinematics, Hardware Abstraction & Safety
# =============================================================================


class TestKinematicsAndSafety(unittest.TestCase):
    def setUp(self) -> None:
        self.cell = load_cell(str(EXAMPLE_CELL_PATH))
        self.spec = from_cell(MARVIN_M6_CCS_40, self.cell)
        self.chain = Chain(self.spec)
        self.safety = SafetyLayer(self.spec, table_z=self.spec.table_z)

    def test_cell_loading_codecs_and_fake_env(self) -> None:
        self.assertEqual(len(self.spec.joints), 7)
        self.assertAlmostEqual(self.spec.table_z, float(self.cell["table_z"]), places=4)
        self.assertIn("left", self.spec.q_home_default)
        self.assertIn("right", self.spec.q_home_default)

        dec = decode_dm_mit_payload(encode_dm_mit_payload(0.8, 0.1, 3.0, 0.12, 0.25))
        self.assertIn("tau", dec)
        rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
        self.assertEqual(nv12_to_rgb(rgb_to_nv12(rgb), 32, 32).shape, (32, 32, 3))

        env = RealMarvinEnv(cell_path=str(EXAMPLE_CELL_PATH), fake=True)
        try:
            self.assertEqual(env.read_q("left").shape, (7,))
            env.set_grip("left", 0.04)
            env.stop()
            self.assertTrue(env.is_stopped())
            env.clear_stop()
            self.assertFalse(env.is_stopped())
        finally:
            env.close()

    def test_fk_jacobian_finite_difference_match(self) -> None:
        eps = 1e-6
        for arm in ("left", "right"):
            q = np.asarray(self.spec.q_home_default[arm], dtype=np.float64)
            J_ana = self.chain.jacobian(arm, q, at_tcp=True)
            self.assertEqual(J_ana.shape, (6, 7))
            p0, R0 = self.chain.tcp_pose(arm, q)
            J_num = np.zeros((6, 7), dtype=np.float64)
            for j in range(7):
                qp, qm = q.copy(), q.copy()
                qp[j] += eps
                qm[j] -= eps
                pp, Rp = self.chain.tcp_pose(arm, qp)
                pm, Rm = self.chain.tcp_pose(arm, qm)
                J_num[:3, j] = (pp - pm) / (2.0 * eps)
                dR = Rp @ Rm.T
                J_num[3:, j] = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (4.0 * eps)
            self.assertLess(float(np.max(np.abs(J_ana - J_num))), 1e-4)
            np.testing.assert_allclose(self.chain.tcp_to_vlink6(p0, R0), self.chain.fk(arm, q), atol=1e-9)

    def test_dls_ik_round_trip_both_arms(self) -> None:
        R_down = tool_R(90.0, 0.0, 0.0)
        pitch_out, yaw_out = rot_to_pitch_yaw_deg(R_down)
        self.assertAlmostEqual(pitch_out, 90.0, delta=0.5)
        self.assertAlmostEqual(yaw_out, 0.0, delta=0.5)
        for arm, target_xyz in (
            ("left", np.array([-0.18, -0.22, self.spec.table_z + 0.14])),
            ("right", np.array([0.18, -0.22, self.spec.table_z + 0.14])),
        ):
            q_sol, err = self.chain.dls_ik(arm, target_xyz, R_down, q0=np.asarray(self.spec.q_home_default[arm], float))
            self.assertIsNotNone(q_sol, f"dls_ik failed on {arm}")
            self.assertLess(err, 0.015, f"{arm} dls_ik err={err}")
            pos, R = self.chain.tcp_pose(arm, q_sol)
            self.assertLess(float(np.linalg.norm(pos - target_xyz)), 2e-3)
            self.assertTrue(self.chain.in_limits(q_sol))
            self.assertTrue(self.chain.above_table(arm, q_sol, 0.0))
            self.assertLess(float(np.linalg.norm(R[:, 0] - R_down[:, 0])), 0.02)

    def test_safety_layer_diamond_coupling_and_table_workspace(self) -> None:
        q_home_l = np.asarray(self.spec.q_home_default["left"], dtype=np.float64)
        ok, reason = self.safety.check_pose("left", q_home_l)
        self.assertTrue(ok, f"Home pose rejected: {reason}")

        # J6=50 deg, J7=70 deg is within per-joint limits but violates J6/J7 bevel diamond (>104 deg)
        q_bad = q_home_l.copy()
        q_bad[5], q_bad[6] = np.radians(50.0), np.radians(70.0)
        self.assertGreater(wrist_coupled_deg(q_bad), 105.0)
        ok_w, why_w = self.safety.check_pose("left", q_bad)
        self.assertFalse(ok_w)
        self.assertIn("wrist_couple", why_w)

        k = float(self.spec.wrist_couple_k)
        lim = float(self.spec.wrist_couple_fw_rad - self.safety.cfg.joint_margin)
        self.assertLessEqual(wrist_coupled_val(project_wrist_coupled(q_bad, lim, k=k), k), lim + 1e-6)
        q_filt = self.safety.filter("left", q_bad, q_home_l, dt=0.05)
        self.assertLessEqual(wrist_coupled_val(q_filt, k), lim + 1e-5)

        q_nan = q_home_l.copy()
        q_nan[2] = float("nan")
        out_nan, why_nan = self.safety.filter({"left": q_nan}, {"left": q_home_l})
        np.testing.assert_allclose(out_nan["left"], q_home_l)
        self.assertTrue(any("nonfinite" in r for r in why_nan))

        tight = SafetyLayer(self.spec, SafetyCfg(box_hi=(0.95, 0.70, self.spec.table_z + 0.05), max_dq_tick=np.radians(45.0)), table_z=self.spec.table_z)
        q_shift = q_home_l.copy()
        q_shift[1] += np.radians(2.0)
        out_box, why_box = tight.filter({"left": q_shift}, {"left": q_home_l})
        np.testing.assert_allclose(out_box["left"], q_home_l)
        self.assertTrue(any("tcp_out" in r for r in why_box))


# =============================================================================
# 2. Planning (`vertical_dls`, `ForceProfile`, `CuRoboMarvinIK` CPU fallback)
# =============================================================================


class TestPlanning(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = MARVIN_M6_CCS_40
        self.chain = Chain(self.spec)
        self.safety = SafetyLayer(self.spec, table_z=self.spec.table_z)

    def test_vertical_dls_lift_and_lower_straight_xy(self) -> None:
        R_down = tool_R(90.0, 0.0, 0.0)
        p_hi = np.array([-0.18, -0.22, self.spec.table_z + 0.18])
        p_lo = np.array([-0.18, -0.22, self.spec.table_z + 0.06])
        q_hi, err = self.chain.dls_ik("left", p_hi, R_down, q0=np.asarray(self.spec.q_home_default["left"], float))
        self.assertIsNotNone(q_hi)
        self.assertLess(err, 0.01)

        self.assertIsNotNone(
            solve_vertical_dls_step(self.chain, "left", p_hi - [0.0, 0.0, 0.01], R_down, q_hi, spec=self.spec, safety=self.safety)
        )
        q_dn, wps_dn = solve_vertical_dls_chain(
            self.chain, "left", p_hi, p_lo, R_down, q_hi, spec=self.spec, safety=self.safety, max_seg_dz=0.01
        )
        self.assertIsNotNone(q_dn)
        self.assertGreaterEqual(len(wps_dn), 10)
        for q_wp in wps_dn:
            pos, _ = self.chain.tcp_pose("left", q_wp)
            self.assertLess(float(np.linalg.norm(pos[:2] - p_hi[:2])), 2e-3)
            self.assertTrue(self.chain.in_limits(q_wp))

        q_up, _ = solve_vertical_dls_chain(
            self.chain, "left", p_lo, p_hi, R_down, q_dn, spec=self.spec, safety=self.safety, max_seg_dz=0.01
        )
        self.assertIsNotNone(q_up)
        self.assertLess(float(np.linalg.norm(self.chain.tcp_pose("left", q_up)[0] - p_hi)), 2e-3)

    def test_estimate_tcp_ext_force_and_tz_rebase(self) -> None:
        q0 = np.asarray(self.spec.q_home_default["left"], dtype=np.float64)
        J_v = self.chain.jacobian("left", q0, at_tcp=True)[:3, :]
        f_true = np.array([1.2, -0.8, 5.5])
        np.testing.assert_allclose(estimate_tcp_ext_force(self.chain, "left", q0, J_v.T @ f_true), f_true, atol=0.35)

        st = TouchZoneRebaseState()
        tau_base = np.zeros(7)
        target_z = self.spec.table_z + 0.03
        tau_base, in_tz, reb = update_touch_zone_rebase(
            st, tcp_z=target_z + 0.06, target_z=target_z, tau_now=np.full(7, 0.4), tau_base=tau_base,
            fz_abs=0.5, fxy_norm=0.4, w_tau=0.3, fz_threshold=4.2, w_threshold=1.6,
            touch_zone_m=0.035, table_z=self.spec.table_z,
        )
        self.assertFalse(in_tz)
        self.assertFalse(reb)
        self.assertGreater(float(tau_base[0]), 0.1)

        tau_entry = np.full(7, 0.9)
        tau_base, in_tz, reb = update_touch_zone_rebase(
            st, tcp_z=target_z + 0.034, target_z=target_z, tau_now=tau_entry, tau_base=tau_base,
            fz_abs=0.9, fxy_norm=0.5, w_tau=0.4, fz_threshold=4.2, w_threshold=1.6,
            touch_zone_m=0.035, table_z=self.spec.table_z,
        )
        self.assertTrue(in_tz and reb)
        np.testing.assert_allclose(tau_base, tau_entry)

        tau_base2, in_tz2, reb2 = update_touch_zone_rebase(
            st, tcp_z=target_z + 0.020, target_z=target_z, tau_now=np.full(7, 2.0), tau_base=tau_base,
            fz_abs=5.0, fxy_norm=0.5, w_tau=1.8, fz_threshold=4.2, w_threshold=1.6,
            touch_zone_m=0.035, table_z=self.spec.table_z,
        )
        self.assertTrue(in_tz2)
        self.assertFalse(reb2)
        np.testing.assert_allclose(tau_base2, tau_entry)

    def test_compliant_vertical_lower_soft_touchdown_and_force_profile(self) -> None:
        self.assertEqual(select_force_profile({"is_fragile": True}), PROFILE_FRAGILE)
        self.assertEqual(select_force_profile({"is_hollow_container": True}), PROFILE_COMPLIANT)
        self.assertEqual(select_force_profile(mode=ContactMode.INSERTION), PROFILE_INSERTION)
        self.assertEqual(select_force_profile(None), PROFILE_RIGID)

        env = ShadowMarvinEnv()
        R_down = tool_R(90.0, 0.0, 0.0)
        p_start = np.array([-0.18, -0.22, env.table_z + 0.16])
        p_target = np.array([-0.18, -0.22, env.table_z + 0.04])
        q_start, _ = env.chain.dls_ik("left", p_start, R_down, q0=env.read_q("left"))
        self.assertIsNotNone(q_start)
        env.step_joints("left", q_start)

        def _make_torque_fn(z_trig: float, fz_val: float):
            def _fn():
                qn = env.read_q("left")
                if env.chain.tcp_pose("left", qn)[0][2] <= z_trig:
                    return env.chain.jacobian("left", qn, at_tcp=True)[:3, :].T @ np.array([0.0, 0.0, fz_val])
                return np.zeros(7)
            return _fn

        res = execute_compliant_vertical_lower(
            env, "left", p_start, p_target, R_down, q_start, profile=PROFILE_COMPLIANT,
            touch_zone_m=0.04, step_dz=0.005, read_torque_fn=_make_torque_fn(env.table_z + 0.068, PROFILE_COMPLIANT.touchdown_fz_n + 2.5),
        )
        self.assertTrue(res.ok and res.landed and res.tz_rebased)
        self.assertGreater(float(res.final_tcp[2]), float(p_target[2]) + 0.01)

        env.step_joints("left", q_start)
        res_ex = execute_compliant_vertical_lower(
            env, "left", p_start, p_target, R_down, q_start, profile=PROFILE_FRAGILE,
            step_dz=0.008, read_torque_fn=_make_torque_fn(env.table_z + 0.12, PROFILE_FRAGILE.fz_limit_n + 15.0),
        )
        self.assertFalse(res_ex.ok)
        self.assertEqual(res_ex.reason, "contact_profile_excess")

    def test_curobo_ik_cpu_fallback_and_relative_assets(self) -> None:
        for arm in ("left", "right"):
            yml_path = resolve_asset_path(f"marvin_{arm}_curobo.yml")
            urdf_path = resolve_asset_path(f"marvin_{arm}.urdf")
            self.assertTrue(os.path.isfile(yml_path) and os.path.isfile(urdf_path))

            robot_cfg, kin = _load_robot_dict(yml_path, load_meshes=False)
            self.assertFalse(robot_cfg["load_meshes"])
            self.assertEqual(kin["mesh_link_names"], [])
            self.assertEqual(Path(kin["urdf_path"]).name, f"marvin_{arm}.urdf")
            self.assertEqual(Path(kin["asset_root_path"]).resolve(), Path(yml_path).resolve().parent)

            urdf_text = Path(urdf_path).read_text(encoding="utf-8")
            self.assertNotIn("<mesh", urdf_text.lower())
            root = ET.fromstring(urdf_text)
            jnames = {j.attrib.get("name") for j in root.findall("joint")}
            for idx in range(1, 8):
                self.assertIn(f"joint{idx}", jnames)

        with mock.patch.dict("sys.modules", {"curobo": None, "curobo.inverse_kinematics": None}):
            ik = CuRoboMarvinIK(self.spec, use_curobo=True, load_meshes=False)
        self.assertFalse(ik.available)
        self.assertEqual(ik.backend, "cpu_dls")

        p_tgt = np.array([-0.18, -0.22, self.spec.table_z + 0.14])
        q_sol = ik.solve_tcp("left", p_tgt, tool_R(90.0, 0.0, 0.0), np.asarray(self.spec.q_home_default["left"]))
        self.assertIsNotNone(q_sol)
        self.assertLess(float(np.linalg.norm(self.chain.tcp_pose("left", q_sol)[0] - p_tgt)), 3e-3)

        CollisionWorldManager(ik, table_z=self.spec.table_z).sync(
            [{"name": "obs_1", "center": [0.0, -0.22, self.spec.table_z + 0.04], "half": [0.03, 0.03, 0.04]}]
        )
        traj = SmoothTrajectory.from_waypoints([np.zeros(7), np.full(7, 0.1)], max_dq=0.05)
        self.assertGreater(traj.duration, 0.0)
        self.assertEqual(traj.at(0.5 * traj.duration).shape, (7,))
        self.assertGreaterEqual(len(resample_trajectory([np.zeros(7), np.full(7, 0.2)], max_dq=0.05)), 4)
        self.assertIsNotNone(JointTrackingMonitor())
        lim = Limits(4.5, 1.8, 0.04, self.spec.table_z + 0.03, self.spec.table_z + 0.01, 28.0, 5.5, 16.0, 40.0)
        self.assertIsNotNone(DescentReviewer(self.chain, "left", np.zeros(7), lim))


# =============================================================================
# 3. Perception (`SoMTracker`, `object_geometry`, `VoxelGeom`, `SceneIdentityTracker`)
# =============================================================================


class TestPerception(unittest.TestCase):
    def test_table_plane_som_extraction_tracking_and_hand_hold(self) -> None:
        rng = np.random.default_rng(7)
        xs, ys = rng.uniform(-0.35, 0.35, 600), rng.uniform(-0.35, 0.05, 600)
        zs = 0.012 * xs - 0.008 * ys + 0.766 + rng.normal(0.0, 0.001, 600)
        (a, b, c), rms = fit_table_plane_points(np.column_stack([xs, ys, zs]), nominal_table_z=0.766)
        self.assertAlmostEqual(a, 0.012, delta=0.002)
        self.assertAlmostEqual(b, -0.008, delta=0.002)
        self.assertAlmostEqual(c, 0.766, delta=0.002)
        self.assertLess(rms, 0.003)

        env = ShadowMarvinEnv()
        tracker = SoMTracker(workspace=WorkspaceConfig(table_z=env.table_z), table_z=env.table_z, hand_hold_static_timeout_s=0.12)
        obs0 = env.get_obs()
        snap = tracker.extract(obs0, render=True)
        self.assertGreaterEqual(len(snap.proposals), 4)
        self.assertIsNotNone(snap.som_rgb)
        self.assertEqual(annotate_som(snap.rgb, snap.proposals).shape, snap.rgb.shape)

        red_obj = env.get_object("red_block")
        red_prop = min(snap.proposals, key=lambda p: float(np.linalg.norm(p.center_xyz[:2] - red_obj.xyz[:2])))
        target = TrackTarget.from_proposal(red_prop)
        ref0 = target.track_ref_xyz()
        target_shifted = TrackTarget.from_proposal(red_prop)
        target_shifted.xyz = target_shifted.xyz + np.array([0.05, -0.04, 0.0])
        np.testing.assert_allclose(target_shifted.track_ref_xyz()[:2], target_shifted.raw_track_xy, atol=1e-9)

        self.assertEqual(tracker.update_track(obs0, target).kind, "ok")

        move_info = env.move_object("red_block", dx=0.06, dy=0.03)
        self.assertTrue(move_info["ok"])
        obs_moved = env.get_obs()
        ev_moved = None
        for _ in range(4):
            ev_moved = tracker.update_track(obs_moved, target)
            if ev_moved.kind == "retarget":
                break
        self.assertEqual(ev_moved.kind, "retarget")
        self.assertLess(float(np.linalg.norm(np.asarray(ev_moved.new_xyz[:2]) - np.asarray(move_info["new_xy"]))), 0.03)
        self.assertGreater(float(np.linalg.norm(ev_moved.new_xyz[:2] - ref0[:2])), 0.03)

        # Human-hand intrusion detection (both primed and unprimed fresh tracker!) + static timeout release
        env.inject_hand_intrusion(True, target_xyz=red_obj.xyz)
        obs_hand = env.get_obs()
        self.assertTrue(tracker.detect_hand_intrusion(obs_hand, target=target)[0])
        self.assertEqual(tracker.update_track(obs_hand, target).kind, "hand_hold")
        fresh_tracker = SoMTracker(workspace=WorkspaceConfig(table_z=env.table_z), table_z=env.table_z)
        self.assertEqual(fresh_tracker.update_track(obs_hand, target).kind, "hand_hold")

        time.sleep(0.18)
        self.assertNotEqual(tracker.update_track(obs_hand, target).kind, "hand_hold")
        env.inject_hand_intrusion(False)
        self.assertFalse(tracker.detect_hand_intrusion(env.get_obs(), target=None)[0])

    def test_object_geometry_grasp_slice_thin_and_scale_invariant_hollow(self) -> None:
        tz = 0.766
        T_wc = np.array(
            [[1, 0, 0, 0], [0, -0.90630779, 0.42261826, -0.52], [0, -0.42261826, -0.90630779, 1.25], [0, 0, 0, 1]],
            dtype=np.float64,
        )
        for scale in (0.7, 1.0, 1.4):
            pts_up = _make_hollow_cup_points((0.10, -0.20), tz, r_bot=0.026 * scale, r_top=0.042 * scale, height=0.095 * scale)
            r_up = classify_vertical_hollow_3d(pts_up, tz, T_wc=T_wc)
            self.assertEqual(r_up["pose"], "upright")
            self.assertTrue(r_up["is_hollow"] and r_up["open_top_ring"])

            pts_dn = _make_hollow_cup_points(
                (0.10, -0.20), tz, r_bot=0.026 * scale, r_top=0.042 * scale, height=0.095 * scale, upside_down=True
            )
            r_dn = classify_vertical_hollow_3d(pts_dn, tz, T_wc=T_wc)
            self.assertEqual(r_dn["pose"], "upside_down")
            self.assertTrue(r_dn["is_hollow"])

        self.assertEqual(classify_vertical_hollow_3d(_make_lying_cylinder_points((0.0, -0.20), tz), tz, T_wc=T_wc)["pose"], "lying")

        wide_cup = _make_hollow_cup_points((0.0, -0.20), tz, r_bot=0.022, r_top=0.046, height=0.10)
        sl = select_grasp_slice(wide_cup, tz, max_grip_w=0.072)
        self.assertTrue(sl.ok)
        self.assertLessEqual(sl.width_m, 0.072)
        self.assertGreater(sl.z_m, tz)
        self.assertGreater(extract_object_geometry(wide_cup, tz, T_wc=T_wc).height_m, 0.08)

        # Pure geometric slender-object ray-table intersection under zero depth
        env = ShadowMarvinEnv()
        obs = env.get_obs()
        cam = obs["vision"]["cam_head"]
        K = np.asarray(cam["intrinsic_matrix"], dtype=np.float64)
        T_cv = np.asarray(cam["extrinsic_matrix"], dtype=np.float64) @ np.diag([1.0, -1.0, -1.0, 1.0])
        pen = env.get_object("yellow_pen")
        h_img, w_img = cam["color"].shape[:2]
        ux, uy = math.cos(pen.yaw_rad), math.sin(pen.yaw_rad)
        vx, vy = -uy, ux
        mask = np.zeros((h_img, w_img), dtype=bool)
        for s in np.linspace(-pen.half[0], pen.half[0], 60):
            for t in np.linspace(-pen.half[1], pen.half[1], 7):
                pw = np.array([pen.xyz[0] + s * ux + t * vx, pen.xyz[1] + s * uy + t * vy, env.table_z + 0.008])
                pc = T_cv[:3, :3].T @ (pw - T_cv[:3, 3])
                u, v = int(round(K[0, 0] * pc[0] / pc[2] + K[0, 2])), int(round(K[1, 1] * pc[1] / pc[2] + K[1, 2]))
                if 0 <= u < w_img and 0 <= v < h_img:
                    mask[max(0, v - 1) : min(h_img, v + 2), max(0, u - 1) : min(w_img, u + 2)] = True
        thin = estimate_thin_object_on_table(mask, np.zeros((h_img, w_img), np.float32), K, T_cv, env.table_z)
        self.assertTrue(thin["ok"] and thin["triggered"])
        self.assertLess(float(np.linalg.norm(thin["center_xyz"][:2] - pen.xyz[:2])), 0.02)
        self.assertGreater(thin["length_m"], 0.08)

        dense_cup = _make_hollow_cup_points((0.10, -0.20), tz, r_bot=0.032, r_top=0.044, height=0.095, n_z=36, n_theta=72)
        vg = VoxelGeom.from_points(dense_cup)
        self.assertGreater(vg.top_z(), tz + 0.08)
        ops = vg.openings()
        self.assertGreaterEqual(len(ops), 1)
        self.assertIn("xy", ops[0])

        snap = SoMTracker(workspace=WorkspaceConfig(table_z=env.table_z), table_z=env.table_z).extract(obs, render=False)
        self.assertEqual(len(SceneIdentityTracker().update(snap.proposals)), len(snap.proposals))


# =============================================================================
# 4. VLM Layer (`SceneStateContract`, `OutputGate`, `TaskLedger`, `UnifiedVLMPlanner`)
# =============================================================================


class TestVLMLayer(unittest.TestCase):
    def test_scene_state_contract_and_height_helper(self) -> None:
        self.assertAlmostEqual(compute_height_above_table_cm(0.846, None, 0.766), 8.0, places=1)
        env = ShadowMarvinEnv()
        snap = SoMTracker(workspace=WorkspaceConfig(table_z=env.table_z), table_z=env.table_z).extract(env.get_obs(), render=False)
        ledger = TaskLedger(instruction="Stack red block on blue block")
        contract = SceneStateContract.build(
            head_rgb=snap.rgb, proposals=snap.proposals,
            hands={"left": HandState(arm="left", holding=""), "right": HandState(arm="right", holding="")},
            local_table_z=env.table_z, active_task=ledger.instruction, ledger=ledger,
        )
        self.assertIn("Stack red block on blue block", contract.to_prompt_text())
        self.assertEqual(len(contract.to_dict()["objects"]), len(snap.proposals))

    def test_output_gate_structural_only_all_skills_zero_persona_rejection(self) -> None:
        gate = OutputGate(skill_specs=DEFAULT_SKILL_SPECS)
        for case in (
            {"intent": "execute", "skill": "pick_and_place", "target_id": 1, "dest_id": 2, "reply": "Moving item 1 to 2."},
            {"intent": "execute", "skill": "stack", "target_id": 1, "dest_id": 2, "reply": "好的，马上叠起来。"},
            {"intent": "execute", "skill": "cover", "target_id": 3, "dest_id": 2},
            {"intent": "execute", "skill": "insert_upright", "target_id": 4, "dest_id": 5},
            {"intent": "execute", "skill": "place_at", "target_id": 1, "dest_xy": [0.1, -0.2], "dest_yaw_deg": 45.0},
            {"intent": "execute", "skill": "flip_upside_down", "target_id": 3},
            {"intent": "execute", "skill": "set_upright", "target_id": 3},
            {"intent": "execute", "skill": "look_at", "params": {"where": "left"}},
            {"intent": "done", "skill": "done", "done": True, "reply": "All finished!"},
        ):
            res = gate.check(case)
            self.assertTrue(res.ok, f"Expected valid for {case}, got {res.violations}")

        self.assertFalse(gate.check({"intent": "execute", "skill": "unknown_skill", "target_id": 1}).ok)
        self.assertFalse(gate.check({"intent": "execute", "skill": "stack", "target_id": 1}).ok)
        self.assertFalse(gate.check({"intent": "execute", "skill": "stack", "target_id": 2, "dest_id": 2}).ok)
        for reply in ("Sure thing!", "没问题，立刻执行。", ""):
            self.assertTrue(gate.check({"intent": "execute", "skill": "place_at", "target_id": 1, "reply": reply}).ok)

    def test_task_ledger_explicit_dag_prerequisites_only(self) -> None:
        self.assertTrue(TaskLedger(instruction="cover target").check_prerequisites("cover")[0])
        ledger = TaskLedger(instruction="stack then cover")
        ledger.plan_steps([LedgerStep(step_id="s1", skill="stack"), LedgerStep(step_id="s2", skill="cover", requires=["s1"])])
        self.assertFalse(ledger.check_prerequisites("cover")[0])
        gate = OutputGate()
        self.assertFalse(gate.check({"intent": "execute", "skill": "cover", "target_id": 3, "dest_id": 2}, ledger=ledger).ok)
        ledger.start_step("stack", step_id="s1")
        ledger.mark_verified("s1", "stacked")
        self.assertTrue(ledger.check_prerequisites("cover")[0])
        self.assertTrue(gate.check({"intent": "execute", "skill": "cover", "target_id": 3, "dest_id": 2}, ledger=ledger).ok)

    def test_unified_vlm_planner_json_parsing_and_clean_prompt(self) -> None:
        for sk in GENERIC_SKILLS:
            self.assertIn(sk, UNIFIED_SYSTEM_PROMPT)
        self.assertIn("English", UNIFIED_SYSTEM_PROMPT)
        self.assertIn("Chinese", UNIFIED_SYSTEM_PROMPT)
        self.assertIn("MERGE", UNIFIED_SYSTEM_PROMPT)

        payload = json.dumps({
            "reasoning": "Place block 1 onto target coordinates with 30 degree yaw.",
            "intent": "execute", "reply": "Placing the block now.",
            "normalized_instruction": "Place red block at (0.10, -0.20) rotated 30 deg",
            "skill": "place_at", "subtask": "move red block",
            "target_id": 1, "dest_id": None, "dest_xy": [0.10, -0.20], "dest_yaw_deg": 30.0,
            "targets": [{"role": "object", "som_id": 1, "box_2d": [100, 200, 180, 280], "name": "red block", "pose": "upright"}],
            "params": {"rotate_deg": 30.0}, "done": False,
        })
        client = OpenAIVLMClient(
            url="http://offline.local/v1", model="offline-test-vlm", api_key="test-token",
            transport_fn=lambda _body: {
                "choices": [{"message": {"content": f"```json\n{payload}\n```"}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45},
            },
        )
        planner = UnifiedVLMPlanner(client=client)
        env = ShadowMarvinEnv()
        snap = SoMTracker(workspace=WorkspaceConfig(table_z=env.table_z), table_z=env.table_z).extract(env.get_obs(), render=False)
        dec = planner.plan("Place red block at (0.10, -0.20) rotated 30 deg", snap)
        self.assertIsInstance(dec, Decision)
        self.assertEqual((dec.intent, dec.skill, dec.target_id), ("execute", "place_at", 1))
        self.assertEqual(dec.dest_xy, (0.10, -0.20))
        self.assertAlmostEqual(dec.dest_yaw_deg, 30.0, places=2)
        self.assertEqual(planner.plan("停一下", snap).intent, "stop")
        self.assertEqual(planner.plan("go home", snap).intent, "home")


# =============================================================================
# 5. Runtime & Skills End-to-End `--shadow` Smoke Tests
# =============================================================================


class TestRuntimeShadowE2E(unittest.TestCase):
    def test_task1_stack_and_cover_with_auto_flip(self) -> None:
        env, _tr, _vlm, _ik, _hk, rt = _make_shadow_runtime()
        rt.start()
        try:
            res = rt.run_command_sync("Stack the red block on the blue block and cover them with the green cup", timeout_s=25.0)
            self.assertTrue(res["ok"], f"Task 1 failed: {res}")
            self.assertEqual(rt.get_status()["state"], RuntimeState.IDLE.value)
            red, blue, cup = env.get_object("red_block"), env.get_object("blue_block"), env.get_object("green_cup")
            self.assertLess(float(np.linalg.norm(red.xyz[:2] - blue.xyz[:2])), 0.05)
            self.assertGreater(red.xyz[2], blue.xyz[2] + 0.02)
            self.assertLess(float(np.linalg.norm(cup.xyz[:2] - blue.xyz[:2])), 0.06)
            self.assertEqual(cup.pose, "upside_down")
        finally:
            rt.close()

    def test_task1_mid_execution_steering_retarget_and_hand_hold(self) -> None:
        self.assertFalse(is_explicit_cancel_or_replace("actually cover with the green cup instead"))
        self.assertTrue(is_explicit_cancel_or_replace("cancel that and start over"))
        self.assertTrue(is_explicit_cancel_or_replace("算了，换个任务"))
        merged, kept = compose_mid_execution_goal("stack red block on blue block and cover with cup", "put red block on top first")
        self.assertTrue(kept and "adjustment:" in merged)
        replaced, kept2 = compose_mid_execution_goal("stack red block", "cancel that, go home")
        self.assertFalse(kept2)
        self.assertEqual(replaced, "cancel that, go home")

        # Live hand-hold pause/resume, mid-execution steering, and SoMTracker -> PreemptToken retarget propagation
        env, tracker, _vlm, _ik, _hk, rt = _make_shadow_runtime(vision_hz=30.0)
        tracker.hand_hold_static_timeout_s = 2.0
        rt.skill_ctx.step_sleep_s = 0.012
        rt.start()
        try:
            self.assertTrue(rt.submit_utterance("Stack the red block on the blue block and cover them with the green cup")["ok"])
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and rt.get_status()["state"] != RuntimeState.EXECUTING.value:
                time.sleep(0.01)

            env.inject_hand_intrusion(True, target_xyz=env.get_object("red_block").xyz)
            saw_hh = False
            deadline_hh = time.monotonic() + 2.0
            while time.monotonic() < deadline_hh:
                if rt.preempt.is_hand_hold() or rt.get_status()["state"] == RuntimeState.HAND_HOLD.value:
                    saw_hh = True
                    break
                time.sleep(0.02)
            self.assertTrue(saw_hh, "Vision loop did not enter HAND_HOLD on synthetic hand intrusion")
            env.inject_hand_intrusion(False)
            deadline_clr = time.monotonic() + 2.0
            while time.monotonic() < deadline_clr and rt.preempt.is_hand_hold():
                time.sleep(0.02)
            self.assertFalse(rt.preempt.is_hand_hold())

            self.assertTrue(rt.submit_utterance("keep the red block centered on the blue block")["ok"])
            self.assertTrue(rt.wait_idle(timeout_s=25.0))
            self.assertEqual(rt.get_status()["state"], RuntimeState.IDLE.value)

            # Verify runtime vision loop forwards SoMTracker `retarget` events directly into PreemptToken
            snap_live = tracker.extract(env.get_obs(), render=False)
            blue_live = env.get_object("blue_block")
            p_b = min(snap_live.proposals, key=lambda p: float(np.linalg.norm(p.center_xyz[:2] - blue_live.xyz[:2])))
            rt._set_active_target(TrackTarget.from_proposal(p_b))
            rt._capture_and_update_vision()
            env.move_object("blue_block", dx=0.06, dy=0.02)
            for _ in range(4):
                rt._capture_and_update_vision()
                if rt.preempt.peek_retarget() is not None:
                    break
            self.assertIsNotNone(rt.preempt.peek_retarget(), "Runtime did not forward SoMTracker retarget event")
            rt.preempt.consume_retarget()
            rt._set_active_target(None)
        finally:
            env.inject_hand_intrusion(False)
            rt.close()

        # Dynamic retargeting mid-approach during ManipSkillExecutor.execute_stack
        env2 = ShadowMarvinEnv()
        ws2 = WorkspaceConfig(table_z=env2.table_z)
        tracker2 = SoMTracker(workspace=ws2, table_z=env2.table_z)
        preempt2 = PreemptToken()
        snap2 = tracker2.extract(env2.get_obs(), render=False)
        red2, blue2 = env2.get_object("red_block"), env2.get_object("blue_block")
        p_red = min(snap2.proposals, key=lambda p: float(np.linalg.norm(p.center_xyz[:2] - red2.xyz[:2])))
        p_blue = min(snap2.proposals, key=lambda p: float(np.linalg.norm(p.center_xyz[:2] - blue2.xyz[:2])))
        moved_once = {"done": False}
        orig_step = env2.step_joints

        def _hooked_step(arm, q, grip=None, block=True):
            orig_step(arm, q, grip=grip, block=block)
            if not moved_once["done"]:
                moved_once["done"] = True
                info = env2.move_object("red_block", dx=0.04, dy=0.02)
                if info["ok"]:
                    preempt2.request_retarget({"new_xyz": [info["new_xy"][0], info["new_xy"][1], red2.xyz[2]]})

        env2.step_joints = _hooked_step  # type: ignore[method-assign]
        ex2 = ManipSkillExecutor(SkillContext(
            env=env2, preempt=preempt2, hooks=NullTelemetryHooks(), tracker=tracker2,
            ik_solver=CuRoboMarvinIK(env2.spec, use_curobo=False), workspace=ws2,
        ))
        sk_res = ex2.execute_stack(p_red, p_blue)
        self.assertTrue(sk_res.ok, f"Dynamic retarget stack failed: {sk_res}")
        self.assertGreaterEqual(sk_res.retargets, 1)

    def test_task2_insert_upright(self) -> None:
        env, _tr, _vlm, _ik, _hk, rt = _make_shadow_runtime()
        rt.start()
        try:
            res = rt.run_command_sync("Insert the yellow pen upright into the orange holder", timeout_s=25.0)
            self.assertTrue(res["ok"], f"Task 2 failed: {res}")
            self.assertEqual(rt.get_status()["state"], RuntimeState.IDLE.value)
            pen, holder = env.get_object("yellow_pen"), env.get_object("orange_holder")
            self.assertLess(float(np.linalg.norm(pen.xyz[:2] - holder.xyz[:2])), 0.06)
        finally:
            rt.close()

    def test_task3_general_spatial_arrangement_xy_and_yaw(self) -> None:
        env, _tr, _vlm, _ik, _hk, rt = _make_shadow_runtime()
        rt.start()
        try:
            res = rt.run_command_sync("Place the blue block at (0.12, -0.22) rotated 45 degrees", timeout_s=25.0)
            self.assertTrue(res["ok"], f"Task 3 failed: {res}")
            self.assertEqual(rt.get_status()["state"], RuntimeState.IDLE.value)
            blue = env.get_object("blue_block")
            self.assertLess(float(np.linalg.norm(blue.xyz[:2] - np.array([0.12, -0.22]))), 0.05)
            self.assertGreater(abs(float(np.degrees(blue.yaw_rad))), 10.0)
        finally:
            rt.close()

    def test_cross_arm_relay_look_at_recovery_and_stop_resume_home(self) -> None:
        env = ShadowMarvinEnv()
        ws = WorkspaceConfig(table_z=env.table_z)
        tracker = SoMTracker(workspace=ws, table_z=env.table_z)
        ik = CuRoboMarvinIK(env.spec, use_curobo=False)
        snap = tracker.extract(env.get_obs(), render=False)
        red = env.get_object("red_block")
        p_red = min(snap.proposals, key=lambda p: float(np.linalg.norm(p.center_xyz[:2] - red.xyz[:2])))
        ex = ManipSkillExecutor(SkillContext(env=env, preempt=PreemptToken(), hooks=NullTelemetryHooks(), tracker=tracker, ik_solver=ik, workspace=ws))

        relay_res = ex.execute_place_at(p_red, dest_xy=(0.24, -0.22), yaw_deg=30.0)
        self.assertTrue(relay_res.ok and relay_res.relayed)
        self.assertLess(float(np.linalg.norm(red.xyz[:2] - np.array([0.24, -0.22]))), 0.06)

        look_res = ex.execute_look_at(where="left")
        self.assertTrue(look_res.ok)
        self.assertGreaterEqual(len(ex.ctx.wrist_memory), 1)

        pol = RecoveryPolicy(max_local_retries=2, max_outer_retries=2)
        self.assertEqual(classify_failure("hardware_fault:servo"), FailureCode.HARDWARE_FAULT)
        self.assertEqual(pol.decide_local("hardware_fault:servo", attempt=0).action, RecoveryAction.ABORT_TO_IDLE)
        self.assertEqual(pol.decide_local("needs_flip", attempt=0).action, RecoveryAction.REORIENT_FIRST)
        self.assertEqual(pol.decide_local("opposite_arm_workspace", attempt=0).action, RecoveryAction.RELAY_OTHER_ARM)
        self.assertEqual(pol.decide_local("grasp_empty", attempt=0).action, RecoveryAction.RETRY_LOCAL)
        self.assertEqual(pol.decide_local("grasp_empty", attempt=2).action, RecoveryAction.ABORT_TO_IDLE)
        self.assertEqual(pol.decide_outer("ik_unreachable", consecutive_errors=0).action, RecoveryAction.REPLAN_OUTER)
        self.assertEqual(pol.decide_outer("ik_unreachable", consecutive_errors=2).action, RecoveryAction.ABORT_TO_IDLE)

        class _AlwaysFailVLM:
            def plan(self, utterance, snapshot, **_kw):
                return Decision(intent="execute", skill="stack", target_id=999, dest_id=998, reply="Trying...")

        env_f = ShadowMarvinEnv()
        ws_f = WorkspaceConfig(table_z=env_f.table_z)
        rt_f = MarvinRuntime(
            env=env_f, vlm=_AlwaysFailVLM(), tracker=SoMTracker(workspace=ws_f, table_z=env_f.table_z),
            ik_solver=CuRoboMarvinIK(env_f.spec, use_curobo=False),
            recovery_policy=RecoveryPolicy(max_local_retries=1, max_outer_retries=2), max_steps=4, step_sleep_s=0.0,
        )
        rt_f.start()
        try:
            self.assertFalse(rt_f.run_command_sync("stack missing items", timeout_s=10.0)["ok"])
            self.assertEqual(rt_f.get_status()["state"], RuntimeState.IDLE.value)
        finally:
            rt_f.close()

        _ec, _tc, _vc, _ic, _hc, rt_c = _make_shadow_runtime()
        rt_c.start()
        try:
            self.assertTrue(rt_c.trigger_stop(reason="unit_test")["ok"])
            self.assertEqual(rt_c.get_status()["state"], RuntimeState.STOPPED.value)
            self.assertFalse(rt_c.submit_utterance("stack red block on blue block")["accepted"])
            self.assertTrue(rt_c.trigger_resume()["ok"])
            self.assertEqual(rt_c.get_status()["state"], RuntimeState.IDLE.value)
            self.assertTrue(rt_c.trigger_home()["ok"])
            self.assertTrue(rt_c.wait_idle(timeout_s=10.0))
            self.assertEqual(rt_c.get_status()["state"], RuntimeState.IDLE.value)
        finally:
            rt_c.close()


# =============================================================================
# 6. Web HUD & Voice UI (`MarvinHUDServer`, `LocalASREngine(mock=True)`)
# =============================================================================


class TestWebHUDAndVoiceUI(unittest.TestCase):
    def test_local_asr_engine_mock_and_segmenter(self) -> None:
        self.assertTrue(is_stop_command("stop"))
        self.assertTrue(is_stop_command("停一下"))
        self.assertFalse(is_stop_command("stop, pick the blue block instead"))

        asr = LocalASREngine(mock=True)
        sr = 16000
        t = np.linspace(0.0, 0.5, sr // 2, endpoint=False)
        pcm = (0.3 * np.sin(2.0 * math.pi * 440.0 * t) * 32767.0).astype("<i2").tobytes()
        res = asr.transcribe(pcm, sample_rate=sr)
        self.assertEqual(res.backend, "mock")
        self.assertTrue(bool(res.text.strip()))
        self.assertGreater(res.audio_duration_s, 0.4)

        seg = SpeechSegmenter(sample_rate=sr, mode="ptt", use_silero_gate=False)
        seg.set_ptt(True)
        seg.feed_pcm(pcm)
        committed = seg.set_ptt(False)
        self.assertIsNotNone(committed)
        self.assertGreater(len(committed), sr // 2)

    def test_hud_server_endpoints_ephemeral_port(self) -> None:
        _e, _t, _v, _i, _h, rt = _make_shadow_runtime()
        rt.start()
        server = MarvinHUDServer(
            rt, host="127.0.0.1", port=0, asr_engine=LocalASREngine(mock=True),
            tts_backend=BrowserTTSBackend(), shadow=True,
        )
        port = server.start_background(timeout_s=5.0)
        base = f"http://127.0.0.1:{port}"
        try:
            with urlopen(f"{base}/", timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                html = resp.read().decode("utf-8")
            for tok in ("Ultra-LaViRA", "/stream", "STOP", "RESUME", "HOME"):
                self.assertIn(tok, html)
            self.assertNotIn("cdn.", html.lower())

            with urlopen(f"{base}/frame.jpg", timeout=5.0) as resp:
                self.assertEqual(resp.status, 200)
                self.assertTrue(resp.read().startswith(b"\xff\xd8"))

            code, st = _http_json(f"{base}/api/status")
            self.assertEqual(code, 200)
            self.assertTrue(st["shadow"] and st["mode"] == "shadow" and st["asr_enabled"])

            code_c, body_c = _http_json(f"{base}/api/command", method="POST", payload={"text": "Look at the right side"})
            self.assertEqual(code_c, 200)
            self.assertTrue(body_c["ok"] and rt.wait_idle(timeout_s=15.0))

            self.assertEqual(_http_json(f"{base}/api/stop", method="POST", payload={"reason": "test_stop"})[0], 200)
            self.assertEqual(_http_json(f"{base}/api/status")[1]["state"], RuntimeState.STOPPED.value)
            self.assertEqual(_http_json(f"{base}/api/resume", method="POST", payload={})[0], 200)
            self.assertEqual(_http_json(f"{base}/api/home", method="POST", payload={})[0], 200)
            self.assertTrue(rt.wait_idle(timeout_s=10.0))
        finally:
            server.stop_background(timeout_s=5.0)
            rt.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
