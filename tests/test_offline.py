"""Self-contained CPU-only offline verification suite for Ultra-LaViRA (Franka Panda).

Runs with zero hardware, zero GPU, and zero network access:
  python3 -m unittest -v tests/test_offline.py
  pytest -v tests/test_offline.py
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np

from ultra_lavira.core import ra
from ultra_lavira.core.safety import SafetyCfg, SafetyLayer
from ultra_lavira.detector import perceive_scene
from ultra_lavira.franka import env as FE, robot_spec as RS
from ultra_lavira.franka.kin_franka import Chain7, DlsIK7, Q_READY, SafeHomePlanner, panda_link8_fk_dh
from ultra_lavira.grasp_geom import (
    _is_rimmed_container,
    evaluate_and_rank,
    plan_rim_from_points,
    refine_for_grasp,
)
from ultra_lavira.run_tabletop import parse as parse_cli, run as run_tabletop
from ultra_lavira.som import SomWebServer, render_som
from ultra_lavira.web_ui import UltraLaViRAWebController, _ReuseServer, make_handler

CELL_PATH = RS.resolve("config/franka_cell.example.json")


def _ray_box_depth(
    o_b: np.ndarray,
    d_b: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> np.ndarray:
    """Vectorised slab intersection returning nearest positive `t` (`depth_c`) for each pixel."""
    H, W, _ = d_b.shape
    t_near = np.full((H, W), -np.inf, dtype=np.float64)
    t_far = np.full((H, W), np.inf, dtype=np.float64)
    for axis in range(3):
        dir_a = d_b[..., axis]
        orig_a = float(o_b[axis])
        parallel = np.abs(dir_a) < 1e-9
        safe_d = np.where(parallel, 1.0, dir_a)
        t1 = (lo[axis] - orig_a) / safe_d
        t2 = (hi[axis] - orig_a) / safe_d
        ta = np.minimum(t1, t2)
        tb = np.maximum(t1, t2)
        outside = parallel & ((orig_a < lo[axis]) | (orig_a > hi[axis]))
        ta = np.where(outside, np.inf, np.where(parallel, -np.inf, ta))
        tb = np.where(outside, -np.inf, np.where(parallel, np.inf, tb))
        t_near = np.maximum(t_near, ta)
        t_far = np.minimum(t_far, tb)
    hit = (t_far >= np.maximum(t_near, 0.05)) & np.isfinite(t_near)
    return np.where(hit, np.maximum(t_near, 0.05), np.inf)


def _synth_tabletop_rgbd(
    cell: dict,
    boxes_base: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[int, int, int]]],
    width: int = 640,
    height: int = 480,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render an exact ray-cast synthetic tabletop RGB-D frame using `T_base_cam` from `cell`."""
    K = np.array([[600.0, 0.0, width / 2.0], [0.0, 600.0, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_bc = RS.T_base_cam(cell)
    T_wb = RS.T_world_base(cell)
    T_w_usd = T_wb @ T_bc @ np.diag([1.0, -1.0, -1.0, 1.0])

    uu, vv = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    rays_c = np.stack([(uu - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], np.ones_like(uu)], axis=-1)
    o_b = T_bc[:3, 3]
    d_b = np.einsum("ij,hwj->hwi", T_bc[:3, :3], rays_c)

    tz_b = float(cell.get("table_z_in_base", 0.0))
    depth = np.full((height, width), np.nan, dtype=np.float32)
    valid_tbl = d_b[..., 2] < -1e-4
    t_tbl = np.where(valid_tbl, (tz_b - float(o_b[2])) / np.where(valid_tbl, d_b[..., 2], -1.0), np.inf)
    hit_tbl = valid_tbl & (t_tbl > 0.1) & (t_tbl < 3.5)
    depth[hit_tbl] = t_tbl[hit_tbl].astype(np.float32)

    rgb = np.full((height, width, 3), (185, 178, 168), dtype=np.uint8)
    for lo_t, hi_t, col in boxes_base:
        t_box = _ray_box_depth(o_b, d_b, np.asarray(lo_t, float), np.asarray(hi_t, float))
        closer = np.isfinite(t_box) & (t_box < np.where(np.isfinite(depth), depth, np.inf))
        depth[closer] = t_box[closer].astype(np.float32)
        rgb[closer] = np.asarray(col, dtype=np.uint8)

    return rgb, depth, K, T_w_usd


class TestUltraLaViRAOffline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = RS.load_cell(CELL_PATH)
        cls.spec = RS.spec_from_cell(cls.cell)
        FE.install(cls.spec, ik="dls", cell=cls.cell)

    def test_01_kinematics_fk_ik_and_safe_home(self):
        """Chain7 FK matches closed-form DH, DlsIK7 solves round-trip poses, and SafeHomePlanner validates paths."""
        chain = Chain7(self.spec)
        ik = DlsIK7(self.spec)

        T_wb = RS.T_world_base(self.cell)
        for q in (
            Q_READY,
            Q_READY + np.array([0.25, -0.15, 0.10, 0.20, -0.20, 0.15, 0.30]),
            Q_READY + np.array([-0.30, 0.20, -0.15, -0.10, 0.25, -0.10, -0.25]),
        ):
            T_dh = panda_link8_fk_dh(q)
            T_urdf_w = chain.fk("right", q)
            p_dh_w = (T_wb @ np.r_[T_dh[:3, 3], 1.0])[:3]
            err_mm = float(np.linalg.norm(T_urdf_w[:3, 3] - p_dh_w)) * 1000.0
            self.assertLess(err_mm, 1.5, f"FK mismatch between DH and Chain7: {err_mm:.2f} mm")

        q_seed = Q_READY.copy()
        T_target = chain.fk("right", Q_READY + np.array([0.18, 0.12, -0.05, -0.12, 0.08, 0.14, 0.10]))
        q_sol = ik.solve("right", T_target, q_seed)
        self.assertIsNotNone(q_sol)
        pos_err = float(np.linalg.norm(chain.fk("right", q_sol)[:3, 3] - T_target[:3, 3]))
        self.assertLess(pos_err, 5e-3, f"DlsIK7 position error too high: {pos_err:.5f} m")
        self.assertTrue(np.all(q_sol >= self.spec.q_lo - 1e-6))
        self.assertTrue(np.all(q_sol <= self.spec.q_hi + 1e-6))

        planner = SafeHomePlanner(self.cell, self.spec)
        tcp_ready = planner.tcp_base(Q_READY)
        self.assertGreater(tcp_ready[2], 0.30)
        q_near = planner.solve(np.array([0.46, 0.0, 0.30]), 0.0, Q_READY)
        self.assertIsNotNone(q_near)
        planner.check_path([q_near, Q_READY.copy()], Q_READY, "test_ready_path", n=15)

    def test_02_safety_layer_tabletop_and_margins(self):
        """SafetyLayer passes Q_READY with positive clearance and rejects poses violating the table floor."""
        cfg = SafetyCfg(
            box_lo=(-0.75, -0.75, 0.0),
            box_hi=(0.75, 0.45, 1.70),
            min_tip_clear=0.018,
            min_tcp_clear=0.028,
            body_table_clear=0.018,
            use_tip_slack=False,
        )
        sl = SafetyLayer(self.spec, cfg)
        margin_ready = sl.table_clearance_margin("right", Q_READY)
        self.assertGreater(margin_ready, 0.20, f"Expected generous clearance at Q_READY, got {margin_ready}")

        q_ok, reasons = sl.filter({"right": Q_READY + 0.01}, {"right": Q_READY})
        self.assertEqual(reasons, [])
        self.assertEqual(sl.n_reject, 0)
        self.assertIn("right", q_ok)

        chain = Chain7(self.spec)
        ik = DlsIK7(self.spec)
        T_low = np.eye(4)
        T_low[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
        tcp_low_w = RS.base_to_world(self.cell, [0.46, 0.0, 0.002])
        T_low[:3, 3] = tcp_low_w - T_low[:3, 0] * float(self.spec.tcp_offset)
        q_low = ik.solve("right", T_low, Q_READY)
        self.assertIsNotNone(q_low)
        err = float(np.linalg.norm(chain.fk("right", q_low)[:3, 3] - T_low[:3, 3]))
        self.assertLess(err, 0.02)
        _, reasons_low = sl.filter({"right": q_low}, {"right": q_low})
        self.assertTrue(
            any(("tcp_low" in r or "tip_low" in r or "body_low" in r) for r in reasons_low),
            f"Expected tabletop floor rejection, got reasons={reasons_low}",
        )
        self.assertGreater(sl.n_reject, 0)

    def test_03_va_geometry_contract_and_ra_grasp_planning(self):
        """Verify narrow-waist local grasp refinement, hollow rim detection/planning, and synthetic RGB-D VA->RA."""
        tz = float(RS.TABLE_Z)

        # (A) L-shaped / wide-body object with a 3.6 cm narrow handle protruding in +X
        rng = np.random.default_rng(42)
        body_x = rng.uniform(-0.045, 0.045, 500)
        body_y = rng.uniform(-0.045, 0.045, 500)
        body_z = rng.uniform(tz + 0.005, tz + 0.075, 500)
        handle_x = rng.uniform(0.045, 0.115, 250)
        handle_y = rng.uniform(-0.018, 0.018, 250)
        handle_z = rng.uniform(tz + 0.010, tz + 0.065, 250)
        c_w = RS.base_to_world(self.cell, [0.48, 0.05, 0.0])
        pts_l = np.vstack([
            np.column_stack([body_x + c_w[0], body_y + c_w[1], body_z]),
            np.column_stack([handle_x + c_w[0], handle_y + c_w[1], handle_z]),
        ])
        wide_obj = {
            "id": "wide_handle_0",
            "name": "tool",
            "center": np.array([float(pts_l[:, 0].mean()), float(pts_l[:, 1].mean()), tz + 0.04]),
            "half": np.array([0.080, 0.045, 0.037]),
            "top_z": tz + 0.075,
            "yaw_deg": 0.0,
            "points": pts_l,
        }
        refined = refine_for_grasp(wide_obj, [wide_obj], 0.064, tz)
        self.assertIsNotNone(refined, "refine_for_grasp should find the 3.6 cm narrow handle")
        self.assertEqual(refined.get("grasp_hint"), "local")
        self.assertLessEqual(2.0 * float(min(refined["half"][:2])), 0.064)

        # (B) Hollow open-top cup/bowl (diameter 12 cm, rim height 8.5 cm, lower interior floor at 1.2 cm)
        theta = rng.uniform(0.0, 2.0 * np.pi, 900)
        rad = rng.uniform(0.052, 0.060, 900)
        z_rim = rng.uniform(tz + 0.055, tz + 0.085, 900)
        theta_in = rng.uniform(0.0, 2.0 * np.pi, 220)
        rad_in = np.sqrt(rng.uniform(0.0, 1.0, 220)) * 0.042
        z_in = rng.uniform(tz + 0.010, tz + 0.016, 220)
        c_cup = RS.base_to_world(self.cell, [0.46, -0.05, 0.0])
        pts_cup = np.vstack([
            np.column_stack([c_cup[0] + rad * np.cos(theta), c_cup[1] + rad * np.sin(theta), z_rim]),
            np.column_stack([c_cup[0] + rad_in * np.cos(theta_in), c_cup[1] + rad_in * np.sin(theta_in), z_in]),
        ])
        cup_obj = {
            "id": "hollow_cup_0",
            "name": "cup",
            "center": np.array([c_cup[0], c_cup[1], tz + 0.045]),
            "half": np.array([0.060, 0.060, 0.042]),
            "top_z": tz + 0.085,
            "yaw_deg": 0.0,
            "points": pts_cup,
        }
        self.assertTrue(_is_rimmed_container(cup_obj, tz, 0.064))
        ctl = ra.ArmCtl("right", ra.Lut())
        ctl.q_cmd = Q_READY.copy()
        ctl.q_home = Q_READY.copy()
        ctl.obs = {
            "state": {
                "right_arm_joint_state": Q_READY.copy(),
                "left_arm_joint_state": Q_READY.copy(),
                "right_ee_joint_state": np.array([1.0]),
            }
        }
        rim_gp = plan_rim_from_points(cup_obj, ctl, tz)
        self.assertIsNotNone(rim_gp, "plan_rim_from_points should succeed on a reachable hollow cup")
        self.assertEqual(rim_gp["mode"], "rim")

        # (C) Synthetic RGB-D VA perception -> RA evaluate_and_rank
        rgb, depth, K, T_w_usd = _synth_tabletop_rgbd(
            self.cell,
            [
                ((0.44, -0.02, 0.0), (0.486, 0.026, 0.085), (245, 130, 32)),
                ((0.52, 0.10, 0.0), (0.562, 0.142, 0.075), (40, 180, 95)),
            ],
        )
        obs = {
            "vision": {
                "cam_head": {
                    "color": rgb,
                    "depth": depth,
                    "intrinsic_matrix": K,
                    "extrinsic_matrix": T_w_usd,
                }
            },
            "state": ctl.obs["state"],
        }
        res = perceive_scene(obs, client=None, cell=self.cell, use_depth_fallback=True, use_sam=False)
        self.assertGreaterEqual(len(res["objs"]), 2, f"Expected >=2 synthetic objects, got {len(res['objs'])}")
        place_w = RS.base_to_world(self.cell, [0.44, -0.45, 0.25])
        objs, ranked = evaluate_and_rank(
            res["objs"], ctl, place_w[:2], float(place_w[2]), 0.064, float(res["table_z"])
        )
        self.assertGreaterEqual(len(ranked), 1, f"Expected >=1 graspable ranked object, got {objs}")
        self.assertTrue(ranked[0]["graspable"])
        self.assertIsNotNone(ranked[0]["grasp_plan"])

    def test_04_som_renderer_and_web_server(self):
        """render_som produces valid RGB images and SomWebServer serves /, /state, /som.jpg, and POST /select."""
        rgb = np.full((240, 320, 3), 120, dtype=np.uint8)
        mask = np.zeros((240, 320), dtype=bool)
        mask[80:160, 100:220] = True
        objs = [{
            "mark": 1,
            "id": "va0",
            "name": "orange_block",
            "box": [312.5, 333.3, 687.5, 666.7],
            "mask": mask,
            "half": [0.023, 0.023, 0.04],
            "graspable": True,
            "grasp_mode": "body",
            "skip_reason": None,
            "center": [0.0, -0.23, 0.76],
            "color": "orange",
        }]
        som_rgb = render_som(rgb, objs, selected_mark=1, status_text="UNIT TEST")
        self.assertEqual(som_rgb.shape, rgb.shape)
        self.assertEqual(som_rgb.dtype, np.uint8)

        srv = SomWebServer(host="127.0.0.1", port=0).start()
        try:
            srv.update(som_rgb, objs, status="Ready", selected_mark=1)
            base = f"http://127.0.0.1:{srv.port}"

            with urllib.request.urlopen(f"{base}/", timeout=3.0) as r:
                self.assertEqual(r.status, 200)
                self.assertIn("Ultra-LaViRA", r.read().decode("utf-8"))

            with urllib.request.urlopen(f"{base}/state", timeout=3.0) as r:
                st = json.loads(r.read().decode("utf-8"))
                self.assertEqual(st["status"], "Ready")
                self.assertEqual(len(st["objs"]), 1)

            with urllib.request.urlopen(f"{base}/som.jpg", timeout=3.0) as r:
                jpg = r.read()
                self.assertTrue(jpg.startswith(b"\xff\xd8"), "Expected valid JPEG header from /som.jpg")

            req = urllib.request.Request(
                f"{base}/select",
                data=json.dumps({"mark": "1"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0) as r:
                sel_res = json.loads(r.read().decode("utf-8"))
                self.assertTrue(sel_res["ok"])
            self.assertEqual(srv.wait_selection(timeout=1.0), "1")
        finally:
            srv.stop()

    def test_05_web_ui_static_and_non_robot_endpoints(self):
        """web_ui serves sanitized Ultra-LaViRA HTML and handles status, config, drop_uv, record_toggle, render_video."""
        with tempfile.TemporaryDirectory() as td:
            ctrl = UltraLaViRAWebController(
                cell_path=CELL_PATH,
                ik="dls",
                enable_hw=False,
                video_dir=os.path.join(td, "videos"),
                run_log_root=os.path.join(td, "runs"),
            ).start()
            srv = _ReuseServer(("127.0.0.1", 0), make_handler(ctrl))
            port = srv.server_address[1]
            thr = threading.Thread(target=srv.serve_forever, daemon=True)
            thr.start()
            base = f"http://127.0.0.1:{port}"
            try:
                with urllib.request.urlopen(f"{base}/", timeout=3.0) as r:
                    self.assertEqual(r.status, 200)
                    html_txt = r.read().decode("utf-8")
                    self.assertIn("Ultra-LaViRA", html_txt)
                    self.assertIn("Tabletop Manipulation", html_txt)
                    self.assertIn("LaViRA Pipeline + Code Policy + RSI", html_txt)
                    self.assertNotIn("planner-tabs", html_txt)
                    self.assertNotIn("copyScpCmd", html_txt)

                with urllib.request.urlopen(f"{base}/api/status", timeout=3.0) as r:
                    st = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(st["ok"])
                    self.assertEqual(
                        set(st["cfg"].keys()),
                        {
                            "task_mode", "target", "place_x", "place_y", "place_z", "drop_radius",
                            "max_picks", "continuous", "time_scale", "max_body_grasp", "conf",
                            "video", "video_fps",
                        },
                    )
                    self.assertEqual(
                        set(st["hw"].keys()),
                        {
                            "fci_connected", "fci_mode", "has_errors", "errors", "q_deg", "tcp_base",
                            "gripper_mm", "camera_ok", "wrist_d405_usb", "wrist_cam_live",
                            "curobo", "sam", "yolo", "yolo_text", "kernel", "governor",
                        },
                    )

                req = urllib.request.Request(
                    f"{base}/api/config",
                    data=json.dumps({"task_mode": "text", "target": "orange block", "max_picks": 2}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.0) as r:
                    res = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(res["ok"])
                    self.assertEqual(res["cfg"]["task_mode"], "text")
                    self.assertEqual(res["cfg"]["target"], "orange block")
                    self.assertEqual(res["cfg"]["max_picks"], 2)

                req = urllib.request.Request(
                    f"{base}/api/set_drop_uv",
                    data=json.dumps({"u": 320, "v": 240}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.0) as r:
                    res = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(res["ok"])
                    self.assertAlmostEqual(res["place_base"][0], 0.48, places=2)
                    self.assertAlmostEqual(res["place_base"][1], 0.0, places=2)

                req = urllib.request.Request(
                    f"{base}/api/record_toggle",
                    data=json.dumps({"enable": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.0) as r:
                    res = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(res["ok"])
                    self.assertFalse(res["recording"])

                req = urllib.request.Request(
                    f"{base}/api/render_video",
                    data=b"{}",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=3.0)
                self.assertEqual(ctx.exception.code, 501)
                body = json.loads(ctx.exception.read().decode("utf-8"))
                self.assertFalse(body["ok"])
            finally:
                srv.shutdown()
                srv.server_close()
                ctrl.stop()

    def test_06_full_shadow_no_robot_pick_and_place(self):
        """End-to-end --shadow --no-robot --ik dls cycle on a synthetic tabletop .npz dump."""
        with tempfile.TemporaryDirectory() as td:
            rgb, depth, K, T_w_usd = _synth_tabletop_rgbd(
                self.cell,
                [((0.45, 0.02, 0.0), (0.494, 0.064, 0.085), (240, 120, 30))],
            )
            npz_path = os.path.join(td, "scene.npz")
            np.savez_compressed(
                npz_path,
                cam_head__color=rgb,
                cam_head__depth=depth,
                cam_head__intrinsic_matrix=K,
                cam_head__extrinsic_matrix=T_w_usd,
                right_arm_joint_state=Q_READY,
            )
            out_dir = os.path.join(td, "run_out")
            os.makedirs(out_dir, exist_ok=True)
            prev_stop = os.environ.get("FRANKA_STOP_FILE")
            prev_ul_stop = os.environ.get("ULTRA_LAVIRA_STOP_FILE")
            os.environ["FRANKA_STOP_FILE"] = os.path.join(td, "stop_file")
            os.environ["ULTRA_LAVIRA_STOP_FILE"] = os.path.join(td, "graceful_stop")
            try:
                args = parse_cli([
                    "--shadow",
                    "--no-robot",
                    "--no-wrist",
                    "--no-sam",
                    "--ik", "dls",
                    "--cell", CELL_PATH,
                    "--npz", npz_path,
                    "--mode", "auto",
                    "--place", "0.44,-0.32",
                    "--place-z", "0.18",
                    "--max-picks", "1",
                    "--max-actions", "600",
                    "--img-every", "200",
                    "--out", out_dir,
                ])
                rc = run_tabletop(args, out_dir, CELL_PATH)
                self.assertEqual(rc, 0, "Expected SHADOW_OK (rc == 0)")

                summary_path = os.path.join(out_dir, "summary.json")
                self.assertTrue(os.path.isfile(summary_path))
                with open(summary_path, encoding="utf-8") as f:
                    s = json.load(f)
                self.assertEqual(s["status"], "done")
                self.assertIsNone(s["agent_error"])
                self.assertEqual(s["lock_violations"], [])
                self.assertEqual(s["safety"]["n_reject"], 0)
                self.assertGreaterEqual(len(s["picks"]), 1)
                self.assertGreaterEqual(len(s["places"]), 1)
                self.assertTrue(s["places"][-1]["done"])
                self.assertEqual(s["llm_calls"], 0)
                self.assertEqual(s["vlm_calls"], 0)
            finally:
                if prev_stop is None:
                    os.environ.pop("FRANKA_STOP_FILE", None)
                else:
                    os.environ["FRANKA_STOP_FILE"] = prev_stop
                if prev_ul_stop is None:
                    os.environ.pop("ULTRA_LAVIRA_STOP_FILE", None)
                else:
                    os.environ["ULTRA_LAVIRA_STOP_FILE"] = prev_ul_stop


if __name__ == "__main__":
    unittest.main(verbosity=2)
