"""CPU-only offline smoke tests for ultra-lavira-piper (no robot, camera, GPU, or network)."""
from __future__ import annotations

import importlib
import inspect
import json
import os
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_ROOT = os.path.join(REPO_ROOT, "ultra_lavira_piper")

ALL_MODULES = [
    "ultra_lavira_piper",
    "ultra_lavira_piper.kin_piper",
    "ultra_lavira_piper.robot_spec",
    "ultra_lavira_piper.safety",
    "ultra_lavira_piper.real_env",
    "ultra_lavira_piper.calib",
    "ultra_lavira_piper.calib.capture",
    "ultra_lavira_piper.calib.estop",
    "ultra_lavira_piper.calib.hw_arm",
    "ultra_lavira_piper.tools",
    "ultra_lavira_piper.tools.gpu_check",
    "ultra_lavira_piper.tools.gpu_ik",
    "ultra_lavira_piper.tools.handover",
    "ultra_lavira_piper.tools.handover_watch",
    "ultra_lavira_piper.tools.llm_client",
    "ultra_lavira_piper.tools.perceive_scene",
    "ultra_lavira_piper.tools.policy_pour",
    "ultra_lavira_piper.tools.pour_bimanual",
    "ultra_lavira_piper.tools.pour_tube",
    "ultra_lavira_piper.tools.pour_vision",
    "ultra_lavira_piper.tools.video_rec",
]

CLI_MODULES = [
    "ultra_lavira_piper.tools.policy_pour",
    "ultra_lavira_piper.tools.perceive_scene",
    "ultra_lavira_piper.tools.pour_bimanual",
    "ultra_lavira_piper.tools.pour_tube",
    "ultra_lavira_piper.tools.handover",
    "ultra_lavira_piper.tools.handover_watch",
    "ultra_lavira_piper.tools.gpu_ik",
    "ultra_lavira_piper.calib.estop",
    "ultra_lavira_piper.calib.hw_arm",
]


class TestOfflineStack(unittest.TestCase):
    def test_imports_without_optional_deps(self):
        for name in ALL_MODULES:
            with self.subTest(module=name):
                mod = importlib.import_module(name)
                self.assertIsNotNone(mod)

    def test_console_script_entrypoints_exist(self):
        for target in (
            "ultra_lavira_piper.tools.policy_pour:main",
            "ultra_lavira_piper.tools.perceive_scene:main",
            "ultra_lavira_piper.tools.pour_bimanual:main",
            "ultra_lavira_piper.tools.handover:main",
            "ultra_lavira_piper.calib.estop:main",
        ):
            mod_name, fn_name = target.split(":")
            mod = importlib.import_module(mod_name)
            self.assertTrue(callable(getattr(mod, fn_name, None)), f"missing {target}")

    def test_cli_help_and_defaults(self):
        env = dict(os.environ, PYTHONPATH=REPO_ROOT, PYTHONDONTWRITEBYTECODE="1")
        for mod in CLI_MODULES:
            with self.subTest(cli=mod):
                r = subprocess.run(
                    [sys.executable, "-m", mod, "--help"],
                    cwd=REPO_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertEqual(r.returncode, 0, f"{mod} --help failed:\n{r.stderr}")
                self.assertIn("usage:", r.stdout.lower())

        from ultra_lavira_piper.tools import policy_pour, pour_bimanual, pour_tube

        self.assertEqual(policy_pour.CELL, "config/cell.json")
        self.assertEqual(pour_bimanual.parse([]).cell, "config/cell.json")
        self.assertEqual(pour_tube.parse([]).cell, "config/cell.json")

    def test_fk_ik_roundtrip(self):
        from ultra_lavira_piper.kin_piper import Chain, DlsIK
        from ultra_lavira_piper.robot_spec import SPECS

        spec = SPECS["piper_riser01"]
        chain = Chain(spec)
        dls = DlsIK(spec, n_random=2)
        q_nom = np.array([0.1, 0.9, -0.8, 0.1, 0.5, 0.2], dtype=float)
        q_nom = np.clip(q_nom, spec.q_lo + 0.15, spec.q_hi - 0.15)
        for arm in ("left", "right"):
            with self.subTest(arm=arm):
                T = chain.fk(arm, q_nom)
                self.assertEqual(T.shape, (4, 4))
                seed = q_nom + np.array([0.05, -0.04, 0.04, -0.03, 0.04, -0.05])
                q_sol = dls.solve(arm, T, seed)
                self.assertIsNotNone(q_sol)
                T_sol = chain.fk(arm, q_sol)
                pos_err = float(np.linalg.norm(T_sol[:3, 3] - T[:3, 3]))
                rot_trace = np.clip((np.trace(T_sol[:3, :3].T @ T[:3, :3]) - 1.0) * 0.5, -1.0, 1.0)
                rot_err = float(np.arccos(rot_trace))
                self.assertLess(pos_err, 1e-3)
                self.assertLess(rot_err, 1e-2)

    def test_safety_layer_loads_spheres_and_filters(self):
        from ultra_lavira_piper.robot_spec import SPECS
        from ultra_lavira_piper.safety import SafetyLayer

        spec = SPECS["piper_riser01"]
        sl = SafetyLayer(spec)
        self.assertIsNotNone(sl.body_c, "vlink6 collision spheres must load from curobo.yml")
        self.assertGreater(len(sl.body_r), 0)

        q_park = np.radians([0.0, 10.0, -10.0, 0.0, 20.0, 0.0])
        clr = sl.body_clearance("left", q_park)
        self.assertTrue(np.isfinite(clr))

        # Extreme out-of-limit step must trigger safety clipping/rejection
        q_last = {"left": q_park.copy(), "right": q_park.copy()}
        q_bad = {"left": spec.q_hi + 2.0, "right": q_park.copy()}
        _, events = sl.filter(q_bad, q_last)
        self.assertTrue(len(events) > 0 or sl.n_clip > 0 or sl.n_reject > 0)

    def test_config_and_assets_are_portable(self):
        cfg_path = os.path.join(REPO_ROOT, "config", "cell.example.json")
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
        for key in ("can", "cameras", "bases", "table_z", "grippers", "safety"):
            self.assertIn(key, cfg)
        self.assertEqual(cfg["cameras"]["cam_head"]["serial"], "<CAMERA_SERIAL>")

        yml_path = os.path.join(PKG_ROOT, "assets", "piper_pika", "curobo.yml")
        with open(yml_path, encoding="utf-8") as fh:
            y = yaml.safe_load(fh)
        kin = y["robot_cfg"]["kinematics"]
        self.assertFalse(os.path.isabs(kin["urdf_path"]))
        self.assertFalse(os.path.isabs(kin["asset_root_path"]))
        self.assertTrue(os.path.isfile(os.path.join(os.path.dirname(yml_path), kin["urdf_path"])))
        self.assertIn("vlink6", kin["collision_spheres"])

        urdf_path = os.path.join(PKG_ROOT, "assets", "piper_pika", "piper_pika.urdf")
        root = ET.parse(urdf_path).getroot()
        meshes = [el.attrib["filename"] for el in root.iter("mesh")]
        self.assertGreater(len(meshes), 0)
        for fn in meshes:
            self.assertTrue(fn.startswith("meshes/") and fn.endswith(".STL"), f"non-relative mesh: {fn}")

        lic_path = os.path.join(PKG_ROOT, "assets", "piper_description", "LICENSE")
        with open(lic_path, encoding="utf-8") as fh:
            self.assertIn("RosenYin", fh.read())

    def test_llm_client_parsing_and_key_guard(self):
        from ultra_lavira_piper.tools import llm_client

        self.assertEqual(llm_client._extract_json('{"release": true}'), {"release": True})
        self.assertEqual(
            llm_client._extract_json('```json\n{"release": false, "confidence": 0.9}\n```'),
            {"release": False, "confidence": 0.9},
        )
        self.assertEqual(
            llm_client._extract_json('prefix text {"ok": 1} trailing'),
            {"ok": 1},
        )
        with self.assertRaises(ValueError):
            llm_client._extract_json("[1, 2, 3]")

        old = os.environ.pop("DEEPSEEK_API_KEY", None)
        try:
            self.assertFalse(llm_client.has_key())
            with self.assertRaises(RuntimeError):
                llm_client.ds_json([{"role": "user", "content": "hi"}], kind="test")
        finally:
            if old is not None:
                os.environ["DEEPSEEK_API_KEY"] = old

    def test_gpu_ik_and_video_rec_interfaces(self):
        from ultra_lavira_piper.tools import gpu_ik, policy_pour, video_rec

        self.assertIsInstance(gpu_ik.available(), bool)
        sig = list(inspect.signature(video_rec.VideoRec.__init__).parameters)
        self.assertEqual(sig[:4], ["self", "env", "out", "fps"])

        scene = {
            "rack": {"centre": [0.10, -0.10], "yaw_deg": 2.5, "top_z": 0.865},
            "beaker": {"xy": [-0.12, -0.15]},
        }
        rack_args, beaker_args = policy_pour.scene_args(scene)
        self.assertTrue(any(a.startswith("--rack-xy=") for a in rack_args))
        self.assertTrue(any(a.startswith("--beaker-xy=") for a in beaker_args))


if __name__ == "__main__":
    unittest.main()
