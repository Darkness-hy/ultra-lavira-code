"""Local GPU microservice hosting NVIDIA cuRobo IK, Meta SAM 2.1, and optional Ultralytics YOLOE.

Runs in a Python 3.10+ CUDA environment (`.curobo_env`) and serves the robot runtime over a local
newline-delimited JSON TCP socket (`127.0.0.1:5577`). A single GPU dispatch queue serializes all
CUDA-graph IK and segmentation calls cleanly across concurrent clients.

Usage:
  .curobo_env/bin/python -m ultra_lavira.services.curobo_server [--port 5577] [--cell config/franka_cell.json]
"""
from __future__ import annotations

import argparse
import base64
from copy import deepcopy
import json
import os
import queue
import socketserver
import threading
import time

import numpy as np

ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
TABLE_SAFETY_MARGIN = 0.014
KIN_ALLOWED = {
    "format_version", "base_link", "tool_frames", "collision_link_names", "collision_spheres",
    "collision_sphere_buffer", "extra_collision_spheres", "self_collision_ignore", "self_collision_buffer",
    "asset_root_path", "mesh_link_names", "lock_joints", "extra_links", "cspace", "urdf_path",
    "use_global_cumul", "grasp_contact_link_names",
}
CSPACE_ALLOWED = {
    "joint_names", "default_joint_position", "cspace_distance_weight", "null_space_weight",
    "null_space_maximum_distance", "max_acceleration", "max_jerk", "velocity_scale",
    "acceleration_scale", "jerk_scale", "position_limit_clip",
}

SAM_CKPT_DEFAULT = os.environ.get("ULTRA_LAVIRA_SAM_CKPT", "weights/sam2.1_hiera_small.pt")
SAM_CFG_DEFAULT = os.environ.get("ULTRA_LAVIRA_SAM_CFG", "configs/sam2.1/sam2.1_hiera_s.yaml")
YOLO_PF_DEFAULT = os.environ.get("ULTRA_LAVIRA_YOLO_PF", "weights/yoloe-11s-seg-pf.pt")
YOLO_TEXT_DEFAULT = os.environ.get("ULTRA_LAVIRA_YOLO_TEXT", "weights/yoloe-11s-seg.pt")
YOLO_WEIGHTS_DIR = os.environ.get("ULTRA_LAVIRA_YOLO_DIR", "weights")


class FrankaCuroboIK:
    """GPU single & batched Franka Panda IK solver with self- and table-collision checking."""

    def __init__(self, table_z_in_base=0.0, n_return=16, use_cuda_graph=True, batch_sizes=(16, 64)):
        import torch
        import yaml
        from curobo.content import get_robot_configs_path
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        from curobo.types import DeviceCfg

        self.torch = torch
        with open(os.path.join(get_robot_configs_path(), "franka.yml"), encoding="utf-8") as f:
            yml = yaml.safe_load(f)
        k = deepcopy(yml["robot_cfg"]["kinematics"])
        k["tool_frames"] = list(k.get("tool_frames") or [k["ee_link"]])
        k["format_version"] = 2.0
        cs = deepcopy(k.get("cspace", {}))
        if "default_joint_position" not in cs and "retract_config" in cs:
            cs["default_joint_position"] = cs["retract_config"]
        k["cspace"] = {kk: v for kk, v in cs.items() if kk in CSPACE_ALLOWED}
        k = {kk: v for kk, v in k.items() if kk in KIN_ALLOWED}
        # Include wrist camera & bracket clearance envelopes on both +z and -z sides of panda_hand
        # (HAND_T_VLINK maps vlink6 [x, y, z] -> hand [z, -y, x]).
        if isinstance(k.get("collision_spheres"), dict) and "panda_hand" in k["collision_spheres"]:
            k["collision_spheres"]["panda_hand"].extend([
                {"center": [ 0.088, -0.008, -0.012], "radius": 0.042},
                {"center": [ 0.088, -0.008,  0.022], "radius": 0.042},
                {"center": [ 0.068, -0.008,  0.005], "radius": 0.038},
                {"center": [-0.086, -0.007, -0.012], "radius": 0.042},
                {"center": [-0.086, -0.007,  0.022], "radius": 0.042},
                {"center": [-0.066, -0.007,  0.005], "radius": 0.038},
            ])
        robot = {"robot_cfg": {"kinematics": k}, "load_dynamics": False}
        top = float(table_z_in_base) + TABLE_SAFETY_MARGIN
        scene = {"cuboid": {"table": {"dims": [3.0, 3.0, 0.05], "pose": [0, 0, top - 0.025, 1, 0, 0, 0]}}}
        self.dev = DeviceCfg()

        def make(cg, max_batch=1):
            return InverseKinematics(InverseKinematicsCfg.create(
                robot=robot, scene_model=scene, device_cfg=self.dev, num_seeds=32, seed_solver_num_seeds=32,
                position_tolerance=0.001, orientation_tolerance=0.02, self_collision_check=True, use_cuda_graph=cg,
                max_batch_size=max_batch, multi_env=False, max_goalset=1,
            ))

        self._make = make
        self.ik = make(use_cuda_graph, 1)
        self.cuda_graph = use_cuda_graph
        self.tool = k["tool_frames"][0]
        self.names = list(self.ik.joint_names) if hasattr(self.ik, "joint_names") else None
        self.n_return = n_return
        self.retract = np.asarray(k["cspace"]["default_joint_position"], np.float32)
        self.cs_names = list(k["cspace"]["joint_names"])
        self.table_top = top
        self.batch_sizes = tuple(sorted({int(b) for b in batch_sizes if int(b) > 1}))
        self.batch_solvers = {}
        for B in self.batch_sizes:
            try:
                self.batch_solvers[B] = make(use_cuda_graph, B)
            except Exception as e:   # noqa: BLE001
                print(f"[curobo_server] batch solver B={B} skipped: {e}", flush=True)

    def _state(self, q):
        from curobo.types import JointState
        names = self.names or self.cs_names
        Q = np.asarray(q, np.float32)
        if Q.ndim == 1:
            Q = Q.reshape(1, -1)
        row = np.array([self.retract[self.cs_names.index(n)] if n in self.cs_names else 0.0 for n in names],
                       np.float32)
        full = np.repeat(row[None], len(Q), 0)
        for i, n in enumerate(ARM_JOINTS):
            full[:, names.index(n)] = Q[:, i]
        return JointState.from_position(self.torch.as_tensor(full, device=self.dev.device), joint_names=names)

    def solve(self, T_hand, seed, all_solutions=False):
        from curobo.types import GoalToolPose, Pose
        from scipy.spatial.transform import Rotation as Ro

        torch = self.torch
        T = np.asarray(T_hand, float).reshape(4, 4)
        x, y, z, w = Ro.from_matrix(T[:3, :3]).as_quat()
        goal = GoalToolPose.from_poses(
            {self.tool: Pose(
                position=torch.as_tensor(T[:3, 3], dtype=torch.float32, device=self.dev.device).reshape(1, 3),
                quaternion=torch.as_tensor([w, x, y, z], dtype=torch.float32, device=self.dev.device).reshape(1, 4),
            )},
            ordered_tool_frames=[self.tool], num_goalset=1,
        )
        seed = np.asarray(seed, float)
        try:
            res = self.ik.solve_pose(goal_tool_poses=goal, current_state=self._state(seed), return_seeds=self.n_return)
        except RuntimeError:
            if not self.cuda_graph:
                raise
            self.ik, self.cuda_graph = self._make(False, 1), False
            return self.solve(T_hand, seed, all_solutions)
        if res.success is None:
            return [] if all_solutions else None
        succ = res.success.detach().cpu().numpy().reshape(-1)
        pos = res.js_solution.position.detach().cpu().numpy().reshape(len(succ), -1)
        names = list(getattr(res.js_solution, "joint_names", None) or self.cs_names)
        idx = [names.index(n) for n in ARM_JOINTS]
        sols = sorted(
            (p[idx].astype(float) for s, p in zip(succ, pos) if s),
            key=lambda q: float(np.max(np.abs(q - seed))),
        )
        return sols if all_solutions else (sols[0] if sols else None)

    def solve_many(self, Ts_hand, seeds):
        from curobo.types import GoalToolPose, Pose
        from scipy.spatial.transform import Rotation as Ro

        Ts = np.asarray(Ts_hand, float).reshape(-1, 4, 4)
        n = len(Ts)
        if n == 0:
            return []
        S = np.asarray(seeds, float)
        S = np.repeat(S[None], n, 0) if S.ndim == 1 else S.reshape(n, -1)
        if n == 1 or not self.batch_solvers:
            return [self.solve(Ts[i], S[i], all_solutions=True) for i in range(n)]
        max_b = max(self.batch_solvers)
        if n > max_b:
            out = []
            for i in range(0, n, max_b):
                out += self.solve_many(Ts[i:i + max_b], S[i:i + max_b])
            return out
        B = next(b for b in sorted(self.batch_solvers) if b >= n)
        solver = self.batch_solvers[B]
        Tp, Sp = Ts, S
        if n < B:
            Tp = np.concatenate([Ts, np.repeat(Ts[:1], B - n, 0)])
            Sp = np.concatenate([S, np.repeat(S[:1], B - n, 0)])
        xyzw = Ro.from_matrix(Tp[:, :3, :3]).as_quat().reshape(B, 4)
        torch = self.torch
        dev = self.dev.device
        goal = GoalToolPose.from_poses(
            {self.tool: Pose(
                position=torch.as_tensor(Tp[:, :3, 3], dtype=torch.float32, device=dev).reshape(B, 3),
                quaternion=torch.as_tensor(xyzw[:, [3, 0, 1, 2]], dtype=torch.float32, device=dev).reshape(B, 4),
            )},
            ordered_tool_frames=[self.tool], num_goalset=1,
        )
        try:
            res = solver.solve_pose(goal_tool_poses=goal, current_state=self._state(Sp), return_seeds=self.n_return)
        except RuntimeError:
            self.batch_solvers[B] = self._make(False, B)
            res = self.batch_solvers[B].solve_pose(
                goal_tool_poses=goal, current_state=self._state(Sp), return_seeds=self.n_return,
            )
        if res.success is None:
            return [[] for _ in range(n)]
        succ = res.success.detach().cpu().numpy().reshape(B, -1)[:n]
        pos = res.js_solution.position.detach().cpu().numpy().reshape(B, succ.shape[1], -1)[:n]
        names = list(getattr(res.js_solution, "joint_names", None) or self.cs_names)
        idx = [names.index(j) for j in ARM_JOINTS]
        out = []
        for b in range(n):
            sols = [p[idx].astype(float) for ok, p in zip(succ[b], pos[b]) if ok]
            out.append(sols)
        return out

    def fk(self, q):
        from scipy.spatial.transform import Rotation as Ro

        st = self._state(np.asarray(q, float))
        kin = getattr(self.ik, "kinematics", None) or getattr(self.ik, "robot_model", None)
        out = kin.get_state(st.position) if hasattr(kin, "get_state") else kin.compute_kinematics(st)
        tp = getattr(out, "tool_poses", None) or getattr(out, "ee_pose", None)
        pose = tp[self.tool] if isinstance(tp, dict) else (tp.get(self.tool) if hasattr(tp, "get") else tp)
        p = pose.position.detach().cpu().numpy().reshape(-1)[:3]
        w, x, y, z = pose.quaternion.detach().cpu().numpy().reshape(-1)[:4]
        T = np.eye(4)
        T[:3, :3] = Ro.from_quat([x, y, z, w]).as_matrix()
        T[:3, 3] = p
        return T


class Sam2Service:
    """SAM 2.1 hiera-small image predictor caching image embeddings by `img_key`."""

    def __init__(self, cfg=SAM_CFG_DEFAULT, ckpt=SAM_CKPT_DEFAULT, device="auto"):
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.torch = torch
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.pred = SAM2ImagePredictor(build_sam2(cfg, ckpt, device=device))
        self._img_key = None
        self._shape = None
        self._rgb = None

    def ensure_image(self, img_key, rgb_b64=None, shape=None, rgb_arr=None):
        torch = self.torch
        if img_key == self._img_key and self._rgb is not None:
            return self._rgb, None
        if rgb_arr is None:
            if not rgb_b64 or not shape:
                return None, "need_rgb"
            H, W = int(shape[0]), int(shape[1])
            raw = base64.b64decode(rgb_b64)
            rgb_arr = np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3).copy()
        else:
            H, W = rgb_arr.shape[:2]
        with torch.inference_mode():
            if self.device == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    self.pred.set_image(rgb_arr)
            else:
                self.pred.set_image(rgb_arr)
        self._img_key = img_key
        self._shape = (H, W)
        self._rgb = rgb_arr
        return rgb_arr, None

    def predict_box(self, box):
        H, W = self._shape
        b = np.array([[box[0] / 1000.0 * W, box[1] / 1000.0 * H, box[2] / 1000.0 * W, box[3] / 1000.0 * H]], float)
        with self.torch.inference_mode():
            if self.device == "cuda":
                with self.torch.autocast("cuda", dtype=self.torch.bfloat16):
                    m, s, _ = self.pred.predict(box=b, multimask_output=False)
            else:
                m, s, _ = self.pred.predict(box=b, multimask_output=False)
        mask = (np.asarray(m).reshape(-1, H, W)[0] > 0).astype(np.uint8)
        score = float(np.asarray(s).ravel()[0])
        packed = base64.b64encode(np.packbits(mask, axis=None).tobytes()).decode("ascii")
        return packed, score

    def predict_boxes_batch(self, boxes):
        if not boxes:
            return []
        H, W = self._shape
        B = np.array(
            [[bx[0] / 1000.0 * W, bx[1] / 1000.0 * H, bx[2] / 1000.0 * W, bx[3] / 1000.0 * H] for bx in boxes],
            dtype=float,
        )
        with self.torch.inference_mode():
            if self.device == "cuda":
                with self.torch.autocast("cuda", dtype=self.torch.bfloat16):
                    m, s, _ = self.pred.predict(box=B, multimask_output=False)
            else:
                m, s, _ = self.pred.predict(box=B, multimask_output=False)
        m_arr = np.asarray(m)
        s_arr = np.asarray(s).reshape(-1)
        if m_arr.ndim == 4:
            m_arr = m_arr[:, 0, :, :]
        elif m_arr.ndim == 2:
            m_arr = m_arr[None, :, :]
        out = []
        for i in range(len(boxes)):
            mask = (m_arr[i] > 0).astype(np.uint8)
            packed = base64.b64encode(np.packbits(mask, axis=None).tobytes()).decode("ascii")
            out.append((packed, float(s_arr[i])))
        return out

    def mask_for(self, img_key, rgb_b64, shape, box):
        _, why = self.ensure_image(img_key, rgb_b64, shape)
        if why is not None:
            return None, 0.0, why
        packed, score = self.predict_box(box)
        return packed, score, None


def _box_iou_norm(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, ua + ub - inter)


class YoloDetectService:
    """Optional YOLOE prompt-free + open-vocab text-prompted detector/segmenter."""

    def __init__(self, pf_ckpt=YOLO_PF_DEFAULT, text_ckpt=YOLO_TEXT_DEFAULT,
                 weights_dir=YOLO_WEIGHTS_DIR, device="auto"):
        import torch
        from ultralytics import YOLOE
        from ultralytics.utils import SETTINGS

        self.torch = torch
        self._YOLOE = YOLOE
        if weights_dir and os.path.isdir(weights_dir):
            SETTINGS["weights_dir"] = weights_dir
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.pf_ckpt = pf_ckpt
        self.text_ckpt = text_ckpt
        self.pf_model = None
        self.text_model = None
        self.has_text = False
        self._pe_cache = {}
        self._active_classes = None
        self._img_key = None
        self._rgb = None

        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        if pf_ckpt and os.path.exists(pf_ckpt):
            self.pf_model = YOLOE(pf_ckpt)
            with torch.inference_mode():
                self.pf_model.predict(dummy, imgsz=640, conf=0.25, device=self.device, verbose=False)
        if text_ckpt and os.path.exists(text_ckpt):
            try:
                m_tx = YOLOE(text_ckpt)
                with torch.inference_mode():
                    init_cls = ["object", "cup"]
                    pe = m_tx.get_text_pe(init_cls)
                    m_tx.set_classes(init_cls, pe)
                    m_tx.predict(dummy, imgsz=640, conf=0.25, device=self.device, verbose=False)
                self._pe_cache[tuple(init_cls)] = pe
                self._active_classes = list(init_cls)
                self.text_model = m_tx
                self.has_text = True
            except Exception as e:   # noqa: BLE001
                print(f"[curobo_server] YOLOE text encoder unavailable ({type(e).__name__}: {e})", flush=True)

    def decode_rgb(self, img_key, rgb_b64=None, shape=None):
        if img_key == self._img_key and self._rgb is not None:
            return self._rgb, None
        if not rgb_b64 or not shape:
            return None, "need_rgb"
        H, W = int(shape[0]), int(shape[1])
        raw = base64.b64decode(rgb_b64)
        rgb = np.frombuffer(raw, dtype=np.uint8).reshape(H, W, 3).copy()
        self._img_key = img_key
        self._rgb = rgb
        return rgb, None

    def _run_model(self, model, bgr, H, W, conf, iou, max_det, src, include_masks):
        with self.torch.inference_mode():
            res = model.predict(
                bgr, imgsz=640, conf=float(conf), iou=float(iou),
                max_det=int(max_det), device=self.device, verbose=False,
            )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        xyxy = res.boxes.xyxy.detach().cpu().numpy()
        confs = res.boxes.conf.detach().cpu().numpy()
        clss = res.boxes.cls.detach().cpu().numpy()
        names = res.names
        masks_bin = None
        if include_masks and res.masks is not None and res.masks.data is not None:
            mdata = res.masks.data
            if mdata.shape[1:] != (H, W):
                mdata = self.torch.nn.functional.interpolate(
                    mdata[:, None].float(), size=(H, W), mode="bilinear", align_corners=False
                )[:, 0]
            masks_bin = (mdata > 0.5).detach().cpu().numpy().astype(np.uint8)
        dets = []
        for i in range(len(xyxy)):
            x1, y1, x2, y2 = xyxy[i]
            box = [
                round(float(np.clip(x1 / W * 1000.0, 0.0, 1000.0)), 2),
                round(float(np.clip(y1 / H * 1000.0, 0.0, 1000.0)), 2),
                round(float(np.clip(x2 / W * 1000.0, 0.0, 1000.0)), 2),
                round(float(np.clip(y2 / H * 1000.0, 0.0, 1000.0)), 2),
            ]
            if box[2] - box[0] < 2.0 or box[3] - box[1] < 2.0:
                continue
            cls_id = int(clss[i])
            lbl = str(names[cls_id]) if isinstance(names, (dict, list)) else str(cls_id)
            item = {"box": box, "label": lbl, "score": round(float(confs[i]), 4), "src": src}
            if masks_bin is not None:
                item["mask_b64"] = base64.b64encode(np.packbits(masks_bin[i], axis=None).tobytes()).decode("ascii")
            dets.append(item)
        return dets

    def detect(self, rgb, prompts=None, conf=0.20, iou=0.55, max_det=30, include_masks=False, include_pf=False):
        H, W = rgb.shape[:2]
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        clean_prompts = [str(p).strip() for p in (prompts or []) if str(p).strip()]
        dets = []
        if clean_prompts and self.text_model is not None:
            key = tuple(clean_prompts)
            if key not in self._pe_cache:
                with self.torch.inference_mode():
                    self._pe_cache[key] = self.text_model.get_text_pe(list(key))
            if self._active_classes != list(key):
                self.text_model.set_classes(list(key), self._pe_cache[key])
                self._active_classes = list(key)
            tx_conf = min(float(conf), 0.06) if include_pf else float(conf)
            dets = self._run_model(self.text_model, bgr, H, W, tx_conf, iou, max_det, "yolo_text", include_masks)
            for d in dets:
                d["text_label"] = d["label"]
                d["text_score"] = d["score"]
        if (not clean_prompts or self.text_model is None or include_pf) and self.pf_model is not None:
            pf_dets = self._run_model(self.pf_model, bgr, H, W, float(conf), iou, max_det, "yolo_pf", include_masks)
            if not dets:
                dets = pf_dets
            else:
                for pd in pf_dets:
                    matched = None
                    best_iou = 0.45
                    for td in dets:
                        ov = _box_iou_norm(pd["box"], td["box"])
                        if ov > best_iou:
                            best_iou, matched = ov, td
                    if matched is not None:
                        matched.setdefault("pf_label", pd["label"])
                        matched.setdefault("pf_score", pd["score"])
                    else:
                        pd["pf_label"] = pd["label"]
                        pd["pf_score"] = pd["score"]
                        dets.append(pd)
        return dets


def main():
    default_cell = "config/franka_cell.json" if os.path.exists("config/franka_cell.json") else "config/franka_cell.example.json"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5577)
    ap.add_argument("--table-z", type=float, default=None, help="table top in base frame (default: from cell JSON)")
    ap.add_argument("--cell", default=default_cell)
    ap.add_argument("--no-cuda-graph", action="store_true")
    ap.add_argument("--no-curobo", action="store_true", help="serve SAM 2.1 / YOLOE only (no cuRobo IK)")
    ap.add_argument("--no-sam", action="store_true", help="disable SAM 2.1")
    ap.add_argument("--no-yolo", action="store_true", help="disable YOLOE")
    ap.add_argument("--sam-device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--sam-ckpt", default=SAM_CKPT_DEFAULT)
    ap.add_argument("--sam-cfg", default=SAM_CFG_DEFAULT)
    ap.add_argument("--yolo-device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--yolo-pf", default=YOLO_PF_DEFAULT)
    ap.add_argument("--yolo-text", default=YOLO_TEXT_DEFAULT)
    a = ap.parse_args()

    tz = a.table_z
    if tz is None:
        with open(a.cell, encoding="utf-8") as f:
            tz = float(json.load(f).get("table_z_in_base", 0.0))
    t0 = time.time()
    ik = None
    if not a.no_curobo:
        ik = FrankaCuroboIK(tz, use_cuda_graph=not a.no_cuda_graph)
        q0 = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])
        try:
            T0 = ik.fk(q0)
            ik.solve(T0, q0)
            for B in sorted(ik.batch_solvers):
                ik.solve_many(np.repeat(T0[None], B, 0), np.repeat(q0[None], B, 0))
        except Exception as e:   # noqa: BLE001
            print(f"[curobo_server] warm-up failed: {type(e).__name__}: {e}", flush=True)
    sam = None
    if not a.no_sam and os.path.exists(a.sam_ckpt):
        try:
            t_sam = time.time()
            sam = Sam2Service(cfg=a.sam_cfg, ckpt=a.sam_ckpt, device=a.sam_device)
            print(f"[curobo_server] SAM 2.1 ready in {time.time() - t_sam:.1f} s on {sam.device}", flush=True)
        except Exception as e:   # noqa: BLE001
            print(f"[curobo_server] SAM 2.1 unavailable: {type(e).__name__}: {e}", flush=True)
    yolo = None
    if not a.no_yolo and (os.path.exists(a.yolo_pf) or os.path.exists(a.yolo_text)):
        try:
            t_yolo = time.time()
            yolo = YoloDetectService(pf_ckpt=a.yolo_pf, text_ckpt=a.yolo_text, device=a.yolo_device)
            print(
                f"[curobo_server] YOLOE ready in {time.time() - t_yolo:.1f} s on {yolo.device} "
                f"(pf={yolo.pf_model is not None}, text={yolo.has_text})",
                flush=True,
            )
        except Exception as e:   # noqa: BLE001
            print(f"[curobo_server] YOLOE unavailable: {type(e).__name__}: {e}", flush=True)

    dev_str = (
        str(ik.dev.device) if ik is not None
        else (sam.device if sam is not None else (yolo.device if yolo is not None else "none"))
    )
    print(
        f"[curobo_server] ready in {time.time() - t0:.1f} s on {dev_str}, curobo={ik is not None}, "
        f"sam={sam is not None}, yolo={yolo is not None} (text={bool(yolo and yolo.has_text)}), "
        f"table top z {ik.table_top if ik else tz:+.4f}, listening {a.host}:{a.port}",
        flush=True,
    )

    def _get_rgb(r):
        if sam is not None and r.get("img_key") == sam._img_key and sam._rgb is not None:
            return sam._rgb, None
        if yolo is not None:
            return yolo.decode_rgb(r["img_key"], r.get("rgb_b64"), r.get("shape"))
        if sam is not None:
            return sam.ensure_image(r["img_key"], r.get("rgb_b64"), r.get("shape"))
        if not r.get("rgb_b64") or not r.get("shape"):
            return None, "need_rgb"
        H, W = int(r["shape"][0]), int(r["shape"][1])
        return np.frombuffer(base64.b64decode(r["rgb_b64"]), dtype=np.uint8).reshape(H, W, 3).copy(), None

    def _dispatch(r):
        op = r.get("op")
        t = time.time()
        if op == "ping":
            return {
                "ok": True,
                "device": dev_str,
                "joint_names": ARM_JOINTS,
                "table_top": ik.table_top if ik is not None else tz,
                "curobo": ik is not None,
                "sam": sam is not None,
                "yolo": yolo is not None,
                "yolo_text": bool(yolo and yolo.has_text),
                "batch_sizes": list(sorted(ik.batch_solvers)) if ik is not None else [],
            }
        if op == "solve":
            if ik is None:
                return {"ok": False, "error": "curobo disabled"}
            qs = ik.solve(r["T"], r["seed"], all_solutions=True)
            return {
                "ok": True,
                "q": [float(v) for v in qs[0]] if qs else None,
                "qs": [[float(v) for v in q] for q in qs],
                "ms": round(1000 * (time.time() - t), 2),
            }
        if op == "solve_many":
            if ik is None:
                return {"ok": False, "error": "curobo disabled"}
            qss = ik.solve_many(r["Ts"], r["seeds"])
            return {
                "ok": True,
                "qss": [[[float(v) for v in q] for q in qs] for qs in qss],
                "ms": round(1000 * (time.time() - t), 2),
            }
        if op == "fk":
            if ik is None:
                return {"ok": False, "error": "curobo disabled"}
            return {"ok": True, "T": ik.fk(r["q"]).reshape(-1).tolist()}
        if op == "sam_mask":
            if sam is None:
                return {"ok": False, "error": "sam unavailable"}
            packed, score, why = sam.mask_for(r["img_key"], r.get("rgb_b64"), r.get("shape"), r["box"])
            if why == "need_rgb":
                return {"ok": True, "need_rgb": True}
            return {
                "ok": True,
                "mask_b64": packed,
                "shape": list(sam._shape),
                "score": score,
                "ms": round(1000 * (time.time() - t), 2),
            }
        if op == "detect":
            if yolo is None:
                return {"ok": False, "error": "yolo unavailable"}
            rgb, why = _get_rgb(r)
            if why == "need_rgb":
                return {"ok": True, "need_rgb": True}
            dets = yolo.detect(
                rgb,
                prompts=r.get("prompts"),
                conf=r.get("conf", 0.20),
                iou=r.get("iou", 0.55),
                max_det=r.get("max_det", 30),
                include_masks=bool(r.get("include_masks", False)),
                include_pf=bool(r.get("include_pf", False)),
            )
            return {"ok": True, "dets": dets, "shape": list(rgb.shape[:2]), "ms": round(1000 * (time.time() - t), 2)}
        if op == "detect_and_sam":
            if yolo is None:
                return {"ok": False, "error": "yolo unavailable"}
            rgb, why = _get_rgb(r)
            if why == "need_rgb":
                return {"ok": True, "need_rgb": True}
            use_sam = bool(r.get("use_sam", True)) and sam is not None
            t_y = time.time()
            items = yolo.detect(
                rgb,
                prompts=r.get("prompts"),
                conf=r.get("conf", 0.20),
                iou=r.get("iou", 0.55),
                max_det=r.get("max_det", 30),
                include_masks=True,
                include_pf=bool(r.get("include_pf", False)),
            )
            yolo_ms = round(1000 * (time.time() - t_y), 2)
            for eb in (r.get("extra_boxes") or []):
                if any(_box_iou_norm(eb, it["box"]) > 0.45 for it in items):
                    continue
                items.append({"box": [float(v) for v in eb], "label": "object", "score": 0.5, "src": "depth"})
            t_s = time.time()
            if use_sam and items:
                sam_idxs = []
                sam_boxes = []
                for idx_i, it in enumerate(items):
                    b = it["box"]
                    area_f = max(0.0, (b[2] - b[0]) * (b[3] - b[1])) / 1e6
                    border = (b[0] <= 8.0) or (b[1] <= 8.0) or (b[2] >= 992.0) or (b[3] >= 992.0)
                    if border or area_f > 0.45:
                        continue
                    sam_idxs.append(idx_i)
                    sam_boxes.append(b)
                if sam_boxes:
                    sam.ensure_image(r["img_key"], rgb_arr=rgb)
                    res_batch = sam.predict_boxes_batch(sam_boxes)
                    for idx_i, (packed, sc) in zip(sam_idxs, res_batch):
                        it = items[idx_i]
                        it["sam_score"] = round(float(sc), 4)
                        if sc >= 0.40 or "mask_b64" not in it:
                            it["mask_b64"] = packed
            sam_ms = round(1000 * (time.time() - t_s), 2) if use_sam else 0.0
            return {
                "ok": True,
                "dets": items,
                "shape": list(rgb.shape[:2]),
                "yolo_ms": yolo_ms,
                "sam_ms": sam_ms,
                "ms": round(1000 * (time.time() - t), 2),
            }
        return {"ok": False, "error": f"unknown op {op}"}

    work_q: queue.Queue = queue.Queue()

    class H(socketserver.StreamRequestHandler):
        def handle(self):
            for line in self.rfile:
                try:
                    r = json.loads(line)
                    ev = threading.Event()
                    box = [None]
                    work_q.put((r, ev, box))
                    ev.wait()
                    out = box[0]
                except Exception as e:   # noqa: BLE001
                    out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                self.wfile.write((json.dumps(out) + "\n").encode())
                self.wfile.flush()

    class MultiTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    with MultiTCPServer((a.host, a.port), H) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True, name="curobo_tcp").start()
        try:
            while True:
                r, ev, box = work_q.get()
                try:
                    box[0] = _dispatch(r)
                except Exception as e:   # noqa: BLE001
                    box[0] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
                finally:
                    ev.set()
        except KeyboardInterrupt:
            srv.shutdown()


if __name__ == "__main__":
    main()
