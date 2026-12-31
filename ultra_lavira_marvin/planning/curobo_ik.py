"""GPU CuRobo 7-DoF IK with dynamic relative assets (`load_meshes=False`) and CPU DLS fallback."""
from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from copy import deepcopy
from functools import wraps
from typing import Any, Sequence

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as Ro

from ..hw import plan_priority
from ..hw.kin_marvin import Chain, DlsIK, human_branch_score, human_posture_seeds
from ..hw.robot_spec import (
    MARVIN_M6_CCS_40,
    MOUNT_TO_J1_T,
    RobotSpec,
    resolve_asset_path,
    wrist_coupled_margin_rad,
)

ARM_JOINTS = [f"joint{i}" for i in range(1, 8)]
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
TORSO_DIMS = (0.20, 0.24, 1.35)
TORSO_Z_OFFSET = -0.45
GPU_LOCK = threading.RLock()


def _arm_mount_T(spec: RobotSpec, arm: str) -> np.ndarray:
    if hasattr(spec, "arm_mount_T"):
        return np.asarray(spec.arm_mount_T(arm), dtype=float)
    bT = getattr(spec, "base_T_world", None)
    if bT and arm in bT:
        return np.asarray(bT[arm], dtype=float) @ np.linalg.inv(MOUNT_TO_J1_T[arm])
    T = np.eye(4, dtype=float)
    T[:3, 3] = np.asarray(spec.bases[arm], dtype=float)
    return T


def _yml_for(spec: RobotSpec, arm: str) -> str:
    if hasattr(spec, "curobo_yml_for"):
        path = spec.curobo_yml_for(arm)
        if os.path.isfile(path):
            return path
    return resolve_asset_path(f"marvin_{arm}_curobo.yml")


def _load_robot_dict(yml_path: str, *, load_meshes: bool = False) -> tuple[dict, dict]:
    """Load CuRobo YAML and rewrite URDF/asset paths relative to `yml_path` (zero STLs when `load_meshes=False`)."""
    yml_abs = os.path.abspath(yml_path)
    yml_dir = os.path.dirname(yml_abs)
    with open(yml_abs, "r", encoding="utf-8") as f:
        yml = yaml.safe_load(f)
    k = deepcopy(yml["robot_cfg"]["kinematics"])
    k["tool_frames"] = list(k.get("tool_frames") or [k["ee_link"]])
    k["format_version"] = 2.0
    k["asset_root_path"] = yml_dir
    raw_urdf = str(k.get("urdf_path") or "")
    if raw_urdf:
        uname = os.path.basename(raw_urdf)
        local_u = os.path.join(yml_dir, uname)
        k["urdf_path"] = local_u if os.path.isfile(local_u) else resolve_asset_path(uname)
    if not load_meshes:
        k["mesh_link_names"] = []
    cs = deepcopy(k.get("cspace", {}))
    if "default_joint_position" not in cs and "retract_config" in cs:
        cs["default_joint_position"] = cs["retract_config"]
    k["cspace"] = {kk: v for kk, v in cs.items() if kk in CSPACE_ALLOWED}
    k = {kk: v for kk, v in k.items() if kk in KIN_ALLOWED}
    return {"robot_cfg": {"kinematics": k}, "load_dynamics": False, "load_meshes": bool(load_meshes)}, k


def _upload_scene(solver, scene) -> None:
    checker = getattr(solver, "scene_collision_checker", None)
    cubes = getattr(getattr(checker, "data", None), "cuboids", None)
    if not callable(getattr(cubes, "load_batch", None)) or not scene.cuboid:
        solver.update_world(scene)
        return
    checker.data.clear(0)
    cubes.load_batch(scene.cuboid, 0)
    checker.data.scene_model = checker.scene_model = scene
    graph = getattr(solver, "graph_planner", None)
    if graph is not None:
        graph.reset_buffer()


class _ArmSolver:
    def __init__(self, robot, k, scene, dev, batch_size, use_cuda_graph, cu_mods, num_seeds=16):
        self.robot, self.k, self.scene, self.dev = robot, k, scene, dev
        self.batch_size, self.cuda_graph, self.cu, self.num_seeds = int(batch_size), bool(use_cuda_graph), cu_mods, int(num_seeds)
        self.tool = k["tool_frames"][0]
        self.cs_names = list(k["cspace"]["joint_names"])
        self.retract = np.asarray(k["cspace"]["default_joint_position"], dtype=np.float32)
        self._build(self.cuda_graph)

    def _build(self, cg: bool) -> None:
        with GPU_LOCK:
            self.ik = self.cu["InverseKinematics"](
                self.cu["InverseKinematicsCfg"].create(
                    robot=deepcopy(self.robot), scene_model=deepcopy(self.scene),
                    collision_cache={"obb": 32}, device_cfg=self.dev,
                    num_seeds=self.num_seeds, seed_solver_num_seeds=self.num_seeds,
                    position_tolerance=0.001, orientation_tolerance=0.02,
                    self_collision_check=True, use_cuda_graph=cg,
                    max_batch_size=self.batch_size, multi_env=False, max_goalset=1,
                )
            )
        self.cuda_graph = bool(cg)
        self.names = list(getattr(self.ik, "joint_names", self.cs_names))

    def update_world(self, scene_dict: dict) -> None:
        self.scene = deepcopy(scene_dict)
        sc = self.cu["Scene"].create(self.scene)
        with GPU_LOCK:
            _upload_scene(self.ik, sc)

    def make_state(self, Q: np.ndarray):
        Q = np.asarray(Q, dtype=np.float32).reshape(-1, 7)
        names = self.names or self.cs_names
        row = np.array([self.retract[self.cs_names.index(n)] if n in self.cs_names else 0.0 for n in names], np.float32)
        full = np.repeat(row[None], len(Q), axis=0)
        for i, n in enumerate(ARM_JOINTS):
            full[:, names.index(n)] = Q[:, i]
        return self.cu["JointState"].from_position(self.cu["torch"].as_tensor(full, device=self.dev.device), joint_names=names)


def _requires_scene(fn):
    @wraps(fn)
    def guarded(self, arm, *args, **kwargs):
        plan_priority.checkpoint()
        with self._scene_update_lock:
            if arm in self._dirty_scenes:
                raise RuntimeError(f"world_sync_required:{arm}")
            return fn(self, arm, *args, **kwargs)
    return guarded


class CuRoboMarvinIK:
    """Dual-arm 7-DoF GPU CuRobo IK solver with transparent CPU `Chain`/`DlsIK` fallback."""

    def __init__(
        self,
        spec: RobotSpec | None = None,
        *,
        use_curobo: bool = True,
        n_return: int = 32,
        use_cuda_graph: bool = True,
        batch_sizes: tuple[int, ...] = (4, 16, 64),
        torso_dims: tuple[float, float, float] = TORSO_DIMS,
        torso_z_offset: float = TORSO_Z_OFFSET,
        warmup: bool = True,
        num_seeds: int | None = None,
        load_meshes: bool = False,
    ):
        self.spec = spec or MARVIN_M6_CCS_40
        self.num_seeds = max(8, int(num_seeds) if num_seeds is not None else int(os.environ.get("MARVIN_CUROBO_SEEDS", "16")))
        self.n_return = min(max(1, int(n_return)), self.num_seeds)
        self.cuda_graph = bool(use_cuda_graph)
        self.batch_sizes = tuple(sorted({int(b) for b in batch_sizes if int(b) > 1}))
        self.torso_dims = tuple(float(v) for v in torso_dims)
        self.torso_z_offset = float(torso_z_offset)
        self.warmup = bool(warmup)
        self.load_meshes = bool(load_meshes)
        self.calls = 0

        self._scene_update_lock = threading.RLock()
        self._dirty_scenes: set[str] = set()
        self._kin_chain = Chain(self.spec)
        self._dls_ik = DlsIK(self.spec, n_random=3)
        self._cu: dict[str, Any] | None = None
        self.dev: Any = None
        self.available = False
        self.backend = "cpu_dls"
        self.fallback_reason: str | None = None

        self._robot_cfg: dict[str, tuple[dict, dict]] = {}
        self._base_scene: dict[str, dict] = {}
        self._scene: dict[str, dict] = {}
        self._single: dict[str, _ArmSolver] = {}
        self._batch: dict[tuple[str, int], _ArmSolver] = {}
        self._mp: dict[str, Any] = {}
        self._mp_sig: dict[str, tuple] = {}
        self._scene_sig: dict[str, tuple] = {}
        self._dyn_obs_env: list[dict] = []
        self._dyn_ignore: set[str] = set()
        self._dyn_mount_boxes: dict[str, list[dict]] = {"left": [], "right": []}
        self._mount_T: dict[str, np.ndarray] = {}
        self._mount_T_inv: dict[str, np.ndarray] = {}
        self._mount_pos: dict[str, np.ndarray] = {}
        self.warmup_stats: dict[str, dict[str, Any]] = {}

        for arm in ("left", "right"):
            M = _arm_mount_T(self.spec, arm)
            self._mount_T[arm], self._mount_T_inv[arm], self._mount_pos[arm] = M, np.linalg.inv(M), M[:3, 3].copy()
            scene = self._build_scene(arm)
            self._base_scene[arm], self._scene[arm] = deepcopy(scene), deepcopy(scene)

        if use_curobo:
            self._try_init_curobo()
        else:
            self.fallback_reason = "disabled_by_config"

    def _try_init_curobo(self) -> None:
        try:
            import torch
            if not torch.cuda.is_available():
                self.fallback_reason = "cuda_unavailable"
                return
            from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
            from curobo.scene import Scene
            from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose

            cu = {
                "torch": torch, "InverseKinematics": InverseKinematics, "InverseKinematicsCfg": InverseKinematicsCfg,
                "Scene": Scene, "DeviceCfg": DeviceCfg, "GoalToolPose": GoalToolPose, "JointState": JointState, "Pose": Pose,
            }
            dev = DeviceCfg()
            for arm in ("left", "right"):
                yp = _yml_for(self.spec, arm)
                if not os.path.isfile(yp):
                    raise FileNotFoundError(f"CuRobo YAML not found: {yp}")
                robot, k = _load_robot_dict(yp, load_meshes=self.load_meshes)
                self._robot_cfg[arm] = (robot, k)
                self._single[arm] = _ArmSolver(robot, k, self._scene[arm], dev, 1, self.cuda_graph, cu, self.num_seeds)
            self._cu, self.dev, self.available, self.backend, self.fallback_reason = cu, dev, True, "curobo", None
            if self.warmup:
                for arm in ("left", "right"):
                    t0 = time.perf_counter()
                    q_ref = np.asarray(self._single[arm].retract, float).reshape(7)
                    self.solve(arm, self.fk(arm, q_ref), q_ref, allow_wrist_fallback=False, allow_dls_fallback=False)
                    self.warmup_stats[arm] = {"elapsed_ms": (time.perf_counter() - t0) * 1000.0, "error": None}
        except Exception as exc:
            self._single.clear()
            self._batch.clear()
            self._cu = self.dev = None
            self.available, self.backend, self.fallback_reason = False, "cpu_dls", f"{type(exc).__name__}: {exc}"

    @property
    def max_batch(self) -> int:
        return self.batch_sizes[-1] if self.batch_sizes else 1

    def _build_scene(self, arm: str) -> dict:
        M_L, M_R = _arm_mount_T(self.spec, "left"), _arm_mount_T(self.spec, "right")
        M = M_L if arm == "left" else M_R
        sh_z, tz = float(M[2, 3]), float(self.spec.table_z)
        ped_env = np.array([0.5 * (M_L[0, 3] + M_R[0, 3]), 0.5 * (M_L[1, 3] + M_R[1, 3]), sh_z + self.torso_z_offset, 1.0])
        ped_m = (np.linalg.inv(M) @ ped_env)[:3]
        return {
            "cuboid": {
                "table": {"dims": [3.0, 3.0, 0.05], "pose": [0.0, 0.0, -(sh_z - tz) - 0.025, 1.0, 0.0, 0.0, 0.0]},
                "torso": {"dims": list(self.torso_dims), "pose": [float(ped_m[0]), float(ped_m[1]), float(ped_m[2]), 1.0, 0.0, 0.0, 0.0]},
            }
        }

    def _get_batch_solver(self, arm: str, batch_size: int) -> _ArmSolver:
        assert self.available and self._cu is not None
        key = (arm, int(batch_size))
        if key not in self._batch:
            robot, k = self._robot_cfg[arm]
            self._batch[key] = _ArmSolver(robot, k, self._scene[arm], self.dev, batch_size, self.cuda_graph, self._cu, self.num_seeds)
        return self._batch[key]

    def _in_workspace_mask(self, arm: str, Ts_env: np.ndarray) -> np.ndarray:
        pos = Ts_env[:, :3, 3]
        d = np.linalg.norm(pos - self._mount_pos[arm][None, :], axis=1)
        return (d >= 0.06) & (d <= 0.96) & (pos[:, 2] >= float(self.spec.table_z) - 0.08) & np.all(np.isfinite(pos), axis=1)

    def fk(self, arm: str, q) -> np.ndarray:
        if not self.available:
            return self._kin_chain.fk(arm, q)
        s = self._single[arm]
        with GPU_LOCK:
            tp = s.ik.kinematics.compute_kinematics(s.make_state(np.asarray(q, np.float32).reshape(1, 7))).tool_poses
        pos = tp.position.detach().cpu().numpy().reshape(-1, 3)[0]
        qw, qx, qy, qz = tp.quaternion.detach().cpu().numpy().reshape(-1, 4)[0]
        T_m = np.eye(4, dtype=float)
        T_m[:3, :3], T_m[:3, 3] = Ro.from_quat([qx, qy, qz, qw]).as_matrix(), pos
        return self._mount_T[arm] @ T_m

    def _wrist_ok(self, q) -> bool:
        k = float(getattr(self.spec, "wrist_couple_k", 0.0) or 0.0)
        fw = float(getattr(self.spec, "wrist_couple_fw_rad", 0.0) or 0.0)
        return True if (k <= 0.0 or fw <= 0.0) else wrist_coupled_margin_rad(q, np.radians(5.0), k, fw) >= -1e-8

    def _pick_best(self, arm: str, succ: np.ndarray, pos: np.ndarray, idx: list[int], seed: np.ndarray) -> np.ndarray | None:
        Q = pos[np.asarray(succ, bool).reshape(-1)][:, idx].astype(float)
        Q = np.array([q for q in Q if self._wrist_ok(q)], dtype=float)
        if len(Q) == 0:
            return None
        return min(Q, key=lambda qi: human_branch_score(self._kin_chain, arm, qi, seed)).copy()

    def _robot_spheres(self, arm: str, q) -> np.ndarray:
        if self.available:
            s = self._single[arm]
            with GPU_LOCK:
                sph = s.ik.kinematics.compute_kinematics(s.make_state(np.asarray(q, np.float32).reshape(1, 7))).robot_spheres.detach().cpu().numpy()
            return np.asarray(sph, dtype=float).reshape(-1, 4)
        joints, T = self._kin_chain.fk_all(arm, q)
        tcp = T[:3, 3] + T[:3, 0] * float(self.spec.tcp_offset)
        pts_env = [o for o, _ in joints[1:]] + [T[:3, 3], tcp]
        radii = [0.045] * len(joints[1:]) + [0.045, 0.030]
        M_inv = self._mount_T_inv[arm]
        return np.asarray([list((M_inv @ np.r_[p, 1.0])[:3]) + [r] for p, r in zip(pts_env, radii)], dtype=float)

    _fk_spheres = _robot_spheres

    def _table_clearance(self, arm: str, sph: np.ndarray) -> float:
        cub = (self._scene.get(arm) or {}).get("cuboid", {}).get("table")
        if not cub:
            return -1.0
        dims, ctr = np.asarray(cub["dims"], float), np.asarray(cub["pose"][:3], float)
        lo_b, hi_b = ctr - 0.5 * dims, ctr + 0.5 * dims
        p, r = sph[:, :3], sph[:, 3]
        dist = np.linalg.norm(p - np.clip(p, lo_b, hi_b), axis=1) - r
        inside = np.all((p >= lo_b) & (p <= hi_b), axis=1)
        if np.any(inside):
            dist = np.where(inside, -(np.minimum(np.min(p - lo_b, axis=1), np.min(hi_b - p, axis=1)) + r), dist)
        return float(dist.min()) if dist.size else -1.0

    def _self_collision_free(self, arm: str, sph: np.ndarray) -> bool:
        return True

    def solve_tcp(self, arm: str, pos: Sequence[float], R: np.ndarray, seed: Sequence[float]) -> np.ndarray | None:
        return self.solve(arm, self._kin_chain.tcp_to_vlink6(pos, R), seed)

    @_requires_scene
    def solve(self, arm: str, T_env, seed, allow_wrist_fallback: bool = True, allow_dls_fallback: bool = True) -> np.ndarray | None:
        self.calls += 1
        T_env = np.asarray(T_env, dtype=float)
        if not bool(self._in_workspace_mask(arm, T_env.reshape(1, 4, 4))[0]):
            return None
        seed_arr = np.asarray(seed, dtype=float).reshape(7)
        if not self.available:
            q = self._dls_ik.solve(arm, T_env, seed_arr)
            if q is None:
                return None
            if self._dyn_mount_boxes.get(arm) and self._obstacles_clearance(arm, self._robot_spheres(arm, q)) < -1e-4:
                return None
            return q
        assert self._cu is not None
        s = self._single[arm]
        Tb = self._mount_T_inv[arm] @ T_env
        qx, qy, qz, qw = Ro.from_matrix(Tb[:3, :3]).as_quat()
        with GPU_LOCK:
            goal = self._cu["GoalToolPose"].from_poses(
                {s.tool: self._cu["Pose"](
                    position=self._cu["torch"].as_tensor(Tb[:3, 3], dtype=self._cu["torch"].float32, device=s.dev.device).reshape(1, 3),
                    quaternion=self._cu["torch"].as_tensor([qw, qx, qy, qz], dtype=self._cu["torch"].float32, device=s.dev.device).reshape(1, 4),
                )},
                ordered_tool_frames=[s.tool], num_goalset=1,
            )
            try:
                res = s.ik.solve_pose(goal_tool_poses=goal, current_state=s.make_state(seed_arr), return_seeds=self.n_return)
            except RuntimeError:
                if not s.cuda_graph:
                    raise
                self.cuda_graph = False
                s._build(cg=False)
                res = s.ik.solve_pose(goal_tool_poses=goal, current_state=s.make_state(seed_arr), return_seeds=self.n_return)
        if res.success is None:
            return None
        succ = res.success.detach().cpu().numpy().reshape(-1)
        pos = res.js_solution.position.detach().cpu().numpy().reshape(len(succ), -1)
        names = list(getattr(res.js_solution, "joint_names", None) or s.cs_names)
        q_best = self._pick_best(arm, succ, pos, [names.index(j) for j in ARM_JOINTS], seed_arr)
        if q_best is None and allow_dls_fallback:
            q_dls = self._dls_ik.solve(arm, T_env, seed_arr)
            if q_dls is not None and self._wrist_ok(q_dls) and self._obstacles_clearance(arm, self._robot_spheres(arm, q_dls)) >= -1e-4:
                return q_dls
        return q_best

    @_requires_scene
    def solve_many(self, arm: str, Ts_env, seeds, allow_wrist_fallback: bool = True, allow_dls_fallback: bool = True) -> list[np.ndarray | None]:
        Ts = np.asarray(Ts_env, dtype=float).reshape(-1, 4, 4)
        n = len(Ts)
        if n == 0:
            return []
        S = np.asarray(seeds, dtype=float)
        S = np.repeat(S.reshape(1, 7), n, axis=0) if S.ndim == 1 else S.reshape(n, 7)
        if (not self.available) or n == 1 or not self.batch_sizes:
            return [self.solve(arm, Ts[i], S[i], allow_wrist_fallback, allow_dls_fallback) for i in range(n)]
        max_b = self.max_batch
        if n > max_b:
            out: list[np.ndarray | None] = []
            for i in range(0, n, max_b):
                out.extend(self.solve_many(arm, Ts[i : i + max_b], S[i : i + max_b], allow_wrist_fallback, allow_dls_fallback))
            return out
        assert self._cu is not None
        B = next(b for b in self.batch_sizes if b >= n)
        s = self._get_batch_solver(arm, B)
        Tb = self._mount_T_inv[arm][None] @ Ts
        Sb = S
        if n < B:
            Tb = np.concatenate([Tb, np.repeat(Tb[:1], B - n, axis=0)], axis=0)
            Sb = np.concatenate([Sb, np.repeat(Sb[:1], B - n, axis=0)], axis=0)
        xyzw = Ro.from_matrix(Tb[:, :3, :3]).as_quat().reshape(B, 4)
        wxyz = xyzw[:, [3, 0, 1, 2]]
        self.calls += 1
        with GPU_LOCK:
            goal = self._cu["GoalToolPose"].from_poses(
                {s.tool: self._cu["Pose"](
                    position=self._cu["torch"].as_tensor(Tb[:, :3, 3], dtype=self._cu["torch"].float32, device=s.dev.device).reshape(B, 3),
                    quaternion=self._cu["torch"].as_tensor(wxyz, dtype=self._cu["torch"].float32, device=s.dev.device).reshape(B, 4),
                )},
                ordered_tool_frames=[s.tool], num_goalset=1,
            )
            res = s.ik.solve_pose(goal_tool_poses=goal, current_state=s.make_state(Sb), return_seeds=self.n_return)
        if res.success is None:
            return [None] * n
        succ = res.success.detach().cpu().numpy().reshape(B, -1)[:n]
        pos = res.js_solution.position.detach().cpu().numpy().reshape(B, succ.shape[1], -1)[:n]
        names = list(getattr(res.js_solution, "joint_names", None) or s.cs_names)
        idx = [names.index(j) for j in ARM_JOINTS]
        return [self._pick_best(arm, succ[b], pos[b], idx, S[b]) for b in range(n)]

    solve_batch = solve_many

    def _normalize_obs_box(self, b: dict) -> dict | None:
        if not isinstance(b, dict):
            return None
        bid, yaw = str(b.get("id") or f"obs_{id(b)}"), float(b.get("yaw", 0.0) or 0.0)
        if "center" in b and ("dims" in b or "size" in b):
            c = np.asarray(b["center"], dtype=float).reshape(3)
            d = np.asarray(b["dims"] if "dims" in b else b["size"], dtype=float).reshape(3)
        elif "c" in b and "h" in b and "top" in b:
            cxy, hxy = np.asarray(b["c"], float).reshape(2), np.asarray(b["h"], float).reshape(2)
            zlo, zhi = float(b.get("bot", self.spec.table_z)), float(b["top"])
            if zhi <= zlo + 0.004:
                return None
            c, d = np.array([cxy[0], cxy[1], 0.5 * (zlo + zhi)]), np.array([2.0 * hxy[0], 2.0 * hxy[1], zhi - zlo])
        else:
            return None
        return {"id": bid, "center": c, "dims": d, "yaw": yaw} if (np.all(np.isfinite(c)) and np.all(np.isfinite(d)) and np.all(d > 0.004)) else None

    def _build_dynamic_scene(self, arm: str, boxes_env: list[dict], ignore_ids: set[str]) -> tuple[dict, list[dict], tuple]:
        scene = deepcopy(self._base_scene[arm])
        cubs, M_inv, mboxes, sig = scene.setdefault("cuboid", {}), self._mount_T_inv[arm], [], []
        for k_i, raw in enumerate(boxes_env):
            nb = self._normalize_obs_box(raw)
            if nb is None or nb["id"] in ignore_ids or len(mboxes) >= 28:
                continue
            T_env = np.eye(4, dtype=float)
            cy, sy = float(np.cos(nb["yaw"])), float(np.sin(nb["yaw"]))
            T_env[0, 0], T_env[0, 1], T_env[1, 0], T_env[1, 1] = cy, -sy, sy, cy
            T_env[:3, 3] = nb["center"]
            T_m = M_inv @ T_env
            pos_m, R_m = T_m[:3, 3], T_m[:3, :3]
            qx, qy, qz, qw = Ro.from_matrix(R_m).as_quat()
            dims = nb["dims"]
            cubs[f"dyn_{k_i}_{nb['id']}"] = {
                "dims": [float(v) for v in dims],
                "pose": [float(pos_m[0]), float(pos_m[1]), float(pos_m[2]), float(qw), float(qx), float(qy), float(qz)],
            }
            mboxes.append({"id": nb["id"], "pos": pos_m.copy(), "R": R_m.copy(), "half": 0.5 * dims.copy()})
            sig.append((nb["id"], *map(float, pos_m), *map(float, dims), float(nb["yaw"])))
        return scene, mboxes, tuple(sig)

    def set_world_obstacles(self, boxes_env: Sequence[dict] | None, ignore_ids=None, arms: tuple[str, ...] = ("left", "right")) -> bool:
        with self._scene_update_lock:
            obs_list, ign = list(boxes_env or []), {str(x) for x in (ignore_ids or ())}
            changed = False
            for arm in arms:
                scene_dict, mboxes, sig = self._build_dynamic_scene(arm, obs_list, ign)
                if self._scene_sig.get(arm) == sig:
                    continue
                if self.available and arm in self._single:
                    self._single[arm].update_world(scene_dict)
                    for (b_arm, _), b_s in list(self._batch.items()):
                        if b_arm == arm:
                            b_s.update_world(scene_dict)
                    if arm in self._mp and self._cu is not None:
                        with GPU_LOCK:
                            _upload_scene(self._mp[arm], self._cu["Scene"].create(deepcopy(scene_dict)))
                self._scene[arm], self._dyn_mount_boxes[arm], self._scene_sig[arm] = scene_dict, mboxes, sig
                changed = True
            self._dyn_obs_env, self._dyn_ignore = obs_list, ign
            self._dirty_scenes.difference_update(arms)
            return changed

    @contextmanager
    def ignore_obstacles_ctx(self, ignore_ids):
        prev_obs, prev_ign = list(self._dyn_obs_env), set(self._dyn_ignore)
        try:
            self.set_world_obstacles(prev_obs, ignore_ids=prev_ign | {str(x) for x in (ignore_ids or ())})
            yield
        finally:
            self.set_world_obstacles(prev_obs, ignore_ids=prev_ign)

    def _obstacles_clearance(self, arm: str, sph: np.ndarray, ignore_ids: set[str] | None = None) -> float:
        mboxes = self._dyn_mount_boxes.get(arm) or []
        if not mboxes or sph.shape[0] == 0:
            return 9.9
        ign, p, r, min_d = set(ignore_ids or ()), sph[:, :3], sph[:, 3], 9.9
        for mb in mboxes:
            if mb["id"] in ign:
                continue
            q = np.abs((p - mb["pos"][None, :]) @ mb["R"]) - mb["half"][None, :]
            sd = float((np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(np.max(q, axis=1), 0.0) - r).min())
            min_d = min(min_d, sd)
        return min_d

    @_requires_scene
    def path_obstacle_clearance(self, arm: str, qs: Sequence[np.ndarray] | np.ndarray, ignore_ids=None, substeps_rad: float = 0.08) -> float:
        if not (self._dyn_mount_boxes.get(arm) or []):
            return 9.9
        q_list = [np.asarray(q, float).reshape(7) for q in qs]
        if not q_list:
            return 9.9
        samples = [q_list[0]]
        for qa, qb in zip(q_list[:-1], q_list[1:]):
            n = max(1, int(np.ceil(float(np.max(np.abs(qb - qa))) / max(0.02, float(substeps_rad)))))
            samples.extend(qa + (qb - qa) * (i / n) for i in range(1, n + 1))
        return min(self._obstacles_clearance(arm, self._robot_spheres(arm, q_s), ignore_ids=ignore_ids) for q_s in samples)

    @_requires_scene
    def plan_cspace(
        self, arm: str, q_start: np.ndarray, q_goal: np.ndarray, q_other: np.ndarray | None = None,
        sl=None, max_attempts: int = 6, min_obs_clear: float = -0.002, step_rad: float = 0.12, min_tcp_z: float | None = None,
    ) -> list[np.ndarray] | None:
        q0, q1 = np.asarray(q_start, float).reshape(7), np.asarray(q_goal, float).reshape(7)
        if float(np.max(np.abs(q1 - q0))) < 1e-3:
            return [q1.copy()]
        n_st = max(2, int(np.ceil(float(np.max(np.abs(q1 - q0))) / max(0.03, float(step_rad)))))
        out = [q0 + (q1 - q0) * (i / n_st) for i in range(1, n_st + 1)]
        other = "right" if arm == "left" else "left"
        for q_i in out:
            if not self._wrist_ok(q_i):
                return None
            if sl is not None:
                if float(sl.tip_clear(arm, q_i)) < 0.005 or float(sl.body_clearance(arm, q_i)) < 0.010:
                    return None
                if min_tcp_z is not None and float(sl.chain.tcp_pose(arm, q_i)[0][2]) < float(min_tcp_z):
                    return None
                if q_other is not None and float(sl.arm_clear({arm: q_i, other: q_other})) < 0.015:
                    return None
        if self.path_obstacle_clearance(arm, [q0] + out, substeps_rad=max(0.06, step_rad * 0.6)) < float(min_obs_clear):
            return None
        return out


def world_boxes_from_objs(objs: dict[str, Any] | None, table_z: float, ignore_ids=None, pad_xy: float = 0.014, pad_z: float = 0.012) -> list[dict[str, Any]]:
    ign, boxes = {str(x) for x in (ignore_ids or ())}, []
    for oid, o in (objs or {}).items():
        sid = str(oid)
        if not isinstance(o, dict) or o.get("stale") or sid in ign or o.get("center") is None or o.get("half") is None:
            continue
        c, h = np.asarray(o["center"], float).reshape(-1), np.asarray(o["half"], float).reshape(-1)
        if c.size < 3 or h.size < 2 or not (np.all(np.isfinite(c)) and np.all(np.isfinite(h))):
            continue
        z_hi = float(o.get("top_z") or (c[2] + (h[2] if h.size >= 3 else 0.04))) + float(pad_z)
        if z_hi <= float(table_z) + 0.015:
            continue
        boxes.append({
            "id": sid,
            "center": np.array([c[0], c[1], 0.5 * (float(table_z) + z_hi)], float),
            "dims": np.array([2.0 * (h[0] + pad_xy), 2.0 * (h[1] + pad_xy), max(0.02, z_hi - float(table_z))], float),
            "yaw": float(np.radians(float(o.get("yaw_deg", 0.0) or 0.0))),
        })
    return boxes


MarvinCuroboIK = CuRoboMarvinIK
CuRoboIK = CuRoboMarvinIK

__all__ = [
    "ARM_JOINTS", "CuRoboIK", "CuRoboMarvinIK", "GPU_LOCK", "MarvinCuroboIK",
    "TORSO_DIMS", "TORSO_Z_OFFSET", "world_boxes_from_objs",
]
