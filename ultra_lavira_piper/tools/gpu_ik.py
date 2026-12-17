"""Batched GPU IK (cuRobo, robot PC RTX 4090) for one Piper + Pika arm, as a drop-in IK backend for the offline pour
planners (tools/pour_bimanual.py, tools/pour_tube.py --ik gpu). N world-frame target poses -> ONE cuRobo call.

Frames / limits = the CPU planner's (kin_piper.Chain, safety.SafetyLayer):
  * target = the VIRTUAL link6 pose in the world frame (Chain.fk convention: x approach, y fingers); the TCP is that
    pose + tcp_offset along x (pour_tube.Planner.T_of), so a TCP target goes through solve_tcp() -> T_of here too
  * world -> arm base with Chain.base_T(arm) = the spec's base_T_world (robot_spec.from_cell on the robot cell; the
    measured stand-in on the Mac). The cuRobo model (spec.curobo_yml, tools/build_curobo_piper.py) has the same URDF
    chain (piper_description.urdf) and its tool frame vlink6 = link6 @ Ry(-90 deg) = spec.flange
  * joint limits: spec.q_lo / q_hi shrunk by SafetyCfg.joint_margin (+ LIMIT_EPS) through cuRobo's cspace
    position_limit_clip, so the optimiser stays inside the safety margins
  * NO collision terms (no self-collision, no scene): the CPU Chain.ik has none either; every clearance stays with the
    planners' CPU checks
CORRECTNESS CONTRACT: every GPU solution is re-verified before it is returned: FK(q) vs the target (position <=
VERIFY_POS 1 mm, rotation <= VERIFY_ROT 0.5 deg) and inside the safety joint band. That check (verify) runs as ONE
float64 torch batch of the Chain.fk recursion (fk_agreement: <= 1e-8 mm vs Chain.fk on 10k random q), not on the CPU;
the CPU Chain.fk re-check (verify_cpu semantics) runs on the chosen plan's Cartesian lines (pour_bimanual.fk_check:
left transit / descend / down_pre / approach / lift, right r_down_pre ... r_rise) and on every run-time path
(pour_bimanual.fk_path_check: correction move, r_lower / r_extract / r_carry_back / r_place). A solution that fails
either check counts as an IK failure (never "repaired"). The planners' PASS / FAIL still comes only
from their CPU checks on the final joint paths: the GPU only proposes q, so it can change WHICH plan is found, never
whether a plan is judged safe.

Batching: cuRobo captures CUDA graphs per max_batch_size; one solver per bucket (BUCKETS), built lazily (~5-15 s each
the first time), the batch is padded to the bucket. Each target can carry its own seed q (Cartesian lines: the previous
waypoint / the line start); the seed is the cuRobo current_state + seed_config of that problem, the other num_seeds - 1
seeds are cuRobo's own. Of the return_seeds best solutions per target the verified one closest to the seed (max |dq|,
pick "seed": branch continuity, frozen curobo_ik.CuroboIK semantics) or with the largest min joint margin (pick
"margin": pour_tube.Planner.ik without continuity) is returned.

Fallback: available() is False without torch / CUDA / curobo (the Mac) -> the planners keep their CPU path (--ik auto).

usage (robot PC, <repo-root>, offline only, nothing is opened):
  PYTHONDONTWRITEBYTECODE=1 python -m ultra_lavira_piper.tools.gpu_ik [--cell config/cell.json]
      [--n 1000] [--seeds 32]
  agreement report: random in-margin q (both arms, TCP above the table) -> FK targets -> GPU batch vs Chain.ik (DLS,
  one pose at a time): success rates, GPU-vs-CPU FK agreement of the returned q, verify failures, timing.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from copy import deepcopy

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PIPER = os.path.dirname(HERE)
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
VERIFY_POS = 1e-3            # m: CPU FK of a GPU solution vs the target
VERIFY_ROT = np.radians(0.5)
LIMIT_EPS = 0.002            # rad: cuRobo limits this far INSIDE the safety margins (float32 / clip rounding)
BUCKETS = (8, 64, 512)      # largest = chunk size. 1024 / 2048 / 4096: the 2nd call (CUDA graph replay) of that
                             # bucket dies with "illegal memory access" (cuRobo 78fd485, torch 2.7, 4090; 2026-10-21)
GPU_POS_TOL = 5e-4           # cuRobo success tolerances (tighter than the CPU verification)
GPU_ROT_TOL = 0.005
# batched DLS (lines): Chain.ik's algorithm, stops at 20x tighter tolerances than verify (Chain.ik: 1 mm / 0.01 rad)
DLS_ITERS, DLS_TOL_P, DLS_TOL_R = 60, 5e-5, 5e-4
DLS_LOOSE_P, DLS_LOOSE_R = 8e-4, 8e-3    # after DLS_ITERS: accepted like Chain.ik (1 mm / 0.01 rad), inside verify
# frozen curobo_ik.CuroboIK filter of the robot yml keys (curobo v2 config translation), same lists
KIN_ALLOWED = {"format_version", "base_link", "tool_frames", "collision_link_names", "collision_spheres",
               "collision_sphere_buffer", "extra_collision_spheres", "self_collision_ignore", "self_collision_buffer",
               "asset_root_path", "mesh_link_names", "lock_joints", "extra_links", "cspace", "urdf_path",
               "use_global_cumul", "grasp_contact_link_names"}
CSPACE_ALLOWED = {"joint_names", "default_joint_position", "cspace_distance_weight", "null_space_weight",
                  "null_space_maximum_distance", "max_acceleration", "max_jerk", "velocity_scale",
                  "acceleration_scale", "jerk_scale", "position_limit_clip"}

_AVAIL = None


def available() -> bool:
    """torch with CUDA + curobo importable (cached); False on the Mac"""
    global _AVAIL
    if _AVAIL is None:
        try:
            import torch
            import curobo.inverse_kinematics   # noqa: F401
            _AVAIL = bool(torch.cuda.is_available())
        except Exception:   # noqa: BLE001 - any import / driver problem -> CPU path
            _AVAIL = False
    return _AVAIL


def rot_err(Ra, Rb):
    """rotation angle(s) between rotation matrices (..., 3, 3)"""
    c = (np.trace(np.swapaxes(Ra, -1, -2) @ Rb, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.arccos(np.clip(c, -1.0, 1.0))


def mat_to_wxyz(R):
    """(N, 3, 3) -> (N, 4) w x y z (cuRobo order)"""
    from scipy.spatial.transform import Rotation as Ro
    x = Ro.from_matrix(R).as_quat()          # x y z w
    return np.c_[x[:, 3], x[:, :3]]


class GpuIK:
    """batched IK for both arms (one cuRobo robot model in the arm base frame; the arm only selects base_T)"""

    def __init__(self, sl, num_seeds=32, return_seeds=8, yml=None, log=print):
        import torch
        import yaml
        from curobo.types import DeviceCfg
        self.torch = torch
        self.sl, self.spec, self.chain = sl, sl.spec, sl.chain
        self.num_seeds, self.return_seeds = int(num_seeds), int(min(return_seeds, num_seeds))
        self.log = log
        self.lo, self.hi = sl._lims()
        yml_path = os.path.abspath(yml or self.spec.curobo_yml)
        yml_dir = os.path.dirname(yml_path)
        y = yaml.safe_load(open(yml_path))
        k = deepcopy(y["robot_cfg"]["kinematics"])
        for pk in ("urdf_path", "asset_root_path"):
            if k.get(pk) and not os.path.isabs(k[pk]):
                k[pk] = os.path.normpath(os.path.join(yml_dir, k[pk]))
        k["tool_frames"] = list(k.get("tool_frames") or [k["ee_link"]])
        k["format_version"] = 2.0
        cs = deepcopy(k.get("cspace", {}))
        if "default_joint_position" not in cs and "retract_config" in cs:
            cs["default_joint_position"] = cs["retract_config"]
        cs["position_limit_clip"] = float(sl.cfg.joint_margin) + LIMIT_EPS   # inside the SAFETY margins
        k["cspace"] = {kk: v for kk, v in cs.items() if kk in CSPACE_ALLOWED}
        k = {kk: v for kk, v in k.items() if kk in KIN_ALLOWED}
        self.robot = {"robot_cfg": {"kinematics": k}, "load_dynamics": False}
        self.tool = k["tool_frames"][0]
        self.cs_names = list(k["cspace"]["joint_names"])
        self.retract = np.asarray(k["cspace"]["default_joint_position"], float)
        self.dev = DeviceCfg()
        self._solvers = {}
        self.stats = dict(calls=0, targets=0, gpu_ok=0, verified=0, rejected=0, t_gpu=0.0, t_verify=0.0, t_build=0.0)

    # --------------------------------------------------------- solvers
    def _solver(self, n):
        from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
        b = next((x for x in BUCKETS if x >= n), None)
        if b is None:
            raise ValueError(f"batch {n} > {BUCKETS[-1]} (split by the caller)")
        if b not in self._solvers:
            t = time.time()
            cfg = InverseKinematicsCfg.create(
                robot=self.robot, scene_model=None, device_cfg=self.dev, num_seeds=self.num_seeds,
                seed_solver_num_seeds=self.num_seeds, position_tolerance=GPU_POS_TOL,
                orientation_tolerance=GPU_ROT_TOL, self_collision_check=False, load_collision_spheres=False,
                use_cuda_graph=True, max_batch_size=b, multi_env=False, max_goalset=1)
            ik = InverseKinematics(cfg)
            names = list(ik.joint_names)
            if [n_ for n_ in names if n_ in ARM_JOINTS] != ARM_JOINTS:
                raise RuntimeError(f"cuRobo joint names {names} do not contain {ARM_JOINTS} in order")
            self._check_limits(ik)
            self._solvers[b] = (ik, names)
            dt = time.time() - t
            self.stats["t_build"] += dt
            self.log(f"[gpu_ik] cuRobo IK solver batch {b}, {self.num_seeds} seeds: built in {dt:.1f} s")
        return b, self._solvers[b]

    def _check_limits(self, ik):
        """cuRobo's (clipped) limits must lie inside the safety band [q_lo + m, q_hi - m] (else every solution near a
        limit would be rejected by the CPU check: the backend would silently lose reach)"""
        try:
            jl = ik.kinematics.get_joint_limits()
            pos = jl.position.detach().cpu().numpy().reshape(2, -1)
            names = list(jl.joint_names)
            idx = [names.index(n) for n in ARM_JOINTS]
            lo, hi = pos[0, idx], pos[1, idx]
        except Exception as e:   # noqa: BLE001 - API drift: the CPU verification still guards every solution
            self.log(f"[gpu_ik] WARNING: cuRobo joint limits unreadable ({type(e).__name__}: {e}); relying on the "
                     f"CPU margin check")
            return
        if np.any(lo < self.lo - 1e-4) or np.any(hi > self.hi + 1e-4):
            raise RuntimeError(f"cuRobo limits {np.round(lo, 4).tolist()} / {np.round(hi, 4).tolist()} exceed the "
                               f"safety band {np.round(self.lo, 4).tolist()} / {np.round(self.hi, 4).tolist()}")
        self.limits = (lo, hi)

    # --------------------------------------------------------- solve
    def solve(self, arm, T, seeds=None, pick="seed"):
        """T: (N, 4, 4) virtual link6 targets (world). seeds: None | (6,) | (N, 6). Returns (q (N, 6), ok (N,));
        q rows of failures are NaN. Every ok row passed the CPU verification (FK + margins)"""
        T = np.asarray(T, float).reshape(-1, 4, 4)
        N = len(T)
        q_out, ok_out = np.full((N, 6), np.nan), np.zeros(N, bool)
        if N == 0:
            return q_out, ok_out
        if seeds is None:
            S = np.tile(np.clip(self.retract, self.lo, self.hi), (N, 1))
        else:
            S = np.asarray(seeds, float)
            S = np.tile(S, (N, 1)) if S.ndim == 1 else S
            S = np.clip(S, self.lo, self.hi)
        Binv = np.linalg.inv(self.chain.base_T(arm))
        Tb = Binv[None] @ T
        for i0 in range(0, N, BUCKETS[-1]):
            sl_ = slice(i0, min(N, i0 + BUCKETS[-1]))
            q, ok = self._solve_chunk(arm, T[sl_], Tb[sl_], S[sl_], pick)
            q_out[sl_], ok_out[sl_] = q, ok
        return q_out, ok_out

    def _solve_chunk(self, arm, T, Tb, S, pick):
        import torch
        from curobo.types import GoalToolPose, JointState, Pose
        n = len(T)
        b, (ik, names) = self._solver(n)
        dev = self.dev.device
        pos = np.zeros((b, 3), np.float32)
        quat = np.tile(np.array([1.0, 0, 0, 0], np.float32), (b, 1))
        pos[:n] = Tb[:, :3, 3]
        quat[:n] = mat_to_wxyz(Tb[:, :3, :3])
        full = np.tile(np.array([self.retract[self.cs_names.index(x)] if x in self.cs_names else 0.0 for x in names],
                                np.float32), (b, 1))
        idx = [names.index(x) for x in ARM_JOINTS]
        Sp = np.tile(S[:1], (b, 1))
        Sp[:n] = S
        full[:, idx] = Sp
        t = time.time()
        goal = GoalToolPose.from_poses(
            {self.tool: Pose(position=torch.as_tensor(pos, device=dev), quaternion=torch.as_tensor(quat, device=dev))},
            ordered_tool_frames=[self.tool], num_goalset=1)
        st = JointState.from_position(torch.as_tensor(full, device=dev), joint_names=names)
        res = ik.solve_pose(goal_tool_poses=goal, current_state=st, return_seeds=self.return_seeds)
        succ = res.success.detach().cpu().numpy().reshape(b, -1)
        sol = res.js_solution.position.detach().cpu().numpy().reshape(b, succ.shape[1], -1)
        rn = list(getattr(res.js_solution, "joint_names", None) or names)
        sol = sol[:n][:, :, [rn.index(x) for x in ARM_JOINTS]].astype(float)
        succ = succ[:n]
        self.stats["t_gpu"] += time.time() - t
        self.stats["calls"] += 1
        self.stats["targets"] += n
        t = time.time()
        q_out, ok_out = np.full((n, 6), np.nan), np.zeros(n, bool)
        ver = self.verify(arm, sol.reshape(-1, 6), np.repeat(T, sol.shape[1], axis=0)).reshape(n, -1)
        good = ver & succ.astype(bool)
        self.stats["gpu_ok"] += int(succ.any(axis=1).sum())
        self.stats["verified"] += int(good.any(axis=1).sum())
        self.stats["rejected"] += int((succ.astype(bool) & ~ver).any(axis=1).sum())
        for i in np.flatnonzero(good.any(axis=1)):
            c = sol[i][good[i]]
            if pick == "margin":
                k = int(np.argmax(np.minimum(c - self.lo, self.hi - c).min(axis=1)))
            else:
                k = int(np.argmin(np.abs(c - S[i]).max(axis=1)))
            q_out[i], ok_out[i] = c[k], True
        self.stats["t_verify"] += time.time() - t
        return q_out, ok_out

    def verify(self, arm, Q, T):
        """check of (M, 6) joint vectors against (M, 4, 4) targets: FK pose error (position <= VERIFY_POS, rotation
        <= VERIFY_ROT) + inside the safety joint band. GPU: one float64 torch batch (fk_batch = the Chain.fk
        recursion, agreement test fk_agreement: <= 1e-8 mm on 10k random q); the CPU loop (verify_cpu) is kept for the
        final plan (pour_bimanual.final_verdict) and the agreement report"""
        torch = self.torch
        Q, T = np.asarray(Q, float).reshape(-1, 6), np.asarray(T, float).reshape(-1, 4, 4)
        fin = np.all(np.isfinite(Q), axis=1)
        Qz = np.where(fin[:, None], Q, 0.0)
        inb = fin & np.all((Qz >= self.lo) & (Qz <= self.hi), axis=1)
        _, Tq = self.fk_batch(arm, Qz)
        Tt = self.tensor(T)
        pe = torch.linalg.norm(Tq[:, :3, 3] - Tt[:, :3, 3], dim=-1)
        c = ((Tq[:, :3, :3] * Tt[:, :3, :3]).sum((-1, -2)) - 1.0) / 2.0
        re = torch.arccos(c.clamp(-1.0, 1.0))
        ok = ((pe <= VERIFY_POS) & (re <= VERIFY_ROT)).cpu().numpy()
        return ok & inb

    def verify_cpu(self, arm, Q, T):
        """CPU reference of verify(): Chain.fk pose error + SafetyLayer.margin_violations, one q at a time"""
        Q, T = np.asarray(Q, float).reshape(-1, 6), np.asarray(T, float).reshape(-1, 4, 4)
        out = np.zeros(len(Q), bool)
        for i, (q, Tt) in enumerate(zip(Q, T)):
            if not np.all(np.isfinite(q)) or self.sl.margin_violations(arm, q):
                continue
            Tq = self.chain.fk(arm, q)
            out[i] = (np.linalg.norm(Tq[:3, 3] - Tt[:3, 3]) <= VERIFY_POS
                      and rot_err(Tq[:3, :3], Tt[:3, :3]) <= VERIFY_ROT)
        return out

    def solve_tcp(self, arm, G, R, seeds=None, pick="seed"):
        """TCP targets G (N, 3) with rotations R (N, 3, 3) (pour_tube.Planner.T_of)"""
        G, R = np.asarray(G, float).reshape(-1, 3), np.asarray(R, float).reshape(-1, 3, 3)
        T = np.tile(np.eye(4), (len(G), 1, 1))
        T[:, :3, :3] = R
        T[:, :3, 3] = G - R[:, :, 0] * self.spec.tcp_offset
        return self.solve(arm, T, seeds, pick)

    def line(self, arm, q0, Gs, Rs, max_jump=0.15):
        """Cartesian waypoints (TCP Gs (n, 3), rotations Rs (n, 3, 3)) from q0 as ONE batch, every waypoint seeded
        with q0 (closest branch); then the continuity chain is checked (<= max_jump rad between neighbours) and the
        first broken waypoint onwards is re-solved sequentially, each seeded from the previous waypoint. Returns
        (qs (n, 6), index of the first failure or None, reason)"""
        q0 = np.asarray(q0, float)
        n = len(Gs)
        qs, ok = self.solve_tcp(arm, Gs, Rs, q0, "seed")
        prev = q0
        for i in range(n):
            if not ok[i] or np.max(np.abs(qs[i] - prev)) > max_jump:
                q1, ok1 = self.solve_tcp(arm, Gs[i:i + 1], Rs[i:i + 1], prev, "seed")
                if not ok1[0]:
                    return qs, i, "no IK"
                qs[i] = q1[0]
                if np.max(np.abs(qs[i] - prev)) > max_jump:
                    return qs, i, "jump"
            prev = qs[i]
        return qs, None, ""

    # --------------------------------------------------------- batched geometry (torch, float64)
    def _consts(self, arm):
        """chain constants as float64 tensors (cached per arm): base, fixed joint transforms, axes, skew matrices,
        flange"""
        k = getattr(self, "_kc", None)
        if k is None:
            k = self._kc = {}
        if arm not in k:
            torch, dev = self.torch, self.dev.device
            t = lambda x: torch.as_tensor(np.asarray(x, float), dtype=torch.float64, device=dev)   # noqa: E731
            Ks = []
            for ax in self.chain.axes:
                a = np.asarray(ax, float)
                Ks.append([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
            k[arm] = dict(B=t(self.chain.base_T(arm)), Tf=t(np.array(self.chain.fixed)), ax=t(np.array(self.chain.axes)),
                          K=t(np.array(Ks)), F=t(self.chain.F), eye=torch.eye(3, dtype=torch.float64, device=dev))
        return k[arm]

    def fk_full(self, arm, Qt):
        """Chain.fk_all on the GPU for a float64 tensor (M, 6): (joint origins (M, 6, 3), joint axes world (M, 6, 3),
        virtual link6 (M, 4, 4)); same recursion: T = T @ fixed_i, origin / axis recorded, then T[:3, :3] @ Rodrigues"""
        torch = self.torch
        c = self._consts(arm)
        M = Qt.shape[0]
        T = c["B"].expand(M, 4, 4)
        orig, axes = [], []
        for i in range(6):
            T = T @ c["Tf"][i]
            orig.append(T[:, :3, 3])
            axes.append(T[:, :3, :3] @ c["ax"][i])
            q = Qt[:, i].reshape(-1, 1, 1)
            K = c["K"][i]
            Rj = c["eye"] + torch.sin(q) * K + (1 - torch.cos(q)) * (K @ K)
            T = torch.cat([torch.cat([T[:, :3, :3] @ Rj, T[:, :3, 3:]], 2), T[:, 3:]], 1)
        return torch.stack(orig, 1), torch.stack(axes, 1), T @ c["F"]

    def fk_batch(self, arm, Q):
        """kin_piper.Chain.fk_all for (M, 6) joint vectors on the GPU: (joint origins (M, 6, 3), virtual link6
        (M, 4, 4)) as float64 torch tensors"""
        torch = self.torch
        Qt = Q if torch.is_tensor(Q) else torch.as_tensor(np.asarray(Q, float), dtype=torch.float64,
                                                          device=self.dev.device)
        o, _, T = self.fk_full(arm, Qt.reshape(-1, 6).to(torch.float64))
        return o, T

    # --------------------------------------------------------- batched DLS Cartesian lines (torch, float64)
    def _rotvec(self, R):
        """batched kin_piper._rotvec (matrix log) of (B, 3, 3)"""
        torch = self.torch
        c = ((R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1) / 2).clamp(-1.0, 1.0)
        th = torch.arccos(c)
        v = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
        small = th < 1e-6
        k = torch.where(small, torch.full_like(th, 0.5), th / (2 * torch.sin(th).clamp(min=1e-12)))
        out = k[:, None] * v
        near = th > np.pi - 1e-4
        if bool(near.any()):   # near pi: axis from the symmetric part (rare: CPU fallback per row, same formula)
            from ultra_lavira_piper.kin_piper import _rotvec
            Rn = R[near].cpu().numpy()
            out[near] = self.tensor(np.array([_rotvec(x) for x in Rn]))
        return out

    def dls(self, arm, q, P, Rt, iters=DLS_ITERS, tol_p=DLS_TOL_P, tol_r=DLS_TOL_R):
        """kin_piper.Chain.ik (damped least squares, adaptive damping, dq clipped to 0.25 rad, joints clipped to the
        SAFETY band) for B problems at once from the seeds q (B, 6) (one attempt each, no random restarts: Cartesian
        continuity). P (B, 3) / Rt (B, 3, 3): virtual link6 targets. Returns (q (B, 6), converged (B,))"""
        torch = self.torch
        lo, hi = self.tensor(self.lo), self.tensor(self.hi)
        q = q.clone().clamp(lo, hi)
        B = q.shape[0]
        lam = torch.full((B,), 0.02, dtype=torch.float64, device=q.device)
        prev = torch.full((B,), np.inf, dtype=torch.float64, device=q.device)
        done = torch.zeros(B, dtype=torch.bool, device=q.device)
        I6 = torch.eye(6, dtype=torch.float64, device=q.device)
        for it in range(iters):
            o, a, T = self.fk_full(arm, q)
            ep = P - T[:, :3, 3]
            er = self._rotvec(Rt @ T[:, :3, :3].transpose(1, 2))
            en, rn = torch.linalg.norm(ep, dim=1), torch.linalg.norm(er, dim=1)
            done = done | ((en < tol_p) & (rn < tol_r))
            if bool(done.all()):
                break
            e = en + 0.1 * rn
            if it:
                lam = torch.where(e < prev, (lam * 0.7).clamp(min=1e-3), (lam * 2.0).clamp(max=0.5))
            prev = e
            J = torch.cat([torch.cross(a, T[:, None, :3, 3] - o, dim=-1), a], 2).transpose(1, 2)   # (B, 6, 6)
            rhs = torch.cat([ep, er], 1)[:, :, None]
            dq = (J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + (lam ** 2)[:, None, None] * I6,
                                                         rhs))[:, :, 0]
            qn = (q + dq.clamp(-0.25, 0.25)).clamp(lo, hi)
            q = torch.where(done[:, None], q, qn)
        if not bool(done.all()):   # Chain.ik's own acceptance (1 mm / 0.01 rad), kept inside verify (1 mm / 0.5 deg)
            _, _, T = self.fk_full(arm, q)
            en = torch.linalg.norm(P - T[:, :3, 3], dim=1)
            rn = torch.linalg.norm(self._rotvec(Rt @ T[:, :3, :3].transpose(1, 2)), dim=1)
            done = done | ((en < DLS_LOOSE_P) & (rn < DLS_LOOSE_R))
        self.stats["dls_iters"] = self.stats.get("dls_iters", 0) + it + 1
        return q, done

    def lines(self, arm, q0s, Gs_list, Rs_list, max_jump=0.15):
        """many Cartesian lines of ONE arm at once (TCP waypoints Gs_list[i] (n_i, 3), rotations Rs_list[i] (n_i, 3, 3),
        start q0s[i]; start excluded), marched waypoint by waypoint: step k solves waypoint k of every live line in one
        batched DLS (dls) seeded with its waypoint k - 1 (= the CPU Planner.line semantics: IK from the previous
        waypoint, no branch jump > max_jump rad). Returns [(qs (n_i, 6) or None, index of the first failure or None,
        reason)]; continuity, convergence and the joint band are checked on the GPU, every returned q is verified
        (verify: FK <= 1 mm / 0.5 deg, band)"""
        torch = self.torch
        t0 = time.time()
        L = len(Gs_list)
        if L == 0:
            return []
        n = np.array([len(g) for g in Gs_list])
        N = int(n.max())
        P = np.zeros((L, N, 3))
        R = np.tile(np.eye(3), (L, N, 1, 1))
        for i, (G, Rr) in enumerate(zip(Gs_list, Rs_list)):
            G, Rr = np.asarray(G, float).reshape(-1, 3), np.asarray(Rr, float).reshape(-1, 3, 3)
            P[i, :len(G)] = G - Rr[:, :, 0] * self.spec.tcp_offset
            R[i, :len(G)] = Rr
        Pt, Rt = self.tensor(P), self.tensor(R)
        qp = self.tensor(np.asarray(q0s, float).reshape(L, 6))
        out = torch.full((L, N, 6), float("nan"), dtype=torch.float64, device=qp.device)
        nt = torch.as_tensor(n, device=qp.device)
        alive = torch.ones(L, dtype=torch.bool, device=qp.device)
        fail = np.full(L, -1)
        why = [""] * L
        for k in range(N):
            act = alive & (nt > k)
            idx = torch.nonzero(act).flatten()
            if len(idx) == 0:
                continue
            q, conv = self.dls(arm, qp[idx], Pt[idx, k], Rt[idx, k])
            jump = (q - qp[idx]).abs().max(1).values > max_jump
            bad = ~conv | jump
            if bool(bad.any()):
                bi = idx[bad].cpu().numpy()
                cv = conv[bad].cpu().numpy()
                for j, c_ in zip(bi, cv):
                    fail[j], why[j] = k, ("jump" if c_ else "no IK")
                alive[idx[bad]] = False
            g = idx[~bad]
            out[g, k] = q[~bad]
            qp[g] = q[~bad]
        Q = out.cpu().numpy()
        res = []
        okv = np.zeros((L, N), bool)
        flat = [(i, k) for i in range(L) for k in range(n[i] if fail[i] < 0 else fail[i])]
        if flat:
            ii, kk = np.array(flat).T
            Tt = np.tile(np.eye(4), (len(ii), 1, 1))
            Tt[:, :3, :3], Tt[:, :3, 3] = R[ii, kk], P[ii, kk]
            okv[ii, kk] = self.verify(arm, Q[ii, kk], Tt)
        for i in range(L):
            m = n[i] if fail[i] < 0 else fail[i]
            if m and not okv[i, :m].all():   # never seen (DLS tolerance 20x tighter than verify): report, never repair
                k = int(np.argmin(okv[i, :m]))
                res.append((Q[i, :k], k, "verify"))
                continue
            res.append((Q[i, :n[i]] if fail[i] < 0 else Q[i, :fail[i]], None if fail[i] < 0 else int(fail[i]), why[i]))
        self.stats["t_lines"] = self.stats.get("t_lines", 0.0) + time.time() - t0
        self.stats["lines"] = self.stats.get("lines", 0) + L
        self.stats["line_wps"] = self.stats.get("line_wps", 0) + int(n.sum())
        return res

    def tensor(self, x):
        return self.torch.as_tensor(np.asarray(x, float), dtype=self.torch.float64, device=self.dev.device)

    def report(self):
        s = self.stats
        return (f"cuRobo {s['calls']} calls, {s['targets']} targets, success {s['gpu_ok']}, verified "
                f"{s['verified']} (FK + band, GPU float64), rejected by the verification {s['rejected']} | cuRobo "
                f"{s['t_gpu']:.1f} s, verify {s['t_verify']:.1f} s, solver build {s['t_build']:.1f} s | DLS lines "
                f"{s.get('lines', 0)} ({s.get('line_wps', 0)} waypoints, {s.get('dls_iters', 0)} batched iterations) "
                f"{s.get('t_lines', 0.0):.1f} s")


def seg_dist_t(p0, p1, q0, q1):
    """safety._seg_dist_v in torch (broadcasting (..., 3) tensors), same clamping logic"""
    import torch
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1)
    c, b = (d1 * r).sum(-1), (d1 * d2).sum(-1)
    sa, se = a.clamp(min=1e-12), e.clamp(min=1e-12)
    den = a * e - b * b
    s = torch.where(den > 1e-12, ((b * f - c * e) / den.clamp(min=1e-12)).clamp(0, 1), torch.zeros_like(den))
    s = torch.where(a < 1e-12, torch.zeros_like(s), torch.where(e < 1e-12, (-c / sa).clamp(0, 1), s))
    t = torch.where(e < 1e-12, torch.zeros_like(s), (b * s + f) / se)
    lo, hi = (t < 0) & (a >= 1e-12), (t > 1) & (a >= 1e-12)
    s = torch.where(lo, (-c / sa).clamp(0, 1), torch.where(hi, ((b - c) / sa).clamp(0, 1), s))
    t = t.clamp(0, 1)
    return torch.linalg.norm((p0 + d1 * s[..., None]) - (q0 + d2 * t[..., None]), dim=-1)


def make(sl, kind="auto", num_seeds=32, log=print):
    """IK backend for --ik: GpuIK, or None for the CPU path. auto: GPU when available(); gpu: required"""
    if kind == "cpu":
        return None
    if not available():
        if kind == "gpu":
            raise SystemExit("--ik gpu: torch with CUDA / curobo not available here (use --ik cpu or auto)")
        log("[gpu_ik] torch / CUDA / curobo unavailable -> CPU IK")
        return None
    try:
        return GpuIK(sl, num_seeds=num_seeds, log=log)
    except Exception as e:   # noqa: BLE001
        if kind == "gpu":
            raise
        log(f"[gpu_ik] GPU IK setup failed ({type(e).__name__}: {e}) -> CPU IK")
        return None


# ---------------------------------------------------------------------------------------------- agreement report
def agreement(sl, n=1000, num_seeds=32, rng_seed=0):
    """random in-margin q (both arms) with the TCP >= 3 cm and the joint origins above the table -> FK targets.
    GPU: one batch per arm, seeds = the canonical mid-point (no hint); CPU: pour_tube-style Chain.ik from the same
    seed + canonical seeds. Reports success, FK agreement and the GPU solutions the CPU verification rejected."""
    ch = sl.chain
    lo, hi = sl._lims()
    rng = np.random.default_rng(rng_seed)
    g = GpuIK(sl, num_seeds=num_seeds)
    print(f"[gpu_ik] spec {sl.spec.name}, safety margin {np.degrees(sl.cfg.joint_margin):.1f} deg, tcp_offset "
          f"{sl.spec.tcp_offset:.4f}, bases {[np.round(ch.base_T(a)[:3, 3], 4).tolist() for a in ('left', 'right')]}")
    out = {}
    for arm in ("left", "right"):
        Q, T = [], []
        while len(Q) < n:
            q = rng.uniform(lo, hi)
            Tq = ch.fk(arm, q)
            if not ch.above_table(arm, q, 0.03):
                continue
            Q.append(q)
            T.append(Tq)
        Q, T = np.array(Q), np.array(T)
        seed = np.clip((sl.spec.q_lo + sl.spec.q_hi) / 2, lo, hi)
        g._solver(min(n, BUCKETS[-1]))                 # build (CUDA graph capture) outside the timing
        g.solve(arm, T[:1], seed)
        t = time.time()
        qg, okg = g.solve(arm, T, seed)
        tg = time.time() - t
        # FK agreement on EVERY GPU candidate cuRobo called a success (before the CPU filter)
        t = time.time()
        okc, qc = np.zeros(n, bool), np.full((n, 6), np.nan)
        for i in range(n):
            for s0 in [seed] + ch.canonical_seeds():
                q, ok, _, _ = ch.ik(arm, T[i], s0, seeds=1)
                if ok and not sl.margin_violations(arm, q):
                    okc[i], qc[i] = True, q
                    break
        tc = time.time() - t
        pe = np.array([np.linalg.norm(ch.fk(arm, q)[:3, 3] - Tt[:3, 3]) for q, Tt in zip(qg[okg], T[okg])])
        re = np.array([rot_err(ch.fk(arm, q)[:3, :3], Tt[:3, :3]) for q, Tt in zip(qg[okg], T[okg])])
        mg = np.minimum(qg[okg] - lo, hi - qg[okg]).min(axis=1)
        out[arm] = dict(n=n, gpu=int(okg.sum()), cpu=int(okc.sum()), both=int((okg & okc).sum()),
                        gpu_only=int((okg & ~okc).sum()), cpu_only=int((~okg & okc).sum()), t_gpu=tg, t_cpu=tc,
                        pe_max=float(pe.max()) if len(pe) else np.nan, pe_med=float(np.median(pe)) if len(pe) else np.nan,
                        re_max=float(np.degrees(re.max())) if len(re) else np.nan, mg_min=float(np.degrees(mg.min())))
        r = out[arm]
        print(f"[gpu_ik] {arm}: {n} reachable targets | GPU (1 batch) {r['gpu']}/{n} in {tg:.2f} s "
              f"({tg / n * 1000:.2f} ms/target) | CPU Chain.ik {r['cpu']}/{n} in {tc:.1f} s ({tc / n * 1000:.1f} "
              f"ms/target) | both {r['both']}, GPU only {r['gpu_only']}, CPU only {r['cpu_only']} | GPU solutions vs "
              f"CPU FK: pos max {r['pe_max'] * 1000:.3f} mm (median {r['pe_med'] * 1000:.3f}), rot max "
              f"{r['re_max']:.3f} deg, min joint margin inside the safety band {r['mg_min']:.2f} deg")
    print(f"[gpu_ik] {g.report()}")
    bad = [a for a in out if out[a]["gpu"] < 0.95 * out[a]["cpu"]]
    print("GPU_IK_AGREEMENT_OK" if not bad else f"GPU_IK_AGREEMENT_LOW {bad}")
    return out


def main(argv=None):
    from ultra_lavira_piper.tools import pour_tube as PT
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cell", default="config/cell.json")
    ap.add_argument("--spec", default="piper_riser01")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=32)
    ap.add_argument("--batches", default="", help="only time random-q batches of these sizes, e.g. 8,512,4096")
    a = ap.parse_args(argv)
    if not available():
        print("[gpu_ik] torch / CUDA / curobo unavailable: nothing to compare (CPU path only)")
        return 1
    cell, spec, sl = PT.load_spec(a.cell, a.spec)
    print(f"[gpu_ik] {'cell ' + a.cell if cell else 'measured stand-in (no cell.json)'}")
    if a.batches:
        g, rng = GpuIK(sl, num_seeds=a.seeds), np.random.default_rng(0)
        lo, hi = sl._lims()
        for n in (int(v) for v in a.batches.split(",")):
            T = np.array([sl.chain.fk("left", q) for q in rng.uniform(lo, hi, (n, 6))])
            for rep in range(2):   # the first call of a bucket captures its CUDA graphs
                t = time.time()
                _, ok = g.solve("left", T, (lo + hi) / 2)
                print(f"[gpu_ik] batch {n} (call {rep + 1}): {ok.mean() * 100:.0f} % solved, {time.time() - t:.3f} s",
                      flush=True)
        return 0
    agreement(sl, a.n, a.seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
