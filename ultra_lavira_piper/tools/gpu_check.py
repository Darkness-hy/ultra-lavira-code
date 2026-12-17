"""GPU (torch) SCREENING twin of the bimanual planner's CPU checks (tools/pour_bimanual.World.metrics + bviolations,
the capture.plan_slow / SafetyLayer.filter terms, the correction envelope, rim visibility, pour / flow checks), for
many candidate plans at once on the robot PC's RTX 4090.

Role (user decision 2026-10-21): the GPU only SCREENS and RANKS. Every GPU threshold is STRICTER than the official
limit by a screening margin (distances: --gpu-screen-margin, default 2 mm, >= 1 mm; joint margins 0.1 deg; leans
0.2 deg; rim visibility +2 px image margin and occluders + the margin), so float32 / sampling differences can only
REJECT a borderline candidate, never accept a bad one. The verdict of the ONE chosen plan is the CPU code
(pour_bimanual.final_verdict: evaluate + envelope_check, every interpolated sample), and --real re-runs it.

Same models as the CPU code (constants read from the same SafetyLayer / Geo / scene objects, never re-typed):
  * FK: tools/gpu_ik.GpuIK.fk_full (float64, the Chain.fk_all recursion); geometry in float32 with TF32 OFF
    (exact_fp32: cuRobo turns TF32 matmuls on globally)
  * Pika body spheres (SafetyLayer.body_c, tip-shifted) in the gripper state of each arm: closed, open (+ the 10
    open-finger copies at +-OPEN_FINGER_Y), beaker (finger spheres at the held beaker surface); finger exclusion while
    straddling; arm link capsules sampled 13 per link (World.link_pts); safety capsules (links, tool capsule to the
    fingertip, finger rail, camera housing: SafetyLayer.tool_points)
  * rack box (rotated by the rack yaw), standing tube / table beaker cylinders, held tube axis samples (21), held
    beaker cylinder (axis from the right TCP: b_local), table, the safety box / TCP / fingertip floors
  * samples: plan_slow's interpolation (step min(v / HZ, 0.8 max_dq_tick), v = pour_tube.pair_vmax incl. the
    Cartesian TCP cap, the segment start sample included)
A job = one segment of one candidate (moving arm samples, the other arm static at its q, the segment's gripper /
tube / beaker states). screen() evaluates any number of jobs (grouped by state signature, chunked) and returns the
per-job metric minima / maxima; violations() applies the stricter thresholds.
"""
from __future__ import annotations

import numpy as np

from ultra_lavira_piper.tools import pour_tube as PT

D, R_ = np.degrees, np.radians
ARMS = ("left", "right")
SCREEN_MARGIN = 0.002          # m: default GPU screening margin on every distance limit (CLI --gpu-screen-margin)
SCREEN_MARGIN_MIN = 0.001
ANG_MARGIN = R_(0.1)           # joint margins / J5: GPU requires >= 0.1 deg inside the band
LEAN_MARGIN = R_(0.2)          # tube / beaker lean: GPU limit 0.2 deg below the official one
VIS_PX_EXTRA = 2.0             # rim visibility: GPU image margin RIM_VIS_MARGIN_PX + this
CHUNK = 24576                  # samples per GPU chunk (largest temporary: link points x spheres ~ 0.4 GB float32)
MIN_KEYS_GPU = ("sl_tcp", "sl_tip")   # GPU-only safety-layer terms (filter): TCP floor / box, fingertip floor


def exact_fp32(fn):
    """run fn with TF32 matmuls OFF (cuRobo's seed_ik_solver switches torch.backends.cuda.matmul.allow_tf32 on at
    import: 10-bit mantissas put 0.5 mm errors into the einsum sphere / rack transforms, measured by consistency());
    the previous setting is restored"""
    import functools

    @functools.wraps(fn)
    def run(*a, **k):
        import torch
        m, c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        try:
            return fn(*a, **k)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = m, c
    return run


class GpuWorld:
    """batched metrics for jobs. B = the pour_bimanual module (constants), bp = its BiPlanner (sl, sl_near, sc, o)"""

    def __init__(self, gik, bp, margin=SCREEN_MARGIN):
        import torch

        from ultra_lavira_piper.tools import pour_bimanual as B
        if margin < SCREEN_MARGIN_MIN - 1e-12:
            raise ValueError(f"--gpu-screen-margin {margin} < {SCREEN_MARGIN_MIN} m")
        self.torch, self.B, self.gik, self.bp = torch, B, gik, bp
        self.margin = float(margin)
        self.dev = gik.dev.device
        self.f32 = torch.float32
        sl, sc, o = bp.sl, bp.sc, bp.o
        self.sl, self.sc, self.o, self.spec = sl, sc, o, sl.spec
        g = PT.Geo(sl, sc, "left")
        t = self.t
        fing = g.fing
        Cb, rb, fb = B.beaker_finger_model(g.C, g.r, fing, sc)   # = World.spheres "beaker" (body + lip widths)
        self.state = {
            "closed": (t(g.C), t(g.r), torch.as_tensor(fing, device=self.dev)),
            "open": (t(np.r_[g.C, g.C_open]), t(np.r_[g.r, g.r_open]),
                     torch.as_tensor(np.r_[fing, np.ones(len(g.r_open), bool)], device=self.dev)),
            "beaker": (t(Cb), t(rb), torch.as_tensor(fb, device=self.dev))}
        self.body_c, self.body_r, self.body_slack = t(sl.body_c), t(sl.body_r), t(sl.body_slack)
        self.lr, self.n_links = float(sl.cfg.link_radius), len(sl.spec.joints)
        self.tipx = float(self.spec.tcp_offset + sl.tip_past_tcp)
        self.ex0 = t(np.array([p0 for p0, _, _ in sl.tool_extra]).reshape(-1, 4))
        self.ex1 = t(np.array([p1 for _, p1, _ in sl.tool_extra]).reshape(-1, 4))
        self.R_caps = t([self.lr] * self.n_links + [sl.cfg.tool_radius] + [r for _, _, r in sl.tool_extra])
        self.u13 = t(np.linspace(0.0, 1.0, 13))
        self.t21 = t(g.t_n)
        self.ax9 = t(np.linspace(0.0, 1.0, 9))
        lo, hi = sc.rack_box()
        self.rack_lo, self.rack_hi = t(lo), t(hi)
        th = np.radians(sc.rack_yaw_deg)
        self.rack_c = t(np.asarray(sc.rack_c, float))
        self.rack_M = t(np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]]).T)
        self.band_lo, self.band_hi = (self.t64(x) for x in sl._lims())
        cfg = sl.cfg
        self.box_lo, self.box_hi = t(np.asarray(cfg.box_lo, float)), t(np.asarray(cfg.box_hi, float))
        self.tcp_floor = float(self.spec.table_z + cfg.min_tcp_clear)
        self.tip_floor = float(self.spec.table_z + cfg.min_tip_clear)
        self.table_z = float(sc.table_z)
        self.z = t([0.0, 0.0, 1.0])
        self.tube_c = t(np.r_[sc.tube_xy, sc.tube_top_z - sc.tube_len])
        self.beaker_c = t(np.r_[sc.beaker_xy, sc.table_z])
        self.n_calls, self.n_samples, self.t_gpu = 0, 0, 0.0

    # ----------------------------------------------------------------------------------- tensors / primitives
    def t(self, x):
        return self.torch.as_tensor(np.asarray(x, float), dtype=self.f32, device=self.dev)

    def t64(self, x):
        return self.torch.as_tensor(np.asarray(x, float), dtype=self.torch.float64, device=self.dev)

    def rack_local(self, P):
        xy = (P[..., :2] - self.rack_c) @ self.rack_M + self.rack_c
        return self.torch.cat([xy, P[..., 2:]], -1)

    def box_dist(self, P, lo, hi):
        d = self.torch.maximum(lo - P, P - hi)
        out = self.torch.linalg.norm(d.clamp(min=0.0), dim=-1)
        return self.torch.where((d <= 0).all(-1), d.max(-1).values, out)

    def cyl(self, P, c, b, r, h0, h1):
        """pour_bimanual.cyl_axis_dist batched: P (..., N, 3), c / b (..., 3) broadcast over N"""
        torch = self.torch
        d = P - c[..., None, :]
        s = (d * b[..., None, :]).sum(-1)
        rad = torch.linalg.norm(d - s[..., None] * b[..., None, :], dim=-1) - r
        if not torch.is_tensor(h1):
            h1 = torch.full_like(s, float(h1))
        ax = torch.maximum(h0 - s, s - h1)
        q = torch.stack([rad, ax], -1)
        out = torch.linalg.norm(q.clamp(min=0.0), dim=-1)
        return torch.where((q <= 0).all(-1), q.max(-1).values, out)

    @staticmethod
    def pair_min(A, rA, B, rB):
        """min over (N, M) of |A_i - B_j| - rA_i - rB_j, batched (K, N, 3) x (K, M, 3) -> (K,)"""
        d = (A[:, :, None] - B[:, None]).norm(dim=-1) - rA[..., :, None] - rB[..., None, :]
        return d.flatten(1).min(1).values

    # ----------------------------------------------------------------------------------- arm geometry
    def geo(self, arm, Q64, state):
        """per-sample geometry of one arm: Q64 (K, 6) float64 -> dict (float32)"""
        torch = self.torch
        o, _, T64 = self.gik.fk_full(arm, Q64)
        T = T64.to(self.f32)
        orig = o.to(self.f32)
        tcp = T[:, :3, 3] + T[:, :3, 0] * float(self.spec.tcp_offset)
        tip = T[:, :3, 3] + T[:, :3, 0] * self.tipx
        pts = torch.cat([orig, T[:, None, :3, 3]], 1)                       # 6 joint origins + vlink6 origin
        P0 = [pts[:, :-1], T[:, None, :3, 3]]
        P1 = [pts[:, 1:], tip[:, None]]
        if len(self.ex0):
            P0.append(torch.einsum("kij,nj->kni", T, self.ex0)[..., :3])
            P1.append(torch.einsum("kij,nj->kni", T, self.ex1)[..., :3])
        C, r, f = self.state[state]
        S = torch.einsum("kij,nj->kni", T, C)[..., :3]
        a, b = pts[:, :self.n_links], pts[:, 1:self.n_links + 1]
        L = (a[:, :, None] + (b - a)[:, :, None] * self.u13[None, None, :, None]).reshape(len(T), -1, 3)
        hz = torch.einsum("kj,nj->kn", T[:, 2], self.body_c) - self.body_r - self.table_z
        return dict(T=T, tcp=tcp, tip=tip, P0=torch.cat(P0, 1), P1=torch.cat(P1, 1), S=S, r=r, f=f, L=L,
                    body=(hz + self.body_slack).min(1).values, Q=Q64)

    @staticmethod
    def take(G, idx):
        return {k: (v[idx] if k not in ("r", "f") else v) for k, v in G.items()}

    # ----------------------------------------------------------------------------------- per-sample metrics
    def metrics(self, sig, Gm, Go, ul, bl, bo=None):
        """World.metrics for one state signature over K samples. Gm / Go: geometry of the moving / static arm per
        sample, ul / bl (K, 3) tube / beaker axis in the vlink6 frames, bo (K, 3) the held beaker's in-hand offset in
        the right TCP frame (World.b_off_local; None: 0). Returns {key: (K,) tensor}"""
        torch = self.torch
        from ultra_lavira_piper.tools.gpu_ik import seg_dist_t
        sc, o = self.sc, self.o
        mv, tube, beaker, straddle = sig["mv"], sig["tube"], sig["beaker"], sig["straddle"]
        G = {mv: Gm, ("right" if mv == "left" else "left"): Go}
        q = Gm["Q"]
        mar = torch.minimum(q - self.band_lo, self.band_hi - q)
        m = {"margin": mar.min(1).values.to(self.f32), "j5": mar[:, 4].to(self.f32),
             "table_tcp": Gm["tcp"][:, 2] - self.table_z, "body_table": Gm["body"]}
        tcp = Gm["tcp"]
        m["sl_tcp"] = torch.stack([tcp[:, 2] - self.tcp_floor, tcp[:, 0] - self.box_lo[0], tcp[:, 1] - self.box_lo[1],
                                   *(self.box_hi[i] - tcp[:, i] for i in range(3))], 1).min(1).values
        m["sl_tip"] = Gm["tip"][:, 2] - self.tip_floor
        lr = self.lr
        rk = []
        for a in ARMS:
            rk.append((self.box_dist(self.rack_local(G[a]["S"]), self.rack_lo, self.rack_hi) - G[a]["r"]).min(1).values)
            rk.append((self.box_dist(self.rack_local(G[a]["L"]), self.rack_lo, self.rack_hi) - lr).min(1).values)
        m["rack"] = torch.stack(rk, 1).min(1).values
        rt, rb = sc.tube_d / 2, sc.beaker_d / 2
        K = len(q)
        zK = self.z.expand(K, 3)
        bc = bb = None
        if beaker == "table":
            c = self.beaker_c.expand(K, 3)
            h1 = sc.beaker_rim_z - sc.table_z
            vals = []
            for a in ARMS:
                d = self.cyl(G[a]["S"], c, zK, rb, 0.0, h1) - G[a]["r"]
                if a == "right" and straddle and mv == "right":
                    d = torch.where(G[a]["f"], torch.full_like(d, np.inf), d)
                vals += [d.min(1).values, (self.cyl(G[a]["L"], c, zK, rb, 0.0, h1) - lr).min(1).values]
            m["beaker"] = torch.stack(vals, 1).min(1).values
        else:
            GR = G["right"]
            bb = torch.einsum("kij,kj->ki", GR["T"][:, :3, :3], bl)
            bc = GR["tcp"] - o.beaker_grasp_h * bb
            if bo is not None:
                bc = bc + torch.einsum("kij,kj->ki", GR["T"][:, :3, :3], bo)
            h1 = sc.beaker_h
            GL = G["left"]
            m["beaker"] = torch.minimum((self.cyl(GL["S"], bc, bb, rb, 0.0, h1) - GL["r"]).min(1).values,
                                        (self.cyl(GL["L"], bc, bb, rb, 0.0, h1) - lr).min(1).values)
            lean = torch.arccos(bb[:, 2].clamp(-1.0, 1.0))
            m["b_lean"] = lean
            m["b_table"] = bc[:, 2] - rb * torch.sin(lean) - self.table_z
            ax = bc[:, None] + (self.ax9 * h1)[None, :, None] * bb[:, None]
            m["b_rack"] = (self.box_dist(self.rack_local(ax), self.rack_lo, self.rack_hi) - rb).min(1).values
            if tube == "standing":
                m["b_tube"] = (self.cyl(ax, self.tube_c.expand(K, 3), zK, rt, 0.0, sc.tube_len) - rb).min(1).values
        if tube == "standing":
            vals = []
            for a in ARMS:
                d = self.cyl(G[a]["S"], self.tube_c.expand(K, 3), zK, rt, 0.0, sc.tube_len) - G[a]["r"]
                if a == "left" and straddle and mv == "left":
                    d = torch.where(G[a]["f"], torch.full_like(d, np.inf), d)
                vals.append(d.min(1).values)
            m["tube_grip"] = torch.stack(vals, 1).min(1).values
        elif tube in ("held", "held_in_rack"):
            GL, GR = G["left"], G["right"]
            u = torch.einsum("kij,kj->ki", GL["T"][:, :3, :3], ul)
            d_top = o.grasp_below_top
            bot, mouth = GL["tcp"] - (sc.tube_len - d_top) * u, GL["tcp"] + d_top * u
            pts = bot[:, None] + (mouth - bot)[:, None] * self.t21[None, :, None]
            m["dry"] = mouth[:, 2] - bot[:, 2]
            m["tube_right"] = torch.minimum(self.pair_min(pts, torch.full((21,), rt, device=self.dev), GR["S"], GR["r"]),
                                            self.pair_min(pts, torch.full((21,), rt, device=self.dev), GR["L"],
                                                          torch.full((GR["L"].shape[1],), lr, device=self.dev)))
            if tube == "held":
                m["held_table"] = (pts[..., 2] - rt).min(1).values - self.table_z
                if beaker == "table":
                    hb = self.cyl(pts, self.beaker_c.expand(K, 3), zK, rb, 0.0, sc.beaker_rim_z - sc.table_z)
                else:
                    hb = self.cyl(pts, bc, bb, rb, 0.0, sc.beaker_h)
                m["held_beaker"] = (hb - rt).min(1).values
                m["held_rack"] = (self.box_dist(self.rack_local(pts), self.rack_lo, self.rack_hi) - rt).min(1).values
                m["lean"] = torch.arccos(u[:, 2].clamp(-1.0, 1.0))
            else:
                m["inrack_xy"] = (GL["tcp"][:, :2] - self.tube_c[:2]).norm(dim=1)
                m["inrack_tilt"] = torch.arccos(u[:, 2].clamp(-1.0, 1.0))
            m["_mouth"], m["_bot"], m["_u"] = mouth, bot, u
            if bc is not None:
                m["_top"] = bc + sc.beaker_h * bb
        # the OTHER tubes standing in the rack (sc.obst_tubes, World.metrics): arm bodies / links (obst), finger spheres
        # (obst_fing), the held tube (obst_held), the held beaker axis (obst_beaker). Review 2026-10-26: these were
        # CPU-only, so every GPU-ranked candidate of a scene with a near obstacle tube failed the verdict
        for ox, oy, oz, od in getattr(sc, "obst_tubes", ()):
            oc, oh, orr = self.t([ox, oy, sc.table_z]).expand(K, 3), oz - sc.table_z, od / 2
            for a in ARMS:
                Ga = G[a]
                d_ = self.cyl(Ga["S"], oc, zK, orr, 0.0, oh) - Ga["r"]
                f_ = Ga["f"]
                v = (self.cyl(Ga["L"], oc, zK, orr, 0.0, oh) - lr).min(1).values
                if (~f_).any():
                    v = torch.minimum(v, d_[:, ~f_].min(1).values)
                m["obst"] = torch.minimum(m["obst"], v) if "obst" in m else v
                if f_.any():
                    vf = d_[:, f_].min(1).values
                    m["obst_fing"] = torch.minimum(m["obst_fing"], vf) if "obst_fing" in m else vf
            if tube in ("held", "held_in_rack"):
                vh = (self.cyl(pts, oc, zK, orr, 0.0, oh) - rt).min(1).values
                m["obst_held"] = torch.minimum(m["obst_held"], vh) if "obst_held" in m else vh
            if bc is not None:
                vb = (self.cyl(ax, oc, zK, orr, 0.0, oh) - rb).min(1).values
                m["obst_beaker"] = torch.minimum(m["obst_beaker"], vb) if "obst_beaker" in m else vb
        A, Bm = G["left"], G["right"]
        nl = self.n_links
        da = seg_dist_t(A["P0"][:, :, None], A["P1"][:, :, None], Bm["P0"][:, None], Bm["P1"][:, None])
        m["arm_arm"] = (da - self.R_caps[:, None] - self.R_caps[None]).flatten(1).min(1).values
        m["links"] = da[:, :nl, :nl].flatten(1).min(1).values - 2 * lr
        m["pika_pika"] = self.pair_min(A["S"], A["r"], Bm["S"], Bm["r"])
        lrv = torch.full((A["L"].shape[1],), lr, device=self.dev)
        m["link_pika"] = torch.minimum(self.pair_min(A["L"], lrv, Bm["S"], Bm["r"]),
                                       self.pair_min(Bm["L"], lrv, A["S"], A["r"]))
        return m

    # ----------------------------------------------------------------------------------- jobs
    def samples(self, jobs):
        """plan_slow samples of every job on the GPU: (Q (N, 6) float64, job index (N,)). job: dict(arm, kind, q0,
        wps, near) (the segment start q0 is the first sample, like evaluate's start metrics)"""
        torch = self.torch
        bp, o = self.bp, self.o
        qa, qb, kind, jid, near = [], [], [], [], []
        for j, jb in enumerate(jobs):
            prev = np.asarray(jb["q0"], float)
            for w in jb["wps"]:
                w = np.asarray(w, float)
                qa.append(prev)
                qb.append(w)
                kind.append({"tilt": 0, "joint": 1, "cart": 2}.get(jb["kind"], 1))
                jid.append(j)
                near.append(jb["near"])
                prev = w
        starts = self.t64(np.array([jb["q0"] for jb in jobs]))
        sj = torch.arange(len(jobs), device=self.dev)
        if not qa:
            return starts, sj
        qa, qb = self.t64(np.array(qa)), self.t64(np.array(qb))
        kind = torch.as_tensor(kind, device=self.dev)
        jid = torch.as_tensor(jid, device=self.dev)
        dq = (qb - qa).abs().max(1).values
        v = torch.full_like(dq, o.vmax)
        v = torch.where(kind == 0, torch.full_like(dq, o.vtilt), v)
        cart = kind == 2
        if bool(cart.any()):
            arms = np.array([jobs[j]["arm"] for j in jid.cpu().numpy()])
            dp = torch.zeros_like(dq)
            for arm in ARMS:
                sel = torch.as_tensor(arms == arm, device=self.dev) & cart
                if bool(sel.any()):
                    _, _, Ta = self.gik.fk_full(arm, qa[sel])
                    _, _, Tb = self.gik.fk_full(arm, qb[sel])
                    off = float(self.spec.tcp_offset)
                    pa = Ta[:, :3, 3] + Ta[:, :3, 0] * off
                    pb = Tb[:, :3, 3] + Tb[:, :3, 0] * off
                    dp[sel] = (pb - pa).norm(dim=1)
            vc = torch.where(dp > 1e-6, torch.minimum(v, dq * o.vlin / dp.clamp(min=1e-12)), v)
            v = torch.where(cart, vc, v)
        v = v.clamp(min=1e-4)
        mdq = 0.8 * float(bp.sl.cfg.max_dq_tick)
        step = torch.minimum(v / PT.HZ, torch.full_like(v, mdq))
        n = torch.ceil(dq / step).clamp(min=1).long()
        pid = torch.repeat_interleave(torch.arange(len(n), device=self.dev), n)
        first = torch.cumsum(n, 0) - n
        i = torch.arange(int(n.sum()), device=self.dev) - first[pid] + 1
        frac = (i.to(torch.float64) / n[pid].to(torch.float64))[:, None]
        Q = qa[pid] + (qb[pid] - qa[pid]) * frac
        return torch.cat([starts, Q]), torch.cat([sj, jid[pid]])

    @exact_fp32
    def screen(self, jobs, extra_cb=None):
        """metrics of every job: list of {key: value} (minima of MIN keys, maxima of the leans / in-rack terms) in
        job order. job: dict(arm, kind, q0, wps, other_q, st (gripper state per arm), tube, beaker, straddle, near,
        ul, bl, name; optional bo: the in-hand beaker offset, World.b_off_local). extra_cb(job indices, per-sample metric dict, sample job index): hook for the pour flow check"""
        import time as _t
        torch = self.torch
        t0 = _t.time()
        out = [dict() for _ in jobs]
        groups = {}
        for j, jb in enumerate(jobs):
            sig = (jb["arm"], jb["st"]["left"], jb["st"]["right"], jb["tube"], jb["beaker"], bool(jb["straddle"]))
            groups.setdefault(sig, []).append(j)
        maxk = ("lean", "b_lean", "inrack_xy", "inrack_tilt")
        for sig, idx in groups.items():
            mv, stl, str_, tube, beaker, straddle = sig
            ot = "right" if mv == "left" else "left"
            sg = dict(mv=mv, tube=tube, beaker=beaker, straddle=straddle)
            sub = [jobs[j] for j in idx]
            Q, jl = self.samples(sub)
            self.n_samples += len(Q)
            Qo = self.t64(np.array([jb["other_q"] for jb in sub]))
            st = {"left": stl, "right": str_}
            Go_all = self.geo(ot, Qo, st[ot])
            ul = self.t(np.array([jb["ul"] for jb in sub]))
            bl = self.t(np.array([jb["bl"] for jb in sub]))
            bo = None
            if any(jb.get("bo") is not None for jb in sub):
                bo = self.t(np.array([np.zeros(3) if jb.get("bo") is None else jb["bo"] for jb in sub]))
            J = len(sub)
            acc = {}
            order = torch.argsort(jl, stable=True)
            Q, jl = Q[order], jl[order]
            for c0 in range(0, len(Q), CHUNK):
                qc, jc = Q[c0:c0 + CHUNK], jl[c0:c0 + CHUNK]
                Gm = self.geo(mv, qc, st[mv])
                Go = self.take(Go_all, jc)
                m = self.metrics(sg, Gm, Go, ul[jc], bl[jc], None if bo is None else bo[jc])
                if extra_cb is not None:
                    extra_cb([idx[k] for k in range(J)], m, jc)
                for k, v in m.items():
                    if k.startswith("_"):
                        continue
                    is_max = k in maxk
                    if k not in acc:
                        acc[k] = torch.full((J,), -np.inf if is_max else np.inf, dtype=self.f32, device=self.dev)
                    acc[k].scatter_reduce_(0, jc, v.to(self.f32), reduce="amax" if is_max else "amin")
            res = {k: v.cpu().numpy() for k, v in acc.items()}
            for jj, j in enumerate(idx):
                out[j] = {k: float(v[jj]) for k, v in res.items()}
        self.n_calls += 1
        self.t_gpu += _t.time() - t0
        return out

    # ----------------------------------------------------------------------------------- violations (stricter)
    def violations(self, m, name, near, margin=None):
        """pour_bimanual.bviolations with every limit made STRICTER by the screening margin (margin: another one, e.g.
        HAND_ERR_SCREEN_MARGIN for the in-hand error cases; never below 1 mm) (+ the GPU-only safety layer terms
        sl_tcp / sl_tip)"""
        B = self.B
        mg = self.margin if margin is None else max(0.001, min(self.margin, margin))
        lim = {"rack": PT.CLR_RACK, "beaker": B.CLR_BEAKER, "tube_grip": PT.CLR_TUBE, "held_table": PT.CLR_HELD,
               "held_beaker": B.CLR_TUBE_BEAKER, "held_rack": PT.CLR_HELD, "body_table": PT.CLR_BODY_TABLE,
               "b_table": B.CLR_BEAKER_TABLE, "b_rack": PT.CLR_RACK, "b_tube": B.CLR_TUBE_BEAKER,
               "tube_right": B.CLR_TUBE_RIGHT, "links": B.MIN_ARM_DIST, "pika_pika": B.CLR_PIKA_PIKA,
               "link_pika": B.CLR_LINK_PIKA, "sl_tcp": 0.0, "sl_tip": 0.0, "obst": PT.CLR_TUBE,
               "obst_fing": B.CLR_OBST_FINGER, "obst_held": B.CLR_OBST_HELD, "obst_beaker": B.CLR_TUBE_BEAKER}
        if not near:
            lim["arm_arm"] = B.MIN_ARM_DIST
        if name in ("r_lift", "r_place"):   # a contact term (the beaker stands on the table): the CPU limit
            lim["b_table"] = -B.B_TABLE_PRESS - mg   # -B_TABLE_PRESS exactly, no extra margin
        bad = []
        for k, v in lim.items():
            # obst_fing: a designed near-contact (the open fingers pass a rack neighbour near the CLR_OBST_FINGER limit, the
            # same for every candidate): the GPU uses the official limit there, the CPU verdict decides (2026-10-26)
            if k in m and m[k] < v + (0.0 if k == "obst_fing" else mg):
                bad.append(f"{k} {m[k] * 100:.2f}cm < {v * 100:.1f}+{mg * 100:.1f}")
        for k in ("margin", "j5"):
            if k in m and m[k] < ANG_MARGIN:
                bad.append(f"{k} {D(m[k]):.2f}deg < {D(ANG_MARGIN):.1f}")
        if m.get("inrack_xy", 0.0) > PT.INRACK_XY_TOL - mg / 2:   # a precision term (3 mm): half the margin
            bad.append(f"in-rack axis offset {m['inrack_xy'] * 1000:.1f} mm")
        if m.get("inrack_tilt", 0.0) > R_(PT.INRACK_TILT_DEG) - LEAN_MARGIN:
            bad.append(f"in-rack tilt {D(m['inrack_tilt']):.2f} deg")
        if name not in PT.WET_SEGS and m.get("dry", np.inf) < PT.DRY_MIN + mg:
            bad.append(f"mouth {m['dry'] * 100:.1f} cm above the bottom (dry)")
        if name in PT.UPRIGHT_SEGS and m.get("lean", 0.0) > R_(PT.LEAN_MAX_DEG) - LEAN_MARGIN:
            bad.append(f"tube lean {D(m['lean']):.1f} deg")
        if m.get("b_lean", 0.0) > R_(B.BEAKER_LEAN_MAX_DEG) - LEAN_MARGIN:
            bad.append(f"beaker lean {D(m['b_lean']):.1f} deg")
        return bad

    # ----------------------------------------------------------------------------------- camera / pour (per candidate)
    @exact_fp32
    def rim_visibility(self, q_left, q_right, bl):
        """pour_bimanual.rim_visibility for C candidates (q_left / q_right (C, 6), bl (C, 3)), STRICTER: image margin
        RIM_VIS_MARGIN_PX + VIS_PX_EXTRA, occluder radii + the screening margin. Returns (vis (C,), hidden (C,))"""
        torch = self.torch
        B, sc = self.B, self.sc
        Wc = self.spec.wrist_cam("left")
        if Wc is None:
            from ultra_lavira_piper.robot_spec import pika_d405_T_vlink6_cv
            Wc = pika_d405_T_vlink6_cv()
        from ultra_lavira_piper.tools import pour_vision as V
        f = float(B.V_SIM_F["cam_left_wrist"])
        K = V.K_of(f)
        GL = self.geo("left", self.t64(q_left), "closed")
        GR = self.geo("right", self.t64(q_right), "beaker")
        Tc = GL["T"] @ self.t(Wc)                                              # camera -> world (C, 4, 4)
        bb = torch.einsum("kij,kj->ki", GR["T"][:, :3, :3], self.t(bl))
        top = GR["tcp"] - self.o.beaker_grasp_h * bb + sc.beaker_h * bb
        rb_ = getattr(self.o, "receive_bias", None) or (0.0, 0.0)   # pour_bimanual World.lshift (the left view)
        sh = self.t([-float(rb_[0]), -float(rb_[1]), 0.0])
        top = top + sh
        ang = self.t(np.linspace(0, 2 * np.pi, 72, endpoint=False))
        rb = sc.beaker_d / 2
        P = torch.stack([top[:, None, 0] + rb * torch.cos(ang), top[:, None, 1] + rb * torch.sin(ang),
                         top[:, None, 2].expand(-1, 72)], -1)
        Rw = Tc[:, :3, :3].transpose(1, 2)

        def proj(X):
            Pc = torch.einsum("kij,knj->kni", Rw, X - Tc[:, None, :3, 3])
            z = Pc[..., 2]
            zz = torch.where(z.abs() < 1e-9, torch.full_like(z, 1e-9), z)
            uv = Pc[..., :2] / zz[..., None] * f + self.t([K[0, 2], K[1, 2]])
            return uv, z
        uv, z = proj(P)
        mpx = B.RIM_VIS_MARGIN_PX + VIS_PX_EXTRA
        vis = ((uv[..., 0] >= mpx) & (uv[..., 0] < V.W - 1 - mpx) & (uv[..., 1] >= V.BAND_TOP + mpx)
               & (uv[..., 1] < V.H - V.BAND_BOT - mpx) & (z > 0.03))
        u = torch.einsum("kij,j->ki", GL["T"][:, :3, :3], self.t(self.bp.u_local))
        d_top = self.o.grasp_below_top
        bot, mouth = GL["tcp"] - (sc.tube_len - d_top) * u, GL["tcp"] + d_top * u
        pts = bot[:, None] + (mouth - bot)[:, None] * self.t21[None, :, None]
        occ = torch.cat([GR["S"] + sh, pts], 1)
        orad = torch.cat([GR["r"], torch.full((21,), sc.tube_d / 2, device=self.dev)]) + self.margin
        ouv, oz = proj(occ)
        rad = f * orad[None] / oz.clamp(min=1e-3)
        dd = (ouv[:, None] - uv[:, :, None]).norm(dim=-1)                       # (C, 72, n_occ)
        hid = ((oz[:, None] > 0.01) & (oz[:, None] < z[:, :, None]) & (dd < rad[:, None])).any(-1)
        return vis.float().mean(1).cpu().numpy(), hid.float().mean(1).cpu().numpy()

    @exact_fp32
    def rim_vis_planned(self, q_left, rim_xyz):
        """pour_bimanual.rim_vis_left for C left poses at once (the planned rim circle at rim_xyz (C, 3), no
        occluders), image margin RIM_VIS_MARGIN_PX + VIS_PX_EXTRA. Returns vis (C,)"""
        torch = self.torch
        B, sc = self.B, self.sc
        from ultra_lavira_piper.tools import pour_vision as V
        Wc = self.spec.wrist_cam("left")
        if Wc is None:
            from ultra_lavira_piper.robot_spec import pika_d405_T_vlink6_cv
            Wc = pika_d405_T_vlink6_cv()
        f = float(B.V_SIM_F["cam_left_wrist"])
        out = []
        for c0 in range(0, len(q_left), 4096):
            GL = self.geo("left", self.t64(np.asarray(q_left[c0:c0 + 4096], float)), "closed")
            Tc = GL["T"] @ self.t(Wc)
            top = self.t(np.asarray(rim_xyz[c0:c0 + 4096], float))
            ang = self.t(np.linspace(0, 2 * np.pi, 72, endpoint=False))
            rb = sc.beaker_d / 2
            P = torch.stack([top[:, None, 0] + rb * torch.cos(ang), top[:, None, 1] + rb * torch.sin(ang),
                             top[:, None, 2].expand(-1, 72)], -1)
            Pc = torch.einsum("kij,knj->kni", Tc[:, :3, :3].transpose(1, 2), P - Tc[:, None, :3, 3])
            z = Pc[..., 2]
            uv = Pc[..., :2] / torch.where(z.abs() < 1e-9, torch.full_like(z, 1e-9), z)[..., None] * f \
                + self.t([V.W / 2, V.H / 2])
            mpx = B.RIM_VIS_MARGIN_PX + VIS_PX_EXTRA
            vis = ((uv[..., 0] >= mpx) & (uv[..., 0] < V.W - 1 - mpx) & (uv[..., 1] >= V.BAND_TOP + mpx)
                   & (uv[..., 1] < V.H - V.BAND_BOT - mpx) & (z > 0.03))
            out.append(vis.float().mean(1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    @exact_fp32
    def pour_flow(self, q_pour, q_right, bl, flow_q):
        """pour_tube.pour_check + flow_check for C candidates with the beaker at its held pose (q_right): q_pour (C, 6),
        flow_q: list of (n_c, 6) pour-roll samples (segment start first). Returns a list of violation lists
        (STRICTER by the screening margin)"""
        torch = self.torch
        sc, o, mg = self.sc, self.o, self.margin
        GR = self.geo("right", self.t64(q_right), "beaker")
        bb = torch.einsum("kij,kj->ki", GR["T"][:, :3, :3], self.t(bl))
        top = (GR["tcp"] - o.beaker_grasp_h * bb + sc.beaker_h * bb).cpu().numpy()
        rb = getattr(o, "receive_bias", None) or (0.0, 0.0)   # pour_bimanual --receive-bias-mm: the TRUE rim
        top[:, 0] -= float(rb[0])
        top[:, 1] -= float(rb[1])
        rt = sc.tube_d / 2
        d_top = o.grasp_below_top
        ul = self.t(self.bp.u_local)

        def tube(q):
            G = self.geo("left", self.t64(q), "closed")
            u = torch.einsum("kij,j->ki", G["T"][:, :3, :3], ul)
            bot, mouth = G["tcp"] - (sc.tube_len - d_top) * u, G["tcp"] + d_top * u
            return [x.cpu().numpy() for x in (u, mouth, bot)]
        u, mouth, bot = tube(np.asarray(q_pour, float))
        out = []
        for c in range(len(q_pour)):
            bad = []
            lip = mouth[c, 2] - rt * np.sqrt(max(0.0, 1 - u[c, 2] ** 2)) - top[c, 2]
            xy = np.linalg.norm(mouth[c, :2] - top[c, :2])
            if xy > PT.MOUTH_XY_TOL - mg:
                bad.append(f"mouth {xy * 100:.1f} cm from the beaker centre")
            if not PT.MOUTH_CLEAR_RANGE[0] + mg <= lip <= PT.MOUTH_CLEAR_RANGE[1] - mg:
                bad.append(f"lip {lip * 100:.1f} cm above the rim")
            if bot[c, 2] - mouth[c, 2] <= mg:
                bad.append("mouth not below the tube bottom")
            uf, mf, bf = tube(np.asarray(flow_q[c], float))
            k = np.flatnonzero(mf[:, 2] < bf[:, 2])
            if not len(k):
                bad.append("no flow")
            else:
                k = k[0]
                lipf = mf[k, 2] - rt * np.sqrt(max(0.0, 1 - uf[k, 2] ** 2)) - top[c, 2]
                xyf = np.linalg.norm(mf[k, :2] - top[c, :2])
                if lipf > o.mouth_clear + PT.FLOW_LIP_SLACK - mg or xyf > PT.FLOW_XY_TOL - mg:
                    bad.append(f"flow starts lip {lipf * 100:.1f} cm / {xyf * 100:.1f} cm off")
            out.append(bad)
        return out


def consistency(bp, gik, n=4000, seed=0, log=print, keys=None):
    """GPU vs CPU distances on random joint samples near the plan's stations (both arms perturbed around the given
    key q, every state signature the planner uses): max |GPU - CPU| per metric (World.metrics + safety terms). Returns
    (max error per metric, overall max error m)"""
    from ultra_lavira_piper.tools import pour_bimanual as B
    GW = GpuWorld(gik, bp)
    rng = np.random.default_rng(seed)
    W = B.World(bp.sl, bp.sc, bp.o, bp.u_local, bp.b_local_ref)
    keys = keys or bp.consistency_q
    sigs = [("left", "open", "closed", "standing", "table", True), ("left", "closed", "closed", "held_in_rack", "table", False),
            ("left", "closed", "open", "held", "table", False), ("right", "closed", "open", "held", "table", True),
            ("right", "closed", "beaker", "held", "held", False), ("left", "closed", "beaker", "held", "held", False),
            ("right", "closed", "beaker", "standing", "held", False)]
    err, jobs, cpu = {}, [], []
    lo, hi = bp.sl._lims()
    per = max(1, n // (len(sigs) * len(keys)))
    for (mv, sl_, sr, tube, beaker, straddle) in sigs:
        for kq in keys:
            for _ in range(per):
                qd = {a: np.clip(kq[a] + rng.normal(0, 0.15, 6), lo, hi) for a in ARMS}
                st = {"left": sl_, "right": sr}
                seg = B.BSeg("chk", "joint", [], tube, st[mv] == "open", straddle=straddle, arm=mv, beaker=beaker)
                grip = dict(st)
                if st[mv] == "open":
                    grip[mv] = "closed"
                cpu.append(W.metrics(qd, seg, grip))
                cpu[-1]["sl_tcp"], cpu[-1]["sl_tip"] = _sl_terms(bp.sl, mv, qd[mv])
                jobs.append(dict(arm=mv, kind="joint", q0=qd[mv], wps=[], other_q=qd["right" if mv == "left" else "left"],
                                 st=st, tube=tube, beaker=beaker, straddle=straddle, near=True, ul=bp.u_local,
                                 bl=bp.b_local_ref, name="chk"))
    gpu = GW.screen(jobs)
    for c, g in zip(cpu, gpu):
        for k, v in g.items():
            if k in c and np.isfinite(c[k]) and np.isfinite(v):
                err[k] = max(err.get(k, 0.0), abs(v - c[k]))
    worst = max(v for k, v in err.items() if k not in ("margin", "j5", "lean", "b_lean", "inrack_tilt"))
    log(f"[gpu_check] consistency on {len(jobs)} random joint samples (7 state signatures): max |GPU - CPU| "
        + ", ".join(f"{k} {v * (D(1) if k in ('margin', 'j5', 'lean', 'b_lean', 'inrack_tilt') else 1000):.4f}"
                    f"{' deg' if k in ('margin', 'j5', 'lean', 'b_lean', 'inrack_tilt') else ' mm'}"
                    for k, v in sorted(err.items())))
    return err, worst


def _sl_terms(sl, arm, q):
    """CPU reference of the GPU-only safety-layer terms (SafetyLayer.filter: TCP floor / box, fingertip floor)"""
    _, tcp, tip = sl.tool_points(arm, q)
    c, s = sl.cfg, sl.spec
    sl_tcp = min(tcp[2] - (s.table_z + c.min_tcp_clear), tcp[0] - c.box_lo[0], tcp[1] - c.box_lo[1],
                 *(c.box_hi[i] - tcp[i] for i in range(3)))
    return float(sl_tcp), float(tip[2] - (s.table_z + c.min_tip_clear))
