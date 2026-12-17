"""Code policy for the long sequence (user 2026-10-26, option B: tube / beaker positions generalize, no hand-typed
coordinates): perceive the scene with the head camera (tools/perceive_scene), then run the skills on it:
  pour k (high -> low, the measured tube tops): the left takes the tube from its hole, pours into the beaker the RIGHT
  holds (step 1 grasps the standing beaker after the right-wrist LOOK), puts the tube back; then the handover
  (right -> left mid-air, the left gives it to the person on the table's left).
Every skill solves its motions from the perceived positions (pour_bimanual / handover, GPU planner + CPU verdict).
The policy picks, per pour, the beaker STATION (where the right holds the rim): a short candidate list
(STATIONS, nearest to the poses that ran on the robot first) planned in parallel, the first that passes in list order
wins. The other tubes standing in the rack are obstacles of every step.

--offline (default; no hardware): the whole sequence planned from the scene (the held steps from the previous plan's
end: synthesized held state, nominal in-hand offset) -> DIR/policy.json (stations, plan times) + per-step logs.
--real (robot PC, user approval): each step = pour_bimanual / handover --real with the chosen station (the module
re-plans from the measured start, re-checks every segment, holds on any refusal); a failure stops the sequence (the
arms hold; resume with --first).

usage (robot PC, repo root):
  PYTHONPATH=. python -m ultra_lavira_piper.tools.policy_pour --out DIR [--scene scene.json | --from-npz head.npz]
  ... --real --tag TAG [--first 1|2|3|h] [--last ...]
  ... --real --tag TAG --first 3 --resume-at gate [--resume-from DIR] [--gate-res-mm 5]   (a halted pour + the rest)
Perception: perceive_scene as a subprocess, up to PERCEIVE_TRIES (the first complete scene: 3 tubes + a beaker);
obstacle-only tubes (a fit that failed) are obstacles of every step. --real with h: the LA key + mediapipe checked
before pour 1; h never takes the standing-beaker path while a held state is in progress (--beaker-standing: the
operator says it stands); HANDOVER_DONE renames held_state.json -> .done; policy.json is merged, not overwritten.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import shutil
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CELL = "config/cell.json"
# beaker rim stations (x, y, rim z), tried in this order (parallel batches of PAR): the robot-run ones first
# (2026-10-25/26: (-0.02,-0.12,0.89) / (-0.02,-0.12,0.90) / (0,-0.16,0.92)), then (-0.02,-0.15,0.89) (the rack 4 cm
# nearer the robot, 2026-10-26: the tilted tall tube's bottom reached over hole 6 at y -0.12), then a ring around them
STATIONS = [(-0.020, -0.150, 0.890), (-0.020, -0.120, 0.890), (-0.020, -0.120, 0.900), (0.000, -0.160, 0.920),
            (-0.020, -0.140, 0.900), (0.000, -0.140, 0.920), (-0.040, -0.150, 0.900), (0.000, -0.180, 0.920),
            (-0.020, -0.170, 0.900)]
PAR = 3
PLAN_TIMEOUT = 600
# the pour options of the real runs (pour_sequence.sh 2026-10-25/26)
# no shake at the pour pose (user 2026-10-28: only the shake after the tube is upright, i.e. drain_shake, stays)
# (user 2026-10-28: drain hold 5 -> 3 s; a station / calibrated tube without a drain within 45 deg is refused, so the
# kept shake always runs)
# receive bias (user 2026-10-28, Q3d: from the measured runs): 1,-21 -> 5,-11 mm. The 6 pours of pol_r3 / pol_r4
# (bias 1,-21) needed a total correction (the last measure's moved + its residual, world xy) of [3.6, 9.3] [5.3, 10.4]
# [7.4, 14.5] / [3.5, 7.8] [0.3, 8.0] [5.3, 12.6] mm (pours 1 / 2 / 3), median [4.5, 9.9] (first measure only:
# median [4.3, 9.4]); the bias pre-compensates it in the plan, so the first correction drops from 7-16 mm to
# 1-5 mm (pol_r4 pour 2 needed a 2nd correction move after 8 mm). Pour 3 (hole 6) reads ~3 mm more than the others
POUR = ["--beaker-yaw-deg", "10", "--drain-hold", "3", "--receive-bias-mm=5,-11", "--tilt-deg", "110",
        "--shake-n", "0", "--drain-max-deg", "45"]
BEAKER = ["--beaker-d", "0.060", "--beaker-body-d", "0.052", "--beaker-grasp-h", "0.045", "--beaker-pitch-deg", "20,10"]
HAND = ["--release-mode", "la", "--left-grasp-mm", "18,16", "--left-pitch-deg", "0,10,20,30"]
# the margins of the 2026-10-26 real runs; beaker 1.15 cm (user 2026-10-26: the short tubes' y correction ends at
# 1.19-1.29 cm from the beaker at station (-0.02, -0.15))
ENV = {"PIPER_CLR_BEAKER": "0.0115", "PIPER_LIP_MAX": "0.055"}
BEAKER_RIM_PLAN = 0.831   # the rim height every plan used (the LOOK measures the real one before the grasp)
RIGHT_CMD_W = 0.048       # synthesized held state (offline): the squeeze command / width of the real holds
RIGHT_W = 0.052
PERCEIVE_TRIES = 3        # live head perception: subprocess tries (each closes the cameras on exit), first complete used
PERCEIVE_TIMEOUT = 180
LLM_ENV = os.environ.get("LLM_ENV_FILE", "")


def scene_args(scene):
    r = scene["rack"]
    rack = [f"--rack-xy={r['centre'][0]:.4f},{r['centre'][1]:.4f}", "--rack-yaw-deg", f"{r['yaw_deg']:.2f}",
            "--rack-top-z", f"{r['top_z']:.3f}"]
    b = scene["beaker"]
    beaker = [f"--beaker-xy={b['xy'][0]:.4f},{b['xy'][1]:.4f}", "--beaker-rim-z", f"{BEAKER_RIM_PLAN}"] + BEAKER
    return rack, beaker


TUBE_D = {"tall": 0.020, "short": 0.018}   # outer diameters (user 2026-10-26): scene.json files without "d"


def tube_d(t):
    return float(t.get("d") or TUBE_D[t["cls"]])


def tube_args(t):
    return [f"--tube-xy={t['xy'][0]:.4f},{t['xy'][1]:.4f}", "--tube-top-z", f"{t['top_z']:.3f}", "--tube-len",
            f"{t['len']:.3f}", "--tube-open-mm", f"{t['open_mm']:g}", "--grasp-below-top", f"{t['grasp_below_top']:.3f}",
            "--tube-d", f"{tube_d(t):.3f}"]


def obst_args(tubes, skip_hole):
    return [f"--obstacle-tube={t['xy'][0]:.4f},{t['xy'][1]:.4f},{t['top_z']:.3f},{tube_d(t):.3f}" for t in tubes
            if t["hole"] != skip_hole]


def run_py(mod, args, log_path, timeout=PLAN_TIMEOUT, stdin=None, nice=0):
    env = dict(os.environ, PYTHONPATH=".", PYTHONDONTWRITEBYTECODE="1", **ENV)
    pre = ["nice", "-n", str(nice)] if nice else []
    with open(log_path, "w") as fh:
        return subprocess.Popen(pre + [sys.executable, "-u", "-m", f"ultra_lavira_piper.tools.{mod}"] + args, stdout=fh,
                                stderr=subprocess.STDOUT, env=env, stdin=stdin)


def load_llm_env():
    """the LA's key file into os.environ (setdefault; never printed) -> path or None"""
    if not LLM_ENV:
        return None
    env_llm = os.path.expanduser(LLM_ENV)
    if not os.path.exists(env_llm):
        return None
    for ln in open(env_llm):
        if "=" in ln and not ln.lstrip().startswith("#"):
            k_, v_ = ln.strip().split("=", 1)
            os.environ.setdefault(k_.replace("export ", "").strip(), v_.strip().strip('"').strip("'"))
    return env_llm


def preflight_handover(log):
    """--real with h in the plan (A4.3, pol_r4: the key was first checked ~15 min in, the beaker held): the LA key
    set and mediapipe importable BEFORE pour 1 -> list of problems (empty = ok). The key is never printed"""
    bad = []
    if "--release-mode" in HAND and HAND[HAND.index("--release-mode") + 1] == "la":
        load_llm_env()
        if not os.environ.get("DEEPSEEK_API_KEY", "").strip():
            bad.append("DEEPSEEK_API_KEY not set (export DEEPSEEK_API_KEY=<your-key>, or run pour-only with --last 3 and invoke ultra_lavira_piper.tools.handover --release-mode confirm)")
        try:   # a child interpreter: the policy process stays free of mediapipe's threads
            r = subprocess.run([sys.executable, "-c", "import mediapipe"], capture_output=True, text=True, timeout=180)
            if r.returncode != 0:
                bad.append("import mediapipe failed: " + (r.stderr.strip().splitlines() or ["?"])[-1][:160])
        except subprocess.TimeoutExpired:
            bad.append("import mediapipe timed out")
    log("[policy] handover preflight: " + ("ok (LA key set, mediapipe imports)" if not bad else f"FAILED {bad}"))
    return bad


def perceive(a, log):
    """perceive_scene in a SUBPROCESS (its exit closes the head / wrist cameras grab_head opened, before pour 1 opens
    them), up to PERCEIVE_TRIES tries -> (scene, try dir) of the first complete one (rc 0, 3 tubes, a beaker), else
    (None, last scene). pol_r4 2026-10-28: 1 of 3 manual tries was INCOMPLETE (a ghost tube); --from-npz is
    deterministic: one try"""
    last = None
    for n in range(1, (1 if a.from_npz else PERCEIVE_TRIES) + 1):
        d_ = os.path.join(a.out, f"try{n}")
        os.makedirs(d_, exist_ok=True)
        lg = os.path.join(d_, "perceive.log")
        sj = os.path.join(d_, "scene.json")
        if os.path.exists(sj):   # a stale one (an earlier policy run into this out dir) never counts
            os.remove(sj)
        p = run_py("perceive_scene", ["--cell", CELL, "--out", d_] + (["--from-npz", a.from_npz] if a.from_npz else []),
                   lg)
        try:
            p.wait(timeout=PERCEIVE_TIMEOUT)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        sc = None
        if os.path.exists(sj):
            try:
                sc = json.load(open(sj))
            except ValueError:
                sc = None
        ok = p.returncode == 0 and sc is not None and len(sc.get("order", [])) == 3 and sc.get("beaker") is not None
        log(f"[policy] perception try {n}/{PERCEIVE_TRIES}: rc {p.returncode}, tubes "
            f"{None if sc is None else sc.get('order')}, obstacle-only {[] if sc is None else [t['hole'] for t in sc.get('obstacles', [])]}"
            f", beaker {None if sc is None else sc.get('beaker') is not None} -> {'used' if ok else 'not complete'} ({lg})")
        if ok:
            for f in ("scene.json", "scene_overlay.png", "head_raw.npz"):
                if os.path.exists(os.path.join(d_, f)):
                    shutil.copyfile(os.path.join(d_, f), os.path.join(a.out, f))
            return sc, d_
        last = sc if sc is not None else last
    return None, last


def tail_has(path, key):
    try:
        return key in open(path).read()
    except OSError:
        return False


def plan_pour(base, held, out, name, log, par=PAR, extra=(), nice=0):
    """parallel batches over STATIONS -> (station, plan json, seconds) of the first in list order that passes, else
    (None, None, seconds, reasons). extra / nice: the background (ahead) planning while a step runs on the robot"""
    t0 = time.time()
    why = []
    for i in range(0, len(STATIONS), par):
        batch = STATIONS[i:i + par]
        procs = []
        for st in batch:
            tag = f"{name}_st{st[0]:+.3f}{st[1]:+.3f}{st[2]:.3f}"
            pj, lg = os.path.join(out, tag + ".plan.json"), os.path.join(out, tag + ".log")
            args = ["--plan", "--cell", CELL] + base + [f"--station={st[0]:.3f},{st[1]:.3f},{st[2]:.3f}",
                                                        "--save-plan", pj]
            if held:
                args += ["--held-state", held]
            procs.append((st, pj, lg, run_py("pour_bimanual", args + list(extra), lg, nice=nice)))
        res = []
        for st, pj, lg, p in procs:
            try:
                p.wait(timeout=PLAN_TIMEOUT)
            except subprocess.TimeoutExpired:
                p.kill()
            ok = p.returncode == 0 and os.path.exists(pj)
            res.append((st, pj, lg, ok))
            if not ok:
                why.append(f"{st}: " + next((ln.strip()[:160] for ln in open(lg) if "GPU screen (S2)" in ln or
                                              "NO PLAN" in ln), f"rc {p.returncode}"))
        for st, pj, lg, ok in res:   # list order
            if ok:
                log(f"[policy] {name}: station {st} PLAN_PASS ({time.time() - t0:.1f} s, {lg})")
                return st, pj, time.time() - t0, why
        log(f"[policy] {name}: stations {batch} no plan ({time.time() - t0:.1f} s)")
    return None, None, time.time() - t0, why


def held_from_plan(plan_json, beaker, tube_xy, prev, path):
    """offline: the held state a pour step that ends holding the beaker at H would save (the plan's end pose, the
    nominal in-hand offset; tubes / liquid accumulated)"""
    from ultra_lavira_piper.tools import pour_bimanual as B
    plan, meta = B.load_plan(plan_json)
    rp = ((meta or {}).get("look") or {}).get("replanned")
    if rp and not prev:   # a first step's plan_after_look: the beaker where its LOOK measured it
        prev = dict(beaker_xy=[float(v) for v in rp["beaker_xy"]], beaker_rim_z=float(rp["rim_z"]))
    q = {a: np.asarray(plan.start[a], float).copy() for a in B.ARMS}
    for s_ in plan.segs:
        if s_.wps and not s_.abort:
            q[s_.arm] = np.asarray(s_.wps[-1], float)
    inf = plan.info
    prev = prev or {}
    st = dict(version=1, t=time.strftime("%Y-%m-%d %H:%M:%S"), q_hold=q["right"].tolist(), q_left=q["left"].tolist(),
              beaker_pitch=float(inf["beaker_pitch"]), psi_beaker=float(inf["psi_beaker"]),
              beaker_xy=prev.get("beaker_xy", list(beaker["xy"])), beaker_rim_z=prev.get("beaker_rim_z", BEAKER_RIM_PLAN),
              beaker_grasp_h=0.045, q_beaker=np.asarray(inf["q_beaker"], float).tolist(),
              b_off_local=prev.get("b_off_local", [0.0, 0.0, 0.0]), b_off_grasp=prev.get("b_off_grasp", [0.0, 0.0, 0.0]),
              inhand_dz=prev.get("inhand_dz"), inhand_dz_grasp=prev.get("inhand_dz_grasp"), b_off_left=None,
              right_cmd_w=RIGHT_CMD_W, right_w=RIGHT_W, tubes=list(prev.get("tubes", [])) + [list(tube_xy)],
              liquid_ml=float(prev.get("liquid_ml", 0.0)) + 10.0, synthesized=True)
    json.dump(st, open(path, "w"), indent=1)
    return st


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--scene", default=None, help="scene.json of perceive_scene (else the head camera now)")
    ap.add_argument("--from-npz", default=None, help="perceive from a saved head frame")
    ap.add_argument("--real", action="store_true", help="execute (robot PC; the user approved this run)")
    ap.add_argument("--tag", default=None, help="--real: logs_bringup/<tag>")
    ap.add_argument("--first", default="1")
    ap.add_argument("--last", default="h")
    ap.add_argument("--liquid-ml", type=float, default=10.0)
    ap.add_argument("--hand-ml", type=float, default=30.0)
    ap.add_argument("--held-in", default=None, help="offline --first 2/3: the held state a real step saved")
    ap.add_argument("--fresh", action="store_true",
                    help="--first 2/3 with the beaker standing on the table (no held state): that pour is a first step "
                         "(right-wrist LOOK, beaker grasp); the earlier tubes count as poured only as obstacles")
    # A4.4: a halted --first pour goes on in one command (the handover follows): pour_bimanual's resume / gate options
    ap.add_argument("--resume-at", default=None, help="--real: the --first pour resumes at this segment "
                                                       "(pour_bimanual --resume-at, e.g. gate)")
    ap.add_argument("--resume-from", default=None,
                    help="--resume-at: the halted run's out dir (default logs_bringup/<tag>/pour<first>); its station "
                         "and receive bias are reused, --held-state = held_state.json.inprogress (a held step) or "
                         "--resume-plan (a first step)")
    ap.add_argument("--gate-res-mm", type=float, default=None,
                    help="--real: the --first pour's gate left-residual bound (user decision; pour_bimanual caps it)")
    ap.add_argument("--beaker-standing", action="store_true",
                    help="--real --first h without held_state.json: the operator confirms the beaker STANDS on the "
                         "table (the standing-beaker handover); refused otherwise")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "policy.log"), "a")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()
    T0 = time.time()
    steps = ["1", "2", "3", "h"]
    todo = steps[steps.index(a.first):steps.index(a.last) + 1]
    held0 = os.path.join(a.out, "held_state.json")
    if (a.resume_at or a.resume_from or a.gate_res_mm is not None) and not (a.real and a.first in ("1", "2", "3")):
        log("[policy] --resume-at / --resume-from / --gate-res-mm: only with --real and --first 1|2|3: stop")
        return 2
    if a.resume_from and not a.resume_at:
        log("[policy] --resume-from needs --resume-at: stop")
        return 2
    if a.real and a.first == "1" and not a.resume_at and any(os.path.exists(held0 + x) for x in ("", ".inprogress")):
        # A4.7: a finished handover renames it .done; one still here = an unfinished sequence (the beaker may be held)
        log(f"[policy] {held0}(.inprogress) exists: --real --first 1 into an out dir with a held state is refused "
            f"(a new --tag / --out, or resume with --first 2|3|h): nothing moved")
        return 2
    if a.real and "h" in todo and preflight_handover(log):
        log("[policy] handover preflight failed: stop before any motion (source the LA key / fix mediapipe)")
        return 2
    if a.scene:
        scene = json.load(open(a.scene))
    else:
        scene, last = perceive(a, log)
        if scene is None:
            log(f"[policy] perception incomplete after {1 if a.from_npz else PERCEIVE_TRIES} try(s): "
                f"{(last or {}).get('why')} -> stop (fix the scene / tell the user)")
            return 2
    tubes = {t["hole"]: t for t in scene["tubes"]}
    order = scene["order"]
    if len(order) != 3 or scene["beaker"] is None:
        log(f"[policy] expected 3 tubes + a beaker, perceived tubes in holes {order}, beaker {scene['beaker']}: stop")
        return 2
    rack, beaker = scene_args(scene)
    log(f"[policy] scene: tubes (hole: class) {[(h, tubes[h]['cls']) for h in order]} (pour order high -> low), "
        f"beaker {scene['beaker']['xy']}, rack centre {scene['rack']['centre']} yaw {scene['rack']['yaw_deg']}")
    if scene.get("obstacles"):
        log(f"[policy] obstacle-only tubes (fit failed, never poured) in holes {[t['hole'] for t in scene['obstacles']]}")
    obst_all = scene["tubes"] + scene.get("obstacles", [])   # every step plans around both
    summary = dict(scene=scene, steps={}, t0=time.strftime("%Y-%m-%d %H:%M:%S"), first=a.first, last=a.last)

    def pour_base(k):
        t_ = tubes[order[k - 1]]
        return POUR + ["--liquid-ml", f"{a.liquid_ml:g}"] + rack + beaker + tube_args(t_) + \
            obst_args(obst_all, t_["hole"]) + ["--end-held"] + (["--end-left", "up_pre"] if k < 3 else [])

    ahead = {}   # --real: pour k+1 planned in the background while pour k runs on the robot

    k0 = int(a.first) if a.first in ("1", "2", "3") else 1

    def held_step(k):   # the right already holds the beaker at H when pour k starts
        return k > (k0 if a.fresh else 1)

    def plan_ahead(k, pj_k, prev_k, running):
        """pour k+1 from the held state pour k will leave (synthesized from pour k's plan: step 1's plan_after_look,
        written after its LOOK, so the beaker is where the LOOK measured it), niced, one station at a time"""
        res = ahead[k + 1]
        try:
            src = pj_k
            if not held_step(k):
                src = os.path.join("logs_bringup", a.tag or "policy", f"pour{k}", "plan_after_look.json")
                while not os.path.exists(src) and running.is_set():
                    time.sleep(1.0)
                time.sleep(1.0)
                if not os.path.exists(src):
                    res["why"] = "pour 1 ended before its LOOK re-plan"
                    return
            d_ = os.path.join(a.out, "ahead")
            os.makedirs(d_, exist_ok=True)
            hp = os.path.join(d_, f"held_syn_{k}.json")
            held_from_plan(src, scene["beaker"], tubes[order[k - 1]]["xy"], prev_k, hp)
            t_ = time.time()
            st_, pj_, _, why_ = plan_pour(pour_base(k + 1), hp, d_, f"pour{k + 1}", log, par=1,
                                          extra=["--cpu-workers", "4"], nice=15)
            res.update(st=st_, pj=pj_, why=why_, t=time.time() - t_)
            log(f"[policy] pour{k + 1} planned ahead: " + (f"station {st_} ({res['t']:.0f} s)" if st_ else
                                                          f"no station ({why_[:2]})"))
        except Exception as e:   # noqa: BLE001 - the step then plans the usual way
            res["why"] = f"{type(e).__name__}: {e}"

    held, prev = (os.path.join(a.out, "held_state.json") if a.real else None), None
    if a.held_in and not a.real:
        held, prev = a.held_in, json.load(open(a.held_in))
    for s in todo:
        if s == "h":
            t1 = tubes[order[0]]
            args = ["--cell", CELL] + HAND + ["--liquid-ml", f"{a.hand_ml:g}", "--tube-open-mm", "45"] + [
                f"--tube-xy={t1['xy'][0]:.4f},{t1['xy'][1]:.4f}", "--tube-top-z", f"{t1['top_z']:.3f}"] + rack + \
                obst_args(obst_all, t1["hole"]) + beaker
            # pour 3 ends holding the beaker at H (user 2026-10-28: straight to the handover, no place / re-grasp)
            args += ["--held-state", held] if held and os.path.exists(held) else []
            if a.real and not (held and os.path.exists(held)):
                # A4.2: never the standing-beaker path (r_look) while the right may hold the beaker
                ip = held + ".inprogress"
                why_h = (f"{ip} exists (a halted held pour: the right may HOLD the beaker; resume that pour with "
                         f"--first <k> --resume-at ...)" if os.path.exists(ip) else
                         "a pour ran in this policy run but left no held_state.json" if
                         any(x in summary["steps"] for x in ("1", "2", "3")) else
                         None if a.beaker_standing else
                         f"no {held}: pass --beaker-standing only if the beaker STANDS on the table")
                if why_h:
                    log(f"[policy] handover REFUSED (non-held path): {why_h}: nothing moved")
                    summary["steps"]["h"] = dict(ok=False, refused=why_h)
                    break
            if not a.real:
                t_ = time.time()
                lg = os.path.join(a.out, "handover.log")
                p = run_py("handover", args, lg)
                p.wait()
                ok = tail_has(lg, "PLAN_PASS")
                summary["steps"]["h"] = dict(ok=ok, plan_s=round(time.time() - t_, 1), log=lg)
                log(f"[policy] handover: {'PLAN_PASS' if ok else 'NO PLAN'} ({time.time() - t_:.1f} s)")
                if not ok:
                    break
            else:
                rc = real_step("handover", ["--real"] + args + ["--video"], a, log)
                summary["steps"]["h"] = dict(ok=rc == 0)
                if rc != 0:
                    break
                if held and os.path.exists(held):   # A4.7: consumed (the beaker is with the person)
                    os.replace(held, held + ".done")
                    log(f"[policy] {held} -> .done (HANDOVER_DONE)")
            continue
        k = int(s)
        t = tubes[order[k - 1]]
        base = pour_base(k)
        name = f"pour{k}"
        if not a.real:
            st, pj, secs, why = plan_pour(base, held, a.out, name, log)
            summary["steps"][s] = dict(ok=st is not None, station=st, plan_s=round(secs, 1), plan=pj, why=why[:6],
                                       hole=t["hole"])
            if st is None:
                log(f"[policy] {name} (hole {t['hole']}): NO station passes: {why[:4]} -> stop")
                break
            # every pour ends holding the beaker (pour 3: the handover's held start)
            held_p = os.path.join(a.out, f"held_after_{k}.json")
            prev = held_from_plan(pj, scene["beaker"], t["xy"], prev, held_p)
            held = held_p
        else:
            t_ = time.time()
            ah = ahead.pop(k, None)
            st = pj = None
            if ah is not None:
                ah["thread"].join()
                st, pj = ah.get("st"), ah.get("pj")
                log(f"[policy] {name}: " + (f"planned ahead, station {st} (waited {time.time() - t_:.1f} s)" if st
                                            else f"ahead planning failed ({ah.get('why')}): planning now"))
            secs = time.time() - t_
            res_args, pj_ahead, held_src = [], None, held   # held_src: the held state this step starts from
            if k == k0 and a.resume_at:   # A4.4: the halted step's station / bias, no new plan (it re-plans itself)
                rdir = a.resume_from or os.path.join("logs_bringup", a.tag or "policy", f"pour{k}")
                try:
                    run0 = json.load(open(os.path.join(rdir, "run.json")))
                    st = tuple(float(v) for v in run0["station"])
                    rb = [float(v) * 1000 for v in run0.get("receive_bias") or (0.0, 0.0)]
                except (OSError, ValueError, KeyError, TypeError) as e:
                    log(f"[policy] {name}: --resume-from {rdir}: no usable run.json ({type(e).__name__}: {e}): stop")
                    return 1
                base = [x for x in base if not x.startswith("--receive-bias-mm")] + [
                    f"--receive-bias-mm={rb[0]:g},{rb[1]:g}"]   # the re-plan must reproduce the halted run's
                if held_step(k):
                    hs = held + ".inprogress" if os.path.exists(held + ".inprogress") else held
                    if not os.path.exists(hs):
                        log(f"[policy] {name}: resume of a held step without {held}(.inprogress): stop")
                        return 1
                    res_args, held_src = ["--held-state", hs], hs
                else:
                    res_args = ["--resume-plan"]
                res_args += ["--resume-from", rdir, "--resume-at", a.resume_at]
                pj, pj_ahead = None, os.path.join(rdir, "plan.json")
                n_ = 1
                while os.path.exists(os.path.join("logs_bringup", a.tag or "policy", name + "_resume" + (
                        str(n_) if n_ > 1 else ""))):
                    n_ += 1
                name = name + "_resume" + (str(n_) if n_ > 1 else "")
                log(f"[policy] {name}: resume at {a.resume_at} from {rdir} (station {st}, bias {rb} mm)")
            if st is None:
                st, pj, secs, why = plan_pour(base, held if held_step(k) else None, a.out, name, log)
            if st is None:
                log(f"[policy] {name}: no station passes {why[:4]} -> stop (nothing moved in this step)")
                return 1
            args = ["--real", "--cell", CELL] + base + [f"--station={st[0]:.3f},{st[1]:.3f},{st[2]:.3f}"]
            if res_args:
                args += res_args + ["--save-held", held]
            else:
                args += (["--held-state", held] if held_step(k) else []) + ["--save-held", held]
            args += ["--plan-file", pj] if pj else []
            if k == k0 and a.gate_res_mm is not None:
                args += ["--gate-res-mm", f"{a.gate_res_mm:g}"]
            running = threading.Event()
            if k < 3 and str(k + 1) in todo:
                # (a resumed held step: its input is held.inprogress, the halted run renamed held_state.json)
                prev_k = json.load(open(held_src)) if held_step(k) and os.path.exists(held_src) else None
                running.set()
                ahead[k + 1] = dict()
                ahead[k + 1]["thread"] = threading.Thread(target=plan_ahead, args=(k, pj or pj_ahead, prev_k, running),
                                                          daemon=True)
                ahead[k + 1]["thread"].start()
            rc = real_step(name, args, a, log, held=held)
            running.clear()
            summary["steps"][s] = dict(ok=rc == 0, station=st, plan_s=round(secs, 1))
            if rc != 0:
                break
    summary["total_s"] = round(time.time() - T0, 1)
    ok = all(v["ok"] for v in summary["steps"].values()) and len(summary["steps"]) == len(todo)
    # A4.6: merged into an existing policy.json (pol_r4: the --first h run overwrote the pours' record): the latest
    # result per step, every invocation in "runs"
    pjs = os.path.join(a.out, "policy.json")
    try:
        old = json.load(open(pjs))
    except (OSError, ValueError):
        old = {}
    merged = dict(old, **summary)
    merged["steps"] = dict(old.get("steps", {}), **summary["steps"])
    merged["runs"] = old.get("runs", []) + [dict(first=a.first, last=a.last, t0=summary["t0"], ok=ok,
                                                 total_s=summary["total_s"], steps=summary["steps"])]
    json.dump(merged, open(pjs, "w"), indent=1, default=str)
    log(f"[policy] {'POLICY_OK' if ok else 'POLICY_STOPPED'} ({summary['total_s']} s) -> {a.out}/policy.json")
    return 0 if ok else 1


def real_step(name, args, a, log, held=None):
    """one skill on the robot: every prompt answered yes (the user approved the sequence and stands at the e-stop).
    A4.8: a signal exit (rc < 0, e.g. -11 at interpreter teardown) counts as done only with the step's DONE line in
    its log and (a pour: held given) a held_state.json written after the step started"""
    if os.path.exists("/tmp/piper_stop"):
        log(f"[policy] /tmp/piper_stop present: {name} not started")
        return 2
    d = os.path.join("logs_bringup", a.tag or "policy")
    os.makedirs(d, exist_ok=True)
    lg = os.path.join(d, name + ".log")
    yes = subprocess.Popen(["yes", "yes"], stdout=subprocess.PIPE)
    load_llm_env()   # the LA's key (never printed)
    log(f"[policy] {time.strftime('%H:%M:%S')} {name} start ({lg})")
    t0 = time.time()
    pour = name.startswith("pour")
    p = run_py("pour_bimanual" if pour else "handover", args + ["--out", os.path.join(d, name)], lg, stdin=yes.stdout)
    p.wait()
    yes.kill()
    rc = p.returncode
    log(f"[policy] {time.strftime('%H:%M:%S')} {name} rc {rc}")
    if rc is not None and rc < 0:
        done = tail_has(lg, "POUR_BIMANUAL_DONE" if pour else "HANDOVER_DONE")
        fresh = held is None or (os.path.exists(held) and os.path.getmtime(held) >= t0)
        if done and fresh:
            log(f"[policy] WARNING {name}: signal exit {rc} AFTER its DONE line" +
                (f" and a fresh {held}" if held else "") + ": counted as done")
            return 0
        log(f"[policy] {name}: signal exit {rc}, DONE line {done}, fresh held state {fresh}: failed")
    return rc


if __name__ == "__main__":
    sys.exit(main())
