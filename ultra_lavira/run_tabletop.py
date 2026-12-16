"""CLI runner for Ultra-LaViRA tabletop manipulation on Franka Panda (LA -> VA -> RA).

Modes (`--mode`):
  auto  Autonomous tabletop clearing / bin-picking into fixed drop point `--place X,Y`
  text  Open-vocabulary query (`--target "orange cup"`) via local YOLOE text + HSV colour filter
  som   Interactive Set-of-Mark (#1, #2, ...) selection via CLI or `--web` browser UI

Examples:
  python3 -m ultra_lavira.run_tabletop --shadow --no-robot --ik dls --npz scene.npz --mode auto --max-picks 3
  python3 -m ultra_lavira.run_tabletop --shadow --no-robot --mode text --target "orange cup" --max-picks 1
  python3 -m ultra_lavira.run_tabletop --shadow --no-robot --mode som --web --web-port 8780
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import os
import signal
import sys
import time
import traceback

import numpy as np

from ultra_lavira.agent import UltraLaViRAAgent
from ultra_lavira.core import harness as H, ra, runner as R8
from ultra_lavira.core.env_base import FakeArm, FakeGripper, stop_requested
from ultra_lavira.franka import env as FE, robot_spec as RS, runtime as RT
from ultra_lavira.franka.kin_franka import Q_READY
from ultra_lavira.smooth import install_smooth_goto, install_wrist_holding
from ultra_lavira.som import SomWebServer
from ultra_lavira.video_rec import DualCamRecorder, REC_SIGNAL_FILE

LOG_ROOT = RT.LOG_ROOT
MIN_REAL_TIME_SCALE = 3.0


def _parse_xy(s: str) -> tuple[float, float]:
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"expected X,Y, got {s!r}")
    return float(parts[0]), float(parts[1])


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--shadow", action="store_true", help="dry-run on FakeArm/FakeGripper with real or offline sensors")
    m.add_argument("--real", action="store_true", help="real Franka FCI execution (requires Desk FCI active)")

    ap.add_argument("--cell", default=FE.DEFAULT_CELL)
    ap.add_argument("--mode", dest="task_mode", default="auto", choices=["auto", "som", "text"],
                    help="LA mode: auto clearing, som interactive, or open-vocab text query")
    ap.add_argument("--target", default=None, help="target object phrase(s) for --mode text (comma-separated)")
    ap.add_argument("--place", default="0.44,-0.45", type=_parse_xy,
                    help="drop/basket XY coordinates (default: 0.44,-0.45 in base frame)")
    ap.add_argument("--place-frame", default="base", choices=["base", "world"],
                    help="coordinate frame of --place XY (default: base)")
    ap.add_argument("--place-z", type=float, default=0.25,
                    help="drop/basket height above table surface in metres (default: 0.25)")
    ap.add_argument("--drop-radius", type=float, default=0.09,
                    help="objects within this XY radius (m) of drop centre are ignored (default: 0.09)")
    ap.add_argument("--no-drop-ok", action="store_true", help="place gently down instead of dropping into bin")
    ap.add_argument("--max-picks", type=int, default=None, help="max successful picks (default: 10 auto/som, 1 text)")
    ap.add_argument("--continuous", action="store_true",
                    help="keep watching table and picking newly placed objects until graceful stop / E-STOP")
    ap.add_argument("--max-retries", type=int, default=2, help="retries per object on empty grasp/stall (default: 2)")
    ap.add_argument("--conf", type=float, default=0.20, help="YOLO confidence threshold (default: 0.20)")
    ap.add_argument("--no-sam", action="store_true", help="disable SAM 2.1 refinement")
    ap.add_argument("--no-depth-fallback", action="store_true", help="disable depth foreground proposal fallback")
    ap.add_argument("--with-rest", action="store_true", help="run go_rest swings instead of fast direct transitions")

    ap.add_argument("--web", action="store_true", help="start HTTP SoM live viewer / click-to-grasp UI")
    ap.add_argument("--web-port", type=int, default=8780, help="SoM Web UI port (default: 8780)")
    ap.add_argument("--ik", default="curobo", choices=["curobo", "dls"])
    ap.add_argument("--time-scale", type=float, default=3.2, help="real seconds per sim second (default: 3.2)")
    ap.add_argument("--max-body-grasp", type=float, default=0.064,
                    help=f"max body grasp width in m <= {RT.MAX_BODY_GRASP_FRANKA} (default: 0.064)")
    ap.add_argument("--max-actions", type=int, default=1500)
    ap.add_argument("--with-wrist", action="store_true", default=True,
                    help="open wrist D405 camera for thin-rim holding verification (default: enabled)")
    ap.add_argument("--no-wrist", action="store_true", help="disable wrist D405 camera (head D435i only)")
    ap.add_argument("--no-robot", action="store_true", help="shadow only: do not connect to FCI (q_real = Q_READY)")
    ap.add_argument("--npz", default=None, help="offline shadow: load camera frames from obs.npz")
    ap.add_argument("--video", action="store_true", help="record 30 FPS dual-camera H.264 MP4 clips")
    ap.add_argument("--video-fps", type=float, default=30.0)
    ap.add_argument("--img-every", type=int, default=25)
    ap.add_argument("--out", default=None)
    ap.add_argument("--yes", action="store_true", help="real: skip typed yes confirmation (operator at stop)")

    a = ap.parse_args(argv)
    if a.no_robot and a.real:
        ap.error("--no-robot is for --shadow only")
    if a.real and a.time_scale < MIN_REAL_TIME_SCALE:
        ap.error(f"--real refuses --time-scale < {MIN_REAL_TIME_SCALE}")
    if not 0.02 <= a.max_body_grasp <= RT.MAX_BODY_GRASP_FRANKA:
        ap.error(f"--max-body-grasp must be in [0.02, {RT.MAX_BODY_GRASP_FRANKA}]")
    if a.task_mode == "text" and not (a.target and a.target.strip()):
        ap.error('--mode text requires --target "..."')
    if a.max_picks is None:
        a.max_picks = 1 if a.task_mode == "text" else 10
    if a.continuous:
        a.max_actions = max(int(a.max_actions), 10_000_000)

    a.mode = "shadow" if a.shadow else "real"
    a.locked = RT.LOCKED
    a.no_wrist = bool(a.no_wrist)
    a.allow_replan = True
    a.pipeline = "ultra_lavira"
    a.ops = 0
    a.instruction = f"ultra_lavira:{a.task_mode}" + (f":{a.target}" if a.target else "")
    return a


def _resolve_place_world(a, cell: dict) -> tuple[np.ndarray, float]:
    px, py = float(a.place[0]), float(a.place[1])
    if a.place_frame == "base":
        z_base = float(cell.get("table_z_in_base", 0.0)) + float(a.place_z)
        pw = RS.base_to_world(cell, [px, py, z_base])
        return pw[:2].astype(float), float(pw[2])
    return np.array([px, py], float), float(RS.TABLE_Z + float(a.place_z))


def _check_shadow(s: dict, task_mode: str) -> list[str]:
    why = []
    if s.get("status") != "done":
        why.append(f"status {s.get('status')}")
    if s.get("agent_error"):
        why.append(f"agent_error {s.get('agent_error')}")
    if s.get("lock_violations"):
        why.append("lock_violations")
    sf = s.get("safety") or {}
    if int(sf.get("n_reject") or 0) > 0:
        why.append(f"safety rejects {sf.get('n_reject')}")
    rc = sf.get("reason_counts") or {}
    bad_rc = {k: v for k, v in rc.items() if not k.startswith("locked_drop")}
    if bad_rc:
        why.append(f"safety reasons {bad_rc}")
    if task_mode != "som":
        if not s.get("picks") or not s.get("places") or not s["places"][-1].get("done"):
            why.append("no completed pick+place")
    return why


def run(a, out: str, cell_path: str) -> int:
    try:
        import cv2
        cv2.setNumThreads(2)
    except Exception:   # noqa: BLE001
        pass
    os.environ["ULTRA_LAVIRA_RUN_DIR"] = out
    cell = RS.load_cell(RS.resolve(cell_path))
    stop_file = FE.configure_stop_file(cell)
    graceful_stop_file = os.environ.get("ULTRA_LAVIRA_STOP_FILE", "/tmp/ultra_lavira_stop")

    spec = replace(RS.spec_from_cell(cell), max_body_grasp=float(a.max_body_grasp))
    FE.install(spec, ik=a.ik, cell=cell)

    hm = (cell.get("gripper") or {}).get("hold_min_width_m")
    if hm is not None:
        FE.HOLD_MIN_WIDTH_ARM["right"] = float(hm)
    a.spec = spec.name

    install_smooth_goto(ra)
    install_wrist_holding(ra, cell)
    R8.install_policy_lock(ra, a.locked)
    R8.install_move_labels(ra)
    probe = R8.Probe(ra, spec)

    place_xy_w, place_z_w = _resolve_place_world(a, cell)
    cid = R8.cell_identity(RS.resolve(cell_path))
    extra = {
        "pipeline": "ultra_lavira",
        "task_mode": a.task_mode,
        "target": a.target,
        "place_world": [round(float(place_xy_w[0]), 4), round(float(place_xy_w[1]), 4), round(place_z_w, 4)],
        "place_frame": a.place_frame,
        "place_arg": [float(a.place[0]), float(a.place[1])],
        "llm_calls": 0,
        "vlm_calls": 0,
        "npz": a.npz,
        "real_inputs": (not a.npz and not a.no_robot),
        "cell": cid[0],
        "cell_sha256": cid[1],
        "ik": FE.IK_USED,
        "yolo_rpc": bool(getattr(ra._IK, "has_yolo", False)),
        "yolo_text_rpc": bool(getattr(ra._IK, "has_yolo_text", False)),
        "sam_rpc": bool(getattr(ra._IK, "has_sam", False)),
        "robot": "franka_panda",
    }

    if a.real and stop_requested():
        return R8._refuse(out, f"stop file {stop_file} present: remove it first")

    ro = None
    if a.npz:
        d = np.load(a.npz)
        q_real = np.asarray(d["right_arm_joint_state"], float) if "right_arm_joint_state" in d else Q_READY.copy()
    elif a.no_robot:
        q_real = Q_READY.copy()
    else:
        from ultra_lavira.franka.hw import FrankyArm
        rc = cell["robot"]
        ro = FrankyArm(
            rc["ip"],
            control=a.real,
            dynamics=rc.get("dynamics_factor", 0.3),
            dynamics_max=rc.get("dynamics_factor_max", 0.8),
        )
        ro.stream_dyn = float((cell.get("stream") or {}).get("dynamics", 0.8))
        q_real = ro.read_q()
    extra["real_q_start_deg"] = {"right": R8._f(np.degrees(q_real)), "left": R8._f(np.degrees(Q_READY))}

    cams = RT.cams_for(a, cell)
    extra["cameras"] = sorted(cams.keys())

    def _stop_cams():
        from ultra_lavira.franka.hw import close_cam
        for cam in cams.values():
            close_cam(cam)

    if a.real:
        from ultra_lavira.franka.hw import FrankaHand
        g = cell.get("gripper") or {}
        hand = FrankaHand(cell["robot"]["ip"], speed=g.get("speed", 0.1), force=g.get("force", 40.0))
        arms = {"left": FakeArm(Q_READY), "right": ro}
        grippers = {"right": hand}
    else:
        hand = None
        arms = {"left": FakeArm(Q_READY), "right": FakeArm(q_real)}
        grippers = {"left": FakeGripper("left"), "right": FakeGripper("right", held_width=RT.SHADOW_HELD_W)}

    env = RT.make_env(a, cell, spec, arms, cams, grippers)
    bad = env.margin_violations().get("right")
    if bad:
        msg = f"Franka start pose outside 5 deg joint margins: {bad}"
        if a.real:
            _stop_cams()
            return R8._refuse(out, msg)
        print(f"[ultra_lavira] WARNING {msg}", flush=True)

    client = ra._IK if getattr(ra._IK, "has_yolo", False) or getattr(ra._IK, "has_sam", False) else None

    if a.real:
        gov = ""
        try:
            with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor", encoding="utf-8") as gf:
                gov = gf.read().strip()
        except OSError:
            pass
        if gov and gov != "performance":
            _stop_cams()
            return R8._refuse(out, f"CPU governor is {gov!r}: set 'performance' first")
        print(
            f"[ultra_lavira] REAL RUN: place {extra['place_world']}, time_scale {a.time_scale}, "
            f"stream={getattr(env, 'control', 'position')} kp={getattr(env, 'kp', '-')} "
            f"smooth_tau={getattr(env, 'smooth_tau', '-')} ramp_k={getattr(env, 'ramp_k', '-')} "
            f"stages={getattr(env, 'n_stages', '-')}, stop file {stop_file}",
            flush=True,
        )
        if not a.yes and input("type yes to start: ").strip() != "yes":
            _stop_cams()
            return R8._refuse(out, "operator declined")

    som_web = SomWebServer(port=a.web_port, cams=cams).start() if a.web else None
    if som_web is not None:
        print(f"[ultra_lavira] SoM Web UI listening on http://0.0.0.0:{som_web.port}", flush=True)

    def make_agent():
        return UltraLaViRAAgent(
            place_xy_w,
            place_z_w,
            cell,
            spec,
            client=client,
            mode=a.task_mode,
            prompts=a.target,
            conf=a.conf,
            max_picks=a.max_picks,
            max_retries=a.max_retries,
            drop_radius=a.drop_radius,
            drop_ok=not a.no_drop_ok,
            skip_rest=not a.with_rest,
            use_sam=not a.no_sam,
            use_depth_fallback=not a.no_depth_fallback,
            continuous=bool(a.continuous),
            stop_signal_file=graceful_stop_file,
            shadow=bool(a.shadow),
            out_dir=out,
            som_web=som_web,
            probe=probe,
        )

    h = H.Harness(make_agent, {"seed": 101, "task_name": f"ultra_lavira_{a.mode}"})
    rec = R8.FRecorder(env, spec, out, a.locked, a.img_every, real=a.real)
    publish_dir = os.path.join(RS.REPO, "logs", "videos")
    enable_video_ctl = bool(a.video or a.web or a.real)
    rec_sig_file = os.environ.get("ULTRA_LAVIRA_REC_SIGNAL_FILE", REC_SIGNAL_FILE)
    dual_rec = DualCamRecorder(cams, out, fps=float(a.video_fps), publish_dir=publish_dir) if enable_video_ctl else None
    if dual_rec is not None:
        try:
            with open(rec_sig_file, "w", encoding="utf-8") as sf:
                sf.write("on" if a.video else "off")
        except OSError:
            pass

    print(
        f"[ultra_lavira] {a.mode} task_mode={a.task_mode} target={a.target!r} place_world={extra['place_world']} "
        f"IK={FE.IK_USED} YOLO={extra['yolo_rpc']} SAM={extra['sam_rpc']} time_scale={a.time_scale} "
        f"video={'ON' if a.video else 'OFF'}@{a.video_fps:.0f}fps",
        flush=True,
    )

    if a.real:
        hand.open()
        env.start()

    status = "exception"
    try:
        if dual_rec is not None:
            if a.video:
                dual_rec.start()
            dual_rec.start_signal_watcher(rec_sig_file)
        status = R8.drive(a, env, h, rec, probe, info=extra)
    except KeyboardInterrupt:
        env.estop(hard=False, why="KeyboardInterrupt")
        status = "keyboard_interrupt"
    except Exception as e:   # noqa: BLE001
        extra["exception"] = traceback.format_exc()[-3000:]
        status = f"exception:{type(e).__name__}"
        env.estop(hard=False, why=status)
    finally:
        if som_web is not None:
            som_web.stop()
        if dual_rec is not None:
            dual_rec.close()
            extra["recorded_videos"] = list(dual_rec.saved_files)
        else:
            extra["recorded_videos"] = []
        if a.real:
            time.sleep(0.5)
            env.close()
            extra["franky_error"] = getattr(ro, "error", None)
            ro.stop()
            time.sleep(0.3)

    if ro is not None and not a.real:
        extra["real_q_drift_deg"] = {
            "right": round(float(np.degrees(np.max(np.abs(ro.read_q() - q_real)))), 3),
            "left": 0.0,
        }
    elif a.npz or a.no_robot:
        extra["real_q_drift_deg"] = {"right": 0.0, "left": 0.0}

    try:
        rec.image(env.get_obs(), "end")
    except Exception as e:   # noqa: BLE001
        print(f"[ultra_lavira] end image failed: {e}")
    finally:
        _stop_cams()

    s = R8.finish(a, out, env, h, rec, probe, status, extra)
    if a.shadow:
        why = _check_shadow(s, a.task_mode)
        print("[ultra_lavira] SHADOW_OK" if not why else f"[ultra_lavira] SHADOW_NOT_OK: {why}", flush=True)
        return 0 if not why else 1
    rc_exit = 0 if status == "done" else 1
    if a.real:
        # Avoid harmless franky C++ destructor SIGABRT (-6) at interpreter teardown after ro.stop()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc_exit)
    return rc_exit


def _hangup_is_interrupt():
    def _h(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, _h)


def main(argv=None):
    _hangup_is_interrupt()
    a = parse(argv)
    out = RS.resolve(a.out) if a.out else os.path.join(
        LOG_ROOT, time.strftime("%Y%m%d_%H%M%S") + f"_ul_{a.task_mode}_{a.mode}"
    )
    os.makedirs(out, exist_ok=True)
    print(f"[ultra_lavira] logs -> {out}", flush=True)
    raise SystemExit(run(a, out, a.cell))


if __name__ == "__main__":
    main()
