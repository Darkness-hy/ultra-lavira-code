"""Language Action (LA) orchestrator for Ultra-LaViRA tabletop manipulation.

Connects Language Action (`auto`, open-vocabulary `text`, or Set-of-Mark `som`) ->
Vision Action (`VA`: RGB-D pixels to 3D geometry contract) ->
Robot Action (`RA`: blindfolded geometric Code Policy).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
from types import SimpleNamespace

import cv2
import numpy as np

from ultra_lavira.core import ra
from ultra_lavira.core.harness import ARMS
from ultra_lavira.detector import perceive_scene, quick_depth_watch
from ultra_lavira.franka import robot_spec as RS
from ultra_lavira.grasp_geom import evaluate_and_rank
from ultra_lavira.som import render_som


def _save_som_jpg(out_dir: str | None, name: str, som_rgb: np.ndarray) -> None:
    if not out_dir:
        return
    os.makedirs(out_dir, exist_ok=True)
    bgr = cv2.cvtColor(np.ascontiguousarray(np.asarray(som_rgb, np.uint8)[..., :3]), cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(out_dir, name), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])


def _append_jsonl(out_dir: str | None, fname: str, row: dict) -> None:
    if not out_dir:
        return
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, fname), "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=str) + "\n")


def _probe_obj_summary(o: dict) -> dict:
    def _r(x):
        a = np.asarray(x, float)
        return [round(float(v), 5) for v in a.ravel()]

    return {
        "id": o.get("id"),
        "name": o.get("name"),
        "desc": str(o.get("desc", ""))[:80],
        "center": _r(o["center"]),
        "top_z": round(float(o["top_z"]), 5),
        "half": _r(o["half"]),
        "yaw_deg": round(float(o.get("yaw_deg", 0.0)), 5),
    }


class UltraLaViRAAgent:
    """Harness-compatible Ultra-LaViRA agent: LA -> VA (3D Geometry Contract) -> RA (Geometric Code Policy)."""

    def __init__(
        self,
        place_xy_world,
        place_z_world: float,
        cell: dict,
        spec,
        *,
        client=None,
        mode: str = "auto",
        prompts=None,
        conf: float = 0.20,
        max_picks: int = 10,
        max_retries: int = 2,
        drop_radius: float = 0.09,
        drop_ok: bool = True,
        skip_rest: bool = True,
        use_sam: bool = True,
        use_depth_fallback: bool = True,
        continuous: bool = False,
        stop_signal_file: str = "/tmp/ultra_lavira_stop",
        settle_scans: int = 2,
        shadow: bool = False,
        out_dir: str | None = None,
        som_web=None,
        probe=None,
    ):
        self.lut = ra.Lut()
        self.ctl = {a: ra.ArmCtl(a, self.lut) for a in ARMS}
        self.la = SimpleNamespace(meta={
            "backend": "ultra_lavira_local",
            "mode": str(mode),
            "prompts": prompts,
            "llm_calls": 0,
            "vlm_calls": 0,
        })
        self.place_xy_world = np.asarray(place_xy_world, float)[:2]
        self.place_z_world = float(place_z_world)
        self.place_world = [float(self.place_xy_world[0]), float(self.place_xy_world[1]), self.place_z_world]
        self.cell = cell
        self.spec = spec
        self.client = client
        self.mode = str(mode)
        self.prompts = prompts
        self.conf = float(conf)
        self.max_picks = int(max_picks)
        self.max_retries = int(max_retries)
        self.drop_radius = float(drop_radius)
        self.drop_ok = bool(drop_ok)
        self.skip_rest = bool(skip_rest)
        self.use_sam = bool(use_sam)
        self.use_depth_fallback = bool(use_depth_fallback)
        self.continuous = bool(continuous)
        self.stop_signal_file = str(stop_signal_file)
        self.settle_scans = max(1, int(settle_scans))
        self.shadow = bool(shadow)
        self.out_dir = out_dir
        self.som_web = som_web
        self.probe = probe

        self.log: list[str] = []
        self.plan: list[dict] = []
        self.replan = None
        self.prog = None
        self.t = 0
        self.done_at: int | None = None
        self.step_records: list[dict] = []
        # Background thread for non-blocking SoM overlay rendering, disk JPEG saves & Web UI pushes
        self._ui_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ul_ui")
        self._ui_fut = None

    def close(self) -> None:
        try:
            self._ui_pool.shutdown(wait=True, cancel_futures=False)
        except TypeError:
            self._ui_pool.shutdown(wait=True)

    def _submit_ui(
        self,
        rgb: np.ndarray,
        objs: list[dict],
        *,
        status_text: str,
        web_status: str | None = None,
        selected_mark: int | None = None,
        save_name: str | None = None,
        cam: dict | None = None,
        drop_if_busy: bool = False,
    ):
        if drop_if_busy and self._ui_fut is not None and not self._ui_fut.done():
            return
        rgb_snap = rgb.copy()
        objs_snap = [
            {
                k: o.get(k)
                for k in (
                    "mark", "id", "name", "box", "mask", "half", "graspable", "grasp_mode",
                    "skip_reason", "grasp_plan", "center", "color",
                )
            }
            for o in (objs or ())
        ]
        cam_snap = (
            {"intrinsic_matrix": cam.get("intrinsic_matrix"), "extrinsic_matrix": cam.get("extrinsic_matrix")}
            if isinstance(cam, dict) else None
        )

        def _work():
            try:
                som_rgb = render_som(
                    rgb_snap,
                    objs_snap,
                    selected_mark=selected_mark,
                    status_text=status_text,
                    place_world=self.place_world,
                    cam=cam_snap,
                )
                if save_name:
                    _save_som_jpg(self.out_dir, save_name, som_rgb)
                if self.som_web is not None and web_status is not None:
                    self.som_web.update(som_rgb, objs_snap, status=web_status, selected_mark=selected_mark)
            except Exception:   # noqa: BLE001
                pass

        self._ui_fut = self._ui_pool.submit(_work)

    def _perceive_and_rank(self, obs: dict, c, done_centers: list, failed_centers: list):
        res = perceive_scene(
            obs,
            self.client,
            cell=self.cell,
            prompts=self.prompts if self.mode == "text" else None,
            conf=self.conf,
            use_depth_fallback=self.use_depth_fallback,
            use_sam=self.use_sam,
        )
        objs = res["objs"]
        table_z = float(res["table_z"])
        skip_centers = list(done_centers) + list(failed_centers)
        objs, ranked = evaluate_and_rank(
            objs,
            c,
            self.place_xy_world,
            self.place_z_world,
            float(self.spec.max_body_grasp),
            table_z,
            drop_radius=self.drop_radius,
            skip_centers=skip_centers,
        )
        return res, objs, ranked

    def _record_probe_inventory(self, objs: list[dict]):
        if self.probe is None:
            return
        self.probe.inventories.append({
            "action": getattr(self.probe, "n_action", self.t),
            "ident": False,
            "objs": [_probe_obj_summary(o) for o in objs],
        })

    def _safe_rise(self, c, z_target: float):
        cur = c.tcp()
        if float(cur[2]) < float(z_target) - 0.01:
            try:
                yield from c.goto_tcp(np.r_[cur[:2], float(z_target)], c.cmd[:3, :3], name="ul_clear_rise", partial=True)
            except ra.Stall:
                c.q_cmd = c.q().copy()
                c.track_bad = 0

    def _choose_som_target(self, step: int, c, res: dict, objs: list[dict], ranked: list[dict]):
        """Interactive SoM selection via Web UI (non-blocking poll) or terminal input()."""
        while True:
            som_rgb = render_som(
                res["rgb"],
                objs,
                status_text=f"step {step} WAIT SELECT ({self.mode})",
                place_world=self.place_world,
                cam=c.obs["vision"].get("cam_head"),
            )
            _save_som_jpg(self.out_dir, f"som_step_{step:02d}.jpg", som_rgb)
            if self.som_web is not None:
                self.som_web.update(som_rgb, objs, status=f"Step {step}: click a #mark to grasp")
                t_last_refresh = time.time()
                choice = None
                while choice is None:
                    choice = self.som_web.wait_selection(timeout=0.35)
                    if choice is not None:
                        break
                    if time.time() - t_last_refresh >= 1.2:
                        yield
                        res, objs, ranked = self._perceive_and_rank(
                            c.obs, c, self._done_centers, self._failed_centers
                        )
                        som_rgb = render_som(
                            res["rgb"],
                            objs,
                            status_text=f"step {step} WAIT SELECT ({self.mode})",
                            place_world=self.place_world,
                            cam=c.obs["vision"].get("cam_head"),
                        )
                        self.som_web.update(som_rgb, objs, status=f"Step {step}: click a #mark to grasp")
                        t_last_refresh = time.time()
            else:
                listing = ", ".join(
                    f"#{o['mark']}:{o['name']}({'ok' if o['graspable'] else o['skip_reason']})"
                    for o in objs
                )
                print(f"[ultra_lavira] SoM step {step}: {listing or '(none)'}", flush=True)
                try:
                    choice = input("Select #mark (or 'a'=auto, 'r'=refresh, 'q'=quit): ").strip().lower()
                except EOFError:
                    choice = "q"

            if choice in ("q", "quit", "exit", "stop"):
                return "quit", res, objs, ranked, None
            if choice in ("r", "refresh", ""):
                yield
                res, objs, ranked = self._perceive_and_rank(c.obs, c, self._done_centers, self._failed_centers)
                continue
            if choice in ("a", "auto"):
                return ("ok", res, objs, ranked, ranked[0]) if ranked else ("empty", res, objs, ranked, None)
            num_str = choice.lstrip("#")
            try:
                m = int(num_str)
            except ValueError:
                print(f"[ultra_lavira] ignoring invalid SoM choice: {choice!r}", flush=True)
                continue
            hit = next((o for o in objs if int(o.get("mark", -1)) == m), None)
            if hit is None:
                print(f"[ultra_lavira] mark #{m} not found; refreshing", flush=True)
                continue
            if not hit.get("graspable"):
                print(f"[ultra_lavira] mark #{m} not graspable ({hit.get('skip_reason')})", flush=True)
                continue
            return "ok", res, objs, ranked, hit

    def _graceful_stop(self) -> bool:
        return bool(self.stop_signal_file) and os.path.exists(self.stop_signal_file)

    @staticmethod
    def _scene_moving(depth_ws: np.ndarray | None, prev_depth_ws: np.ndarray | None) -> bool:
        if depth_ws is None or prev_depth_ws is None or depth_ws.shape != prev_depth_ws.shape:
            return False
        valid = np.isfinite(depth_ws) & np.isfinite(prev_depth_ws)
        changed = int((valid & (np.abs(depth_ws - prev_depth_ws) > 0.025)).sum())
        return changed > 120

    def _prune_removed_failures(self, objs: list[dict], retry_counts: dict):
        if not self._failed_centers:
            return
        kept_failed = []
        for fc in self._failed_centers:
            still_present = any(
                float(np.linalg.norm(np.asarray(o["center"][:2], float) - fc)) < 0.06
                for o in objs
            )
            if still_present:
                kept_failed.append(fc)
            else:
                key = (round(float(fc[0]) * 25.0) / 25.0, round(float(fc[1]) * 25.0) / 25.0)
                retry_counts.pop(key, None)
        self._failed_centers = kept_failed

    def program(self, obs):
        if self.stop_signal_file and os.path.exists(self.stop_signal_file):
            try:
                os.remove(self.stop_signal_file)
            except OSError:
                pass

        c = self.ctl["right"]
        cl = self.ctl["left"]
        yield from cl.go_rest()

        if not self.skip_rest:
            yield from c.go_rest()
        else:
            yield from self._safe_rise(c, float(RS.TABLE_Z) + 0.18)

        self._done_centers: list[np.ndarray] = []
        self._failed_centers: list[np.ndarray] = []
        retry_counts: dict[tuple[float, float], int] = {}
        picked_count = 0
        max_steps = max(self.max_picks * (self.max_retries + 2), self.max_picks + 2)
        prev_depth_ws = None
        step = 0

        while True:
            if self._graceful_stop():
                self.log.append("ul_stop:user_graceful_stop")
                break
            if (not self.continuous or self.shadow) and (picked_count >= self.max_picks or step >= max_steps):
                break

            target = None
            res = objs = ranked = None

            if self.continuous and self.mode != "som" and not self.shadow:
                # 2-stage continuous watch with human-hand & motion safety pause:
                #   Stage 1: ~5 ms pure-depth watch (hand/motion/foreground stability, zero GPU/IK)
                #   Stage 2: single VA (RGB-D -> 3D geometry contract) + RA batch-IK pass -> immediate pick
                place_b = RS.world_to_base(self.cell, self.place_world)
                side_basket = abs(float(place_b[1])) >= 0.25
                quiet_fg_hits = 0
                t_last_ui = 0.0
                last_ui_state = None
                t_hand_warn = 0.0
                t_last_ungraspable = 0.0
                tz_hint = None
                while True:
                    if self._graceful_stop():
                        self.log.append("ul_stop:user_graceful_stop")
                        break
                    tcp_b = RS.world_to_base(self.cell, c.tcp())
                    at_side_park = (
                        side_basket
                        and picked_count > 0
                        and abs(float(tcp_b[1])) >= 0.26
                        and float(tcp_b[2]) >= float(self.cell.get("table_z_in_base", 0.0)) + 0.24
                    )
                    if (not at_side_park) and float(np.max(np.abs(c.q() - c.q_home))) > 0.12:
                        yield from c.go_home()
                        prev_depth_ws = None
                        quiet_fg_hits = 0
                        if self._graceful_stop():
                            self.log.append("ul_stop:user_graceful_stop")
                            break

                    dw = quick_depth_watch(c.obs, cell=self.cell, tz_hint=tz_hint)
                    tz_hint = dw["table_z"]
                    hand_in = int(dw["hand_px"]) > 180
                    moving = self._scene_moving(dw["depth_ws"], prev_depth_ws)
                    prev_depth_ws = dw["depth_ws"]
                    now_ui = time.time()

                    if hand_in or moving:
                        quiet_fg_hits = 0
                        t_last_ungraspable = 0.0
                        if now_ui - t_hand_warn >= 4.0:
                            print(
                                f"[ultra_lavira] paused waiting for clear pick zone "
                                f"(hand_px={int(dw['hand_px'])}, moving={moving})",
                                flush=True,
                            )
                            t_hand_warn = now_ui
                        if self.som_web is not None and (last_ui_state != "hand" or now_ui - t_last_ui >= 0.40):
                            self._submit_ui(
                                dw["rgb"], [],
                                status_text=f"HAND/MOTION PAUSED (picked {picked_count})",
                                web_status=f"检测到手部/移动，暂停等待安全撤离 (已入篮 {picked_count} 件)",
                                cam=c.obs["vision"].get("cam_head"),
                                drop_if_busy=True,
                            )
                            t_last_ui = now_ui
                            last_ui_state = "hand"
                        for _ in range(2):
                            if self._graceful_stop():
                                break
                            yield
                        continue

                    if int(dw["fg_px"]) < 90 or (t_last_ungraspable > 0.0 and now_ui - t_last_ungraspable < 0.70):
                        quiet_fg_hits = 0
                        if self.som_web is not None and (last_ui_state != "watch" or now_ui - t_last_ui >= 0.45):
                            self._submit_ui(
                                dw["rgb"], [],
                                status_text=f"WATCHING TABLE (picked {picked_count})",
                                web_status=f"持续守候中：请放置下一个物体 (已入篮 {picked_count} 件)",
                                cam=c.obs["vision"].get("cam_head"),
                                drop_if_busy=True,
                            )
                            t_last_ui = now_ui
                            last_ui_state = "watch"
                        if not self._graceful_stop():
                            yield
                        continue

                    quiet_fg_hits += 1
                    if quiet_fg_hits < self.settle_scans:
                        if not self._graceful_stop():
                            yield
                        continue

                    res, objs, ranked = self._perceive_and_rank(
                        c.obs, c, self._done_centers, self._failed_centers
                    )
                    self._prune_removed_failures(objs, retry_counts)
                    tm = res["timing_ms"]
                    tz_hint = float(res["table_z"])
                    if int(res.get("hand_px", 0)) > 180:
                        quiet_fg_hits = 0
                        yield
                        continue
                    if not ranked:
                        quiet_fg_hits = 0
                        t_last_ungraspable = time.time()
                        if self.som_web is not None:
                            self._submit_ui(
                                res["rgb"], objs,
                                status_text=f"WATCHING TABLE (picked {picked_count}) | {tm['total_ms']:.0f}ms",
                                web_status=f"持续守候中：暂无可抓物体 (已入篮 {picked_count} 件)",
                                cam=c.obs["vision"].get("cam_head"),
                                drop_if_busy=True,
                            )
                            t_last_ui = time.time()
                            last_ui_state = "watch"
                        if not self._graceful_stop():
                            yield
                        continue

                    target = ranked[0]
                    self._record_probe_inventory(objs)
                    self.log.append(
                        f"va_perceive:step={step}:n={len(objs)}:graspable={len(ranked)}:ms={tm['total_ms']}"
                    )
                    self._submit_ui(
                        res["rgb"], objs,
                        status_text=f"step {step} continuous | picked {picked_count} | {tm['total_ms']:.0f}ms",
                        save_name=f"som_step_{step:02d}.jpg",
                        cam=c.obs["vision"].get("cam_head"),
                    )
                    break

                if target is None:
                    break
            else:
                res, objs, ranked = self._perceive_and_rank(
                    c.obs, c, self._done_centers, self._failed_centers
                )
                self._record_probe_inventory(objs)
                tm = res["timing_ms"]
                self.log.append(
                    f"va_perceive:step={step}:n={len(objs)}:graspable={len(ranked)}:ms={tm['total_ms']}"
                )

                som_rgb = render_som(
                    res["rgb"],
                    objs,
                    status_text=f"step {step} {self.mode} | {tm['yolo_ms']}+{tm['sam_ms']}ms",
                    place_world=self.place_world,
                    cam=c.obs["vision"].get("cam_head"),
                )
                _save_som_jpg(self.out_dir, f"som_step_{step:02d}.jpg", som_rgb)
                if self.som_web is not None:
                    self.som_web.update(som_rgb, objs, status=f"Step {step} ({self.mode})")

                if self.mode == "som":
                    status_sel, res, objs, ranked, target = yield from self._choose_som_target(
                        step, c, res, objs, ranked
                    )
                    if status_sel == "quit":
                        self.log.append("ul_quit:user_requested")
                        break
                    if status_sel != "ok" or target is None:
                        self.log.append("ul_empty:no_graspable_object")
                        break
                else:
                    if not ranked:
                        self.log.append("ul_done:no_more_graspable")
                        break
                    target = ranked[0]

            grasp_obj = target["grasp_obj"]
            gp = target["grasp_plan"]
            carry_z = float(target.get("carry_z_est") or max(
                float(res["table_z"]) + 0.16,
                float(grasp_obj["top_z"]) + 0.10,
                self.place_z_world + float(gp["hold_dz"]) + 0.08,
            ))

            self._submit_ui(
                res["rgb"],
                objs,
                selected_mark=target["mark"],
                status_text=f"PICK #{target['mark']} {target['name']} ({target['grasp_mode']})",
                web_status=f"Picking #{target['mark']} {target['name']}",
                save_name=f"som_step_{step:02d}_pick.jpg",
                cam=c.obs["vision"].get("cam_head"),
            )

            self.log.append(
                f"la_select:step={step}:mark={target['mark']}:id={target['id']}:"
                f"name={target['name']}:mode={target['grasp_mode']}"
            )
            self.log.append(f"right:pick:{target['id']}->drop cz={carry_z:.3f}")
            plan_rec = {
                "op": "pick_place",
                "step": step,
                "mark": int(target["mark"]),
                "id": target["id"],
                "name": target["name"],
                "grasp_mode": target["grasp_mode"],
                "center": [round(float(v), 4) for v in target["center"]],
                "place": [round(float(v), 4) for v in self.place_world],
            }
            self.plan.append(plan_rec)

            t_exec0 = time.time()
            try:
                gp_out = yield from ra.pick(c, grasp_obj, carry_z=carry_z, gp=gp, safe_z=carry_z)
            except ra.Stall as e:
                self.log.append(f"ra_pick_stall:step={step}:{target['id']}:{e}")
                yield from c.set_grip(1.0, ra.OPEN_N)
                c.q_cmd = c.q().copy()
                c.track_bad = 0
                yield from self._safe_rise(c, carry_z)
                self._register_failure(target["center"][:2], retry_counts, self._failed_centers)
                continue

            held = float(gp_out.get("holding", float("nan")))
            if np.isfinite(held) and held < 0.5:
                self.log.append(f"ra_empty_grasp:step={step}:{target['id']}:holding={held:.2f}")
                yield from c.set_grip(1.0, ra.OPEN_N)
                yield from self._safe_rise(c, carry_z)
                self._register_failure(target["center"][:2], retry_counts, self._failed_centers)
                continue

            placed_ok = True
            try:
                yield from ra.place(
                    c,
                    gp_out,
                    self.place_xy_world,
                    self.place_z_world,
                    clearance=0.010,
                    carry_z=carry_z,
                    drop_ok=self.drop_ok,
                )
            except ra.Stall as e:
                self.log.append(f"ra_place_stall:step={step}:{target['id']}:{e}")
                placed_ok = False
                yield from c.set_grip(1.0, ra.OPEN_N)
                c.q_cmd = c.q().copy()
                c.track_bad = 0
                yield from self._safe_rise(c, carry_z)

            exec_s = round(time.time() - t_exec0, 2)
            if placed_ok:
                picked_count += 1
                self.log.append(f"ra_placed:step={step}:{target['id']}:count={picked_count}:s={exec_s}")
                if self.shadow:
                    self._done_centers.append(np.asarray(target["center"][:2], float))
            step_rec = {
                "step": step,
                "mark": int(target["mark"]),
                "id": target["id"],
                "name": target["name"],
                "grasp_mode": target["grasp_mode"],
                "holding": round(held, 3) if np.isfinite(held) else None,
                "placed_ok": placed_ok,
                "timing_ms": tm,
                "exec_s": exec_s,
            }
            self.step_records.append(step_rec)
            _append_jsonl(self.out_dir, "ultra_lavira_steps.jsonl", step_rec)

            place_b = RS.world_to_base(self.cell, self.place_world)
            if self.continuous and not self.shadow:
                if abs(float(place_b[1])) < 0.25:
                    yield from c.go_home()
                prev_depth_ws = None
            elif abs(float(place_b[1])) < 0.22 or not self.skip_rest:
                yield from c.go_rest()
            step += 1

        if float(np.max(np.abs(c.q() - c.q_home))) > 0.05:
            yield from c.go_home()
        yield from cl.go_home()
        self.done_at = self.t

    def _register_failure(self, c2, retry_counts: dict, failed_centers: list):
        key = (round(float(c2[0]) * 25.0) / 25.0, round(float(c2[1]) * 25.0) / 25.0)
        retry_counts[key] = retry_counts.get(key, 0) + 1
        if retry_counts[key] >= self.max_retries:
            failed_centers.append(np.asarray(c2, float))
            self.log.append(f"ul_skip_after_retries:{key}:{retry_counts[key]}")

    def act(self, obs: dict) -> list[dict]:
        self.t += 1
        for c in self.ctl.values():
            c.update(obs)
        if self.prog is None:
            self.prog = self.program(obs)
        try:
            next(self.prog)
        except StopIteration:
            pass
        except ra.Stall as e:
            self.log.append(f"ra_stall_top:{e}")
            self.done_at = self.t
        act = {}
        for c in self.ctl.values():
            act.update(c.action())
        return [act]

    def summary(self) -> dict:
        return {
            "agent": "ultra_lavira",
            "mode": self.mode,
            "steps": self.t,
            "done_at": self.done_at,
            "log": self.log,
            "la": self.la.meta,
            "step_records": self.step_records,
            "events": {a: c.events for a, c in self.ctl.items()},
            "trace": {a: c.trace for a, c in self.ctl.items()},
        }
