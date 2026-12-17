# Ultra-LaViRA · Bimanual PiPER Pouring & Handover

> Real-robot bimanual transparent-glass manipulation built on the **LaViRA pipeline (`LA → VA → RA`) + zero-parameter Code Policy + RSI (Recursive Self-Improvement)**.

**Branches:** [`main`](https://github.com/Darkness-hy/ultra-lavira-code/tree/main) · [`day01-franka-pnp`](https://github.com/Darkness-hy/ultra-lavira-code/tree/day01-franka-pnp) (Franka Panda tabletop) · [`day02-piper-pour`](https://github.com/Darkness-hy/ultra-lavira-code/tree/day02-piper-pour) (AgileX PiPER bimanual pouring)

<p align="center">
  <img src="assets/demo.gif" alt="Ultra-LaViRA PiPER Bimanual Pouring Demo" width="760">
</p>

This branch releases the standalone **dual AgileX PiPER** sequential test-tube pouring and **R→L mid-air handover** stack for **Ultra-LaViRA** — zero learned policy weights, generalized directly from perceived rack/beaker poses, with every trajectory gated by deterministic CPU kinematics and collision checks.

## Technical Route (`LaViRA Pipeline + Code Policy + RSI`)

```text
Sequential Code Policy (policy_pour.py: perceive -> pour 1..3 high-to-low -> handover)
   └──► Language Action (LA)  : Sequencing & optional handover release decision (policy_pour.py, handover_watch.py, llm_client.py)
          └──► Vision Action (VA) : Head & wrist RGB-D glass perception          (perceive_scene.py, pour_vision.py)
                 └──► Robot Action (RA) : Self-improved Code Policy (RSI)        (pour_bimanual.py, pour_tube.py, handover.py)
```

## Hardware Setup

- **Arms & Grippers:** Dual **AgileX PiPER** (6-DoF, SocketCAN) with **AgileX Pika Grippers** (USB-serial 460800 8N1).
- **Cameras:** 1× overhead **Orbbec Gemini 336L** (head RGB-D) + 2× built-in **Intel RealSense D405** (left/right wrist RGB-D).
- **Compute:** CPU-only planning and verification via NumPy/SciPy (`--ik cpu`); optional CUDA GPU + `nvidia-curobo` (`--ik gpu`) accelerates batched IK proposals only.

## Repository Map

- `ultra_lavira_piper/tools/policy_pour.py` — End-to-end Code Policy orchestrating perception, 3 sequential pours, and handover (with `--first`/`--last`/`--resume-at`).
- `ultra_lavira_piper/tools/perceive_scene.py`, `pour_vision.py` — **VA** transparent-glass tube, rack, and beaker pose estimation.
- `ultra_lavira_piper/tools/pour_bimanual.py`, `pour_tube.py` — **RA** bimanual pouring planner, station search, closed-loop alignment, and CPU safety-gate verifier.
- `ultra_lavira_piper/tools/handover.py`, `handover_watch.py`, `llm_client.py` — **R→L** mid-air handover plus optional MediaPipe + LLM release watcher (`--release-mode la | confirm`).
- `ultra_lavira_piper/tools/gpu_ik.py`, `gpu_check.py`, `video_rec.py` — Optional batched `cuRobo` IK backend, FK verifier, and thread-safe multi-camera MP4 recorder.
- `ultra_lavira_piper/{kin_piper,robot_spec,safety,real_env}.py`, `calib/{capture,hw_arm,estop}.py` — Kinematics, arm specs, safety layer, hardware drivers, and software e-stop.
- `config/cell.example.json`, `assets/README.md`, `tests/test_offline.py` — Calibration template, optional STL fetch guide, and offline smoke tests.

## Quickstart

### 1. Install

```bash
pip install -r requirements-robot.txt
pip install -e .
```

For real hardware, uncomment/install `piper_sdk`, `pyserial`, `pyrealsense2`, and `pyorbbecsdk` in `requirements-robot.txt`. For optional handover `--release-mode la` or GPU IK (`--ik gpu`), see `requirements-optional.txt` and [`assets/README.md`](assets/README.md).

### 2. Offline Smoke Test (No GPU / Robot / Camera)

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest -v tests/test_offline.py
```

Offline single-step planning (uses the nominal stand-in geometry when `config/cell.json` is absent):

```bash
python3 -m ultra_lavira_piper.tools.pour_bimanual --plan --ik cpu --out logs/plan_test
python3 -m ultra_lavira_piper.tools.policy_pour --scene logs/scene/scene.json --out logs/policy_plan
```

### 3. Run on Dual AgileX PiPER

Copy the calibration template and populate your CAN interfaces, camera serials, hand-eye extrinsics, and gripper ports:

```bash
cp config/cell.example.json config/cell.json
```

```bash
# 1) Perceive rack, 3 tubes, and beaker from the head camera
python3 -m ultra_lavira_piper.tools.perceive_scene --cell config/cell.json --out logs/scene

# 2) Full real sequence (pour 1..3 + LA-assisted handover; requires DEEPSEEK_API_KEY + mediapipe)
export DEEPSEEK_API_KEY=<your-key>
python3 -u -m ultra_lavira_piper.tools.policy_pour --real --tag run01 --out logs/run01

# 3) Or run pour-only and standalone handover with offline manual confirm release
python3 -u -m ultra_lavira_piper.tools.policy_pour --real --tag run01 --last 3 --out logs/run01
python3 -u -m ultra_lavira_piper.tools.handover --real --cell config/cell.json --liquid-ml 30 --held-state logs/run01/held_state.json --release-mode confirm --out logs/handover
# When the recipient holds the beaker, trigger release via: touch /tmp/handover_release
```

## Safety Gate & Stopping

Every planned and re-planned segment is checked on CPU against joint margins, dual-arm capsule clearance, obstacle tubes, and `vlink6` body-sphere table clearance (`safety.py`); any refusal halts in place and requires operator confirmation before motion.

> **Important:** The dual-PiPER setup has **no physical e-stop button**. Keep a spare terminal open during every hardware run:
> - **Soft stop (hold in place):** `touch /tmp/piper_stop` (or `python3 -m ultra_lavira_piper.calib.estop`; clear with `--clear`).
> - **Hard stop (damped CAN descent):** `python3 -m ultra_lavira_piper.calib.estop --hard --cell config/cell.json`.

## License

Released under **CC BY-NC-SA 4.0** — see [LICENSE](LICENSE). Third-party components retain their respective upstream licenses; see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
