# Ultra-LaViRA · Interactive Bimanual Manipulation (Marvin Pro)

> Real-robot interactive bimanual manipulation built on the **LaViRA pipeline (`LA → VA → RA`) + Preemptible Code Policy + RSI (Recursive Self-Improvement)**.

**Branches:** [`main`](https://github.com/Darkness-hy/ultra-lavira-code/tree/main) · [`day01-franka-pnp`](https://github.com/Darkness-hy/ultra-lavira-code/tree/day01-franka-pnp) (Franka Panda tabletop) · [`day02-piper-pour`](https://github.com/Darkness-hy/ultra-lavira-code/tree/day02-piper-pour) (AgileX PiPER bimanual pouring) · [`day03-marvin-bimanual`](https://github.com/Darkness-hy/ultra-lavira-code/tree/day03-marvin-bimanual) (Tianji Marvin Pro interactive bimanual)

<p align="center">
  <img src="assets/demo.gif" alt="Ultra-LaViRA Marvin Pro Interactive Bimanual Demo" height="480">
</p>

This branch releases the standalone **Tianji Marvin Pro** interactive dual-arm manipulation stack for **Ultra-LaViRA** — featuring closed-loop multimodal VLM planning, CPU-first RGB-D Set-of-Mark perception, live target retargeting, mid-execution voice/text steering, cooperative human-hand safety pause, and compliant 7-DoF vertical DLS execution with zero learned policy weights.

## Technical Route (`LaViRA Pipeline + Preemptible Code Policy + RSI`)

```text
Live Voice / Text / Web HUD (server.py, static/index.html, optional asr_engine.py)
   └──► Language Action (LA)  : Provider-agnostic VLM planning, mid-execution steering,
                                structural output gate & DAG task ledger         (vlm/)
          └──► Vision Action (VA) : CPU RGB-D SoM proposals, 3D object geometry,
                                    live target tracking & hand-intrusion watch  (perception/)
                 └──► Robot Action (RA) : Preemptible bimanual Code Policy —
                                          7-DoF vertical DLS, compliant contact,
                                          cross-arm relay & bounded recovery     (runtime/, planning/, hw/)
```

Key capabilities built into the general-purpose Code Policy:
- **Preemptible execution & mid-execution steering**: Users can refine or redirect an active multi-step task mid-flight via text or voice (`PreemptToken`), merging preferences cleanly or canceling on explicit stop/replace commands.
- **Dynamic target retargeting & human-hand safety**: Continuous RGB-D tracking updates object coordinates during approach and automatically pauses/resumes motion when a human hand enters the workspace.
- **Geometry-driven 7-DoF manipulation**: Scale-invariant 3D cross-section grasp slicing, hollow-vessel cavity/rim orientation checks, slender-object ray-table estimation, continuous vertical DLS lowering with torque-bias rebasing, and automatic left↔right cross-arm relay.

## Hardware Setup

- **Arms & Grippers:** Dual 7-DoF **Tianji Marvin Pro** (`M6-CCS-696 V4.0`, external `TJ_FX_ROBOT_CONTRL_SDK`) with **Omni-Gripper DM** (MIT-mode CANFD passthrough).
- **Cameras:** 1× overhead **Intel RealSense D435** (head RGB-D) + 2× wrist **Intel RealSense D405GA** (left/right wrist RGB-D) via a process-isolated ROS 2 Humble bridge.
- **Compute:** CPU-only kinematics, perception, and 7-DoF DLS IK (`--ik cpu`) run purely on NumPy/SciPy; optional CUDA GPU + `nvidia-curobo` (`--ik curobo`, `load_meshes=False`) accelerates collision-aware IK, and optional `faster-whisper` (`--asr`) provides local offline speech-to-text.

## Repository Map

- `ultra_lavira_marvin/vlm/` — **LA** OpenAI-compatible multimodal client (`client.py`), scene state contract (`contract.py`), structural action gate (`gate.py`), DAG task ledger (`ledger.py`), and unified VLM planner (`unified_vlm.py`).
- `ultra_lavira_marvin/perception/` — **VA** pure-NumPy 3D voxel geometry (`voxel_geom.py`), scale-invariant object/cavity/slender geometry (`object_geometry.py`), persistent identity & relations (`scene_identity.py`), and CPU RGB-D SoM tracker + hand-intrusion detector (`som_tracker.py`).
- `ultra_lavira_marvin/runtime/` — **RA** cooperative preemption (`preempt.py`), bounded recovery policy (`recovery_policy.py`), generic bimanual manipulation skills (`skills_manip.py`), offline shadow simulator (`shadow_env.py`), and closed-loop session executor (`executor.py`).
- `ultra_lavira_marvin/planning/` — Optional GPU `cuRobo` IK with CPU DLS fallback (`curobo_ik.py`), trajectory smoothing (`smooth.py`), dynamic obstacle world (`collision_world.py`), affordance force profiles (`force_profile.py`), tracking feedback (`motion_feedback.py`), descent review (`descent_review.py`), and compliant 7-DoF vertical DLS (`vertical_dls.py`).
- `ultra_lavira_marvin/hw/` — Marvin Pro specs (`robot_spec.py`), 7-DoF kinematics (`kin_marvin.py`), safety layer (`safety.py`), planning priority (`plan_priority.py`), lazy Tianji SDK wrapper (`sdk_arm.py`), MIT CANFD gripper driver (`gripper_io.py`, `gripper.py`), isolated ROS 2 camera bridge (`ros2_cam_bridge.py`, `camera.py`), load watchdog (`load_watch.py`), and unified robot env (`real_env.py`).
- `ultra_lavira_marvin/ui/` — Single-port HTTP/MJPEG/WebSocket HUD server (`server.py`), minimal self-contained English Web HUD (`static/index.html`), and optional local Whisper ASR (`asr_engine.py`).
- `ultra_lavira_marvin/assets/` — Kinematics-only `marvin_{left,right}.urdf` and pre-fitted collision-sphere `marvin_{left,right}_curobo.yml` (zero STLs required).
- `config/`, `scripts/`, `assets/`, `tests/` — Sanitized cell & D435 templates, launcher script (`scripts/run_marvin.sh`), optional CAD STL guide (`assets/README.md`), and offline test suite (`tests/test_offline.py`).

## Quickstart

### 1. Install

```bash
pip install -r requirements-robot.txt
pip install -e .
```

Optional extras (see `requirements-optional.txt` and `pyproject.toml`):
- GPU collision-aware IK (`--ik curobo`): `pip install -e ".[gpu]"` plus `nvidia-curobo` per NVIDIA's upstream instructions (no STL files required; see [`assets/README.md`](assets/README.md)).
- Local offline ASR (`--asr`): `pip install -e ".[voice]"`.
- Test runner: `pip install -e ".[dev]"`.

### 2. Offline Smoke Test (No GPU / Robot / Camera / Network)

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 -m unittest -v tests/test_offline.py
```

### 3. Shadow Dry-Run with Interactive Web HUD (Zero Hardware)

```bash
bash scripts/run_marvin.sh --shadow --port 8767
# or via installed console entrypoint:
ultra-lavira-marvin --shadow --port 8767
```

Open `http://127.0.0.1:8767` in a browser (use an SSH local port forward `ssh -N -L 8767:127.0.0.1:8767 <user>@<host>` for remote hosts). Shadow mode simulates both 7-DoF Marvin arms and a synthetic RGB-D tabletop scene using the offline stub planner by default.

### 4. Connect an OpenAI-Compatible Multimodal VLM

Any OpenAI-compatible multimodal chat-completions endpoint works via environment variables (no vendor lock-in):

```bash
export LAVIRA_LLM_URL="https://api.openai.com/v1"
export LAVIRA_LLM_API_KEY="<your-api-key>"
export LAVIRA_LLM_MODEL="gpt-4o"
# Optional: point to a local .env file instead of exporting in the shell
# export LAVIRA_LLM_ENV_FILE="$HOME/.config/ultra-lavira/llm.env"

bash scripts/run_marvin.sh --shadow --vlm --port 8767
```

### 5. Run on Real Tianji Marvin Pro

1. Copy the example config templates and fill in your robot IP, external SDK directory, camera serial number, and measured hand-eye extrinsics:

```bash
cp config/marvin_cell.example.json config/marvin_cell.json
cp config/orin_rgbd_d435.example.yaml config/orin_rgbd_d435.yaml
```

2. Install Tianji's external `TJ_FX_ROBOT_CONTRL_SDK` (Apache-2.0) and point `MARVIN_SDK_DIR` (or `marvin.sdk_dir` in `config/marvin_cell.json`) to it. Ensure the ROS 2 Humble D435 / D405GA camera streams are publishing.
3. Verify the physical workspace is clear and launch `--real` from an interactive terminal (explicit `'yes'` confirmation is enforced before enabling hardware):

```bash
export MARVIN_SDK_DIR="/path/to/TJ_FX_ROBOT_CONTRL_SDK"
bash scripts/run_marvin.sh --real --cell config/marvin_cell.json --ik cpu --port 8767
# Optional GPU IK + local Whisper ASR:
bash scripts/run_marvin.sh --real --cell config/marvin_cell.json --ik curobo --asr --port 8767
```

## Safety Gate & Safe Stopping

Every trajectory step is gated by `SafetyLayer` (7-DoF joint margins, J6/J7 diamond coupling, table plane, workspace bounds, and dual-arm clearance), while live RGB-D monitoring automatically pauses motion on human-hand intrusion and resumes once the workspace clears.

- **Immediate soft stop (hold in place):** Click **STOP** in the Web HUD, call `POST /api/stop`, or run `touch /tmp/marvin_stop` in a terminal.
- **Resume / Home safely:** Confirm the workspace is clear, remove `/tmp/marvin_stop` if set, then click **RESUME** or **HOME** in the Web HUD (or `POST /api/resume` / `POST /api/home`).
- **Low-speed bring-up:** `config/marvin_cell.example.json` ships with conservative defaults (`vel_ratio: 10`, `acc_ratio: 10`, `time_scale: 4.5`); verify your hand-eye extrinsics at low speed before raising limits.

## License

Released under **CC BY-NC-SA 4.0** — see [LICENSE](LICENSE). Third-party components retain their respective upstream licenses; see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
