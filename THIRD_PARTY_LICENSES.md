# Third-Party Licenses and Notices

This branch (`day03-marvin-bimanual` / `ultra-lavira-marvin`) of `ultra-lavira-code` is released under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)** — see [`LICENSE`](LICENSE).

No third-party Python packages, compiled binaries (`.so` / `.dll`), model checkpoints, or CAD STL mesh files are vendored in this repository. The kinematics-only URDF files (`ultra_lavira_marvin/assets/marvin_{left,right}.urdf`) and collision-sphere configs (`marvin_{left,right}_curobo.yml`) contain pure kinematic link/joint definitions and geometric spheres without vendor meshes. Browser voice output uses the standard browser Web Speech API with no copyleft speech or text-conversion dependencies. All third-party software components below are installed externally by the user under their respective upstream licenses.

| Component | Role in `ultra-lavira-marvin` | Upstream License | Notes |
|---|---|---|---|
| **Tianji Marvin Robot Control SDK** (`TJ_FX_ROBOT_CONTRL_SDK` / `fx_robot`) | Optional external real-robot controller SDK loaded dynamically via `MARVIN_SDK_DIR` / `sdk_dir` (`hw/sdk_arm.py`) | **Apache License 2.0** | Installed externally by the user; zero shared libraries vendored. |
| **Omni-Gripper DM CANFD Protocol** | MIT-mode CANFD motor passthrough protocol over the arm controller (`hw/gripper_io.py`, `hw/gripper.py`) | Vendor protocol specification | Implemented in pure Python + NumPy; offline `--shadow` mode requires no hardware. |
| **ROS 2 Humble** (`rclpy`, `sensor_msgs`, `rmw_fastrtps_cpp`) | Optional process-isolated RGB-D camera bridge (`hw/ros2_cam_bridge.py`) for head & wrist streams | **Apache License 2.0** | Optional; only spawned when connecting to live RealSense ROS 2 topics. |
| **Intel RealSense ROS / SDK** (`realsense2_camera`) | Optional head D435 and wrist D405GA RGB-D camera streams configured via `config/orin_rgbd_d435.example.yaml` | **Apache License 2.0** | Runs externally on the camera host / Orin. |
| **NVIDIA cuRobo v2** (`nvidia-curobo`) | Optional GPU collision-aware IK / motion planning backend (`planning/curobo_ik.py`) | **Apache License 2.0** | Loaded lazily with `load_meshes=False`; CPU 7-DoF DLS IK fallback works without CUDA/cuRobo. |
| **PyTorch** (`torch`) | Optional GPU tensor runtime for cuRobo IK (`--ik curobo`) | **BSD-3-Clause** | Optional; `--ik cpu` runs purely on NumPy/SciPy. |
| **faster-whisper / CTranslate2** (`faster-whisper`) | Optional local offline speech-to-text engine (`ui/asr_engine.py`, `--asr`) | **MIT** | Opt-in `[voice]` extra; Web HUD text input and browser speech input work without it. |
| **Silero VAD & ONNX Runtime** (`onnxruntime`) | Optional local voice activity detection for `--asr` (`ui/asr_engine.py`) | **MIT** | Opt-in `[voice]` extra. |
| **NumPy / SciPy / OpenCV / PyYAML / websockets / httpx** | Core 7-DoF kinematics, DLS IK, RGB-D perception, YAML parsing, WebSocket/HTTP HUD server, and OpenAI-compatible VLM client | **BSD-3-Clause / Apache-2.0 / MIT** | Standard external Python dependencies. |
