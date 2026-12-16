# Third-Party Licenses and Notices

This repository (`ultra-lavira-code` / `ultra_lavira`) is released under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)** — see [`LICENSE`](LICENSE).

None of the third-party libraries or model checkpoints below are vendored in this repository; users install them externally according to their own upstream licenses.

| Component | Role in Ultra-LaViRA | Upstream License | Notes |
|---|---|---|---|
| **NVIDIA cuRobo** (`nvidia-curobo` + Franka URDF assets) | GPU single & batched inverse kinematics with self-collision and table-collision checking (`ultra_lavira/services/curobo_server.py`) | Apache License 2.0 (code & Franka asset license) | Installed externally in the Python 3.10 GPU server environment. |
| **Meta SAM 2.1** (`sam2`, `sam2.1_hiera_small.pt`) | Vision Action (VA) instance segmentation mask refinement over detected tabletop proposals | Apache License 2.0 | Checkpoint downloaded separately by the user. |
| **Intel RealSense SDK** (`pyrealsense2`) | RGB-D streaming and depth-to-color alignment for Head D435i and Wrist D405 cameras | Apache License 2.0 | Installed externally in the robot runtime environment. |
| **franky-control** (`franky-control==1.1.3`, bundling `libfranka`) | Real-time Franka Panda FCI motion control and Franka Hand gripper control | LGPL-3.0-or-later (`franky-control`) / Apache-2.0 (`libfranka`) | Dynamically imported at runtime only when controlling or reading a real Franka Panda arm. |
| **Ultralytics YOLOE** (`ultralytics`, optional: `yoloe-11s-seg-pf.pt`, `yoloe-11s-seg.pt`) | Optional local GPU prompt-free & open-vocabulary tabletop detection/segmentation for VA | **AGPL-3.0** (commercial license available from Ultralytics) | Optional external pip dependency in the GPU server environment. `curobo_server.py` also runs with `--no-yolo` using depth-foreground proposals without installing `ultralytics`. |
| **PyTorch** (`torch`) | GPU tensor runtime for cuRobo, SAM 2.1, and optional YOLOE | BSD-3-Clause | Installed externally in the GPU server environment. |
| **NumPy / SciPy / OpenCV / Pillow / PyYAML** | Core numerical math, spline/arc-length resampling, 3D geometry, SoM rendering, config parsing | BSD-3-Clause / Apache-2.0 / HPND / MIT | Standard external Python dependencies. |
| **FFmpeg** (`ffmpeg` CLI, optional) | External subprocess encoder for 30 FPS H.264 dual-camera MP4 recording (`ultra_lavira/video_rec.py`) | LGPL-2.1+ / GPL-2.0+ (depending on system build, e.g., `libx264`) | Invoked only as a separate CLI subprocess when `--video` recording is enabled. |
