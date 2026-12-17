# Third-Party Licenses and Notices

This branch (`day02-piper-pour` / `ultra-lavira-piper`) of `ultra-lavira-code` is released under the **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)** — see [`LICENSE`](LICENSE).

No third-party Python packages, binaries, model checkpoints, or CAD mesh files are vendored here. The sole upstream-derived assets committed are `ultra_lavira_piper/assets/piper_pika/{piper_pika.urdf,curobo.yml}` alongside the required MIT license notice in [`ultra_lavira_piper/assets/piper_description/LICENSE`](ultra_lavira_piper/assets/piper_description/LICENSE). All other components below are installed externally by the user under their respective upstream licenses.

| Component | Role in `ultra-lavira-piper` | Upstream License | Notes |
|---|---|---|---|
| **AgileX `piper_ros`** (`piper_description`, commit `ac41fcbcdda598f01b51cf6175ed9a24d0dacadc`) | Upstream URDF lineage for `piper_pika.urdf`; optional 7 STL meshes fetched separately via [`assets/README.md`](assets/README.md) | **MIT** (`Copyright (c) 2024 RosenYin`) | Full MIT notice retained in `ultra_lavira_piper/assets/piper_description/LICENSE`. |
| **AgileX `piper_sdk`** (`piper_sdk`) | Optional SocketCAN interface for real AgileX PiPER arms (`real_env.py`, `calib/estop.py`) | **MIT** | Dynamically imported only during real-robot operation. |
| **AgileX Pika Gripper Protocol** | USB-serial gripper control & nominal drawing geometry (`real_env.py`, `robot_spec.py`) | Vendor documentation | Official docs: https://agilexsupport.yuque.com/staff-hso6mo/peoot3/ikpluvz30nxwcnkx (no doc export vendored). |
| **pyserial** (`pyserial`) | Optional USB-serial transport for Pika grippers (460800 8N1) | **BSD-3-Clause** | Imported lazily on real hardware only. |
| **Intel RealSense SDK** (`pyrealsense2`) | Optional RGB-D streaming for built-in wrist D405 cameras | **Apache License 2.0** | Imported lazily on real hardware only. |
| **Orbbec SDK** (`pyorbbecsdk`) | Optional RGB-D streaming for the head Orbbec Gemini 336L camera | **Apache License 2.0** | Imported lazily on real hardware only. |
| **Google MediaPipe** (`mediapipe<0.10.30`) | Optional face tracking & 3D hand landmark cues for handover `--release-mode la` (`handover_watch.py`) | **Apache License 2.0** | Uses legacy `mp.solutions`; not required for `--release-mode confirm` or pouring. |
| **PyTorch** (`torch`) | Optional GPU tensor runtime for batched IK & float64 FK verification (`gpu_ik.py`, `gpu_check.py`) | **BSD-3-Clause** | Optional; `--ik cpu` runs purely on NumPy/SciPy. |
| **NVIDIA cuRobo** (`nvidia-curobo`) | Optional batched GPU IK proposal backend (`gpu_ik.py`) | **Apache License 2.0** | Proposals are always re-verified by float64 FK and CPU safety checks. |
| **NumPy / SciPy / OpenCV / PyYAML** | Core kinematics, DLS IK, RGB-D vision, MP4 writing, YAML config parsing | **BSD-3-Clause / Apache-2.0 / MIT** | Standard external Python dependencies. |
