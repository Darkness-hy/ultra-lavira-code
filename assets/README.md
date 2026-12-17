# Assets & Optional Upstream Meshes

To keep this branch lightweight, large upstream CAD meshes and documentation exports are **not** committed to git.

## Included in This Repository

- `assets/demo.gif` — Demo highlight clip embedded in `README.md`.
- `ultra_lavira_piper/assets/piper_pika/curobo.yml` — PiPER + Pika collision-sphere and kinematics config (required at runtime by `safety.py` for CPU `vlink6` table-clearance checks).
- `ultra_lavira_piper/assets/piper_pika/piper_pika.urdf` — Combined PiPER + Pika virtual-flange URDF (derived from AgileX `piper_description.urdf`, referencing relative `meshes/*.STL`).
- `ultra_lavira_piper/assets/piper_description/{LICENSE,SOURCE.txt}` — Upstream MIT license notice and source commit pin.

## Optional: Fetch the 7 PiPER STL Meshes (for GPU `cuRobo` IK only)

CPU kinematics (`kin_piper.py`), CPU safety checks (`safety.py`), and `--ik cpu` do **not** require STL meshes.

If you enable batched GPU IK (`--ik gpu` via `ultra_lavira_piper/tools/gpu_ik.py`), fetch the 7 MIT-licensed STL files (`base_link.STL`, `link1.STL`–`link6.STL`, ~7.9 MB total) from [`agilexrobotics/piper_ros`](https://github.com/agilexrobotics/piper_ros) pinned at commit `ac41fcbcdda598f01b51cf6175ed9a24d0dacadc` into `ultra_lavira_piper/assets/piper_pika/meshes/`:

```bash
git clone --filter=blob:none --no-checkout https://github.com/agilexrobotics/piper_ros /tmp/piper_ros
git -C /tmp/piper_ros sparse-checkout set --no-cone \
  /src/piper_description/meshes/base_link.STL '/src/piper_description/meshes/link[1-6].STL'
git -C /tmp/piper_ros checkout ac41fcbcdda598f01b51cf6175ed9a24d0dacadc
mkdir -p ultra_lavira_piper/assets/piper_pika/meshes
cp /tmp/piper_ros/src/piper_description/meshes/*.STL ultra_lavira_piper/assets/piper_pika/meshes/
rm -rf /tmp/piper_ros
```

## Hardware Reference Documentation

- **AgileX Pika Gripper** (serial protocol & nominal geometry): https://agilexsupport.yuque.com/staff-hso6mo/peoot3/ikpluvz30nxwcnkx
