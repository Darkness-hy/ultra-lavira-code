# Assets & Optional Vendor CAD Meshes

To keep this branch lightweight and free of large binary blobs, vendor CAD STL meshes are **not** committed to git.

## Included in This Repository

- `assets/demo.gif` — Demo highlight clip embedded in `README.md`.
- `ultra_lavira_marvin/assets/marvin_left.urdf` & `marvin_right.urdf` — Kinematics-only single-arm Z-up URDF models for Tianji Marvin Pro (M6-CCS-696 V4.0), rooted at `arm_mount_link` through `joint1`–`joint7`, `tcp_link`, and `vlink6`, with all `<visual>` / `<collision>` `<mesh>` references stripped.
- `ultra_lavira_marvin/assets/marvin_left_curobo.yml` & `marvin_right_curobo.yml` — Pre-fitted collision-sphere and cspace configs (`mesh_link_names: []`, relative `urdf_path`, `asset_root_path: "."`) so both CPU kinematics and GPU `cuRobo` (`load_meshes=False`) work out of the box with zero STL files (~76 KB total).

## Optional: Placing Tianji Marvin Pro CAD STLs (Only If Regenerating Spheres)

Neither CPU 7-DoF DLS IK (`--ik cpu`) nor GPU `cuRobo` IK (`--ik curobo`, `load_meshes=False`) requires STL meshes at runtime.

If you want to re-fit link collision spheres or inspect 3D CAD geometry externally, obtain the official Marvin Pro + Omni-Gripper DM STL meshes from your Tianji robot SDK distribution and place them under the git-ignored directory `ultra_lavira_marvin/assets/meshes/`:

- Left arm links: `Link1_L.STL` through `Link7_L.STL`
- Right arm links: `Link1_R.STL` through `Link7_R.STL`
- Omni-Gripper DM + wrist D405GA camera housing: `Link8_L.STL`, `Arm_L9_Link.STL`, `Arm_L10_Link.STL`, `Arm_L11_Link.STL`, `Link_Left_wrist.STL`

> **Note on symmetric gripper spheres:** The pre-fitted `vlink6` collision spheres in both `marvin_left_curobo.yml` and `marvin_right_curobo.yml` are derived symmetrically from the clean left-side gripper geometry and shared identically across both arms to avoid upstream CAD export anomalies on right-side finger sub-assemblies.
