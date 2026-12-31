# Ultra-LaViRA · Tabletop Manipulation

> Real-robot manipulation built on the **LaViRA pipeline (`LA → VA → RA`) + Code Policy + RSI (Recursive Self-Improvement)**.

**Branches:** [`main`](https://github.com/Darkness-hy/ultra-lavira-code/tree/main) · [`day01-franka-pnp`](https://github.com/Darkness-hy/ultra-lavira-code/tree/day01-franka-pnp) (Franka Panda tabletop) · [`day02-piper-pour`](https://github.com/Darkness-hy/ultra-lavira-code/tree/day02-piper-pour) (AgileX PiPER bimanual pouring) · [`day03-marvin-bimanual`](https://github.com/Darkness-hy/ultra-lavira-code/tree/day03-marvin-bimanual) (Tianji Marvin Pro interactive bimanual)

<div align="center">
<table>
  <tr>
    <td align="center" valign="bottom">
      <a href="https://github.com/Darkness-hy/ultra-lavira-code/tree/day01-franka-pnp">
        <img src="assets/demo.gif" alt="Ultra-LaViRA Franka Panda Tabletop Demo" height="350">
      </a><br>
      <sub><b>Franka Panda · Tabletop Manipulation</b> (<a href="https://github.com/Darkness-hy/ultra-lavira-code/tree/day01-franka-pnp"><code>day01-franka-pnp</code></a>)</sub>
    </td>
    <td align="center" valign="bottom">
      <a href="https://github.com/Darkness-hy/ultra-lavira-code/tree/day02-piper-pour">
        <img src="https://raw.githubusercontent.com/Darkness-hy/ultra-lavira-code/day02-piper-pour/assets/demo.gif" alt="Ultra-LaViRA AgileX PiPER Bimanual Pouring Demo" height="350">
      </a><br>
      <sub><b>AgileX PiPER · Bimanual Pouring &amp; Handover</b> (<a href="https://github.com/Darkness-hy/ultra-lavira-code/tree/day02-piper-pour"><code>day02-piper-pour</code></a>)</sub>
    </td>
    <td align="center" valign="bottom">
      <a href="https://github.com/Darkness-hy/ultra-lavira-code/tree/day03-marvin-bimanual">
        <img src="https://raw.githubusercontent.com/Darkness-hy/ultra-lavira-code/day03-marvin-bimanual/assets/demo.gif" alt="Ultra-LaViRA Tianji Marvin Pro Interactive Bimanual Demo" height="350">
      </a><br>
      <sub><b>Tianji Marvin Pro · Interactive Bimanual</b> (<a href="https://github.com/Darkness-hy/ultra-lavira-code/tree/day03-marvin-bimanual"><code>day03-marvin-bimanual</code></a>)</sub>
    </td>
  </tr>
</table>
</div>

This repository releases the standalone **Franka Panda** tabletop manipulation stack for **Ultra-LaViRA**, featuring zero-training **Code Policy** execution ready to pair directly with real-time agents.

## Technical Route (`LaViRA Pipeline + Code Policy + RSI`)

```text
Instruction / Agent Control (auto | text | som)
   └──► Language Action (LA)  : Task planning & interactive target selection   (agent.py, som.py)
          └──► Vision Action (VA) : Visual grounding from tabletop RGB-D     (detector.py, core/geom.py)
                 └──► Robot Action (RA) : Self-improved Code Policy (RSI)    (grasp_geom.py, core/ra.py, smooth.py)
```

## Repository Map

- `ultra_lavira/agent.py`, `som.py` — **LA** task loop (`auto`, open-vocab `text`, interactive `som`).
- `ultra_lavira/detector.py`, `core/geom.py` — **VA** local RGB-D perception and scene representation.
- `ultra_lavira/grasp_geom.py`, `core/ra.py`, `smooth.py` — **RA** Code Policy skill library and execution.
- `ultra_lavira/franka/`, `core/safety.py` — Franka Panda kinematics, hardware drivers, and safety guards.
- `ultra_lavira/services/`, `web_ui.py`, `static/index.html` — Local GPU service and optional Web UI.
- `config/`, `data/`, `scripts/`, `tests/` — Configuration templates, launchers, and offline tests.

## Quickstart

### 1. Install

```bash
pip install -r requirements-robot.txt
pip install -e .
```

For real hardware, also install `pyrealsense2`, `franky-control`, `ffmpeg` (for `--video`), and the GPU server dependencies in `requirements-gpu-server.txt`.

### 2. Offline Smoke Test (No GPU / Robot / Camera)

```bash
python3 -m unittest -v tests/test_offline.py
```

### 3. Run on Franka Panda

Copy the example config templates and fill in your robot IP, camera serials, and extrinsics:

```bash
cp config/franka_cell.example.json config/franka_cell.json
cp config/T_base_cam.example.txt config/T_base_cam.txt
cp config/wrist_handeye.example.json config/wrist_handeye.json
```

Start the local GPU service, verify with `--shadow`, then launch on a **PREEMPT_RT** host (`performance` CPU governor, Desk FCI active, physical **User Stop** at hand):

```bash
# 1) Start local GPU service
bash scripts/curobo_server.sh start

# 2) Shadow dry-run (zero robot motion)
bash scripts/run_tabletop.sh --shadow --no-robot --cell config/franka_cell.json --mode auto --max-picks 3

# 3) Real Franka: autonomous clearing / continuous watch / text / interactive SoM
bash scripts/run_tabletop.sh --real --cell config/franka_cell.json --mode auto --continuous --place 0.44,-0.45 --place-z 0.25 --video
bash scripts/run_tabletop.sh --real --cell config/franka_cell.json --mode text --target "orange cup"
bash scripts/run_tabletop.sh --real --cell config/franka_cell.json --mode som --web --web-port 8780

# 4) Optional Web UI
python3 -u -m ultra_lavira.web_ui --host 0.0.0.0 --port 18880
```

**Stopping safely**: `touch /tmp/ultra_lavira_stop` finishes the current pick and returns to `Q_READY`; `touch /tmp/franka_stop` (or Web UI **STOP** / physical **User Stop**) triggers immediate E-STOP.

## License

Released under **CC BY-NC-SA 4.0** — see [LICENSE](LICENSE). Third-party components retain their respective upstream licenses; see [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
