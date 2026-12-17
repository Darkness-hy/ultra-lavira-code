"""Software stop for the real dual-Piper cell. There is NO physical e-stop button: keep this command typed in a spare
terminal (robot PC, <repo-root>) during every hardware test.

  soft (default): create STOP_FILE (env PIPER_STOP_FILE, default /tmp/piper_stop). Every running PiperRealEnv and every
                  calib move (capture.move_slow, hw_arm) freezes at its last safe target and keeps HOLDING (motors on).
  --hard        : soft + MotionCtrl_1(0x01) on both CAN ports (cell "can" or --can can0,can1). Piper e-stop = damped
                  descent: the joints go limp slowly and an extended arm SAGS / settles on the table. Use only when a
                  hold is not safe (e.g. the arm is pushing into something). Works while another process owns the arm
                  (socketcan allows several users of one port).
  --clear       : remove STOP_FILE. Nothing moves: the owning process must call env.resume() (hw_arm re-reads q).
  --release     : (typed "yes") MotionCtrl_1(0x02) on the CAN ports: clears a hard e-stop when the process that owned
                  the arm is gone (no power cycle). Sends no joint target; the next control process re-enables and
                  commands the MEASURED q (hw_arm hold). The stop file is left as it is.
usage: python -m ultra_lavira_piper.calib.estop [--hard] [--cell config/cell.json] [--can can0,can1]
       python -m ultra_lavira_piper.calib.estop --clear
       python -m ultra_lavira_piper.calib.estop --release [--cell ...]
"""
import argparse
import json
import os
import time

from ultra_lavira_piper.real_env import STOP_FILE, stop_requested


def hard_estop(ports, repeat=3, code=0x01):
    """send MotionCtrl_1(code, 0, 0) on every CAN port (0x01 e-stop, 0x02 release); {port: 'sent' | error str}"""
    from piper_sdk import C_PiperInterface_V2   # lazy: robot PC only
    res = {}
    for p in ports:
        try:
            pi = C_PiperInterface_V2(p)
            pi.ConnectPort()
            for _ in range(repeat):         # a single CAN frame can be lost on a busy bus
                pi.MotionCtrl_1(code, 0, 0)
                time.sleep(0.02)
            res[p] = "sent MotionCtrl_1(0x%02x,0,0) x%d" % (code, repeat)
        except Exception as e:              # keep going: the other arm must still be stopped
            res[p] = f"FAILED {type(e).__name__}: {e}"
    return res


def can_ports(a):
    if a.can:
        return [p for p in a.can.split(",") if p]
    try:
        return list(dict.fromkeys(json.load(open(a.cell))["can"][arm] for arm in ("left", "right")))
    except Exception as e:
        print(f"[estop] could not read CAN ports from {a.cell} ({e}); using can0, can1")
        return ["can0", "can1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard", action="store_true", help="also SDK e-stop both arms (damped descent, arm may sag)")
    ap.add_argument("--clear", action="store_true", help="remove the stop file")
    ap.add_argument("--release", action="store_true", help="clear a hard e-stop (MotionCtrl_1 0x02) on the CAN ports")
    ap.add_argument("--cell", default="config/cell.json")
    ap.add_argument("--can", default=None, help="comma list of CAN ports (default: cell['can'] left,right)")
    a = ap.parse_args()
    if a.release:
        if a.hard or a.clear:
            ap.error("--release takes no --hard / --clear")
        from ultra_lavira_piper.calib.capture import confirm
        ports = can_ports(a)
        if not confirm(f"RELEASE hard e-stop on {ports} (MotionCtrl_1 0x02, no joint target sent). The arm stays "
                       f"where it sagged; restart it with hw_arm hold (commands the measured q)."):
            return
        for p, r in hard_estop(ports, code=0x02).items():
            print(f"[estop]   {p}: {r}")
        print(f"[estop] released; stop file {'present' if stop_requested() else 'absent'}")
        return
    if a.clear:
        if a.hard:
            ap.error("--clear and --hard together make no sense")
        if stop_requested():
            os.remove(STOP_FILE)
            print(f"[estop] removed {STOP_FILE}. Nothing moves by itself: the owning process must resume "
                  f"(env.resume() / rerun hw_arm). A hard-stopped arm also needs resume (MotionCtrl_1 0x02).")
        else:
            print(f"[estop] {STOP_FILE} was not present; nothing done")
        return
    with open(STOP_FILE, "w") as f:         # soft stop first: it is instant and never drops an arm
        f.write(f"{time.strftime('%F %T')} pid {os.getpid()} {'hard' if a.hard else 'soft'}\n")
    print(f"[estop] SOFT STOP: created {STOP_FILE} -> running envs / calib moves freeze and hold (motors stay on)")
    if not a.hard:
        print("[estop] clear with: python -m ultra_lavira_piper.calib.estop --clear")
        return
    ports = can_ports(a)
    print(f"[estop] HARD STOP on {ports}: WARNING Piper e-stop = damped descent, extended arms sag onto the table")
    for p, r in hard_estop(ports).items():
        print(f"[estop]   {p}: {r}")
    print("[estop] soft stop file left in place; after checking the cell: estop --clear, then resume in the owning "
          "process (hw_arm hold --test-hard-estop shows the resume path)")


if __name__ == "__main__":
    main()
