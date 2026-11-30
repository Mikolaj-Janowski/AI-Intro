"""Run prefer=left against the live scene and log phase/sensor transitions."""
from __future__ import annotations

import time
import sys

import vrep
from fuzzy_park import SENSOR_NAMES, ParkingController
from vrep_common import connect, get_handles, make_tank, read_distances, stream_proximity


def main() -> None:
    cid = connect()
    print("start", vrep.simxStartSimulation(cid, vrep.simx_opmode_blocking), flush=True)
    tank = make_tank(cid)
    handles = get_handles(cid, SENSOR_NAMES, prefix="Proximity_sensor_")
    stream_proximity(cid, handles)

    ctrl = ParkingController(prefer_side="left")
    prev = None
    t0 = time.time()
    for step in range(2500):
        r = read_distances(cid, SENSOR_NAMES, handles, max_range=5.0)
        cmd = ctrl.compute(r)
        if cmd.phase != prev or step % 20 == 0:
            print(
                f"step={step:4d} t={time.time()-t0:5.1f}s ph={cmd.phase:8s} "
                f"L={cmd.left:5.1f} R={cmd.right:5.1f} "
                f"WN={r['WN']:.2f} WS={r['WS']:.2f} EN={r['EN']:.2f} ES={r['ES']:.2f} "
                f"NE={r['NE']:.2f} NW={r['NW']:.2f} "
                f"base={ctrl._side_baseline} blocked={ctrl._side_was_blocked} gap={ctrl._gap_ticks}",
                flush=True,
            )
            prev = cmd.phase
        if cmd.phase in ("done", "missed"):
            print("RESULT", cmd.phase, flush=True)
            tank.stop()
            break
        tank.go()
        tank.leftvelocity = cmd.left
        tank.rightvelocity = cmd.right
        tank.setVelocity()
        time.sleep(0.05)
    else:
        tank.stop()
        print("RESULT timeout", ctrl.phase, flush=True)

    vrep.simxFinish(cid)


if __name__ == "__main__":
    main()
