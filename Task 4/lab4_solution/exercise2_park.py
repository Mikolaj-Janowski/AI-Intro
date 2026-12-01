"""Run Exercise 2 against the live V-REP scene ``parking_tank.ttt``.

Prerequisites
-------------
1. Open ``Lab4/parking_tank.ttt`` in V-REP / CoppeliaSim.
2. Start the simulation (remote API listens on port 19999).
3. From this folder::

       python exercise2_park.py              # prefer right (default)
       python exercise2_park.py --side left
       python exercise2_park.py --side right
"""

from __future__ import annotations

import argparse
import time

from fuzzy_park import SENSOR_NAMES, ParkingController
from vrep_common import connect, get_handles, make_tank, read_distances, stream_proximity


def main() -> None:
    import vrep

    parser = argparse.ArgumentParser(description="Exercise 2 – fuzzy parking")
    parser.add_argument(
        "--side",
        choices=("left", "right"),
        default="right",
        help="Which side to prefer when hunting for a bay (default: right)",
    )
    args = parser.parse_args()

    client_id = connect()
    vrep.simxStartSimulation(client_id, vrep.simx_opmode_blocking)
    tank = make_tank(client_id)
    handles = get_handles(client_id, SENSOR_NAMES, prefix="Proximity_sensor_")
    stream_proximity(client_id, handles)

    controller = ParkingController(prefer_side=args.side, live=True)
    print(f"Exercise 2: fuzzy parking (prefer={args.side}). Ctrl+C to abort.")

    try:
        while True:
            readings = read_distances(client_id, SENSOR_NAMES, handles, max_range=5.0)
            cmd = controller.compute(readings)

            if cmd.phase in ("done", "missed"):
                tank.stop()
                summary = " ".join(f"{k}={readings[k]:.2f}" for k in SENSOR_NAMES)
                if cmd.phase == "done":
                    print("PARKED")
                else:
                    print("MISSED – stopped without a clear slot reading")
                print(summary)
                break

            tank.go()
            tank.leftvelocity = cmd.left
            tank.rightvelocity = cmd.right
            tank.setVelocity()

            summary = " ".join(f"{k}={readings[k]:.2f}" for k in ("NE", "NW", "EN", "WN"))
            print(
                f"[{cmd.phase:8s}] L={cmd.left:5.2f} R={cmd.right:5.2f} | {summary}"
            )
            time.sleep(0.05)
    except KeyboardInterrupt:
        tank.stop()
        print("Interrupted – tank stopped.")


if __name__ == "__main__":
    main()
