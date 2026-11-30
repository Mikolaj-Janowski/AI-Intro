"""Run Exercise 1 against the live V-REP scene ``car_and_building.ttt``.

Prerequisites
-------------
1. Open ``car_and_building.ttt`` in V-REP / CoppeliaSim.
2. Start the simulation (remote API listens on port 19999).
3. From this folder: ``python exercise1_stop.py``
"""

from __future__ import annotations

import time

import vrep
from fuzzy_stop import StopController
from vrep_common import connect, make_tank, read_distances, stream_proximity


def main() -> None:
    client_id = connect()
    tank = make_tank(client_id)

    err, handle = vrep.simxGetObjectHandle(
        client_id, "Proximity_sensor", vrep.simx_opmode_blocking
    )
    if err != 0:
        raise RuntimeError(f"Failed to get Proximity_sensor handle (err={err})")
    handles = [handle]
    stream_proximity(client_id, handles)

    controller = StopController()
    print("Exercise 1: fuzzy stop-before-wall. Ctrl+C to abort.")

    try:
        while True:
            readings = read_distances(client_id, ["front"], handles, max_range=10.0)
            distance = readings["front"]
            current_speed = abs((tank.leftvelocity + tank.rightvelocity) / 2.0)
            target = controller.compute(distance, current_speed)

            if target <= 0.05:
                tank.stop()
                print(f"STOPPED  distance={distance:.3f} m  speed={current_speed:.2f}")
                break

            tank.forward(target)
            print(
                f"distance={distance:5.3f} m | velocity={current_speed:4.2f} "
                f"| target={target:4.2f}"
            )
            time.sleep(0.05)
    except KeyboardInterrupt:
        tank.stop()
        print("Interrupted – tank stopped.")


if __name__ == "__main__":
    main()
