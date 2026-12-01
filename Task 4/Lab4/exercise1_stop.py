"""Run Exercise 1 against the live V-REP scene ``car_and_building.ttt``.

Expected behaviour
------------------
The tank must **drive toward the building**, then **slow down and stop** a short
distance before the wall. Standing still the whole time means the wrong scene is
open, or the simulation is not running.

Prerequisites
-------------
1. Open ``../car_and_building.ttt`` in CoppeliaSim (not parking_tank).
2. From this folder: ``python exercise1_stop.py``
   (the script starts the simulation for you).
"""

from __future__ import annotations

import os
import time

import vrep
from fuzzy_stop import StopController
from vrep_common import connect, make_tank, read_distances, stream_proximity

SCENE = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "car_and_building.ttt"))


def main() -> None:
    client_id = connect()

    # Load the Exercise 1 scene if the front sensor is missing (e.g. parking_tank is open).
    err, handle = vrep.simxGetObjectHandle(
        client_id, "Proximity_sensor", vrep.simx_opmode_blocking
    )
    if err != 0:
        print(f"Loading Exercise 1 scene:\n  {SCENE}")
        rc = vrep.simxLoadScene(client_id, SCENE, 0, vrep.simx_opmode_blocking)
        if rc != 0:
            raise RuntimeError(
                f"Could not load scene (rc={rc}). Open car_and_building.ttt manually "
                "in CoppeliaSim, then rerun."
            )
        time.sleep(1.0)
        err, handle = vrep.simxGetObjectHandle(
            client_id, "Proximity_sensor", vrep.simx_opmode_blocking
        )
        if err != 0:
            raise RuntimeError(f"Failed to get Proximity_sensor handle (err={err})")

    # Make sure the physics thread is running – otherwise the tank will sit still.
    vrep.simxStartSimulation(client_id, vrep.simx_opmode_blocking)
    time.sleep(0.3)

    tank = make_tank(client_id)
    handles = [handle]
    stream_proximity(client_id, handles)

    controller = StopController()
    print("Exercise 1: tank should drive forward, then stop before the wall.")
    print("Ctrl+C to abort.")

    last_log = 0.0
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
            # Throttle console I/O — printing every 50 ms stalls the loop on Windows.
            now = time.time()
            if now - last_log >= 0.5:
                print(
                    f"distance={distance:5.3f} m | velocity={current_speed:4.2f} "
                    f"| target={target:4.2f}",
                    flush=True,
                )
                last_log = now
            time.sleep(0.05)
    except KeyboardInterrupt:
        tank.stop()
        print("Interrupted – tank stopped.")


if __name__ == "__main__":
    main()
