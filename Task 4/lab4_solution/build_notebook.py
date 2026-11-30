"""Rebuild lab_solutions.ipynb with starter cells + Exercise 1/2 solutions."""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "lab_solutions.ipynb"


def code(source: str) -> dict:
    lines = source.strip("\n").splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def md(source: str) -> dict:
    lines = source.strip("\n").splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


cells = [
    md(
        """# Laboratory 4 – Fuzzy control of a tank in V-REP

**Exercise 1** – stop before the wall (`car_and_building.ttt`) using distance + velocity.  
**Exercise 2** – park in a marked bay (`parking_tank.ttt`) using the eight proximity sensors.

Both controllers are implemented with [scikit-fuzzy](https://pythonhosted.org/scikit-fuzzy/).

### How to run with V-REP / CoppeliaSim
1. Open the matching `.ttt` scene.
2. Start the simulation (the embedded script starts the remote API on port **19999**).
3. Run the cells below (or `python exercise1_stop.py` / `python exercise2_park.py`).
"""
    ),
    md("## Shared imports & connection"),
    code(
        """
import sys
import time
import numpy as np
import matplotlib.pyplot as plt

import vrep
from tank import Tank

import skfuzzy as fuzz
from skfuzzy import control as ctrl

from fuzzy_stop import StopController
from fuzzy_park import SENSOR_NAMES, ParkingController
"""
    ),
    code(
        """
def connect(port=19999):
    vrep.simxFinish(-1)
    client_id = vrep.simxStart('127.0.0.1', port, True, True, 5000, 5)
    if client_id == -1:
        raise RuntimeError(
            'Could not connect. Open the scene, start the simulation, then retry.'
        )
    print('Connected to remote API server')
    return client_id
"""
    ),
    md(
        """## Exercise 1 – fuzzy stop before the wall

Open **`car_and_building.ttt`**, start the simulation, then run the cells in this section.

Inputs: front `Proximity_sensor` distance + current commanded velocity.  
Output: target wheel speed (0 = stop).
"""
    ),
    code(
        """
# Visualise membership functions / control surface (no V-REP needed)
from simulate_2d import plot_membership
import os
os.makedirs('../results', exist_ok=True)
plot_membership('../results/ex1_membership.png')
plt.imshow(plt.imread('../results/ex1_membership.png'))
plt.axis('off')
plt.show()
"""
    ),
    code(
        """
# --- requires V-REP with car_and_building.ttt running ---
clientID = connect()
tank = Tank(clientID)

err, sensor = vrep.simxGetObjectHandle(clientID, 'Proximity_sensor', vrep.simx_opmode_blocking)
vrep.simxReadProximitySensor(clientID, sensor, vrep.simx_opmode_streaming)
time.sleep(0.1)

controller = StopController()
print('Exercise 1 running…')

while True:
    err, detected, point, _, _ = vrep.simxReadProximitySensor(
        clientID, sensor, vrep.simx_opmode_buffer
    )
    distance = float(np.linalg.norm(point)) if (err == 0 and detected) else 10.0
    velocity = abs((tank.leftvelocity + tank.rightvelocity) / 2.0)
    target = controller.compute(distance, velocity)
    print(f'distance={distance:5.3f}  velocity={velocity:4.2f}  target={target:4.2f}')
    if target <= 0.05:
        tank.stop()
        print('STOPPED')
        break
    tank.forward(target)
    time.sleep(0.05)
"""
    ),
    md(
        """## Exercise 2 – fuzzy parking

Open **`parking_tank.ttt`**, start the simulation, then run the cells in this section.

The eight sensors `Proximity_sensor_{EN,ES,NE,NW,SE,SW,WN,WS}` feed a fuzzy cruise /
avoidance / slot-entry system.  A small FSM switches between *cruise → align →
turn-in → enter → settle*.
"""
    ),
    code(
        """
# Offline 2-D validation (no V-REP needed)
from simulate_2d import simulate_park
result = simulate_park('../results/ex2_park_simulation.png', prefer_side='right')
print(result)
plt.figure(figsize=(5, 7))
plt.imshow(plt.imread('../results/ex2_park_simulation.png'))
plt.axis('off')
plt.show()
"""
    ),
    code(
        """
# --- requires V-REP with parking_tank.ttt running ---
clientID = connect()
tank = Tank(clientID)

handles = []
for name in SENSOR_NAMES:
    err, h = vrep.simxGetObjectHandle(
        clientID, 'Proximity_sensor_' + name, vrep.simx_opmode_blocking
    )
    handles.append(h)
    vrep.simxReadProximitySensor(clientID, h, vrep.simx_opmode_streaming)
time.sleep(0.1)

controller = ParkingController(prefer_side='right')
print('Exercise 2 running…')

while True:
    readings = {}
    for name, h in zip(SENSOR_NAMES, handles):
        err, detected, point, _, _ = vrep.simxReadProximitySensor(
            clientID, h, vrep.simx_opmode_buffer
        )
        readings[name] = float(np.linalg.norm(point)) if (err == 0 and detected) else 5.0

    cmd = controller.compute(readings)
    print(f'[{cmd.phase:8s}] L={cmd.left:5.2f} R={cmd.right:5.2f}  '
          f'NE={readings["NE"]:.2f} NW={readings["NW"]:.2f} '
          f'EN={readings["EN"]:.2f} WN={readings["WN"]:.2f}')

    if cmd.phase == 'done':
        tank.stop()
        print('PARKED')
        break

    tank.go()
    tank.leftvelocity = cmd.left
    tank.rightvelocity = cmd.right
    tank.setVelocity()
    time.sleep(0.05)
"""
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 2,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}

OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("Wrote", OUT)
