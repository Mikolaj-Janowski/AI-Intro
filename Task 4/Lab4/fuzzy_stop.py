"""Exercise 1 – fuzzy controller that stops the tank before the wall.

Inputs
------
distance : front proximity-sensor reading [m]  (0 .. 10)
velocity : current commanded forward speed     (0 .. 10)

Output
------
target_velocity : wheel speed to apply         (0 .. 10)
"""

from __future__ import annotations

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


def build_stop_system() -> ctrl.ControlSystemSimulation:
    distance = ctrl.Antecedent(np.arange(0, 10.01, 0.05), "distance")
    velocity = ctrl.Antecedent(np.arange(0, 10.01, 0.05), "velocity")
    target = ctrl.Consequent(np.arange(0, 10.01, 0.05), "target_velocity")

    # Distance to the wall (Proximity_sensor range is 10 m in car_and_building.ttt).
    distance["very_close"] = fuzz.trapmf(distance.universe, [0.0, 0.0, 0.4, 1.0])
    distance["close"] = fuzz.trimf(distance.universe, [0.5, 1.5, 3.0])
    distance["medium"] = fuzz.trimf(distance.universe, [2.0, 4.0, 6.0])
    distance["far"] = fuzz.trapmf(distance.universe, [5.0, 7.0, 10.0, 10.0])

    velocity["slow"] = fuzz.trapmf(velocity.universe, [0.0, 0.0, 1.0, 3.0])
    velocity["medium"] = fuzz.trimf(velocity.universe, [2.0, 5.0, 8.0])
    velocity["fast"] = fuzz.trapmf(velocity.universe, [6.0, 8.0, 10.0, 10.0])

    target["stop"] = fuzz.trapmf(target.universe, [0.0, 0.0, 0.2, 0.8])
    target["slow"] = fuzz.trimf(target.universe, [0.5, 2.0, 4.0])
    target["medium"] = fuzz.trimf(target.universe, [3.0, 5.0, 7.0])
    target["fast"] = fuzz.trapmf(target.universe, [6.0, 8.0, 10.0, 10.0])

    rules = [
        # Always stop when extremely close.
        ctrl.Rule(distance["very_close"], target["stop"]),
        # Close: brake harder the faster we go.
        ctrl.Rule(distance["close"] & velocity["fast"], target["stop"]),
        ctrl.Rule(distance["close"] & velocity["medium"], target["slow"]),
        ctrl.Rule(distance["close"] & velocity["slow"], target["slow"]),
        # Medium distance: cruise / ease off.
        ctrl.Rule(distance["medium"] & velocity["fast"], target["medium"]),
        ctrl.Rule(distance["medium"] & velocity["medium"], target["medium"]),
        ctrl.Rule(distance["medium"] & velocity["slow"], target["medium"]),
        # Far: accelerate.
        ctrl.Rule(distance["far"] & velocity["slow"], target["fast"]),
        ctrl.Rule(distance["far"] & velocity["medium"], target["fast"]),
        ctrl.Rule(distance["far"] & velocity["fast"], target["fast"]),
    ]

    system = ctrl.ControlSystem(rules)
    sim = ctrl.ControlSystemSimulation(system)
    return sim


class StopController:
    """Thin wrapper used by the V-REP loop and the offline simulator."""

    def __init__(self) -> None:
        self.sim = build_stop_system()
        self.stop_distance = 0.55  # hard safety threshold [m]

    def compute(self, distance: float, velocity: float) -> float:
        distance = float(np.clip(distance, 0.0, 10.0))
        velocity = float(np.clip(abs(velocity), 0.0, 10.0))

        if distance <= self.stop_distance:
            return 0.0

        self.sim.input["distance"] = distance
        self.sim.input["velocity"] = velocity
        self.sim.compute()
        return float(np.clip(self.sim.output["target_velocity"], 0.0, 10.0))
