"""Exercise 2 – fuzzy controller that parks the tank in a marked slot.

Sensor layout (forward = tank +X):

    NW  NE
 WN        EN
 WS        ES
    SW  SE

Continuous decisions use scikit-fuzzy.  A small FSM selects the manoeuvre
phase (cruise → turn-in → enter → settle), which is the standard approach for
this parallel-parking scene.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


SENSOR_NAMES = ["EN", "ES", "NE", "NW", "SE", "SW", "WN", "WS"]


def _u(hi: float = 5.0) -> np.ndarray:
    return np.arange(0.0, hi + 0.05, 0.05)


def build_cruise_system() -> ctrl.ControlSystemSimulation:
    front = ctrl.Antecedent(_u(), "front")
    speed = ctrl.Consequent(np.arange(0.0, 6.05, 0.05), "speed")

    front["near"] = fuzz.trapmf(front.universe, [0.0, 0.0, 0.45, 1.0])
    front["mid"] = fuzz.trimf(front.universe, [0.7, 1.8, 3.0])
    front["far"] = fuzz.trapmf(front.universe, [2.4, 3.4, 5.0, 5.0])

    speed["stop"] = fuzz.trapmf(speed.universe, [0.0, 0.0, 0.15, 0.6])
    speed["slow"] = fuzz.trimf(speed.universe, [0.4, 1.4, 2.4])
    speed["fast"] = fuzz.trapmf(speed.universe, [2.0, 3.5, 6.0, 6.0])

    rules = [
        ctrl.Rule(front["near"], speed["stop"]),
        ctrl.Rule(front["mid"], speed["slow"]),
        ctrl.Rule(front["far"], speed["fast"]),
    ]
    return ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))


def build_avoid_system() -> ctrl.ControlSystemSimulation:
    """Small corrective turn when a side obstacle is near."""

    left = ctrl.Antecedent(_u(), "left")
    right = ctrl.Antecedent(_u(), "right")
    turn = ctrl.Consequent(np.arange(-2.5, 2.55, 0.05), "turn")

    for var in (left, right):
        var["near"] = fuzz.trapmf(var.universe, [0.0, 0.0, 0.25, 0.55])
        var["ok"] = fuzz.trapmf(var.universe, [0.4, 0.9, 5.0, 5.0])

    turn["left"] = fuzz.trimf(turn.universe, [-2.5, -1.3, 0.0])
    turn["straight"] = fuzz.trimf(turn.universe, [-0.4, 0.0, 0.4])
    turn["right"] = fuzz.trimf(turn.universe, [0.0, 1.3, 2.5])

    rules = [
        ctrl.Rule(left["near"] & right["ok"], turn["right"]),
        ctrl.Rule(right["near"] & left["ok"], turn["left"]),
        ctrl.Rule(left["near"] & right["near"], turn["straight"]),
        ctrl.Rule(left["ok"] & right["ok"], turn["straight"]),
    ]
    return ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))


def build_slot_system() -> ctrl.ControlSystemSimulation:
    depth = ctrl.Antecedent(_u(), "depth")
    align = ctrl.Antecedent(np.arange(-2.0, 2.05, 0.05), "align")
    speed = ctrl.Consequent(np.arange(-2.0, 3.05, 0.05), "speed")
    turn = ctrl.Consequent(np.arange(-3.0, 3.05, 0.05), "turn")

    depth["deep"] = fuzz.trapmf(depth.universe, [0.0, 0.0, 0.4, 0.85])
    depth["mid"] = fuzz.trimf(depth.universe, [0.6, 1.2, 1.9])
    depth["shallow"] = fuzz.trapmf(depth.universe, [1.5, 2.4, 5.0, 5.0])

    align["left"] = fuzz.trapmf(align.universe, [-2.0, -2.0, -0.45, -0.05])
    align["center"] = fuzz.trimf(align.universe, [-0.35, 0.0, 0.35])
    align["right"] = fuzz.trapmf(align.universe, [0.05, 0.45, 2.0, 2.0])

    speed["stop"] = fuzz.trimf(speed.universe, [-0.4, 0.0, 0.4])
    speed["forward"] = fuzz.trimf(speed.universe, [0.4, 1.5, 3.0])
    speed["creep"] = fuzz.trimf(speed.universe, [0.1, 0.7, 1.3])

    turn["left"] = fuzz.trimf(turn.universe, [-3.0, -1.5, 0.0])
    turn["straight"] = fuzz.trimf(turn.universe, [-0.6, 0.0, 0.6])
    turn["right"] = fuzz.trimf(turn.universe, [0.0, 1.5, 3.0])

    rules = [
        ctrl.Rule(depth["deep"], speed["stop"]),
        ctrl.Rule(depth["mid"] & align["center"], speed["creep"]),
        ctrl.Rule(depth["mid"] & align["left"], speed["forward"]),
        ctrl.Rule(depth["mid"] & align["right"], speed["forward"]),
        ctrl.Rule(depth["shallow"], speed["forward"]),
        ctrl.Rule(align["left"], turn["right"]),
        ctrl.Rule(align["right"], turn["left"]),
        ctrl.Rule(align["center"], turn["straight"]),
    ]
    return ctrl.ControlSystemSimulation(ctrl.ControlSystem(rules))


@dataclass
class WheelCommand:
    left: float
    right: float
    phase: str


class ParkingController:
    def __init__(self, prefer_side: str = "right") -> None:
        # "right" matches the clearer marked bay between car1 and car2.
        self.cruise = build_cruise_system()
        self.avoid = build_avoid_system()
        self.slot = build_slot_system()
        self.prefer_side = prefer_side
        self.reset()

    def reset(self) -> None:
        self.phase = "cruise"
        self.target_side: str | None = None
        self._side_was_blocked = False
        self._gap_ticks = 0
        self._turn_ticks = 0
        self._enter_ticks = 0
        self._settle_ticks = 0
        self._cruise_ticks = 0

    @staticmethod
    def _min(readings: dict[str, float], *names: str) -> float:
        return float(min(readings[n] for n in names))

    @staticmethod
    def _clip(v: float, lo: float = -8.0, hi: float = 8.0) -> float:
        return float(np.clip(v, lo, hi))

    def _speed(self, front: float) -> float:
        self.cruise.input["front"] = float(np.clip(front, 0.0, 5.0))
        self.cruise.compute()
        return float(self.cruise.output["speed"])

    def _turn(self, left: float, right: float) -> float:
        self.avoid.input["left"] = float(np.clip(left, 0.0, 5.0))
        self.avoid.input["right"] = float(np.clip(right, 0.0, 5.0))
        self.avoid.compute()
        return float(self.avoid.output["turn"])

    def _slot(self, depth: float, align: float) -> tuple[float, float]:
        self.slot.input["depth"] = float(np.clip(depth, 0.0, 5.0))
        self.slot.input["align"] = float(np.clip(align, -2.0, 2.0))
        self.slot.compute()
        return float(self.slot.output["speed"]), float(self.slot.output["turn"])

    def compute(self, readings: dict[str, float]) -> WheelCommand:
        for name in SENSOR_NAMES:
            readings.setdefault(name, 5.0)
            readings[name] = float(np.clip(readings[name], 0.05, 5.0))

        front = self._min(readings, "NE", "NW")
        left = self._min(readings, "WN", "WS")
        right = self._min(readings, "EN", "ES")
        rear = self._min(readings, "SE", "SW")
        watch = left if self.prefer_side == "left" else right

        if self.phase == "cruise":
            self._cruise_ticks += 1

            # Require a clear blocked→open transition on the preferred side,
            # and ignore the first moments when the scene is still settling.
            if self._cruise_ticks > 15 and watch < 1.15:
                self._side_was_blocked = True

            # Prefer a fully open side (both forward and rear lateral rays).
            side_front = readings["WN"] if self.prefer_side == "left" else readings["EN"]
            side_rear = readings["WS"] if self.prefer_side == "left" else readings["ES"]
            fully_open = side_front > 2.2 and side_rear > 2.2

            if self._side_was_blocked and fully_open and front > 1.0:
                self._gap_ticks += 1
            else:
                self._gap_ticks = 0

            if self._gap_ticks >= 8:
                self.target_side = "left" if self.prefer_side == "left" else "right"
                if self.prefer_side == "auto":
                    self.target_side = "left" if left > right else "right"
                self.phase = "align"
                self._turn_ticks = 0

            speed = self._speed(front)
            turn = self._turn(left, right)
            # Keep corrections gentle so the tank stays aligned with the corridor.
            # Positive fuzzy "turn" means turn right (right wheel slower).
            turn *= 0.55
            return WheelCommand(self._clip(speed + turn), self._clip(speed - turn), self.phase)

        if self.phase == "align":
            # Creep forward to the middle of the bay before turning in.
            self._turn_ticks += 1
            speed = min(self._speed(front), 1.6)
            if self._turn_ticks >= 55 or front < 1.05:
                self.phase = "turn_in"
                self._turn_ticks = 0
            return WheelCommand(speed, speed, self.phase)

        if self.phase == "turn_in":
            self._turn_ticks += 1
            if self.target_side == "left":
                cmd = WheelCommand(-4.0, 4.0, self.phase)
            else:
                cmd = WheelCommand(4.0, -4.0, self.phase)
            if self._turn_ticks >= 36:
                self.phase = "enter"
                self._enter_ticks = 0
            return cmd

        if self.phase == "enter":
            self._enter_ticks += 1
            if self.target_side == "left":
                wall_a, wall_b = readings["EN"], readings["ES"]
            else:
                wall_a, wall_b = readings["WN"], readings["WS"]
            align = wall_a - wall_b
            # While sliding into the bay the free depth is often large; keep rolling.
            speed, turn = self._slot(max(front, 1.6), align)
            speed = max(speed, 1.6)

            walls_close = min(wall_a, wall_b) < 1.35
            deep_enough = self._enter_ticks >= 70 and walls_close
            timeout = self._enter_ticks > 130
            if deep_enough or timeout:
                self.phase = "settle"
                self._settle_ticks = 0

            return WheelCommand(
                self._clip(speed + 0.7 * turn),
                self._clip(speed - 0.7 * turn),
                self.phase,
            )

        self._settle_ticks += 1
        if self.target_side == "left":
            wall_a, wall_b = readings["EN"], readings["ES"]
        else:
            wall_a, wall_b = readings["WN"], readings["WS"]
        align = wall_a - wall_b
        speed, turn = self._slot(front, align)

        if abs(align) < 0.3 or self._settle_ticks > 45:
            return WheelCommand(0.0, 0.0, "done")

        return WheelCommand(
            self._clip(0.45 * speed + 0.55 * turn),
            self._clip(0.45 * speed - 0.55 * turn),
            self.phase,
        )
