"""Exercise 2 – fuzzy controller that parks the tank in a marked slot.

Sensor layout (forward = tank +X):

    NW  NE
 WN        EN
 WS        ES
    SW  SE

Continuous decisions use scikit-fuzzy.  A small FSM selects the manoeuvre
phase (cruise → align → turn-in → enter → settle).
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
        # right face ≈1.0 m (vertical cars); left face ≈1.85 m (horizontal cars).
        self.cruise = build_cruise_system()
        self.avoid = build_avoid_system()
        self.slot = build_slot_system()
        self.prefer_side = prefer_side
        self.reset()

    def reset(self) -> None:
        self.phase = "cruise"
        self.target_side: str | None = None
        self._side_was_blocked = False
        self._front_seen = False
        self._in_pulse = False
        self._rear_ok = False
        self._gap_ticks = 0
        self._block_ticks = 0
        self._turn_ticks = 0
        self._enter_ticks = 0
        self._settle_ticks = 0
        self._cruise_ticks = 0
        self._side_baseline: float | None = None
        self._saw_slot = False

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

    def _side_thresholds(self) -> tuple[float, float]:
        default = 1.85 if self.prefer_side == "left" else 1.05
        baseline = self._side_baseline if self._side_baseline is not None else default
        blocked = baseline + 0.30
        opened = min(4.7, max(baseline + 1.20, baseline * 1.60))
        return blocked, opened

    def _bay_walls(self, readings: dict[str, float]) -> tuple[float, float]:
        # After ~90° turn-in, tank left/right see the cars that bound the slot.
        return (
            self._min(readings, "WN", "WS"),
            self._min(readings, "EN", "ES"),
        )

    def compute(self, readings: dict[str, float]) -> WheelCommand:
        for name in SENSOR_NAMES:
            readings.setdefault(name, 5.0)
            readings[name] = float(np.clip(readings[name], 0.05, 5.0))

        front = self._min(readings, "NE", "NW")
        left = self._min(readings, "WN", "WS")
        right = self._min(readings, "EN", "ES")

        side_front = readings["WN"] if self.prefer_side == "left" else readings["EN"]
        side_rear = readings["WS"] if self.prefer_side == "left" else readings["ES"]
        watch = min(side_front, side_rear)

        if self.phase == "cruise":
            self._cruise_ticks += 1

            # Only learn baseline from the preferred curb distance band.
            lo, hi = (1.3, 2.4) if self.prefer_side == "left" else (0.55, 1.6)
            if lo < watch < hi:
                if self._side_baseline is None:
                    self._side_baseline = watch
                else:
                    self._side_baseline = 0.88 * self._side_baseline + 0.12 * watch
                if self._cruise_ticks > 15:
                    self._side_was_blocked = True
                    self._block_ticks += 1

            blocked_at, open_at = self._side_thresholds()

            if self.prefer_side == "left":
                # Narrow bay is invisible to dual rays from the corridor. Detect the
                # rising edge on WN after a solid car stretch, then open-loop cruise
                # ~0.9 m into the bay before turning (sensors flicker through the gap).
                if not self._in_pulse:
                    if side_front < blocked_at:
                        self._front_seen = True
                    elif (
                        self._front_seen
                        and self._block_ticks >= 25
                        and side_front > open_at
                        and front > 1.0
                    ):
                        self._in_pulse = True
                        self._gap_ticks = 0
                else:
                    self._gap_ticks += 1
                # Edge opens ~1.07 m; bay centre is ~2.50 m → hold ~1.4 m.
                ready = self._in_pulse and self._gap_ticks >= 72
            else:
                fully_open = side_front > open_at and side_rear > open_at
                if self._side_was_blocked and self._block_ticks >= 8 and fully_open and front > 1.0:
                    self._gap_ticks += 1
                else:
                    self._gap_ticks = 0
                ready = self._gap_ticks >= 8

            if ready:
                self.target_side = "left" if self.prefer_side == "left" else "right"
                if self.prefer_side == "auto":
                    self.target_side = "left" if left > right else "right"
                self.phase = "align"
                self._turn_ticks = 0

            speed = self._speed(front)
            turn = self._turn(left, right) * 0.55
            return WheelCommand(self._clip(speed + turn), self._clip(speed - turn), self.phase)

        if self.phase == "align":
            self._turn_ticks += 1
            speed = min(self._speed(front), 1.6)
            # Left open-loop hold already ends at the bay mouth.
            align_need = 8 if self.target_side == "left" else 40
            if self._turn_ticks >= align_need or front < 1.05:
                self.phase = "turn_in"
                self._turn_ticks = 0
            return WheelCommand(speed, speed, self.phase)

        if self.phase == "turn_in":
            self._turn_ticks += 1
            if self.target_side == "left":
                cmd = WheelCommand(-4.0, 4.0, self.phase)
            else:
                cmd = WheelCommand(4.0, -4.0, self.phase)
            # ~90° with track=0.55, wheel cmd ±4, dt=0.05.
            if self._turn_ticks >= 36:
                self.phase = "enter"
                self._enter_ticks = 0
            return cmd

        if self.phase == "enter":
            self._enter_ticks += 1
            wall_a, wall_b = self._bay_walls(readings)
            align = wall_a - wall_b
            speed, turn = self._slot(max(front, 1.6), align)

            walls_close = min(wall_a, wall_b) < 1.15
            if walls_close:
                self._saw_slot = True

            if self.target_side == "left":
                # Angled front rays hit the horizontal car noses (~1.7 m) before
                # the tank is in the bay, so ignore front and push open-loop.
                speed = 3.8
                turn = 0.0
                turn_gain = 0.0
                if self._enter_ticks >= 85:
                    self._saw_slot = True
                deep_enough = self._enter_ticks >= 100
                max_enter = 110
            else:
                speed = max(speed, 2.4 if front > 1.5 else 1.7)
                deep_enough = self._enter_ticks >= 55 and walls_close
                max_enter = 85
                if not walls_close:
                    turn_gain = 0.12
                elif front > 1.8:
                    turn_gain = 0.25
                else:
                    turn_gain = 0.55

            if deep_enough or self._enter_ticks > max_enter:
                self.phase = "settle"
                self._settle_ticks = 0

            return WheelCommand(
                self._clip(speed + turn_gain * turn),
                self._clip(speed - turn_gain * turn),
                self.phase,
            )

        self._settle_ticks += 1
        wall_a, wall_b = self._bay_walls(readings)
        align = wall_a - wall_b
        speed, turn = self._slot(front, align)

        in_slot = self._saw_slot and min(wall_a, wall_b) < 1.5
        if in_slot and abs(align) < 0.5 and self._settle_ticks > 12:
            return WheelCommand(0.0, 0.0, "done")
        if in_slot and self._settle_ticks > 30:
            return WheelCommand(0.0, 0.0, "done")
        if self._settle_ticks > 60:
            return WheelCommand(0.0, 0.0, "missed" if not in_slot else "done")

        return WheelCommand(
            self._clip(0.45 * speed + 0.55 * turn),
            self._clip(0.45 * speed - 0.55 * turn),
            self.phase,
        )
