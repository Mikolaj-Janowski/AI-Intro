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
    def __init__(self, prefer_side: str = "right", live: bool = False) -> None:
        # right face ≈1.0 m (vertical cars); left face ≈1.85 m (horizontal cars).
        # live=True: CoppeliaSim ultrasonics + slower effective speed need
        # different gap/enter timing than the offline AABB ray model.
        self.cruise = build_cruise_system()
        self.avoid = build_avoid_system()
        self.slot = build_slot_system()
        self.prefer_side = prefer_side
        self.live = live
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
        self._enter_depth_ok = False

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
        blocked = baseline + 0.35
        # Live ultrasonics jump to ~5 m in a gap; keep open clearly above the curb.
        opened = min(4.5, max(baseline + 1.0, 2.2))
        return blocked, opened

    def _bay_walls(self, readings: dict[str, float]) -> tuple[float, float]:
        # After ~90° turn-in, tank left/right see the cars that bound the slot.
        return (
            self._min(readings, "WN", "WS"),
            self._min(readings, "EN", "ES"),
        )

    def _gap_hold_ticks(self) -> int:
        # Leading-edge is near the mouth; hold forward into bay centre.
        # Live right: keep this short — long holds push the tank past the pad
        # before turn-in (bay centre ≈ y=3.04).
        if self.prefer_side == "left":
            return 55
        return 28 if self.live else 28

    def _turn_complete(self, readings: dict[str, float], front: float) -> bool:
        """Live: finish spin when nose points into the target bay."""
        en, es = readings["EN"], readings["ES"]
        wn = readings["WN"]
        if self.target_side == "right":
            # Face east: EN/ES→south, WN/WS→north.
            south = min(en, es)
            north = wn
            flanks_ok = south < 2.0 and north < 2.6
            nose_ok = 0.9 < front < 2.8
            return flanks_ok and nose_ok
        # Face west: EN→north, WN→south.
        flanks_ok = en < 2.2 and wn < 2.2
        nose_ok = 0.8 < front < 2.8
        return flanks_ok and nose_ok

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

            # Learn baseline only while actually alongside the preferred curb.
            lo, hi = (1.2, 2.6) if self.prefer_side == "left" else (0.5, 1.7)
            if lo < watch < hi:
                if self._side_baseline is None:
                    self._side_baseline = watch
                else:
                    self._side_baseline = 0.88 * self._side_baseline + 0.12 * watch
                if self._cruise_ticks > 10:
                    self._side_was_blocked = True
                    self._block_ticks += 1

            blocked_at, open_at = self._side_thresholds()
            # "Scene still alive" — when CoppeliaSim is stopped every sensor
            # reports max range and used to falsely leave cruise.
            lot_alive = min(front, left, right) < 4.0

            if self.prefer_side == "left":
                # Left side rays never open through the ~0.96 m bay (WS stays
                # max-range). Offline: timed curb commit. Live: NW jumps to
                # max-range at ≈y=2.25 (south half of the marked left pad);
                # hold a little forward into the bay centre (~y=2.5).
                if self.live:
                    nw = readings["NW"]
                    if not self._in_pulse:
                        if (
                            lot_alive
                            and self._side_was_blocked
                            and self._block_ticks >= 25
                            and nw > 3.5
                            and 1.60 <= side_front <= 2.35
                            and front > 1.0
                        ):
                            self._in_pulse = True
                            self._gap_ticks = 0
                    else:
                        self._gap_ticks += 1
                    # NW opens ≈y=2.25; ~8 ticks at cruise ≈ bay centre 2.5.
                    ready = self._in_pulse and self._gap_ticks >= 8
                else:
                    need_blocks = 95
                    ready = (
                        lot_alive
                        and self._block_ticks >= need_blocks
                        and 1.55 <= side_front <= 2.45
                        and front > 1.0
                    )
            else:
                # Right bay (~2.1 m): offline thin AABB rays can clear both side
                # sensors together. Live ultrasonics almost never do — use the
                # leading edge (EN opens while ES still sees the previous car)
                # then open-loop hold into the bay centre.
                if not self.live:
                    fully_open = side_front > open_at and side_rear > open_at
                    if (
                        self._side_was_blocked
                        and self._block_ticks >= 8
                        and fully_open
                        and front > 1.0
                    ):
                        self._gap_ticks += 1
                    else:
                        self._gap_ticks = 0
                    ready = self._gap_ticks >= 8
                else:
                    min_block = 12
                    if not self._in_pulse:
                        if side_front < blocked_at:
                            self._front_seen = True
                        elif (
                            self._front_seen
                            and self._side_was_blocked
                            and self._block_ticks >= min_block
                            and side_front > open_at
                            and side_rear < blocked_at + 0.45
                            and front > 0.9
                            and lot_alive
                        ):
                            self._in_pulse = True
                            self._gap_ticks = 0
                    else:
                        self._gap_ticks += 1
                        if (
                            side_front < blocked_at
                            and self._gap_ticks < int(0.45 * self._gap_hold_ticks())
                        ):
                            self._in_pulse = False
                            self._gap_ticks = 0
                    ready = self._in_pulse and self._gap_ticks >= self._gap_hold_ticks()

            if ready:
                self.target_side = "left" if self.prefer_side == "left" else "right"
                if self.prefer_side == "auto":
                    self.target_side = "left" if left > right else "right"
                self.phase = "align"
                self._turn_ticks = 0

            speed = self._speed(front)
            # Live NE/NW often graze car corners at ~1.5 m, which keeps the
            # fuzzy cruise speed stuck on "slow" and the tank never reaches the
            # bay. Push a corridor speed once alongside the curb.
            if self.live:
                if self._in_pulse:
                    speed = max(speed, 3.5)
                elif self._side_was_blocked and front > 1.0:
                    speed = max(speed, 3.2)
            elif self._in_pulse:
                speed = max(speed, 2.4)
            turn = self._turn(left, right) * 0.35
            return WheelCommand(self._clip(speed + turn), self._clip(speed - turn), self.phase)

        if self.phase == "align":
            self._turn_ticks += 1
            speed = min(max(self._speed(front), 1.2), 2.2)
            # Live right already held into the mouth — spin immediately.
            if self.live:
                align_need = 6 if self.target_side == "left" else 3
            else:
                align_need = 10 if self.target_side == "left" else 18
            if self._turn_ticks >= align_need or front < 1.05:
                self.phase = "turn_in"
                self._turn_ticks = 0
                # Fall through to turn_in on the same tick.
            else:
                return WheelCommand(speed, speed, self.phase)

        if self.phase == "turn_in":
            self._turn_ticks += 1
            if self.live:
                # Measured ≈1.2–1.7° per tick at spin=5; old 40-tick cutoff
                # left the nose at ~45–70° so enter drove past / along the lot.
                spin = 5.5
                # ≈90° in-place. Left overshoots past west if spun too long.
                need = 72 if self.target_side == "left" else 88
                min_spin = int(0.78 * need)
            else:
                need = 36
                spin = 4.0
                min_spin = need
            if self.target_side == "left":
                cmd = WheelCommand(-spin, spin, self.phase)
            else:
                cmd = WheelCommand(spin, -spin, self.phase)
            finished = self._turn_ticks >= need
            if (
                self.live
                and self._turn_ticks >= min_spin
                and self._turn_complete(readings, front)
            ):
                finished = True
            if finished:
                self.phase = "enter"
                self._enter_ticks = 0
            return cmd

        if self.phase == "enter":
            self._enter_ticks += 1
            wall_a, wall_b = self._bay_walls(readings)
            align = wall_a - wall_b
            speed, turn = self._slot(max(front, 1.6), align)

            # Offline: tick/walls heuristic. Live: body-fixed flank pair that
            # matches a squared-up bay (corridor scrapes must not count).
            if not self.live:
                walls_close = min(wall_a, wall_b) < 1.6
                if walls_close:
                    self._saw_slot = True
            elif self._live_in_bay(readings):
                self._saw_slot = True

            if self.target_side == "left":
                if self.live:
                    # ~2.4 m from corridor into left pad centre.
                    speed = 3.2
                    turn = 0.0
                    turn_gain = 0.0
                    # Do not stop early on flanks — mouth scrapes look similar.
                    deep_enough = self._enter_ticks >= 82
                    max_enter = 100
                else:
                    speed = 3.8
                    turn = 0.0
                    turn_gain = 0.0
                    if self._enter_ticks >= 85:
                        self._saw_slot = True
                    deep_enough = self._enter_ticks >= 100
                    max_enter = 110
            else:
                if self.live:
                    # Must reach x≈1.25; flank sight alone is still at the mouth.
                    speed = max(speed, 3.0)
                    turn_gain = 0.2
                    deep_enough = self._enter_ticks >= 68
                    max_enter = 90
                else:
                    speed = max(speed, 2.4)
                    turn_gain = 0.35
                    if self._enter_ticks >= 45:
                        self._saw_slot = True
                    deep_enough = self._enter_ticks >= 70
                    max_enter = 100

            if deep_enough or self._enter_ticks > max_enter:
                if self.live:
                    self._enter_depth_ok = self._enter_ticks >= (
                        75 if self.target_side == "left" else 60
                    )
                else:
                    self._enter_depth_ok = True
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

        if self.live:
            if self._live_in_bay(readings) and self._enter_depth_ok:
                self._saw_slot = True
        elif min(wall_a, wall_b) < 1.6 and max(wall_a, wall_b) < 3.0 and front < 2.4:
            self._saw_slot = True

        in_slot = self._saw_slot
        if in_slot and self._settle_ticks > 18:
            return WheelCommand(0.0, 0.0, "done")
        if in_slot and abs(align) < 0.7 and min(wall_a, wall_b) < 2.0 and self._settle_ticks > 10:
            return WheelCommand(0.0, 0.0, "done")
        if self._settle_ticks > 55:
            return WheelCommand(0.0, 0.0, "done" if in_slot else "missed")

        return WheelCommand(
            self._clip(0.35 * speed + 0.40 * turn),
            self._clip(0.35 * speed - 0.40 * turn),
            self.phase,
        )

    def _live_in_bay(self, readings: dict[str, float]) -> bool:
        """True when opposing bay flanks are visible after turn-in."""
        # Painted pads have no back wall — front may read max-range when parked.
        # Right (face east): WN≈north car, ES≈south car.
        # Left  (face west): WN≈south car, EN≈north car (WS is unreliable).
        if self.target_side == "right":
            return readings["WN"] < 1.75 and readings["ES"] < 1.75
        return readings["WN"] < 1.75 and readings["EN"] < 1.75
