"""Offline 2-D kinematic simulator for the Lab 4 fuzzy controllers.

This does **not** replace V-REP – it validates that the fuzzy systems produce
sensible behaviour (stop before the wall / enter a parking bay) when the
geometry matches the provided scenes.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np

from fuzzy_park import SENSOR_NAMES, ParkingController
from fuzzy_stop import StopController


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS = os.path.join(ROOT, "results")


@dataclass
class Box:
    xmin: float
    xmax: float
    ymin: float
    ymax: float

    def contains(self, x: float, y: float) -> bool:
        return self.xmin <= x <= self.xmax and self.ymin <= y <= self.ymax


@dataclass
class TankState:
    x: float
    y: float
    theta: float  # heading, radians (0 = +X)
    track: float = 0.55  # kinematic half-track (keeps turn_in ≈90°)
    length: float = 1.25  # live tank body AABB
    width: float = 0.60
    history: list[tuple[float, float, float]] = field(default_factory=list)

    def pose_step(self, v_left: float, v_right: float, dt: float) -> None:
        # Map wheel command units ≈ rad/s * wheel radius into m/s with a scale
        # chosen so MaxVel=10 roughly matches a few m/s in the lab scenes.
        scale = 0.12
        vl, vr = scale * v_left, scale * v_right
        v = 0.5 * (vl + vr)
        omega = (vr - vl) / (2.0 * self.track)
        self.x += v * math.cos(self.theta) * dt
        self.y += v * math.sin(self.theta) * dt
        self.theta += omega * dt
        self.history.append((self.x, self.y, self.theta))


# Sensor directions in the tank frame (matches parking_tank.ttt layout).
# Tank +X = forward, +Y = left; angles are CCW from forward.
SENSOR_ANGLES = {
    "NE": math.radians(-22.5),
    "EN": math.radians(-67.5),
    "ES": math.radians(-112.5),
    "SE": math.radians(-157.5),
    "SW": math.radians(157.5),
    "WS": math.radians(112.5),
    "WN": math.radians(67.5),
    "NW": math.radians(22.5),
}


def ray_box_distance(
    ox: float,
    oy: float,
    dx: float,
    dy: float,
    box: Box,
    max_range: float,
) -> float:
    """Axis-aligned box ray intersection; returns distance or max_range."""
    inv_dx = 1.0 / dx if abs(dx) > 1e-12 else math.copysign(1e12, dx if dx else 1.0)
    inv_dy = 1.0 / dy if abs(dy) > 1e-12 else math.copysign(1e12, dy if dy else 1.0)

    tx1 = (box.xmin - ox) * inv_dx
    tx2 = (box.xmax - ox) * inv_dx
    ty1 = (box.ymin - oy) * inv_dy
    ty2 = (box.ymax - oy) * inv_dy

    tmin = max(min(tx1, tx2), min(ty1, ty2))
    tmax = min(max(tx1, tx2), max(ty1, ty2))
    if tmax < 0 or tmin > tmax:
        return max_range
    t = tmin if tmin >= 0 else tmax
    if t < 0:
        return max_range
    return float(min(t, max_range))


def sense(
    tank: TankState,
    obstacles: list[Box],
    angles: dict[str, float],
    max_range: float,
) -> dict[str, float]:
    readings = {}
    for name, ang in angles.items():
        world_ang = tank.theta + ang
        dx, dy = math.cos(world_ang), math.sin(world_ang)
        # Sensor origin slightly ahead of the geometric centre.
        ox = tank.x + 0.25 * math.cos(tank.theta)
        oy = tank.y + 0.25 * math.sin(tank.theta)
        d = max_range
        for box in obstacles:
            d = min(d, ray_box_distance(ox, oy, dx, dy, box, max_range))
        readings[name] = d
    return readings


def simulate_stop(out_path: str) -> dict:
    # Geometry approximated from car_and_building.ttt.
    wall = Box(-1.64, 1.84, 7.68, 12.32)
    obstacles = [wall]
    tank = TankState(x=0.0, y=0.0, theta=math.pi / 2)  # facing +Y
    controller = StopController()
    dt = 0.05
    distances, speeds, targets = [], [], []

    for _ in range(800):
        readings = sense(tank, obstacles, {"front": 0.0}, max_range=10.0)
        distance = readings["front"]
        speed = abs((tank.history[-1][0] - tank.history[-2][0]) / dt) if len(tank.history) > 1 else 0.0
        # Use commanded speed proxy instead of finite-difference noise.
        cmd_speed = speeds[-1] if speeds else 5.0
        target = controller.compute(distance, cmd_speed)
        distances.append(distance)
        speeds.append(target)
        targets.append(target)
        if target <= 0.05:
            tank.pose_step(0.0, 0.0, dt)
            break
        tank.pose_step(target, target, dt)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    ax = axes[0]
    ax.add_patch(
        plt.Rectangle(
            (wall.xmin, wall.ymin),
            wall.xmax - wall.xmin,
            wall.ymax - wall.ymin,
            color="0.6",
            label="building",
        )
    )
    xs = [p[0] for p in tank.history]
    ys = [p[1] for p in tank.history]
    ax.plot(xs, ys, "b-", lw=2, label="tank path")
    ax.plot(xs[0], ys[0], "go", label="start")
    ax.plot(xs[-1], ys[-1], "ro", label="stop")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Exercise 1 – stop before wall")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)

    axes[1].plot(distances, label="front distance")
    axes[1].plot(targets, label="fuzzy target speed")
    axes[1].axhline(controller.stop_distance, color="r", ls="--", label="stop threshold")
    axes[1].set_xlabel("step")
    axes[1].set_ylabel("metres / speed units")
    axes[1].set_title("Sensor & control signals")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

    final_gap = distances[-1] if distances else float("nan")
    return {
        "final_distance": final_gap,
        "stopped": targets[-1] <= 0.05 if targets else False,
        "steps": len(targets),
        "path_end": (xs[-1], ys[-1]) if xs else None,
    }


def _parking_obstacles() -> tuple[list[Box], list[Box]]:
    # Live parking_tank.ttt (car0..car7 pose + local bbox, yaw-rotated).
    # Right column: vertical cars (gamma=+90°, ~0.49 x 1.13).
    # Left column:  horizontal cars (gamma=±180°, ~1.13 x 0.49).
    cars = [
        # right vertical: car0, car1, car2, car3
        Box(1.012, 1.498, -0.550, 0.580),
        Box(1.012, 1.498, 0.850, 1.980),
        Box(1.012, 1.498, 4.050, 5.180),
        Box(1.012, 1.498, 5.575, 6.705),
        # left horizontal: car4, car5, car6, car7
        Box(-2.980, -1.850, 0.862, 1.348),
        Box(-2.980, -1.850, 1.587, 2.073),
        Box(-2.980, -1.850, 3.037, 3.523),
        Box(-2.980, -1.850, 3.812, 4.298),
    ]
    slots = [
        # grey pads between the mid pairs (floor centers ~(-2.42,2.50)/(1.25,3.04))
        Box(-2.915, -1.915, 2.000, 3.000),  # left marked bay
        Box(0.750, 1.750, 2.535, 3.535),    # right marked bay
    ]
    return cars, slots


def simulate_park(out_path: str, prefer_side: str = "right") -> dict:
    cars, slots = _parking_obstacles()
    tank = TankState(x=0.0, y=-1.0, theta=math.pi / 2)
    controller = ParkingController(prefer_side=prefer_side, live=False)
    dt = 0.05
    phases = []

    for _ in range(1500):
        readings = sense(tank, cars, SENSOR_ANGLES, max_range=5.0)
        cmd = controller.compute(readings)
        phases.append(cmd.phase)
        tank.pose_step(cmd.left, cmd.right, dt)
        if cmd.phase in ("done", "missed"):
            break

    fig, ax = plt.subplots(figsize=(6.5, 8))
    for box in cars:
        ax.add_patch(
            plt.Rectangle(
                (box.xmin, box.ymin),
                box.xmax - box.xmin,
                box.ymax - box.ymin,
                color="0.35",
            )
        )
    for box in slots:
        ax.add_patch(
            plt.Rectangle(
                (box.xmin, box.ymin),
                box.xmax - box.xmin,
                box.ymax - box.ymin,
                fill=False,
                ec="tab:green",
                lw=2,
                label="parking bay" if box is slots[0] else None,
            )
        )
    xs = [p[0] for p in tank.history]
    ys = [p[1] for p in tank.history]
    ax.plot(xs, ys, "b-", lw=2, label="tank path")
    ax.plot(xs[0], ys[0], "go", label="start")
    ax.plot(xs[-1], ys[-1], "ro", label="end")

    def _draw_pose(pose: tuple[float, float, float], color: str, lw: float = 1.5) -> None:
        # Rectangle + nose mark so heading / non-holonomic motion is visible.
        px, py, th = pose
        c, s = math.cos(th), math.sin(th)
        corners = np.array(
            [
                [-tank.length / 2, -tank.width / 2],
                [tank.length / 2, -tank.width / 2],
                [tank.length / 2, tank.width / 2],
                [-tank.length / 2, tank.width / 2],
                [-tank.length / 2, -tank.width / 2],
            ]
        )
        rot = corners @ np.array([[c, s], [-s, c]])
        ax.plot(rot[:, 0] + px, rot[:, 1] + py, color=color, lw=lw)
        nose = 0.55 * tank.length
        ax.plot(
            [px, px + nose * c],
            [py, py + nose * s],
            color=color,
            lw=lw,
            solid_capstyle="round",
        )

    # Sample poses along the path (including spin-in-place turn_in).
    end = tank.history[-1]
    n = len(tank.history)
    step = max(1, n // 18)
    for i in range(0, n, step):
        _draw_pose(tank.history[i], color="0.55", lw=1.0)
    _draw_pose(end, color="r", lw=2.0)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(f"Exercise 2 – fuzzy parking (prefer={prefer_side})")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

    def overlaps(slot: Box, pose: tuple[float, float, float]) -> bool:
        # Tank centre must sit inside a modestly expanded marked bay.
        px, py, _th = pose
        return (
            slot.xmin - 0.15 <= px <= slot.xmax + 0.15
            and slot.ymin - 0.15 <= py <= slot.ymax + 0.15
        )

    target = slots[0] if prefer_side == "left" else slots[1]
    parked = overlaps(target, end)
    return {
        "parked_in_slot": parked,
        "final_pose": end,
        "phases": phases,
        "steps": len(phases),
        "phase_counts": {p: phases.count(p) for p in sorted(set(phases))},
    }


def plot_membership(out_path: str) -> None:
    """Visualise the Exercise 1 membership functions."""
    import skfuzzy as fuzz

    x_d = np.arange(0, 10.01, 0.05)
    x_v = np.arange(0, 10.01, 0.05)

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=False)
    axes[0].plot(x_d, fuzz.trapmf(x_d, [0.0, 0.0, 0.4, 1.0]), label="very_close")
    axes[0].plot(x_d, fuzz.trimf(x_d, [0.5, 1.5, 3.0]), label="close")
    axes[0].plot(x_d, fuzz.trimf(x_d, [2.0, 4.0, 6.0]), label="medium")
    axes[0].plot(x_d, fuzz.trapmf(x_d, [5.0, 7.0, 10.0, 10.0]), label="far")
    axes[0].set_title("Distance memberships")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(x_v, fuzz.trapmf(x_v, [0.0, 0.0, 1.0, 3.0]), label="slow")
    axes[1].plot(x_v, fuzz.trimf(x_v, [2.0, 5.0, 8.0]), label="medium")
    axes[1].plot(x_v, fuzz.trapmf(x_v, [6.0, 8.0, 10.0, 10.0]), label="fast")
    axes[1].set_title("Velocity memberships")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    ctrl = StopController()
    grid_d = np.linspace(0.2, 9.5, 40)
    grid_v = np.linspace(0.0, 10.0, 40)
    Z = np.zeros((len(grid_v), len(grid_d)))
    for i, v in enumerate(grid_v):
        for j, d in enumerate(grid_d):
            Z[i, j] = ctrl.compute(d, v)
    im = axes[2].contourf(grid_d, grid_v, Z, levels=12, cmap="viridis")
    fig.colorbar(im, ax=axes[2], label="target velocity")
    axes[2].set_xlabel("distance [m]")
    axes[2].set_ylabel("velocity")
    axes[2].set_title("Fuzzy control surface (Exercise 1)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    os.makedirs(RESULTS, exist_ok=True)
    print("Building membership / control-surface plot…")
    plot_membership(os.path.join(RESULTS, "ex1_membership.png"))

    print("Simulating Exercise 1…")
    r1 = simulate_stop(os.path.join(RESULTS, "ex1_stop_simulation.png"))
    print(r1)

    print("Simulating Exercise 2…")
    r2 = simulate_park(os.path.join(RESULTS, "ex2_park_simulation.png"), prefer_side="right")
    print(r2)

    summary = os.path.join(RESULTS, "summary.txt")
    with open(summary, "w", encoding="utf-8") as f:
        f.write("Lab 4 – offline validation of fuzzy controllers\n")
        f.write("=" * 50 + "\n\n")
        f.write("Exercise 1 (stop before wall)\n")
        f.write(f"  stopped           : {r1['stopped']}\n")
        f.write(f"  final distance    : {r1['final_distance']:.3f} m\n")
        f.write(f"  steps             : {r1['steps']}\n")
        f.write(f"  path end (x,y)    : {r1['path_end']}\n\n")
        f.write("Exercise 2 (parking)\n")
        f.write(f"  parked_in_slot    : {r2['parked_in_slot']}\n")
        f.write(f"  final pose        : {r2['final_pose']}\n")
        f.write(f"  steps             : {r2['steps']}\n")
        f.write(f"  last phase        : {r2['phases'][-1] if r2['phases'] else None}\n")
    print("Wrote", summary)


if __name__ == "__main__":
    main()
