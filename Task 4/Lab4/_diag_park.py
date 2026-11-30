import math
from simulate_2d import TankState, sense, SENSOR_ANGLES, _parking_obstacles
from fuzzy_park import ParkingController

cars, slots = _parking_obstacles()
print("CARS:")
for i, c in enumerate(cars):
    print(i, c)
print("SLOTS:")
for s in slots:
    print(s)

for side in ("left", "right"):
    print(f"\n=== {side.upper()} ===")
    tank = TankState(x=0.0, y=-1.0, theta=math.pi / 2)
    ctrl = ParkingController(prefer_side=side)
    for step in range(900):
        r = sense(tank, cars, SENSOR_ANGLES, 5.0)
        prev = ctrl.phase
        cmd = ctrl.compute(r)
        if step % 30 == 0 or cmd.phase != prev:
            b, o = ctrl._side_thresholds()
            sf = r["WN"] if side == "left" else r["EN"]
            sr = r["WS"] if side == "left" else r["ES"]
            print(
                f"step={step:3d} x={tank.x:5.2f} y={tank.y:5.2f} th={tank.theta:5.2f} "
                f"ph={cmd.phase:8s} sf={sf:4.2f} sr={sr:4.2f} "
                f"base={ctrl._side_baseline} blk={b:.2f} op={o:.2f} "
                f"blocked={ctrl._side_was_blocked} gap={ctrl._gap_ticks}"
            )
        if cmd.phase in ("done", "missed"):
            print("END", cmd.phase, "at", tank.x, tank.y, tank.theta)
            break
        tank.pose_step(cmd.left, cmd.right, 0.05)
    else:
        print("timeout at", tank.x, tank.y, ctrl.phase)
