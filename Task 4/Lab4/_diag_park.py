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

tank = TankState(x=0.0, y=-1.0, theta=math.pi / 2)
ctrl = ParkingController(prefer_side="left")
for step in range(400):
    r = sense(tank, cars, SENSOR_ANGLES, 5.0)
    cmd = ctrl.compute(r)
    if step % 20 == 0 or cmd.phase != "cruise":
        print(
            f"y={tank.y:5.2f} phase={cmd.phase:8s} "
            f"WN={r['WN']:4.2f} WS={r['WS']:4.2f} EN={r['EN']:4.2f} ES={r['ES']:4.2f} "
            f"blocked={ctrl._side_was_blocked} gap={ctrl._gap_ticks}"
        )
    if cmd.phase != "cruise":
        print("left left cruise at", tank.x, tank.y)
        break
    tank.pose_step(cmd.left, cmd.right, 0.05)
else:
    print("never left cruise")

print("--- RIGHT ---")
tank = TankState(x=0.0, y=-1.0, theta=math.pi / 2)
ctrl = ParkingController(prefer_side="right")
for step in range(600):
    r = sense(tank, cars, SENSOR_ANGLES, 5.0)
    prev = ctrl.phase
    cmd = ctrl.compute(r)
    if cmd.phase != prev or cmd.phase in ("turn_in", "enter", "settle", "done") and step % 10 == 0:
        print(
            f"step={step} x={tank.x:5.2f} y={tank.y:5.2f} th={tank.theta:5.2f} "
            f"phase={cmd.phase:8s} EN={r['EN']:4.2f} ES={r['ES']:4.2f} "
            f"WN={r['WN']:4.2f} WS={r['WS']:4.2f} NE={r['NE']:4.2f} NW={r['NW']:4.2f}"
        )
    if cmd.phase == "done":
        print("DONE at", tank.x, tank.y, tank.theta)
        break
    tank.pose_step(cmd.left, cmd.right, 0.05)
