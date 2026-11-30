import math

from fuzzy_park import ParkingController
from simulate_2d import SENSOR_ANGLES, TankState, _parking_obstacles, sense

cars, slots = _parking_obstacles()
for side in ("right", "left"):
    tank = TankState(x=0.0, y=-1.0, theta=math.pi / 2)
    c = ParkingController(prefer_side=side)
    dt = 0.05
    print("====", side)
    for i in range(1500):
        r = sense(tank, cars, SENSOR_ANGLES, max_range=5.0)
        prev = c.phase
        cmd = c.compute(r)
        interesting = (
            cmd.phase != prev
            or i % 40 == 0
            or cmd.phase in ("align", "turn_in", "enter", "done", "missed")
        )
        if interesting:
            sf = r["WN"] if side == "left" else r["EN"]
            sr = r["WS"] if side == "left" else r["ES"]
            print(
                f"{i:4d} y={tank.y:6.2f} x={tank.x:6.2f} ph={cmd.phase:7s} "
                f"sf={sf:4.2f} sr={sr:4.2f} base={c._side_baseline} "
                f"blocked={c._side_was_blocked} gap={c._gap_ticks}"
            )
        tank.pose_step(cmd.left, cmd.right, dt)
        if cmd.phase in ("done", "missed"):
            slot = slots[0 if side == "left" else 1]
            print("END", tank.history[-1], "slot", slot)
            break
