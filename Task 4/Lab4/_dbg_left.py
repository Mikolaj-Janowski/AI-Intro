import math

from fuzzy_park import ParkingController
from simulate_2d import SENSOR_ANGLES, TankState, _parking_obstacles, sense

cars, slots = _parking_obstacles()
tank = TankState(x=0.0, y=-1.0, theta=math.pi / 2)
c = ParkingController(prefer_side="left")
dt = 0.05
print("i,y,x,th,front,wa,wb,phase")
for i in range(1500):
    r = sense(tank, cars, SENSOR_ANGLES, max_range=5.0)
    cmd = c.compute(r)
    front = min(r["NE"], r["NW"])
    wa, wb = min(r["WN"], r["WS"]), min(r["EN"], r["ES"])
    if cmd.phase != "cruise" or i % 20 == 0:
        print(
            f"{i},{tank.y:.3f},{tank.x:.3f},{math.degrees(tank.theta):.1f},"
            f"{front:.2f},{wa:.2f},{wb:.2f},{cmd.phase}"
        )
    tank.pose_step(cmd.left, cmd.right, dt)
    if cmd.phase in ("done", "missed"):
        print("END", tank.history[-1], "slot", slots[0])
        break
