"""Read car0..car7 pose from the live scene and print world AABBs."""
from __future__ import annotations

import math
import sys
import time

import vrep


def main() -> None:
    vrep.simxFinish(-1)
    cid = vrep.simxStart("127.0.0.1", 19999, True, True, 4000, 5)
    print(f"cid={cid}", flush=True)
    if cid < 0:
        sys.exit("connect failed – start the sim in CoppeliaSim")

    # Scene may already be running; ignore start errors.
    vrep.simxStartSimulation(cid, vrep.simx_opmode_blocking)
    time.sleep(0.3)

    print("name,x,y,z,gamma_deg,wx,wy,xmin,xmax,ymin,ymax", flush=True)
    for i in range(8):
        name = f"car{i}"
        ec, h = vrep.simxGetObjectHandle(cid, name, vrep.simx_opmode_blocking)
        if ec != 0:
            print(f"{name},HANDLE_FAIL,{ec}", flush=True)
            continue
        ec, pos = vrep.simxGetObjectPosition(cid, h, -1, vrep.simx_opmode_blocking)
        ec2, ori = vrep.simxGetObjectOrientation(cid, h, -1, vrep.simx_opmode_blocking)
        mins, maxs = [], []
        ok = True
        for p in range(15, 21):
            e, v = vrep.simxGetObjectFloatParameter(cid, h, p, vrep.simx_opmode_blocking)
            if e != 0:
                ok = False
                break
            (mins if p < 18 else maxs).append(v)
        if not ok or ec != 0 or ec2 != 0:
            print(f"{name},PARAM_FAIL", flush=True)
            continue
        yaw = ori[2]
        c, s = math.cos(yaw), math.sin(yaw)
        corners = [
            (mins[0], mins[1]),
            (mins[0], maxs[1]),
            (maxs[0], mins[1]),
            (maxs[0], maxs[1]),
        ]
        world = [(pos[0] + c * lx - s * ly, pos[1] + s * lx + c * ly) for lx, ly in corners]
        xs, ys = zip(*world)
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        print(
            f"{name},{pos[0]:.4f},{pos[1]:.4f},{pos[2]:.4f},"
            f"{math.degrees(yaw):.2f},{x1-x0:.3f},{y1-y0:.3f},"
            f"{x0:.3f},{x1:.3f},{y0:.3f},{y1:.3f}",
            flush=True,
        )

    vrep.simxFinish(cid)
    print("done", flush=True)


if __name__ == "__main__":
    main()
