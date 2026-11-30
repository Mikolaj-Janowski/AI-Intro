"""Snapshot tank pose + sensors from the live parking scene."""
from __future__ import annotations

import sys
import time

import vrep

SENSOR_NAMES = ["EN", "ES", "NE", "NW", "SE", "SW", "WN", "WS"]


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> None:
    vrep.simxFinish(-1)
    cid = vrep.simxStart("127.0.0.1", 19999, True, True, 3000, 5)
    log(f"cid={cid}")
    if cid == -1:
        sys.exit("connect failed")

    log(f"startSim={vrep.simxStartSimulation(cid, vrep.simx_opmode_blocking)}")
    time.sleep(0.3)

    handles = {}
    for n in SENSOR_NAMES:
        name = f"Proximity_sensor_{n}"
        ec, h = vrep.simxGetObjectHandle(cid, name, vrep.simx_opmode_blocking)
        log(f"sensor {name}: ec={ec} h={h}")
        if ec == 0:
            handles[n] = h

    body = None
    for name in ("dr12", "DR12", "tank", "Tank", "Pioneer_p3dx"):
        ec, h = vrep.simxGetObjectHandle(cid, name, vrep.simx_opmode_blocking)
        log(f"body try {name}: ec={ec} h={h}")
        if ec == 0:
            body = h
            break

    if handles:
        for h in handles.values():
            vrep.simxReadProximitySensor(cid, h, vrep.simx_opmode_streaming)
        time.sleep(0.2)
        for i in range(6):
            parts = []
            for n, h in handles.items():
                err, det, point, _, _ = vrep.simxReadProximitySensor(
                    cid, h, vrep.simx_opmode_buffer
                )
                if err == 0 and det:
                    d = float((point[0] ** 2 + point[1] ** 2 + point[2] ** 2) ** 0.5)
                else:
                    d = 5.0
                parts.append(f"{n}={d:.2f}")
            pose = ""
            if body is not None:
                ec, pos = vrep.simxGetObjectPosition(cid, body, -1, vrep.simx_opmode_blocking)
                ec2, ori = vrep.simxGetObjectOrientation(cid, body, -1, vrep.simx_opmode_blocking)
                if ec == 0:
                    pose = f" pos=({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}) yaw={ori[2]:.2f}"
            log(f"t{i}{pose} | " + " ".join(parts))
            time.sleep(0.1)

    ec, shapes = vrep.simxGetObjects(cid, vrep.sim_object_shape_type, vrep.simx_opmode_blocking)
    log(f"shapes ec={ec} n={len(shapes or [])}")
    rows = []
    for h in shapes or []:
        ec, pos = vrep.simxGetObjectPosition(cid, h, -1, vrep.simx_opmode_blocking)
        if ec != 0:
            continue
        mins, maxs = [], []
        ok = True
        for p in range(15, 21):
            e, v = vrep.simxGetObjectFloatParameter(cid, h, p, vrep.simx_opmode_blocking)
            if e != 0:
                ok = False
                break
            (mins if p < 18 else maxs).append(v)
        if not ok:
            continue
        sx, sy, sz = maxs[0] - mins[0], maxs[1] - mins[1], maxs[2] - mins[2]
        if min(sx, sy) < 0.25 or max(sx, sy) > 10 or abs(pos[2]) > 2.5:
            continue
        rows.append((round(pos[1], 2), round(pos[0], 2), sx, sy, sz, pos[0], pos[1], pos[2]))
    rows.sort()
    for _, _, sx, sy, sz, x, y, z in rows:
        log(f"shape x={x:6.2f} y={y:6.2f} z={z:5.2f} size=({sx:4.2f},{sy:4.2f},{sz:4.2f})")

    vrep.simxFinish(cid)
    log("done")


if __name__ == "__main__":
    main()
