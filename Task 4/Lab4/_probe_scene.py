"""Probe parking_tank.ttt object positions via remote API."""
from __future__ import annotations

import vrep
from vrep_common import connect

cid = connect()
vrep.simxStartSimulation(cid, vrep.simx_opmode_blocking)

ec, handles = vrep.simxGetObjects(cid, vrep.sim_object_shape_type, vrep.simx_opmode_blocking)
print("shapes", ec, len(handles or []))

for h in handles or []:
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
    sx = maxs[0] - mins[0]
    sy = maxs[1] - mins[1]
    sz = maxs[2] - mins[2]
    if min(sx, sy) < 0.25 or max(sx, sy) > 10:
        continue
    wx0, wx1 = pos[0] + mins[0], pos[0] + maxs[0]
    wy0, wy1 = pos[1] + mins[1], pos[1] + maxs[1]
    print(
        f"h={h:4d} z={pos[2]:5.2f} size=({sx:5.2f},{sy:5.2f},{sz:5.2f}) "
        f"xy=[{wx0:6.2f},{wx1:6.2f}] x [{wy0:6.2f},{wy1:6.2f}]"
    )

vrep.simxStopSimulation(cid, vrep.simx_opmode_blocking)
vrep.simxFinish(cid)
