"""Shared helpers for talking to the V-REP / CoppeliaSim remote API."""

from __future__ import annotations

import sys
import time

import numpy as np

import vrep
from tank import Tank


SENSOR_NAMES = ["EN", "ES", "NE", "NW", "SE", "SW", "WN", "WS"]


def connect(host: str = "127.0.0.1", port: int = 19999, timeout_ms: int = 5000) -> int:
    vrep.simxFinish(-1)
    client_id = vrep.simxStart(host, port, True, True, timeout_ms, 5)
    if client_id == -1:
        sys.exit(
            "Could not connect to the remote API server.\n"
            "Open the scene in V-REP / CoppeliaSim, start the simulation "
            "(the scene script starts the remote API on port 19999), then rerun."
        )
    print("Connected to remote API server")
    return client_id


def get_handles(client_id: int, names: list[str], prefix: str = "Proximity_sensor_") -> list[int]:
    handles = []
    for name in names:
        err, handle = vrep.simxGetObjectHandle(
            client_id, prefix + name, vrep.simx_opmode_blocking
        )
        if err != 0:
            raise RuntimeError(f"Failed to get handle for {prefix + name} (err={err})")
        handles.append(handle)
    return handles


def stream_proximity(client_id: int, handles: list[int]) -> None:
    for handle in handles:
        vrep.simxReadProximitySensor(client_id, handle, vrep.simx_opmode_streaming)
    time.sleep(0.1)


def read_distances(
    client_id: int,
    names: list[str],
    handles: list[int],
    max_range: float,
) -> dict[str, float]:
    readings: dict[str, float] = {}
    for name, handle in zip(names, handles):
        err, detected, point, _, _ = vrep.simxReadProximitySensor(
            client_id, handle, vrep.simx_opmode_buffer
        )
        if err == 0 and detected:
            readings[name] = float(np.linalg.norm(point))
        else:
            readings[name] = float(max_range)
    return readings


def make_tank(client_id: int) -> Tank:
    return Tank(client_id)
