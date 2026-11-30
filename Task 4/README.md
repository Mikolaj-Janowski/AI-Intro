# Laboratory 4 – Fuzzy Control in V-REP

Introduction to Artificial Intelligence – Lab 4.

## Task

From `IAI_4.docx`:

1. **Exercise 1** – Using `car_and_building.ttt`, implement a **fuzzy system** with
   distance and velocity inputs that stops the tank before it hits the wall
   (`scikit-fuzzy`).
2. **Exercise 2** – Using `parking_tank.ttt` / `Lab4/parking_tank.ttt`, implement a
   **fuzzy system** with distance-sensor inputs that parks the tank in a marked
   bay (`scikit-fuzzy`).

## Layout

| Path | Purpose |
|------|---------|
| `Lab4/lab.ipynb` | Starter notebook (sensor demo) |
| `Lab4/lab_solutions.ipynb` | Solution notebook for both exercises |
| `Lab4/fuzzy_stop.py` | Exercise 1 fuzzy controller |
| `Lab4/fuzzy_park.py` | Exercise 2 fuzzy parking controller |
| `Lab4/exercise1_stop.py` | Standalone V-REP runner for Exercise 1 |
| `Lab4/exercise2_park.py` | Standalone V-REP runner for Exercise 2 |
| `Lab4/simulate_2d.py` | Offline 2-D validation (no V-REP required) |
| `Lab4/tank.py`, `vrep.py`, `remoteApi.dll` | Remote API helpers shipped with the lab |
| `car_and_building.ttt` | Scene for Exercise 1 |
| `Lab4/parking_tank.ttt` | Scene for Exercise 2 |
| `results/` | Membership plots + offline simulation figures |

`lab4_solution/` mirrors the same Python modules for convenience.

## Setup

```powershell
pip install -r requirements.txt
```

**CoppeliaSim Edu V4.10.0** is installed at:

`C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu\coppeliaSim.exe`

(Installer saved under `%USERPROFILE%\Downloads\CoppeliaSim\`.)

Legacy remote API listens on ports **19997** and **19999**. The lab clients use
**19999**. `Lab4/remoteApi.dll` was updated to the 64-bit CoppeliaSim build
(original kept as `remoteApi.dll.bak_lab`).

## Run offline validation (no simulator)

```powershell
cd "Lab4"
python run_validation.py
```

This writes figures into `results/`:

- `ex1_membership.png` – membership functions + control surface
- `ex1_stop_simulation.png` – tank stops in front of the building
- `ex2_park_simulation.png` – tank parks in the right marked bay
- `summary.txt` – numeric summary

## Run with V-REP

### Exercise 1

1. Open `car_and_building.ttt` and start the simulation.
2. From `Lab4/`:

```powershell
python exercise1_stop.py
```

### Exercise 2

1. Open `Lab4/parking_tank.ttt` and start the simulation.
2. From `Lab4/`:

```powershell
python exercise2_park.py
```

Or step through `Lab4/lab_solutions.ipynb`.

## Design notes

### Exercise 1

- **Inputs:** front proximity distance \\([0,10]\\,\\mathrm{m}\\), commanded speed \\([0,10]\\).
- **Output:** target wheel speed.
- **Rules:** far → accelerate; medium → cruise; close/fast → brake; very close → stop.
- Hard safety cutoff at \\(0.55\\,\\mathrm{m}\\).

### Exercise 2

- **Sensors:** `EN, ES, NE, NW, SE, SW, WN, WS` (5 m range).
- **Fuzzy systems:** cruise speed, side avoidance, slot entry (depth + alignment).
- **FSM phases:** `cruise → align → turn_in → enter → settle → done`.
- Default `prefer_side='right'` targets the marked bay between `car1` and `car2`
  (the clearer opening in `parking_tank.ttt`).

## Results (offline)

| Check | Result |
|-------|--------|
| Exercise 1 stopped before wall | yes (~0.55 m remaining) |
| Exercise 2 parked in marked bay | yes (right bay) |
