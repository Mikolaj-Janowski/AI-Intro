# Laboratory 4 — Full Code Documentation

This document explains **everything** in `Task 4`: what the assignment asked for,
what a fuzzy controller is and how it decides, what every file is for, and **how
the code of every important function actually works**.

It is written so that you can follow it with almost no robotics or fuzzy-logic
background. Numbers that appear as “offline results” come from running the real
code (`python Lab4/run_validation.py`); geometry numbers come from measuring the
live `parking_tank.ttt` scene.

How to read it:

* Sections 1–3 give the background: the task, the ideas (fuzzy set, membership,
  rule base, defuzzification, FSM, differential-drive tank, proximity sensors)
  and the small amount of Python / libraries needed to read the code.
* Sections 4–5 show the map of the project and how the pieces call each other.
* Sections 6–13 go through every production file and every important function.
* Section 14 follows one offline parking run step by step.
* Sections 15–18: results, design decisions, how to run it, function index, glossary.

Contents:

1. What this project is supposed to do
2. Background from zero: what the words mean
3. The Python and libraries used in this code
4. Folder map
5. Big picture: how the pieces work together
6. `Lab4/fuzzy_stop.py` — Exercise 1 fuzzy stop controller
7. `Lab4/fuzzy_park.py` — Exercise 2 fuzzy parking controller + FSM
8. `Lab4/simulate_2d.py` — offline kinematic world + plots
9. `Lab4/vrep_common.py` — talking to CoppeliaSim
10. `Lab4/tank.py` — remote-API tank driver
11. `Lab4/exercise1_stop.py` / `exercise2_park.py` — live runners
12. `Lab4/run_validation.py` — offline batch that writes `results/`
13. Vendor / helper files (`vrep.py`, `vrepConst.py`, measurements, debug scripts)
14. One parking manoeuvre followed through the code
15. How we know it works
16. Why it was done this way (questions and answers)
17. How to run it
18. Index of every important function
19. Glossary

---

# 1. What this project is supposed to do

## 1.1 The assignment

`IAI_4.docx` contains two exercises:

> **Exercise 1.** Using the provided simulation in V-REP, implement a fuzzy system
> with distance and velocity sensors as inputs that will allow the tank to stop
> before hitting the wall. Make use of scikit-fuzzy library.

> **Exercise 2.** Using the provided simulation in V-REP, implement a fuzzy system
> with distance sensors as inputs that will allow the tank to park in the places
> marked. Make use of scikit-fuzzy library.

“V-REP” here means **CoppeliaSim** (the current name of the same simulator). The
lab ships scenes `car_and_building.ttt` (Exercise 1) and `Lab4/parking_tank.ttt`
(Exercise 2).

## 1.2 What the program does, in one paragraph

A tracked tank robot in a 3-D simulator has proximity sensors that report how far
the nearest obstacle is in several directions. For Exercise 1, a **fuzzy
controller** looks at “how far is the wall?” and “how fast am I going?” and
outputs a target wheel speed that slows the tank and stops it about half a metre
before the building. For Exercise 2, three small fuzzy systems plus a **finite
state machine** (cruise → align → turn-in → enter → settle) watch eight side and
front sensors, find a gap between parked cars, spin the tank 90°, drive into the
marked bay, and stop. The same controllers also run in an **offline 2-D
simulator** that does not need CoppeliaSim, so you can plot and check behaviour
quickly. Offline validation currently reports: Exercise 1 stops at ~0.55 m;
Exercise 2 parks in both the right and left marked bays.

## 1.3 Each requirement and where it is fulfilled

| requirement in the assignment | how the code fulfils it | where |
|---|---|---|
| Exercise 1: fuzzy system | scikit-fuzzy antecedents / consequent / rules / Mamdani inference | `fuzzy_stop.build_stop_system` |
| Exercise 1: distance + velocity inputs | front proximity [m] and commanded speed | `StopController.compute`, `exercise1_stop.main` |
| Exercise 1: stop before wall | soft fuzzy braking + hard cutoff at 0.55 m | `StopController.compute` |
| Exercise 1: scikit-fuzzy | `import skfuzzy`, `skfuzzy.control` | `fuzzy_stop.py` |
| Exercise 2: fuzzy system with distance sensors | three fuzzy subsystems (cruise, avoid, slot) fed by 8 proximity readings | `fuzzy_park.py` |
| Exercise 2: park in marked places | FSM hunts the gap, turns in, drives into bay pad | `ParkingController.compute` |
| Exercise 2: scikit-fuzzy | same library | `fuzzy_park.py` |
| Live V-REP / CoppeliaSim | remote API on port 19999 | `vrep_common.connect`, `exercise*_*.py` |

Extra (not required by the brief, but part of this solution):

* Offline 2-D validation with plots under `results/`
* Prefer-left / prefer-right CLI for Exercise 2
* Scene geometry measured from the live `parking_tank.ttt` cars

---

# 2. Background from zero: what the words mean

## 2.1 Sensors, distance, velocity

* A **proximity sensor** in CoppeliaSim shoots an invisible ray (or a narrow cone)
  and returns the distance to the first hit, or “nothing” up to a maximum range.
* In Exercise 1 there is one front sensor named `Proximity_sensor` (range 10 m).
* In Exercise 2 there are eight sensors named
  `Proximity_sensor_EN`, `_ES`, `_NE`, `_NW`, `_SE`, `_SW`, `_WN`, `_WS`
  (range 5 m). The two-letter codes are compass-ish relative to the tank:
  **N**ear the nose, **S**tern, **E**ast / **W**est of the body.
* **Velocity** in Exercise 1 is not a separate physical speedometer. The lab
  uses the **commanded** left/right wheel speeds as a stand-in for “how hard am
  I currently driving.”

## 2.2 What “fuzzy” means here

Classical logic is crisp: a distance is either “close” or not. **Fuzzy logic**
allows a distance to be *partly* close and *partly* medium at the same time.

* A **membership function** maps a real number (e.g. 1.2 m) to a degree of
  membership in \[0, 1\] for a linguistic label such as `close`.
* A **rule** looks like: “IF distance is close AND velocity is fast THEN target
  is stop.”
* Several rules can fire at once. Their outputs are blended
  (**aggregation**) and turned back into one number
  (**defuzzification**, usually centroid). That number is the control command.

You do **not** write an `if distance < 1.0: stop` tree with dozens of brittle
thresholds. You draw soft overlapping sets and a short rule table; scikit-fuzzy
does the arithmetic.

## 2.3 Membership shapes used in this lab

* **`trimf` (triangular):** three points `[left, peak, right]`. Membership rises
  linearly to 1 at the peak and falls to 0.
* **`trapmf` (trapezoidal):** four points `[a, b, c, d]`. Flat top of membership
  1 between `b` and `c`. Used for “very close” / “far” / “stop” style labels that
  should stay fully true over a range.

Example from Exercise 1: `distance["close"] = trimf(..., [0.5, 1.5, 3.0])`
means “fully close” at 1.5 m, and partially close from 0.5 m to 3.0 m.

## 2.4 Mamdani fuzzy inference (what scikit-fuzzy runs)

For each control step:

1. **Fuzzify** crisp inputs → membership degrees for every label.
2. **Activate rules** (AND usually means minimum or product of degrees).
3. **Clip / scale** each rule’s output membership by its activation.
4. **Aggregate** all clipped output sets into one fuzzy set.
5. **Defuzzify** (centroid) → one crisp output (target speed or turn).

The code never implements these five steps by hand; it builds a
`ControlSystem`, wraps it in `ControlSystemSimulation`, sets
`sim.input[...]`, calls `sim.compute()`, and reads `sim.output[...]`.

## 2.5 Finite state machine (FSM)

Exercise 2 is too sequential for one fuzzy table alone (“first find a gap, then
turn, then enter”). A **finite state machine** keeps a current **phase** string
and switches phases when conditions hold:

```
cruise → align → turn_in → enter → settle → done
                                              ↘ missed
```

Inside each phase, fuzzy systems still choose continuous speeds/turns. The FSM
chooses *which* behaviour is allowed right now.

## 2.6 Differential-drive / tank kinematics (not “pencil on paper”)

The tank has left and right tracks. It is **non-holonomic**:

* Average track speed → motion **along the current heading**
* Difference of track speeds → **yaw rate**
* Opposite tracks → spin roughly in place
* It **cannot** slide sideways or instantly point velocity in an arbitrary
  direction

Offline, `TankState.pose_step` integrates:

```
v     = 0.5 * (v_left + v_right)
omega = (v_right - v_left) / (2 * track)
x    += v * cos(theta) * dt
y    += v * sin(theta) * dt
theta += omega * dt
```

Live CoppeliaSim uses the same idea through joint target velocities on the
tracks (`tank.py`).

## 2.7 Axis-aligned boxes and ray casting (offline sensing)

In the 2-D simulator, cars and the wall are rectangles (`Box`). Each “sensor” is
a ray from a point slightly ahead of the tank centre, in a fixed body-frame
angle. `ray_box_distance` returns the distance to the first box hit, or
`max_range` if nothing is hit. That mimics proximity sensors without physics.

## 2.8 Why left and right parking are different

In `parking_tank.ttt` (measured live):

* **Right** cars are **vertical** (long along Y). Face of the column ≈ x = 1.01 m.
  Gap between car1 and car2 ≈ 2.1 m tall → both angled side rays can clear the
  gap together.
* **Left** cars are **horizontal** (long along X). Face ≈ x = −1.85 m.
  Gap between car5 and car6 ≈ **0.96 m** tall → from the corridor centre the two
  angled side rays land ~1.5 m apart on that face, so they almost never both
  “see open” at once. Offline left therefore uses a **timed curb commit**;
  live left watches **NW jump to max-range** near y≈2.25 (south half of the
  pad) then holds a few ticks into the bay centre. Enter is open-loop straight.

---

# 3. The Python and libraries used in this code

| piece | role |
|---|---|
| `numpy` | arrays for membership universes; clipping |
| `scikit-fuzzy` (`skfuzzy`) | membership functions, rule bases, inference |
| `matplotlib` | offline plots under `results/` |
| `vrep` / `remoteApi.dll` | CoppeliaSim legacy remote API client |
| `dataclasses` | `Box`, `TankState`, `WheelCommand` |
| `argparse` | `--side left/right` for Exercise 2 |

No neural networks, no learning. Controllers are hand-designed fuzzy systems.

---

# 4. Folder map

```
Task 4/
├── IAI_4.docx                 # assignment text
├── README.md                  # short how-to
├── DOCUMENTATION.md           # this file
├── car_and_building.ttt       # Exercise 1 scene
├── requirements.txt
├── results/                   # offline figures + summary.txt
│   ├── ex1_membership.png
│   ├── ex1_stop_simulation.png
│   ├── ex2_park_left.png
│   ├── ex2_park_right.png
│   ├── ex2_park_simulation.png
│   └── summary.txt
├── Lab4/                      # main code (also mirrored in lab4_solution/)
│   ├── fuzzy_stop.py          # Ex1 controller
│   ├── fuzzy_park.py          # Ex2 controller + FSM
│   ├── simulate_2d.py         # offline world + plots
│   ├── run_validation.py      # batch offline run
│   ├── exercise1_stop.py      # live Ex1
│   ├── exercise2_park.py      # live Ex2
│   ├── vrep_common.py         # connect / sensors
│   ├── tank.py                # track velocity wrapper
│   ├── vrep.py, vrepConst.py, remoteApi.dll
│   ├── parking_tank.ttt       # Ex2 scene
│   ├── requirements.txt
│   ├── commands.txt
│   ├── car_measurements.txt   # measured car boxes
│   └── _live_*.py / _dbg_*.py # development probes (not needed to run labs)
└── lab4_solution/             # synced copy of the Python modules
```

---

# 5. Big picture: how the pieces work together

## 5.1 Exercise 1 data flow

```
CoppeliaSim (or 2-D sim)
        │ front distance
        ▼
StopController.compute(distance, velocity)
        │ scikit-fuzzy rules
        ▼
target wheel speed ──► tank.forward(target)   [live]
                   └─► TankState.pose_step    [offline]
```

## 5.2 Exercise 2 data flow

```
8 proximity distances
        │
        ▼
ParkingController.compute(readings)
   ┌──── fuzzy cruise (forward speed from NE/NW)
   ├──── fuzzy avoid  (turn from left/right sides)
   ├──── fuzzy slot   (speed/turn while entering)
   └──── FSM phase logic (when to turn into bay)
        │
        ▼
WheelCommand(left, right, phase)
        │
        ▼
tank.setVelocity()  or  TankState.pose_step()
```

## 5.3 Offline vs live

| | offline (`simulate_2d`) | live (`exercise*_*.py`) |
|---|---|---|
| world | rectangles + rays | CoppeliaSim physics |
| sensors | `sense()` ray casts | `read_distances()` remote API |
| motion | `TankState.pose_step` | `Tank` joint velocities |
| controller | **same** `StopController` / `ParkingController` | **same** |

That sharing is intentional: tune fuzzy/FSM offline, then run the identical
decision code on the robot.

---

# 6. `Lab4/fuzzy_stop.py` — Exercise 1

**Purpose:** given front distance and current speed, output a target speed that
approaches the wall safely and stops.

## 6.1 `build_stop_system()`

Builds one Mamdani system and returns a `ControlSystemSimulation`.

**Universes** (grids of possible values):

* `distance` ∈ \[0, 10\] m, step 0.05  
* `velocity` ∈ \[0, 10\]  
* `target_velocity` ∈ \[0, 10\]

**Distance labels**

| label | shape | meaning |
|---|---|---|
| `very_close` | trap \[0, 0, 0.4, 1.0\] | almost at the wall |
| `close` | tri \[0.5, 1.5, 3.0\] | braking zone |
| `medium` | tri \[2.0, 4.0, 6.0\] | cruise zone |
| `far` | trap \[5, 7, 10, 10\] | accelerate |

**Velocity labels:** `slow` / `medium` / `fast`.

**Target labels:** `stop` / `slow` / `medium` / `fast`.

**Rules (plain English):**

1. If very close → stop (ignore speed).
2. If close and fast → stop; close and medium/slow → slow.
3. If medium → keep medium target (ease off if you were fast).
4. If far → go fast.

Mechanically: each `ctrl.Rule(...)` is added to a `ControlSystem`;
`ControlSystemSimulation` is the runnable object that holds inputs/outputs.

## 6.2 class `StopController`

### `__init__`

* Builds the fuzzy sim once.
* Sets `stop_distance = 0.55` m — a **crisp safety override** outside the fuzzy
  system. If the sensor says ≤ 0.55 m, output is forced to 0.0 immediately.

### `compute(distance, velocity) -> float`

1. Clip distance to \[0, 10\] and velocity to \[0, 10\] (absolute value).
2. If `distance <= stop_distance`: return `0.0`.
3. Else write inputs into the fuzzy sim, `compute()`, clip output to \[0, 10\],
   return it.

Used by both `exercise1_stop.py` and `simulate_stop()`.

---

# 7. `Lab4/fuzzy_park.py` — Exercise 2

**Purpose:** turn eight distance readings into left/right track commands that
park in a marked bay, preferring left or right.

## 7.1 Constants and helpers

### `SENSOR_NAMES`

`["EN", "ES", "NE", "NW", "SE", "SW", "WN", "WS"]` — must match scene object
suffixes and the offline `SENSOR_ANGLES` keys.

### `_u(hi=5.0)`

Convenience: `np.arange(0, hi+0.05, 0.05)` as the universe for 5 m sensors.

## 7.2 `build_cruise_system()`

**In:** `front` distance (min of NE and NW in the controller).  
**Out:** forward `speed` in roughly \[0, 6\].

Rules: near → stop; mid → slow; far → fast.

Used while cruising the corridor and lightly during align.

## 7.3 `build_avoid_system()`

**In:** `left` and `right` side clearances.  
**Out:** `turn` ∈ \[−2.5, 2.5\] (positive means “need more left-wheel speed” in
the combining formula used later).

Rules: if left is near and right ok → turn right (away from left wall); mirror
for the other side; if both near or both ok → straight.

## 7.4 `build_slot_system()`

**In:** `depth` (front while entering) and `align` (left_wall − right_wall).  
**Out:** `speed` and `turn` for centring in the bay.

Rules: deep → stop; shallow → forward; if aligned left of centre → turn right;
etc.

## 7.5 `WheelCommand` dataclass

Fields: `left`, `right` (track command units), `phase` (string for logging and
FSM).

## 7.6 class `ParkingController`

### `__init__(prefer_side="right", live=False)`

Builds the three fuzzy sims, stores `prefer_side` (`"left"`, `"right"`, or
`"auto"`) and `live` (Coppelia ultrasonics need different gap/turn/enter
timing than the offline AABB ray model), then calls `reset()`.

### `reset()`

Clears FSM phase to `"cruise"` and all counters / flags used for gap detection:

| field | role |
|---|---|
| `_side_baseline` | learned typical distance to the preferred curb of cars |
| `_side_was_blocked` / `_block_ticks` | “we have been driving alongside cars” |
| `_front_seen` / `_in_pulse` / `_gap_ticks` | live gap pulse + hold (right EN leading-edge; left NW-open) |
| `_turn_ticks` / `_enter_ticks` / `_settle_ticks` | timers inside phases |
| `_saw_slot` | honesty flag: did sensors look like a real bay? |
| `_enter_depth_ok` | live: enter ran long enough to reach pad centre |
| `target_side` | which way we decided to turn |

### `_min`, `_clip`

Small utilities: minimum of named sensor readings; clamp wheel commands to
\[−8, 8\].

### `_speed`, `_turn`, `_slot`

Thin wrappers: write fuzzy inputs, `compute()`, return crisp outputs.

### `_side_thresholds()`

From the learned baseline distance to the car column:

* `blocked_at = baseline + 0.35` — “still seeing cars”
* `opened = min(4.5, max(baseline+1.0, 2.2))` — “gap looks open”

Defaults: baseline 1.05 m (right) or 1.85 m (left) before anything is learned.

### `_bay_walls(readings)`

After the tank has turned into the bay, “left” and “right” relative to the tank
should see the cars that bound the slot. Returns
`(min(WN,WS), min(EN,ES))`.

### `_live_in_bay` (live only)

Credit the pad only for a real flank pair after a full enter
(right: `WN`+`ES`; left: `WN`+`EN`). Corridor scrapes alone do not count.
Combined with `_enter_depth_ok` so a mouth sighting cannot declare PARKED.
Turn-in is **fixed-duration** on purpose — a sensor early-exit matched the
north-facing curb (EN≈1.1 m) and aborted the spin too early.

### `compute(readings) -> WheelCommand` — the heart

**Common preamble**

1. Ensure every sensor name exists; clip each reading to \[0.05, 5.0\].
2. `front = min(NE, NW)`, `left = min(WN, WS)`, `right = min(EN, ES)`.
3. Pick the preferred curb’s forward/rear side rays:
   * left prefer → watch `WN` (front) and `WS` (rear)
   * right prefer → watch `EN` and `ES`
4. `lot_alive = min(front,left,right) < 4.0` rejects the “sim stopped → every
   sensor reads 5 m” false gap.

#### Phase `cruise`

Goal: drive up the corridor, keep clear of cars, detect the parking gap.

1. Soft-learn `_side_baseline` when `watch` is inside a side-specific band
   (left: 1.2–2.6 m; right: 0.5–1.7 m).
2. Count `_block_ticks` while alongside cars.
3. **Gap detection — right (offline):** both side_front and side_rear exceed
   `open_at` for 8 ticks after a blocked stretch (dual-ray clear).
4. **Gap detection — right (live):** EN leading-edge open while ES still blocked,
   then open-loop hold (~28 ticks) into bay centre — live cones almost never
   clear both rays together.
5. **Gap detection — left (offline):** timed curb commit (~95 block-ticks) —
   the 0.96 m bay is not dual-ray visible.
6. **Gap detection — left (live):** `NW` jumps above 3.5 m near y≈2.25 while WN
   still sees the curb; hold ~8 ticks into bay centre (~y=2.5).
7. On commit: set `target_side`, switch to `align`.
8. Every cruise tick: fuzzy speed from front + light fuzzy turn from sides.
   Live also boosts corridor speed once alongside (NE/NW graze otherwise keeps
   the fuzzy speed stuck on “slow”).

#### Phase `align`

Creep straight a short time so the tank sits better in front of the bay mouth
before spinning.

* Offline: left 10 ticks, right 18 ticks.
* Live: much shorter (hold already centred the mouth) — left 6, right 3.
* Or abort early into `turn_in` if `front < 1.05`.

#### Phase `turn_in`

Fixed differential spin (~90°):

* Left bay: `(-spin, +spin)` (counter-clockwise → face west)
* Right bay: `(+spin, -spin)` (clockwise → face east)
* Offline: spin 4.0 for 36 ticks (`track=0.55`).
* Live: spin 5.5 for ~130 (left) / ~155 (right) ticks under
  ``simxSynchronous`` (1 control tick = 1 sim step). Without sync, a fast
  Python loop and a slow debug loop held each command for different sim time
  and the same tick count produced different headings.

#### Phase `enter`

Drive into the bay.

* **Right offline:** fuzzy slot controller; tick + wall heuristics.
* **Right live:** keep driving ≥68 ticks to reach x≈1.25 — flank sight at the
  mouth is not deep enough.
* **Left offline:** constant speed 3.8, zero turn, ~100 ticks (front rays hit
  horizontal car noses early, so front is a bad depth signal).
* **Left live:** constant speed 3.2 for ≥82 ticks to reach x≈−2.4.

#### Phase `settle` (and terminal `done` / `missed`)

Nudge with the slot fuzzy system. Declare:

* **`done`** if `_saw_slot` (and live: `_enter_depth_ok`) with reasonable walls
* **`missed`** if settle times out without that evidence

Honesty matters: tick-only `_saw_slot` used to print PARKED while still in the
corridor. Live now requires both depth and a real flank pair; offline
validation checks the final pose against the chosen bay rectangle.

---

# 8. `Lab4/simulate_2d.py` — offline world

**Purpose:** validate controllers without CoppeliaSim; write PNGs.

## 8.1 `Box`

Axis-aligned rectangle with `contains(x, y)`.

## 8.2 `TankState`

Pose `(x, y, theta)`, geometric size for drawing (`length=1.25`, `width=0.60`
from the live tank body), kinematic `track=0.55` half-track used in
`pose_step` (kept at 0.55 so the timed 36-tick turn_in stays ≈90°).

`history` stores every pose for plotting.

### `pose_step(v_left, v_right, dt)`

Differential-drive integration (section 2.6) with `scale=0.12` mapping command
units into metres/second-ish values that match the lab’s “MaxVel=10” feel.

## 8.3 `SENSOR_ANGLES`

Body-frame angles for the eight Exercise 2 sensors (degrees → radians), matching
the layout comment in `fuzzy_park.py`. Forward is tank +X in the sensor naming
convention; the offline tank starts facing +Y (`theta = π/2`) like in the scene.

## 8.4 `ray_box_distance(ox, oy, dx, dy, box, max_range)`

Standard ray vs AABB slab method:

* Compute entry/exit parameters `t` for x slabs and y slabs
* Intersect the intervals; take the nearest forward hit
* Return `max_range` on miss

## 8.5 `sense(tank, obstacles, angles, max_range)`

For each named angle: cast a ray from a point 0.25 m ahead of the tank centre;
take the minimum distance over all obstacle boxes.

## 8.6 `simulate_stop(out_path)`

1. One wall box approximating the building in `car_and_building.ttt`
2. Tank at origin facing +Y
3. Loop: sense front → `StopController.compute` → drive both tracks with that
   speed until target ≈ 0
4. Plot path + distance/speed curves → PNG
5. Return dict with `final_distance`, `stopped`, `steps`, `path_end`

## 8.7 `_parking_obstacles()`

Returns `(cars, slots)` measured from live `parking_tank.ttt`
(see `car_measurements.txt`):

* 4 vertical right cars, 4 horizontal left cars
* Two green-outlined marked bay pads

## 8.8 `simulate_park(out_path, prefer_side)`

1. Build cars/slots; tank at `(0, -1)` facing +Y
2. Loop up to 1500 steps: `sense` → `ParkingController.compute` → `pose_step`
3. Stop on phase `done` or `missed`
4. Plot cars, bay outlines, path, and **sampled tank footprints with nose marks**
   so non-holonomic heading (including spin-in-place) is visible
5. `parked_in_slot` = final centre inside the **preferred** bay (slightly expanded)

## 8.9 `plot_membership(out_path)`

Three-panel figure for Exercise 1: distance memberships, velocity memberships,
and a contour of the control surface `target = f(distance, velocity)`.

## 8.10 `main()`

Writes membership plot, Ex1 sim, Ex2 (right) sim, and a short `summary.txt`.
`run_validation.py` is the fuller batch entry point (both sides).

---

# 9. `Lab4/vrep_common.py` — CoppeliaSim bridge

## 9.1 `connect(host, port=19999, timeout_ms)`

Closes leftover connections (`simxFinish(-1)`), opens remote API, exits with a
clear message if CoppeliaSim is not listening.

## 9.2 `get_handles(client_id, names, prefix="Proximity_sensor_")`

Resolves each `prefix+name` to a handle; raises if missing.

## 9.3 `stream_proximity` / `read_distances`

Remote API requires a **streaming** kick then **buffer** reads. If a sensor
detects something, distance is the Euclidean norm of the detection point;
otherwise `max_range`.

## 9.4 `make_tank(client_id)`

Constructs the lab’s `Tank` wrapper.

---

# 10. `Lab4/tank.py` — track interface

Provided with the course materials (lightly used as-is).

### `__init__(ID)`

Caches handles for left/right front/back drive joints and side joints `sj_*`.

### `go()` / `stop()`

Enable drive forces / brake mode for the tracks.

### `setVelocity()`

Clamps `leftvelocity` / `rightvelocity` to \[−MaxVel, MaxVel\] and sends target
velocities to the back track joints.

### `forward` / `backward` / `turn_left` / `turn_right`

Convenience helpers. Exercise 1 uses `forward(target)`. Exercise 2 usually sets
`leftvelocity` / `rightvelocity` directly from `WheelCommand` then calls
`setVelocity()`.

---

# 11. Live runners

## 11.1 `exercise1_stop.py`

1. Connect; if `Proximity_sensor` is missing, try to load `car_and_building.ttt`
2. `simxStartSimulation`
3. Loop at 20 Hz: read front distance → fuzzy → `tank.forward` or `tank.stop`
4. Print distance / velocity / target until stopped

## 11.2 `exercise2_park.py`

1. Parse `--side {left,right}` (default right)
2. Connect, start simulation, get all eight sensor handles
3. Loop: `read_distances` → `ParkingController.compute` → apply wheel speeds
4. On `done` print `PARKED`; on `missed` print an honest miss message

---

# 12. `Lab4/run_validation.py`

Offline batch used to regenerate deliverable figures:

1. `plot_membership` → `results/ex1_membership.png`
2. `simulate_stop` → `results/ex1_stop_simulation.png`
3. `simulate_park` for **right** and **left** → `ex2_park_{side}.png`
4. Copy the successful side’s figure to `ex2_park_simulation.png`
5. Write `results/summary.txt`

---

# 13. Vendor / helper files

| file | role |
|---|---|
| `vrep.py` / `vrepConst.py` / `remoteApi.dll` | CoppeliaSim legacy remote API bindings |
| `car_measurements.txt` | recorded car poses / AABBs / bay pads |
| `commands.txt` | short PowerShell cheatsheet |
| `_live_cars.py` | probe: print yaw-aware car boxes from the live scene |
| `_live_snapshot.py`, `_live_left_trace.py`, `_diag_park.py`, `_probe_scene.py` | development diagnostics |
| `_dbg_gap.py`, `_dbg_left.py` | offline FSM/gap debugging traces |
| `lab.ipynb` / `lab_solutions.ipynb` | course notebook wrappers (if present) |
| `lab4_solution/` | mirror of the production modules |

Debug scripts are **not** required to run the exercises; they exist because
scene geometry and gap detection had to be measured and debugged carefully.

---

# 14. One parking manoeuvre followed through the code

Offline **prefer=right** (numbers from `results/summary.txt`):

1. **Cruise (~157 steps).** Tank drives +Y from `(0,−1)`. Right sensors see the
   vertical cars (~1 m). Baseline learns ~1.05–1.3 m. When both EN and ES clear
   the gap between car1 and car2 for 8 ticks, phase → `align` near y ≈ 2.5.
2. **Align (~18 steps).** Creep forward in the gap mouth.
3. **Turn_in (36 steps).** Tracks `(+4, −4)` → ~90° clockwise to face +X.
4. **Enter (~69 steps).** Drive into the bay; side walls of car1/car2 register;
   stop before overshooting past x ≈ 1.75.
5. **Settle → done.** Final pose ≈ `(1.06, 2.83)` inside the right pad
   `[0.75,1.75]×[2.54,3.54]`.

Offline **prefer=left**:

1. Cruise alongside horizontal cars (~1.85–2.0 m on WN).
2. Timed curb commit (~95 block-ticks) near bay centre (~ y = 2.5).
3. Short align, 90° CCW turn_in to face −X.
4. Open-loop enter (~99 ticks at speed 3.8) because front rays falsely “see”
   car noses at ~1.7 m.
5. Done near `(-2.31, 2.28)`, inside the left pad.

Live CoppeliaSim (same FSM, `live=True` timings): right ends ≈ `(1.1, 3.0)` facing
east; left ends ≈ `(−2.2, 2.5)` facing west — both inside the painted pads.

---

# 15. How we know it works

## 15.1 Offline checks (`run_validation.py`)

| check | result (current) |
|---|---|
| Ex1 stopped | `True`, final distance ≈ **0.546 m** |
| Ex2 right `parked_in_slot` | `True`, pose ≈ (1.06, 2.83) |
| Ex2 left `parked_in_slot` | `True`, pose ≈ (−2.31, 2.28) |

## 15.2 Geometry fidelity

Car boxes in `_parking_obstacles()` match live remote-API measurements
(`car_measurements.txt`) with yaw applied — so left cars are wide in X and right
cars are tall in Y, not the mistaken “all the same AABB” probe.

## 15.3 Live CoppeliaSim

`exercise1_stop.py` / `exercise2_park.py` use the **same** controller classes.
Success depends on the correct `.ttt` being open, simulation running, and remote
API on port **19999**.

## 15.4 Honesty

Exercise 2 can finish as `missed` instead of always printing PARKED. Offline
scoring only accepts the **preferred** bay, not “any green rectangle nearby.”

---

# 16. Why it was done this way (questions and answers)

**Q: Why fuzzy + FSM instead of one giant fuzzy system?**  
A: Parking is sequential. Fuzzy is good for continuous “how hard to brake /
turn”; an FSM is good for “we are now in the turn-in stage.” Mixing them is
standard in behaviour-based robotics.

**Q: Why not pure if/else thresholds?**  
A: The assignment requires scikit-fuzzy. Fuzzy also softens sensor noise and
overlapping conditions (close vs medium) without a brittle threshold jungle.

**Q: Why an offline 2-D sim?**  
A: CoppeliaSim startups and remote-API flakiness make iteration slow. The 2-D
sim uses the same controllers and measured geometry so plots and regression
checks are fast. It does **not** replace the live requirement; it validates
logic.

**Q: Why different left vs right gap logic?**  
A: Real scene asymmetry: right gap ~2.1 m (offline dual-ray works; live needs
EN leading-edge + hold); left gap ~0.96 m (dual-ray fails). Offline left is
timed curb commit; live left uses the NW max-range landmark at y≈2.25. Both
sides use open-loop enter.

**Q: Why timed turn_in instead of fuzzy heading control?**  
A: No compass/yaw sensor is used in the assignment interface — only distances.
A calibrated spin duration is the simple non-holonomic way to get ~90°. Too
short a spin (or a false sensor early-exit) leaves the nose in the corridor.

**Q: Why hard stop at 0.55 m in Exercise 1?**  
A: Fuzzy centroids can leave a tiny creep near zero membership edges. The hard
floor guarantees a true stop before contact.

**Q: Why draw many tank outlines on the PNG?**  
A: A centreline alone hides spin-in-place and heading. Footprints + nose marks
show differential-drive motion.

---

# 17. How to run it

## 17.1 Install

```powershell
cd "E:\Tasks\AI INTRO\Task 4"
pip install -r requirements.txt
```

## 17.2 Offline (no simulator)

```powershell
cd Lab4
python run_validation.py
```

Outputs land in `Task 4/results/`.

## 17.3 Exercise 1 live

1. Open `car_and_building.ttt` in CoppeliaSim Edu  
2. From `Lab4/`: `python exercise1_stop.py`

## 17.4 Exercise 2 live

1. Open `Lab4/parking_tank.ttt` and ensure the simulation can run  
2. From `Lab4/`:

```powershell
python exercise2_park.py --side right
python exercise2_park.py --side left
```

Remote API port: **19999**.

---

# 18. Index of every important function

### `fuzzy_stop.py`
| name | role |
|---|---|
| `build_stop_system` | create Ex1 fuzzy ControlSystemSimulation |
| `StopController.__init__` | store sim + hard stop distance |
| `StopController.compute` | distance+velocity → target speed |

### `fuzzy_park.py`
| name | role |
|---|---|
| `_u` | membership universe helper |
| `build_cruise_system` | front → cruise speed |
| `build_avoid_system` | left/right → turn |
| `build_slot_system` | depth+align → speed/turn |
| `WheelCommand` | left/right/phase command record |
| `ParkingController.__init__` / `reset` | build sims; clear FSM |
| `ParkingController._min` / `_clip` | helpers |
| `ParkingController._speed` / `_turn` / `_slot` | fuzzy wrappers |
| `ParkingController._side_thresholds` | blocked/open distances from baseline |
| `ParkingController._bay_walls` | side distances after turn-in |
| `ParkingController.compute` | full FSM + fuzzy decision step |

### `simulate_2d.py`
| name | role |
|---|---|
| `Box` / `TankState` | geometry + differential drive |
| `TankState.pose_step` | integrate tracks |
| `ray_box_distance` | ray vs rectangle |
| `sense` | emulate proximity array |
| `simulate_stop` | offline Ex1 + plot |
| `_parking_obstacles` | measured cars + bays |
| `simulate_park` | offline Ex2 + plot |
| `plot_membership` | Ex1 membership / surface figure |
| `main` | light offline entry point |

### `vrep_common.py`
| name | role |
|---|---|
| `connect` | remote API client |
| `get_handles` | resolve sensor objects |
| `stream_proximity` / `read_distances` | sensor I/O |
| `make_tank` | construct `Tank` |

### `tank.py`
| name | role |
|---|---|
| `Tank.__init__` | cache joint handles |
| `go` / `stop` / `setVelocity` | enable / brake / send speeds |
| `forward` / `backward` / `turn_*` | convenience motions |

### runners
| name | role |
|---|---|
| `exercise1_stop.main` | live Ex1 loop |
| `exercise2_park.main` | live Ex2 loop (`--side`) |
| `run_validation` (module) | regenerate all `results/` artifacts |

---

# 19. Glossary

| term | meaning in this lab |
|---|---|
| **antecedent** | fuzzy input variable (e.g. distance) |
| **consequent** | fuzzy output variable (e.g. target speed) |
| **baseline** | learned typical distance to the preferred row of cars |
| **bay / slot** | marked grey parking pad between car pairs |
| **defuzzification** | fuzzy output set → one crisp number |
| **differential drive** | motion from left/right track speeds only |
| **FSM** | finite state machine choosing parking phase |
| **membership function** | map from real value to degree in \[0,1\] |
| **non-holonomic** | cannot freely slide sideways; heading matters |
| **proximity sensor** | returns distance to nearest obstacle or max range |
| **remote API** | socket interface to CoppeliaSim (port 19999) |
| **scikit-fuzzy** | Python library for fuzzy control |
| **turn_in** | timed ~90° spin into the bay |
| **universe** | discrete grid of values a fuzzy variable may take |
| **WheelCommand** | left track, right track, and phase label |

---

*End of Laboratory 4 documentation.*
