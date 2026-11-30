import os
import shutil

from simulate_2d import RESULTS, plot_membership, simulate_park, simulate_stop

os.makedirs(RESULTS, exist_ok=True)

plot_membership(os.path.join(RESULTS, "ex1_membership.png"))
r1 = simulate_stop(os.path.join(RESULTS, "ex1_stop_simulation.png"))
print("EX1", r1)

results = {}
for side in ("right", "left"):
    path = os.path.join(RESULTS, f"ex2_park_{side}.png")
    results[side] = simulate_park(path, prefer_side=side)
    print("EX2", side, {k: results[side][k] for k in results[side] if k != "phases"})

# Prefer the successful side's figure as the main Exercise 2 plot (keep both).
best = "right" if results["right"]["parked_in_slot"] else "left"
shutil.copyfile(
    os.path.join(RESULTS, f"ex2_park_{best}.png"),
    os.path.join(RESULTS, "ex2_park_simulation.png"),
)

summary = os.path.join(RESULTS, "summary.txt")
with open(summary, "w", encoding="utf-8") as f:
    f.write("Lab 4 – offline validation of fuzzy controllers\n")
    f.write("=" * 50 + "\n\n")
    f.write("Exercise 1 (stop before wall)\n")
    f.write(f"  stopped           : {r1['stopped']}\n")
    f.write(f"  final distance    : {r1['final_distance']:.3f} m\n")
    f.write(f"  steps             : {r1['steps']}\n")
    f.write(f"  path end (x,y)    : {r1['path_end']}\n\n")
    for side in ("right", "left"):
        r = results[side]
        f.write(f"Exercise 2 (parking, prefer={side})\n")
        f.write(f"  parked_in_slot    : {r['parked_in_slot']}\n")
        f.write(f"  final pose        : {r['final_pose']}\n")
        f.write(f"  steps             : {r['steps']}\n")
        f.write(f"  phase_counts      : {r['phase_counts']}\n\n")
print("Wrote", summary)
