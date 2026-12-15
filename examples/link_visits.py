"""Peaks of three visits linked into sources, and the threshold on their z that a shifted null allows."""
import numpy as np

import planetes

rng = np.random.default_rng(3)
times = [0.0, 3.0, 7.0]  # the reference time of each visit, in hours
field = 300.0  # arcseconds on a side; positions and motions share one unit of length
sources = [(40.0, 60.0, 1.0, 0.0), (200.0, 90.0, -0.5, 0.8), (120.0, 240.0, 0.3, -0.4)]


def visit(k):
    """The peaks of visit k: the three sources at their positions then, and 300 noise peaks of z 6 to 8."""
    peaks = [{"x": x + vx * times[k], "y": y + vy * times[k], "vx": vx, "vy": vy, "z": 14.0 - 2 * k} for x, y, vx, vy in sources]
    peaks += [{"x": rng.uniform(0, field), "y": rng.uniform(0, field), "vx": rng.normal(0, 1), "vy": rng.normal(0, 1), "z": rng.uniform(6, 8)} for _ in range(300)]
    return {"time": times[k], "peaks": peaks}


sets = [visit(k) for k in range(3)]
for source in planetes.link(sets, floor=2.0, rate=0.5, motion_tolerance=0.6):  # position error, error per hour of the motion, motion tolerance
    print("linked", source["members"], "z", [round(z, 1) for z in source["z"]])

result = planetes.link_calibrate({"field": {"sets": sets, "scale": 1.0, "seed": 1}}, z_grid=[6.0, 7.0, 8.0, 9.0], multipliers=[1.0], bar=1.0, draws=20, minimum_shift=40.0, repeats=1)
for row in result["rows"]:
    print(f"z >= {row['z_low']}: {row['linked']} linked, null mean {row['shifted mean']:.2f}, null 95th {row['program false 95th']:.1f}")
print("lowest z whose null is within the bar:", result["threshold"][1.0])
