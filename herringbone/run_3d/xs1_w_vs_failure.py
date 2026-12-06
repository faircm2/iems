"""Interface width W against the iteration at which the herringbone simulation fails.  Identical parameters in all runs (xs1.0 herringbone, sigma 0.1,
theta 60, tau_f 0.6, nu 1e-6, fill 9.4, 736 x 64 x 64 cells): W=3 job 8820586, W=4 job 8815366, W=7 job 8866565 (156013 iterations planned) and
the series W=5, 6, 8, 9, 10, 12, 14, 17 (array job 8873105, logs in logs/W_series, array task k -> W as in lbm_herringbone_W_series.sh).
From the 'iter N ... Ma=' lines of the logs (found anywhere in a line, the output of several ranks can interleave; the spacing of the lines is coarse):
  lower end = last log line with Ma < 0.5 ;   upper end = first log line with Ma > 1 or NaN
Dump-resolved first non-finite iteration where a term dump exists: W=3 2244, W=4 10254.
A run without failure is drawn as an arrow at its last finite log line (W=15, job 8888085_2); W=13 and W=14 (jobs 8888085_0/_1, amplitude monitor stopped them at 520000, oscillation steady) are stars; W=11 and W=16 (first non-finite max|u| from the amplitude monitor).
Run on the PC in herringbone\\run_3d:  python xs1_w_vs_failure.py    ->  xs1_w_vs_failure.png, xs1_w_vs_failure.csv
"""
import csv
import os
import re

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAT = re.compile(r"iter\s+(\d+)\s+t=\s*[\d.]+\s+ms\s+max\|u\|=(\S+)\s+Ma=(\S+)")
SERIES = os.path.join("logs", "W_series", "lbm_Wseries_8873105_{k}.out")
SERIES2 = os.path.join("logs", "W_series", "lbm_Wseries2_8879357_{k}.out")
RUNS = [(3, os.path.join("logs", "lbm_8820586.out"), 2244, "8820586"), (4, os.path.join("logs", "lbm_8815366.out"), 10254, "8815366"),
        (5, SERIES.format(k=0), None, "8873105_0"), (6, SERIES.format(k=1), None, "8873105_1"),
        (7, os.path.join("logs", "lbm_8866565.out"), None, "8866565"),
        (8, SERIES.format(k=2), None, "8873105_2"), (9, SERIES.format(k=3), None, "8873105_3"), (10, SERIES.format(k=4), None, "8873105_4"),
        (12, SERIES.format(k=5), None, "8873105_5"), (17, SERIES.format(k=7), None, "8873105_7"),
        (15, os.path.join("logs", "lbm_Wlong_8888085_2.out"), None, "8888085_2, 1.32 M iterations")]
res = []
for W, name, dump_nan, job in RUNS:
    p = os.path.join(HERE, name)
    if not os.path.exists(p):
        print(f"W={W}: no log yet ({name})")
        continue
    e = [(int(a), float(c)) for a, b, c in PAT.findall(open(p, encoding="utf-8", errors="replace").read())]
    it, ma = np.array([i for i, _ in e]), np.array([m for _, m in e])
    bad = ~np.isfinite(ma) | (ma > 1.0)
    if bad.any():
        up = int(it[bad][0])
        lo = int(it[(it < up) & np.isfinite(ma) & (ma < 0.5)][-1])
        print(f"W={W:2d} (job {job}): failure between log lines {lo} and {up}" + (f"; dump-resolved first non-finite iteration {dump_nan}" if dump_nan else ""))
        res.append((W, lo, up, dump_nan, False))
    else:
        last = int(it[-1])
        print(f"W={W:2d} (job {job}): no failure up to iteration {last} (Ma {ma[-1]:.3f}) in the log")
        res.append((W, last, None, None, True))

# W=11 (job 8886923_0, amplitude monitor, sampled every 10 iterations): first non-finite max|u| at iteration 48740 (the log lines of that run are too coarse to show it)
res.append((11, 48740, 48740, 48740, False))
# W=16 (job 8888085_3, long run with amplitude monitor): first non-finite max|u| at iteration 545540 (last finite log line 518824)
res.append((16, 545540, 545540, 545540, False))
# W=13 and W=14 (jobs 8888085_0 and 8888085_1) have no failure up to 520000 and are drawn as stars below, W=15 (8888085_2) as an arrow up to 1320109
res.append((13, 520000, None, None, True))
res.append((14, 520000, None, None, True))
res.sort()
with open(os.path.join(HERE, "xs1_w_vs_failure.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["W", "last_finite_log_iteration", "first_nan_or_Ma_gt_1_log_iteration", "first_nonfinite_iteration_from_dumps", "no_failure_so_far"])
    w.writerows([(r[0], r[1], r[2] or "", r[3] or "", r[4]) for r in res])


fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
BLUE = "#2171b5"
RED = "#c0392b"
for W, lo, up, dn, survived in res:
    if survived:
        if W in (13, 14):                                                         # drawn as stars below
            continue
        ax.plot(W, lo, "o", color=BLUE, ms=7, zorder=4)
        continue
    ax.plot([W, W], [lo, up], color="k", lw=7, solid_capstyle="butt")
    if dn:
        ax.plot(W, dn, "o", color="k", ms=8, zorder=4)
for W, it in ((13, 520000), (14, 520000)):                                        # jobs 8888085_0 and 8888085_1: stopped by the amplitude monitor, oscillation steady
    ax.plot(W, it, "*", color="#d94801", ms=15, zorder=5)
handles = [Line2D([0], [0], color="k", lw=7, solid_capstyle="butt"),
           Line2D([0], [0], marker="o", color="k", ls="", ms=8),
           Line2D([0], [0], marker="o", color=BLUE, ls="", ms=7),
           Line2D([0], [0], marker="*", color="#d94801", ls="", ms=15)]
labels = ["failure iter interval from log", "failure - NaN", "run completed, amplitude unsteady", "run completed, stopped by amplitude monitor"]
ax.set_yscale("log")
ws = [r[0] for r in res]
ax.set(xlabel="interface width W (cells)", ylabel="iter at failure/success", xticks=ws, xlim=(2.2, max(ws) + 1.0),
       title="herringbone sim: interface width W vs. failure iter\n(sigma 0.1, theta 60°, tau_f 0.6, nu 1e-6, fill 9.4, same lattice for all runs)")
ax.set_ylim(1000, 1.2e7)
ax.set_yticks([1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000, 1000000])
ax.set_yticklabels(["1000", "2000", "5000", "10000", "20000", "50000", "100000", "200000", "500000", "1000000"])
ax.minorticks_off()
ax.grid(alpha=0.3, which="both")
ax.legend(handles, labels, loc="upper left", fontsize=10)
out = os.path.join(HERE, "xs1_w_vs_failure.png")
fig.savefig(out, dpi=110)
print("wrote", out)
