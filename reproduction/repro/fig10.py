"""
Figure 10a: ratio of STABLE's mean stability error to the base algorithm's, per graph.
Reads results/error_reductions_<graph>.pickle written by repro/run_stability_error.py.
A ratio below 1 means STABLE reduced the stability error.

Usage: .venv/bin/python repro/fig10.py
"""
import glob
import os
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from style import PALETTE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPHS = ["Facebook", "LastFM", "ca-HepTh", "Protein-Protein", "Autonomous Systems", "Wikipedia"]

ratios = {}
for f in glob.glob(os.path.join(ROOT, "results", "error_reductions_*.pickle")):
    graph = os.path.basename(f)[len("error_reductions_"):-len(".pickle")]
    with open(f, "rb") as fh:
        for r in pickle.load(fh):
            ratios[(graph, r["Alg"])] = r["Error Reduction"]

graphs = [g for g in GRAPHS if (g, "LE") in ratios]
x = np.arange(len(graphs))
fig, ax = plt.subplots(figsize=(8, 4))
for i, alg in enumerate(["LE", "LINE"]):
    vals = [ratios[(g, alg)] for g in graphs]
    bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, label="Stable " + alg + " / " + alg,
                  color=PALETTE[1 + i], edgecolor="black", linewidth=0.6)
    ax.bar_label(bars, fmt="%.3f", fontsize=7)
ax.axhline(1, color="grey", ls="--", lw=1)
ax.set_xticks(x)
ax.set_xticklabels(graphs, rotation=15)
ax.set_ylabel("Stability error ratio (STABLE / base)")
ax.set_title("Figure 10a: stability error reduction (d = 32)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "results", "figures", "fig10_error_ratio.png"), dpi=150)

lines = ["{:<20} {:>8} {:>8}".format("Graph", "LE", "LINE")]
lines += ["{:<20} {:>8.3f} {:>8.3f}".format(g, ratios[(g, "LE")], ratios[(g, "LINE")]) for g in graphs]
print("\n".join(lines))
with open(os.path.join(ROOT, "results", "fig10_summary.txt"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
