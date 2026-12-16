"""
Aggregate Table 3 results: mean +/- 95% CI per (graph, algorithm) for each setting, and
the base vs STABLE significance test from evaluate/Figure.ipynb (|t| > 1.96 on the stderrs).

Usage: .venv/bin/python repro/table3.py
"""
import glob
import math
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = {  # Table 3 of the paper: (LE, Stable LE, LINE, Stable LINE)
    "Facebook": (0.982, 0.924, 0.971, 0.933), "LastFM": (0.910, 0.785, 0.914, 0.895),
    "ca-HepTh": (0.811, 0.811, 0.893, 0.890), "Protein-Protein": (0.770, 0.761, 0.638, 0.660),
    "Autonomous Systems": (0.693, 0.699, 0.693, 0.672), "Wikipedia": (0.614, 0.615, 0.458, 0.499),
}
ALGS = ["LE", "Stable LE", "LINE", "Stable LINE"]

df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(ROOT, "results", "link-prediction-*.csv"))])
df["config"] = df["setting"] + df["fix_augment"].map({True: "+fixaug", False: ""})

lines = []
for config, sub in df.groupby("config"):
    g = sub.groupby(["Graph", "Algorithm"])["ROC"]
    stats = pd.DataFrame({"mean": g.mean(), "se": g.sem(), "n": g.size()})
    lines.append("\n=== {} (trials per cell: {}) ===".format(config, sorted(stats["n"].unique())))
    lines.append("{:<20}".format("Graph") + "".join("{:>22}".format(a) for a in ALGS))
    for graph in PAPER:
        if graph not in stats.index.get_level_values(0):
            continue
        cells = []
        for i, a in enumerate(ALGS):
            m, se = stats.loc[(graph, a), ["mean", "se"]]
            cells.append("{:.3f}±{:.3f} ({:.3f})".format(m, 1.96 * se, PAPER[graph][i]))
        sig = []
        for base in ["LE", "LINE"]:
            b, s = stats.loc[(graph, base)], stats.loc[(graph, "Stable " + base)]
            t = (s["mean"] - b["mean"]) / math.sqrt(b["se"] ** 2 + s["se"] ** 2)
            if abs(t) > 1.96:
                sig.append(base)
        lines.append("{:<20}".format(graph) + "".join("{:>22}".format(c) for c in cells)
                     + "   sig: " + (",".join(sig) or "-"))
    for base in ["LE", "LINE"]:
        gaps = [stats.loc[(gr, "Stable " + base), "mean"] - stats.loc[(gr, base), "mean"]
                for gr in PAPER if gr in stats.index.get_level_values(0)]
        lines.append("Average STABLE - base gap ({}): {:+.3f} over {} graphs".format(base, sum(gaps) / len(gaps), len(gaps)))

out = "\n".join(lines)
print("Cells: ours mean ± 95% CI (paper value). sig = base vs STABLE significant at p<=0.05\n" + out)
with open(os.path.join(ROOT, "results", "table3_summary.txt"), "w") as f:
    f.write(out)
