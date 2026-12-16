"""
Slide-ready image of Table 3 (code setting): our mean AUC with the paper's value in parentheses.
Also writes the same table as TSV so it can be pasted into a native slide table.

Usage: .venv/bin/python repro/table3_image.py
"""
import glob
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = {  # Table 3 of the paper: (LE, Stable LE, LINE, Stable LINE)
    "Facebook": (0.982, 0.924, 0.971, 0.933), "LastFM": (0.910, 0.785, 0.914, 0.895),
    "ca-HepTh": (0.811, 0.811, 0.893, 0.890), "Protein-Protein": (0.770, 0.761, 0.638, 0.660),
    "Autonomous Systems": (0.693, 0.699, 0.693, 0.672), "Wikipedia": (0.614, 0.615, 0.458, 0.499),
}
LABELS = {"Protein-Protein": "PPI", "Autonomous Systems": "AS"}
ALGS = ["LE", "Stable LE", "LINE", "Stable LINE"]
HIGHLIGHT = {("LastFM", "Stable LE")}

df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(ROOT, "results", "link-prediction-code_*.csv"))])
means = df.groupby(["Graph", "Algorithm"])["ROC"].mean()


def fmt(x):
    return "{:.3f}".format(x).lstrip("0")


rows = [[LABELS.get(g, g)] + ["{} ({})".format(fmt(means[(g, a)]), fmt(PAPER[g][i])) for i, a in enumerate(ALGS)]
        for g in PAPER]

with open(os.path.join(ROOT, "results", "table3_slide.tsv"), "w") as f:
    f.write("\t".join(["Graph"] + ALGS) + "\n")
    f.write("\n".join("\t".join(r) for r in rows) + "\n")

fig, ax = plt.subplots(figsize=(9, 3.4))
ax.axis("off")
table = ax.table(cellText=rows, colLabels=["Graph"] + ALGS, loc="center", cellLoc="center",
                 colWidths=[0.2, 0.2, 0.2, 0.2, 0.2])
table.auto_set_font_size(False)
table.set_fontsize(13)
table.scale(1, 2.0)
for (r, c), cell in table.get_celld().items():
    cell.set_edgecolor("#cccccc")
    if r == 0:
        cell.set_facecolor("#2f4b7c")
        cell.set_text_props(color="white", weight="bold")
    else:
        cell.set_facecolor("#f4f6f9" if r % 2 == 0 else "white")
        if c == 0:
            cell.set_text_props(weight="bold")
        if (list(PAPER)[r - 1], (["Graph"] + ALGS)[c]) in HIGHLIGHT:
            cell.set_facecolor("#fde2e1")
fig.text(0.5, 0.02, "Link-prediction AUC, mean of 15 trials (our reproduction); paper's value in parentheses",
         ha="center", fontsize=10, color="#555555")
fig.savefig(os.path.join(ROOT, "results", "figures", "table3_slide.png"), dpi=300, bbox_inches="tight",
            facecolor="white")
print("saved results/figures/table3_slide.png and results/table3_slide.tsv")
