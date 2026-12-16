"""
Figure 2: LE (d=10) link-prediction AUC on each k-core of Facebook, from the CSV written by
stable/evaluate/link-prediction-toy.py (results/link-prediction-toy.csv).

Usage: .venv/bin/python repro/fig2_plot.py
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from style import PALETTE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(ROOT, "results", "link-prediction-toy.csv"))
df = df[(df["Graph"] == "Facebook") & (df["Algorithm"] == "lap")].sort_values("k")

fig, ax = plt.subplots(figsize=(8, 5))
h1, = ax.plot(df["k"], df["ROC"], color=PALETTE[1], lw=2, label="AUC")
ax.set_xlabel("k")
ax.set_ylabel("Link-prediction AUC")
ax2 = ax.twinx()
h2, = ax2.plot(df["k"], df["Size"], color=PALETTE[2], lw=2, label="Size")
ax2.set_ylabel("Fraction of graph remaining")
ax.legend(handles=[h1, h2], loc="upper right")
ax.set_title("Fig 2: LE (d=10) link prediction per k-core, Facebook")
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "results", "figures", "fig2_facebook_toy.png"), dpi=120)
print("saved results/figures/fig2_facebook_toy.png")
