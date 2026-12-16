"""
Export the values behind Fig 10a and Table 3 (ours and the paper's) as CSVs for re-plotting.

Writes results/plot_data/{table3_auc.csv, fig10a_stability_ratio.csv, README.txt}
and results/plot_data.zip.

Usage: .venv/bin/python repro/export_plot_data.py
"""
import glob
import os
import pickle
import shutil
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "plot_data")
os.makedirs(OUT, exist_ok=True)

ALGS = ["LE", "Stable LE", "LINE", "Stable LINE"]
# Table 3 of the paper: (mean, reported interval) per algorithm, 5 trials.
PAPER_T3 = {
    "Facebook": [(0.982, 0.000), (0.924, 0.047), (0.971, 0.001), (0.933, 0.001)],
    "LastFM": [(0.910, 0.001), (0.785, 0.001), (0.914, 0.001), (0.895, 0.002)],
    "ca-HepTh": [(0.811, 0.008), (0.811, 0.008), (0.893, 0.003), (0.890, 0.001)],
    "Protein-Protein": [(0.770, 0.016), (0.761, 0.008), (0.638, 0.036), (0.660, 0.022)],
    "Autonomous Systems": [(0.693, 0.002), (0.699, 0.020), (0.693, 0.007), (0.672, 0.004)],
    "Wikipedia": [(0.614, 0.001), (0.615, 0.001), (0.458, 0.008), (0.499, 0.003)],
}
# Fig 10a of the paper's appendix gives no numbers, so these were read off the bar chart
# (measured bar heights in a 400-dpi render; about +/-0.003 for LE and +/-0.0002 for LINE).
# The paper's figure has no Autonomous Systems bars.
PAPER_F10 = {
    "Facebook": (0.981, 0.0368), "Protein-Protein": (0.995, 0.0297), "ca-HepTh": (0.276, 0.0201),
    "LastFM": (0.976, 0.0411), "Wikipedia": (0.990, 0.0247),
}
SETTING_LABELS = {"code": "repro_code_hyperparams", "paper": "repro_paper_hyperparams",
                  "paper+fixaug": "repro_paper_hyperparams_shared_graph_fix"}

# ---------------------------------------------------------------- Table 3
df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(ROOT, "results", "link-prediction-*.csv"))
                if "toy" not in f])
df["config"] = df["setting"] + df["fix_augment"].map({True: "+fixaug", False: ""})
g = df.groupby(["config", "Graph", "Algorithm"])["ROC"]
ours = pd.DataFrame({"mean": g.mean(), "sd": g.std(), "se": g.sem(), "n_trials": g.size()}).reset_index()
ours["ci95_halfwidth"] = 1.96 * ours["se"]
ours["source"] = ours["config"].map(SETTING_LABELS)
ours = ours.rename(columns={"Graph": "graph", "Algorithm": "algorithm"})

paper = pd.DataFrame([{"source": "paper", "graph": gr, "algorithm": a, "mean": m, "sd": None, "se": None,
                       "ci95_halfwidth": ci, "n_trials": 5}
                      for gr, vals in PAPER_T3.items() for a, (m, ci) in zip(ALGS, vals)])
t3 = pd.concat([paper, ours[paper.columns]])
t3["source"] = pd.Categorical(t3["source"], ["paper"] + list(SETTING_LABELS.values()))
t3["algorithm"] = pd.Categorical(t3["algorithm"], ALGS)
t3 = t3.sort_values(["source", "graph", "algorithm"]).round(4)
t3.to_csv(os.path.join(OUT, "table3_auc.csv"), index=False)

# ---------------------------------------------------------------- Fig 10a
rows = []
for f in glob.glob(os.path.join(ROOT, "results", "error_reductions_*.pickle")):
    graph = os.path.basename(f)[len("error_reductions_"):-len(".pickle")]
    with open(f, "rb") as fh:
        for r in pickle.load(fh):
            i = 0 if r["Alg"] == "LE" else 1
            rows.append({"graph": graph, "algorithm": r["Alg"],
                         "repro_ratio": round(r["Error Reduction"], 4),
                         "paper_ratio_digitized": PAPER_F10.get(graph, (None, None))[i],
                         "alpha": r["Alpha"], "dimension": r["dimension"], "n_runs": 1})
f10 = pd.DataFrame(rows).sort_values(["algorithm", "graph"])
f10.to_csv(os.path.join(OUT, "fig10a_stability_ratio.csv"), index=False)

with open(os.path.join(OUT, "README.txt"), "w") as fh:
    fh.write("""Data behind Table 3 and Figure 10a of the STABLE reproduction.

table3_auc.csv -- link-prediction AUC, one row per (source, graph, algorithm).
  source:
    paper                                     values printed in the paper's Table 3
    repro_code_hyperparams                    our runs, hyperparameters from the released code
                                              (15 trials; matches the paper; use this for the main comparison)
    repro_paper_hyperparams                   our runs, hyperparameters stated in the paper's Appendix A.5 (5 trials)
    repro_paper_hyperparams_shared_graph_fix  as above, but each method trains on its own copy of the
                                              graph (fixes Stable LE modifying the graph LINE trains on)
  mean, sd, se      across trials (sd/se not available for the paper)
  ci95_halfwidth    ours: 1.96 * se.  paper: the +/- value printed in its Table 3
                    (the paper does not say how its interval was computed)
  n_trials          number of trials

fig10a_stability_ratio.csv -- mean stability error of STABLE divided by the base algorithm's.
  repro_ratio             our value (one run per graph, d=32, seed 0) -- no error bars exist
  paper_ratio_digitized   read off the paper's bar chart (no numbers are given in the paper);
                          accurate to about +/-0.003 for LE and +/-0.0002 for LINE.
                          Blank for Autonomous Systems, which the paper's figure does not include.
  Below 1 means STABLE made the degenerate core more stable.
""")

shutil.make_archive(os.path.join(ROOT, "results", "plot_data"), "zip", OUT)
print(f10.to_string(index=False))
print(t3[t3["source"].isin(["paper", "repro_code_hyperparams"])].head(8).to_string(index=False))
print("wrote", OUT, "and results/plot_data.zip")
