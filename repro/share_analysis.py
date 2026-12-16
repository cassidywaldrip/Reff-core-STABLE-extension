"""
SHARE analysis: Figures 1, 3, 4, 5, 6, 7. The logic is ported from the authors' notebooks
(Figures.ipynb, Degenerate Core Analysis.ipynb, Analyze_Kcore.ipynb, Density_Plots.ipynb,
EMD_Regression.ipynb) so it runs as one script without the missing SDNE/HGCN/BTER inputs.

Deviations from the notebooks (all also listed in REPRODUCTION.md):
  * get_distances' 300-node subsample uses a seeded RNG (the notebook's was unseeded).
  * The regression's Delta_k uses every consecutive pair of cores, following Eq. 2.1/3.2.
    The notebook that produced emd_deltas_pd.pickle looped over an undefined global
    `cores_subset`.
  * Algorithms: PCA, LE, HOPE, Node2Vec (no SDNE/HGCN). Graphs: no BTER/Enron.

Usage: .venv/bin/python repro/share_analysis.py
"""
import os
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STABLE = os.path.join(ROOT, "stable")
OUT = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, STABLE)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import networkx.algorithms.cluster as cluster
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
import diptest
from numpy.random import default_rng
from scipy.stats import wasserstein_distance as EMD
from sklearn.decomposition import PCA
import utils

GRAPHS = ["wiki", "facebook", "ppi", "physics", "lastfm", "AS", "ER-2", "ER-4", "BA-5", "BA-10"]
GRAPH_TITLES = {"facebook": "Facebook", "AS": "AS", "lastfm": "LastFM", "physics": "ca-HepTh",
                "ppi": "PPI", "wiki": "Wikipedia", "ER-2": "ER (p=.002)", "ER-4": "ER (p=.004)",
                "BA-5": "BA (m=5)", "BA-10": "BA (m=10)"}
ALGS = ["pca", "lap", "HOPE", "n2v"]
ALG_TITLES = {"pca": "PCA", "lap": "Laplacian Eigenmap", "HOPE": "HOPE", "n2v": "Node2Vec"}
D_S = ["2", "10", "20"]
rng = default_rng(0)
from style import PALETTE
CORE_COLOR, REST_COLOR = PALETTE[2], PALETTE[1]  # degenerate core vs. other nodes


def load(graphName, kind):
    path = {"cores": "cores/{}_cores.pickle", "emb": "embeddings_all_cores/{}_embeddings.pickle",
            "emb_small": "embeddings/{}_embeddings.pickle"}[kind].format(graphName)
    with open(os.path.join(STABLE, path), "rb") as f:
        return pickle.load(f)


def get_distances(embeddings_list):
    distances = []
    if len(embeddings_list) > 300:
        embeddings_list = rng.choice(embeddings_list, size=300, replace=False)
    for i in range(len(embeddings_list)):
        for j in range(i + 1, len(embeddings_list)):
            distances.append(np.linalg.norm(embeddings_list[j] - embeddings_list[i]))
    return distances


def get_degenerate_subset(core, degenerateCore):
    return [node in degenerateCore for node in core]


def get_xy(embeddings_list, d):
    if d > 2:
        embeddings_list = PCA(n_components=2).fit_transform(embeddings_list)
    return embeddings_list[:, 0], embeddings_list[:, 1]


def dcpd_by_core(embeddings, cores, alg, d_str):
    """Degenerate-core pairwise distribution D_k for every k (list indexed by k-1)."""
    degenerateCore = cores[-1]
    out = []
    for core_idx, core in enumerate(cores):
        k, core_embeddings = embeddings[d_str][1][alg][core_idx]
        assert k == core_idx + 1
        out.append(get_distances(core_embeddings[get_degenerate_subset(core, degenerateCore)]))
    return out


# ---------------------------------------------------------------- compute D_k, Delta_k, dip
def compute_all():
    rows = []
    dcpds = {}
    for g in GRAPHS:
        try:
            embeddings, cores = load(g, "emb"), load(g, "cores")
        except FileNotFoundError:
            print("missing embeddings for", g)
            continue
        for d_str in D_S:
            if d_str not in embeddings:
                continue
            for alg in ALGS:
                if alg not in embeddings[d_str][1] or len(embeddings[d_str][1][alg]) != len(cores):
                    continue
                dists = dcpd_by_core(embeddings, cores, alg, d_str)
                dcpds[(g, d_str, alg)] = dists
                emd_prev = [0.0] + [EMD(dists[i], dists[i - 1]) for i in range(1, len(dists))]
                for k in range(1, len(cores) + 1):
                    rows.append({"Graph Name": g, "Dimension": d_str, "Algorithm": alg, "K": k,
                                 "EMD": emd_prev[k - 1], "Dip": diptest.dipstat(np.array(dists[k - 1]))})
        print("computed DCPDs for", g, flush=True)
    return pd.DataFrame(rows), dcpds


# ---------------------------------------------------------------- figures
def fig1_karate():
    karate_nx = nx.read_edgelist(os.path.join(ROOT, "node2vec", "graph", "karate.edgelist"))
    core_numbers = nx.core_number(karate_nx)
    max_core_num = max(core_numbers.values())
    cores = load("karate", "cores")
    emb = load("karate", "emb_small")["2"][1]
    pos = nx.spring_layout(karate_nx, seed=np.random.RandomState(42))
    for alg in ["n2v", "lap"]:
        fig, axs = plt.subplots(nrows=2, ncols=max_core_num + 1, figsize=(4 * (max_core_num + 1), 8))
        for col in range(max_core_num + 1):
            node_colors = [CORE_COLOR if core_numbers[n] == max_core_num else REST_COLOR if core_numbers[n] >= col
                           else "grey" for n in karate_nx]
            edge_colors = [CORE_COLOR if core_numbers[u] == max_core_num and core_numbers[v] == max_core_num
                           else "grey" for u, v in karate_nx.edges()]
            nx.draw(karate_nx, node_color=node_colors, edge_color=edge_colors, width=2, pos=pos,
                    node_size=80, ax=axs[0][col])
            axs[0][col].set_title("k = {}".format(col))
            # Column 0 is the whole graph, which equals the 1-core for karate (as in Figures.ipynb).
            core_idx = max(col - 1, 0)
            core_nx = cores[core_idx]
            X = emb[alg][core_idx][1]
            c = [CORE_COLOR if core_numbers[n] == max_core_num else REST_COLOR for n in core_nx.nodes()]
            axs[1][col].scatter(X[:, 0], X[:, 1], c=c, s=60, edgecolors="black", linewidths=0.5)
        fig.suptitle("Fig 1: SHARE on Zachary Karate Club ({}, d=2)".format(ALG_TITLES[alg]))
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig1_karate_{}.png".format(alg)), dpi=120)
        plt.close(fig)


def plot_dcpd_kde(ax, dcpds, g, alg, d_str, cores, colors=PALETTE):
    for color, (k, _) in zip(colors, utils.get_cores_subset(cores)):
        sns.kdeplot(dcpds[(g, d_str, alg)][k - 1], ax=ax, color=color, label="k={}".format(k), linewidth=2)
    ax.set_title("{} | {} | d={}".format(GRAPH_TITLES[g], ALG_TITLES[alg], d_str))
    ax.set_xlabel("Pairwise distance")
    ax.legend()


def stacked_bar(ax, df, g, d_str, col, normalize, colors=PALETTE[:4], rot=0, edgecolor="black"):
    sub = df[(df["Graph Name"] == g) & (df["Dimension"] == d_str)]
    piv = sub.pivot(index="K", columns="Algorithm", values=col)
    piv = piv[[a for a in ALGS if a in piv.columns]].rename(columns=ALG_TITLES)
    if normalize:
        piv = piv / piv.max()
    piv.plot(kind="bar", stacked=True, ax=ax, color=colors,
             edgecolor=edgecolor, linewidth=0.6 if edgecolor else None)
    tick_gap = int(len(piv) / 15) + 1
    ax.set_xticks(np.arange(0, len(piv), tick_gap))
    ax.set_xticklabels(piv.index[::tick_gap], rotation=rot)
    ax.set_xlabel("k")


def fig3(df, dcpds):
    # Fig 3: LastFM, HOPE DCPD (A) and normalised Delta_k across algorithms (B), d=10
    fig, axs = plt.subplots(ncols=2, figsize=(16, 5))
    plot_dcpd_kde(axs[0], dcpds, "lastfm", "HOPE", "10", load("lastfm", "cores"))
    stacked_bar(axs[1], df, "lastfm", "10", "EMD", normalize=True)
    axs[1].set_ylabel("Instability (scaled to each algorithm's max)")
    axs[1].set_title("LastFM | instability at each k (stacked over algorithms) | d=10")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_lastfm.png"), dpi=120); plt.close(fig)


def fig3_5(df, dcpds):
    fig3(df, dcpds)

    # Fig 4: ER and BA, HOPE DCPD, d=10
    fig, axs = plt.subplots(ncols=4, figsize=(28, 5))
    for ax, g in zip(axs, ["ER-2", "ER-4", "BA-5", "BA-10"]):
        if (g, "10", "HOPE") in dcpds:
            plot_dcpd_kde(ax, dcpds, g, "HOPE", "10", load(g, "cores"))
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig4_er_ba.png"), dpi=120); plt.close(fig)

    # Fig 5: Wikipedia HOPE DCPD (A) and dip statistic across algorithms (B), d=10
    fig, axs = plt.subplots(ncols=2, figsize=(16, 5))
    plot_dcpd_kde(axs[0], dcpds, "wiki", "HOPE", "10", load("wiki", "cores"))
    stacked_bar(axs[1], df, "wiki", "10", "Dip", normalize=False)
    axs[1].set_ylabel("Dip statistic (stacked)")
    axs[1].set_title("Wikipedia d=10: Hartigan's dip statistic")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig5_wiki.png"), dpi=120); plt.close(fig)

    # Per-graph supplementary panels: normalised Delta_k and dip for every graph and dimension
    for g in df["Graph Name"].unique():
        fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(24, 9))
        for c, d_str in enumerate(D_S):
            stacked_bar(axs[0][c], df, g, d_str, "EMD", normalize=True)
            axs[0][c].set_title("{} d={}: normalised instability".format(GRAPH_TITLES[g], d_str))
            stacked_bar(axs[1][c], df, g, d_str, "Dip", normalize=False)
            axs[1][c].set_title("{} d={}: dip statistic".format(GRAPH_TITLES[g], d_str))
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "supp_pattern_{}.png".format(g)), dpi=90)
        plt.close(fig)


def subgraph_features(g):
    cores = load(g, "cores")
    return {"completeness": [utils.core_completeness(c) for c in cores],
            "size": [len(c) for c in cores],
            "clustering": [cluster.average_clustering(c) for c in cores],
            "transitivity": [cluster.transitivity(c) for c in cores]}


def fig6(df, feats):
    cases = [("facebook", "lap"), ("lastfm", "HOPE")]
    fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(22, 10))
    summary = []
    for r, (g, alg) in enumerate(cases):
        cores = load(g, "cores")
        emb = load(g, "emb")["10"][1][alg]
        sub = df[(df["Graph Name"] == g) & (df["Dimension"] == "10") & (df["Algorithm"] == alg)]
        k_max_inst = int(sub.loc[sub["EMD"].idxmax(), "K"])
        f = feats[g]
        k_density = int(np.argmax(utils.delta(f["completeness"]))) + 2  # first k after the biggest increase
        summary.append({"Graph": g, "Algorithm": alg, "k of max instability": k_max_inst,
                        "k of max density increase": k_density})
        for c, k in enumerate([k_max_inst - 1, k_max_inst]):
            core = cores[k - 1]
            x, y = get_xy(emb[k - 1][1], 10)
            is_core = np.array([n in cores[-1] for n in core.nodes()])
            axs[r][c].scatter(x[~is_core], y[~is_core], c=REST_COLOR, s=8, alpha=0.4)
            axs[r][c].scatter(x[is_core], y[is_core], c=CORE_COLOR, s=10, edgecolors="black", linewidths=0.3)
            axs[r][c].set_title("{} {} d=10, k = {}".format(GRAPH_TITLES[g], ALG_TITLES[alg], k))
        ax = axs[r][2]
        ks = np.arange(1, len(cores) + 1)
        h1, = ax.plot(ks, f["completeness"], color=PALETTE[0], lw=2, label="Edge density")
        ax.axvline(k_density, color="black", ls="--")
        ax2 = ax.twinx(); h2, = ax2.plot(ks, np.array(f["size"]) / f["size"][0], color=PALETTE[3], lw=2, label="Size (frac.)")
        h3, = ax2.plot(ks, f["clustering"], color=PALETTE[4], lw=2, label="Avg clustering")
        ax.set_xlabel("k"); ax.set_ylabel("Edge density")
        ax.legend(handles=[h1, h2, h3]); ax.set_title("{}: subgraph features by core".format(GRAPH_TITLES[g]))
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig6_case_studies.png"), dpi=120); plt.close(fig)
    return pd.DataFrame(summary)


def fig7(df, feats):
    rows = []
    for g in df["Graph Name"].unique():
        f = feats[g]
        size = np.array(f["size"]) / max(f["size"])
        deltas = {"EdgeDensity": utils.delta(f["completeness"]), "Size": utils.delta(size),
                  "Clustering": utils.delta(f["clustering"]), "Transitivity": utils.delta(f["transitivity"])}
        for i, k in enumerate(range(2, len(size) + 1)):
            rows.append(dict({"Graph Name": g, "K": k}, **{n: v[i] for n, v in deltas.items()}))
    feats_pd = pd.DataFrame(rows).set_index(["Graph Name", "K"])

    emd = df[df["K"] > 1].copy()
    # "EMD Delta Normalized" in the notebook: utils.normalize(emd_prev)[1:] per graph/alg/d
    emd["EMDn"] = emd.groupby(["Graph Name", "Dimension", "Algorithm"])["EMD"].transform(
        lambda s: utils.normalize(np.r_[0.0, s.values])[1:])
    data = emd.set_index(["Graph Name", "K"]).join(feats_pd, how="left").reset_index()

    coef_rows = []
    for d_str in D_S:
        for alg in ALGS:
            sub = data[(data["Algorithm"] == alg) & (data["Dimension"] == d_str)]
            if len(sub) == 0:
                continue
            res = smf.ols("EMDn ~ EdgeDensity + Size + Clustering + Transitivity", data=sub).fit()
            for name in res.params.index[1:]:
                coef_rows.append({"Coefficient": name, "Dimension": d_str, "Algorithm": alg,
                                  "Value": res.params[name], "StdErr": res.bse[name],
                                  "p": res.pvalues[name], "n_obs": int(res.nobs)})
    coefs = pd.DataFrame(coef_rows)
    coefs["CI95"] = 1.96 * coefs["StdErr"]

    for d_str in D_S:
        fig, axs = plt.subplots(ncols=4, figsize=(24, 5))
        for ax, name in zip(axs, ["EdgeDensity", "Size", "Clustering", "Transitivity"]):
            sub = coefs[(coefs["Dimension"] == d_str) & (coefs["Coefficient"] == name)]
            ax.bar([ALG_TITLES[a] for a in sub["Algorithm"]], sub["Value"], yerr=sub["CI95"], capsize=4,
                   color=[PALETTE[ALGS.index(a)] for a in sub["Algorithm"]], edgecolor="black", linewidth=0.6)
            ax.axhline(0, color="grey", ls="--")
            ax.set_title("{} OLS coefficient, d={}".format(name, d_str))
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig7_regression_d{}.png".format(d_str)), dpi=120)
        plt.close(fig)
    return data, coefs


if __name__ == "__main__":
    fig1_karate()
    df, dcpds = compute_all()
    df.to_csv(os.path.join(ROOT, "results", "share_emd_dip.csv"), index=False)
    fig3_5(df, dcpds)
    feats = {g: subgraph_features(g) for g in df["Graph Name"].unique()}
    print(fig6(df, feats).to_string(index=False))
    data, coefs = fig7(df, feats)
    data.to_csv(os.path.join(ROOT, "results", "regression_data.csv"), index=False)
    coefs.to_csv(os.path.join(ROOT, "results", "regression_coefficients.csv"), index=False)
    print(coefs[coefs["Dimension"] == "10"].round(4).to_string(index=False))
