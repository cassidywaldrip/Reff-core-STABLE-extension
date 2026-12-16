"""
Figure 9 (Appendix A.4): empirical validation of Theorem 3.1. Not in the original repo.

For n in {20, 50, 100, 200, 500} and increasing p, sample Erdos-Renyi graphs and compute
    min_X l_G(X) / max_X l_G(X) = sum of the d smallest non-zero eigenvalues of L
                                / sum of the d largest eigenvalues of L        (Eq. A.4)
with L = D^-1 (D - A) and d = 5. 100 trials per p, 95% CI error bars. Disconnected
samples are redrawn because the theorem assumes G is connected. The dashed lines show
the bound (sqrt(p(n-1)) - 2) / (sqrt(p(n-1)) + 2) with the o(1) terms dropped.

Usage: .venv/bin/python repro/fig9_theorem.py
"""
import os
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from style import PALETTE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NS = [20, 50, 100, 200, 500]
PS = np.round(np.arange(0.1, 1.0001, 0.1), 2)
D = 5
TRIALS = 100
rng = np.random.default_rng(0)


def loss_ratio(G):
    A = nx.to_numpy_array(G)
    deg = A.sum(axis=1)
    # The random-walk Laplacian D^-1(D-A) has the same spectrum as the symmetric normalized one.
    L_sym = np.eye(len(A)) - A / np.sqrt(np.outer(deg, deg))
    lam = np.sort(np.linalg.eigvalsh(L_sym))
    lam = lam[lam > 1e-9]
    return lam[:D].sum() / lam[-D:].sum()


rows = []
for n in NS:
    for p in PS:
        ratios = []
        while len(ratios) < TRIALS:
            G = nx.erdos_renyi_graph(n, p, seed=int(rng.integers(2**31)))
            if nx.is_connected(G):
                ratios.append(loss_ratio(G))
        rows.append((n, p, np.mean(ratios), 1.96 * np.std(ratios, ddof=1) / np.sqrt(TRIALS)))
        print("n={:<4} p={:.1f} ratio={:.4f}".format(n, p, rows[-1][2]))

rows = np.array(rows)
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
np.savetxt(os.path.join(ROOT, "results", "fig9_theorem.csv"), rows, delimiter=",",
           header="n,p,mean_ratio,ci95", comments="")

fig, ax = plt.subplots(figsize=(8, 5))
for i, n in enumerate(NS):
    sub = rows[rows[:, 0] == n]
    line = ax.errorbar(sub[:, 1], sub[:, 2], yerr=sub[:, 3], marker="o", capsize=3, label="n = {}".format(n),
                       color=PALETTE[i], markeredgecolor="black", markeredgewidth=0.5)
    s = np.sqrt(PS * (n - 1))
    ax.plot(PS, np.clip((s - 2) / (s + 2), 0, None), ls="--", color=PALETTE[i])
ax.set_xlabel("Edge density p")
ax.set_ylabel("min loss / max loss")
ax.set_title("Theorem 3.1: LE loss ratio for ER graphs (d = 5)")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(ROOT, "results", "fig9_theorem.png"), dpi=150)
print("saved results/fig9_theorem.png")
