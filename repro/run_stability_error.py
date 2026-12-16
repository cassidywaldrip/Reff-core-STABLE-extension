"""
Figure 10: ratio of STABLE's mean stability error (Eq. A.8) to the base algorithm's.

Same loop as the __main__ of stable/stable-alg/debias_model.py, for one graph and
only the alphas that stable-alg/Figures.ipynb plots (idx_to_graph): LE alpha=1e5
(1e6 for Facebook) and LINE alpha=100, with d=32, beta=1.0, ratio=1000, seed=0.
Stable LE runs first and augments `graph` in place, so Stable LINE sees the
augmented graph, as in the original loop.

Writes results/error_reductions_<graph>.pickle and the Fig 10b KDE plots into
stable/stable-alg/plots/.

Usage: .venv/bin/python repro/run_stability_error.py Facebook
"""
import os
import pickle
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALG_DIR = os.path.join(ROOT, "stable", "stable-alg")
sys.path.insert(0, ALG_DIR)
os.chdir(ALG_DIR)
os.makedirs("plots", exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import networkx as nx
import debias_model

EDGELISTS = {
    "Facebook": "facebook_combined.edgelist",
    "Autonomous Systems": "AS.edgelist",
    "Protein-Protein": "ppi.edgelist",
    "ca-HepTh": "ca-HepTh.edgelist",
    "LastFM": "lastfm_asia_edges.edgelist",
    "Wikipedia": "wikipedia.edgelist",
}

name = sys.argv[1]
graph = nx.read_edgelist(os.path.join(ROOT, "node2vec", "graph", EDGELISTS[name]))
graph.remove_edges_from(nx.selfloop_edges(graph))
sim = nx.to_numpy_matrix(graph)
beta, dimension, ratio = 1.0, 32, 1000
batch_size = int(len(graph) / 5)
alpha_le = 1e6 if name == "Facebook" else 1e5
alpha_line = 100

FairModel = debias_model.DebiasModel()
FairModel.stable_LE("{}_stable_LE_{}".format(name, alpha_le), graph, sim, alpha_le, beta,
                    dimension=dimension, ratio=ratio, negative=5, init_lr=0.025,
                    batch_size=batch_size, seed=0, save_plot=True)
FairModel.stable_line("{}_stable_LINE_{}".format(name, alpha_line), graph, sim, True, alpha_line,
                      dimension=dimension, ratio=ratio, negative=5, init_lr=0.025,
                      batch_size=batch_size, seed=0, save_plot=True)

os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
with open(os.path.join(ROOT, "results", "error_reductions_{}.pickle".format(name)), "wb") as f:
    pickle.dump(FairModel.get_error_reductions(), f)
print(name, FairModel.get_error_reductions())
