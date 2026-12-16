"""
Table 3: link-prediction AUC for LE / Stable LE / LINE / Stable LINE.

A parallel version of stable/evaluate/link-prediction.py. Each job is one
(graph, trial): a random 85/5/10 edge split followed by all four algorithms,
the same unit of work as rocs_for_graph in link-prediction-parallel.py.

Settings:
  code  : as committed in link-prediction.py   (15 trials, LINE alpha=100, LE beta=1.0)
  paper : as stated in Appendix A.5             (5 trials,  LINE alpha=10,  LE beta=0.1)
LE alpha is 1e5 (1e6 for Facebook) in both. d=32 in both (paper does not state d).

--fix-augment passes a copy of the training graph to each algorithm. Without it
(the authors' behaviour), Stable LE adds a degenerate-core clique to the shared
training graph in place, so LINE and Stable LINE then train on the augmented graph.

Usage (from the project root):
  .venv/bin/python repro/run_link_prediction.py --setting code  --workers 8
  .venv/bin/python repro/run_link_prediction.py --setting paper --workers 8
"""
import argparse
import os
import sys
import time
import warnings
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.join(ROOT, "stable", "evaluate")
GRAPH_DIR = os.path.join(ROOT, "node2vec", "graph")

SETTINGS = {
    "code": {"iterations": 15, "alpha_line": 100, "beta": 1.0},
    "paper": {"iterations": 5, "alpha_line": 10, "beta": 0.1},
}
GRAPHS = [
    ("Facebook", "facebook_combined.edgelist", 1e6),
    ("Autonomous Systems", "AS.edgelist", 1e5),
    ("Protein-Protein", "ppi.edgelist", 1e5),
    ("ca-HepTh", "ca-HepTh.edgelist", 1e5),
    ("LastFM", "lastfm_asia_edges.edgelist", 1e5),
    ("Wikipedia", "wikipedia.edgelist", 1e5),
]
D = 32


def run_job(job):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    warnings.filterwarnings("ignore")
    sys.path.insert(0, EVAL_DIR)
    os.chdir(EVAL_DIR)
    import numpy as np
    import networkx as nx
    import utils
    import embed_cores

    setting, graph_name, edgelist, alpha_le, iteration, fix_augment = job
    cfg = SETTINGS[setting]

    G = nx.read_edgelist(os.path.join(GRAPH_DIR, edgelist))
    G.remove_edges_from(nx.selfloop_edges(G))
    A = nx.to_scipy_sparse_matrix(G, dtype=float)

    # REPRO: explicit per-trial seed so splits are reproducible
    np.random.seed(1000 * (setting == "paper") + iteration)
    data_splits = utils.train_val_test_split(A)
    training_graph = nx.from_scipy_sparse_matrix(data_splits["adjacency_train"],
                                                 create_using=nx.Graph(),
                                                 edge_attribute="weight")

    algorithms = [
        ("LE", lambda g: embed_cores.lap_lambda("NA", g, D)),
        ("Stable LE", lambda g: embed_cores.stable_lap_lambda("NA", g, D, alpha_le, cfg["beta"])),
        ("LINE", lambda g: embed_cores.line_lambda("NA", g, D)),
        ("Stable LINE", lambda g: embed_cores.stable_line_lambda("NA", g, D, cfg["alpha_line"])),
    ]
    results = []
    for alg_name, fn in algorithms:
        g = training_graph.copy() if fix_augment else training_graph
        start = time.time()
        emb = fn(g)
        runtime = time.time() - start
        roc, f1 = utils.link_prediction(data_splits, emb)
        results.append({"Graph": graph_name, "Algorithm": alg_name, "Runtime": runtime,
                        "ROC": roc, "F1": f1, "iteration": iteration, "setting": setting,
                        "fix_augment": fix_augment})
        print("{} | {} | iter {} | {} ROC={:.4f} ({:.0f}s)".format(
            setting, graph_name, iteration, alg_name, roc, runtime), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--setting", choices=SETTINGS.keys(), required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--fix-augment", action="store_true")
    parser.add_argument("--graphs", nargs="*", default=None, help="subset of graph names")
    parser.add_argument("--iterations", type=int, default=None, help="override trial count")
    parser.add_argument("--tag", default="", help="suffix for the output csv")
    args = parser.parse_args()

    import pandas as pd
    cfg = SETTINGS[args.setting]
    iterations = args.iterations or cfg["iterations"]
    graphs = [g for g in GRAPHS if args.graphs is None or g[0] in args.graphs]
    # Interleave graphs so the memory-heavy AS jobs (dense 23K x 23K matrices) are spread out.
    jobs = [(args.setting, name, edgelist, alpha_le, it, args.fix_augment)
            for it in range(iterations) for name, edgelist, alpha_le in graphs]

    start = time.time()
    with Pool(args.workers, maxtasksperchild=1) as pool:
        results = [r for job_results in pool.imap_unordered(run_job, jobs) for r in job_results]
    suffix = ("_fixaug" if args.fix_augment else "") + args.tag
    out = os.path.join(ROOT, "results", "link-prediction-{}{}.csv".format(args.setting, suffix))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(results).to_csv(out, index=False)
    print("Wrote {} ({:.0f} s)".format(out, time.time() - start))


if __name__ == "__main__":
    main()
