# STABLE: Reproduction and Extension

This repository contains our work on **"STABLE: Identifying and Mitigating Instability in Embeddings of the
Degenerate Core"** by David Liu and Tina Eliassi-Rad (SDM 2023). It has two parts:

```
reproduction/   reproduction of the paper's main results using the authors' code
extension/      a new regularizer for STABLE based on effective resistance
```

## Background

The **degenerate core** of a graph is its densest k-core (the k_max-core). The paper shows that the core's
embedding can change a lot as outer k-shells are removed, even though the core itself doesn't change. It calls
this *instability*. The paper then proposes **STABLE**, a regularizer for Laplacian Eigenmaps (LE) and LINE. It
pushes the core's embedding inside the full graph toward the embedding the core would get on its own.

## `reproduction/`

This folder reproduces the paper's core results with the authors' public code
([dliu18/stable](https://github.com/dliu18/stable), commit `c899802`). It covers:

- **Table 2:** dataset statistics.
- **Figures 1–7:** the instability analysis (SHARE), for PCA, LE, HOPE and node2vec.
- **Table 3:** link-prediction accuracy with and without STABLE.
- **Figure 9:** Theorem 3.1.
- **Figure 10:** how much STABLE reduces instability.

The folder contains:

- `setup.sh`, which builds a pinned Python 3.9 environment, clones the authors' code and its dependencies at
  fixed commits, applies our patches and downloads the data;
- `run_all.sh`, which runs the whole pipeline;
- our scripts, our patches to the authors' code, and every figure and table we produced.

**Main findings:**

- The paper's central result reproduces: instability coincides with jumps in the core's edge density.
- Table 3 matches the paper only with the hyperparameters in the released code, not the ones stated in
  the paper.
- Stable LINE makes the core much more stable. Stable LE barely changes instability, which the paper's own
  figure also shows.
- We found a bug in the released code: Stable LE modifies the training graph that LINE and Stable LINE then
  train on. This inflates one of the paper's reported gains.

See [`reproduction/README.md`](reproduction/README.md) for setup, the script for each figure and table,
detailed results, and the full list of issues and changes.

## `extension/`

`extension/stable_extension.py` tests a different target for the regularizer. STABLE makes the core's
embedding match the embedding of the core on its own. The extension instead makes the squared distances
between core nodes match their **effective resistance**, a measure of how well-connected two nodes are
through the graph. A learned scale factor allows the two to differ by a constant. Each training run compares
four methods:

| Method | Regularization target for core-node pairs |
|---|---|
| `Base` | none (plain LE or LINE) |
| `STABLE` | the paper's target: proximities from an embedding of the core on its own |
| `Reff_core` | effective resistance within the core on its own (the same at every k) |
| `Reff_full` | effective resistance in the current k-core graph (changes with k) |

Both LE and LINE are re-implemented in PyTorch, so all four methods share the same optimizer and training
loop. They do not use the authors' code. For each method the script reports:

- **instability:** the earth mover's distance between the core's distribution of normalized pairwise
  distances at k = 1 and at higher k;
- **link-prediction AUC:** on a 90/10 split of the edges, with the embedding trained on the full training
  graph.

The penalty weights are set so the methods can be compared fairly. For LE, the effective-resistance penalty
starts at the same size as STABLE's, which uses the paper's α. For LINE, every regularizer starts at 10× the
base loss.

The script runs three experiments in sequence:

1. **LE:** 3 values of k (1, the middle, and k_max), 5 seeds, on five graphs (Facebook, ca-HepTh, PPI,
   Wikipedia, LastFM).
2. **LINE:** the same design.
3. **Full curves:** instability at up to 20 values of k for both LE and LINE, with 1 seed. `Reff_full` is off
   by default because it is expensive on large graphs.

Each experiment writes a CSV of instability and AUC per graph and seed. The third also writes a summary CSV.

**Running it:**

- **Dependencies:** `torch`, `networkx>=3`, `scipy`, `scikit-learn`, `pandas`, `joblib`, `tqdm`. This is a
  separate environment from `reproduction/`, which needs networkx < 3.
- **Paths:** edit `GRAPH_DIR` and the `OUT_*` paths at the top of each of the three sections. They point to
  the cluster where the script was run.
- **Data:** the input files are the same SNAP and node2vec downloads used in `reproduction/`, renamed to
  `facebook.gz`, `ca-hepth.gz`, `ppi.mat`, `wikipedia.mat` and `lastfm.zip`.
- **Parallelism:** the script runs in parallel with joblib. On a SLURM cluster it uses
  `SLURM_CPUS_PER_TASK` workers.
- **Language:** the code comments are in Italian.

## Citation

```bibtex
@inproceedings{liu2023stable,
  title     = {{STABLE}: Identifying and Mitigating Instability in Embeddings of the Degenerate Core},
  author    = {Liu, David and Eliassi-Rad, Tina},
  booktitle = {Proceedings of the SIAM International Conference on Data Mining (SDM)},
  year      = {2023}
}
```
