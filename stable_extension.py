"""Script unificato: analisi STABLE su LE, LINE e curve complete.

Ogni sezione riproduce uno degli script originali e salva i propri risultati
nei percorsi configurati al suo interno. Le sezioni vengono eseguite in ordine.
"""


# ============================================================================
# Laplacian Eigenmaps (LE)
# ============================================================================

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip
import zipfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import networkx as nx
import scipy.io
from sklearn.manifold import SpectralEmbedding
from sklearn.metrics import roc_auc_score
from scipy.spatial.distance import pdist
from scipy.stats import wasserstein_distance, ttest_rel
from joblib import Parallel, delayed
from tqdm import tqdm

# ============================================================
# CONFIGURAZIONE FINALE LE
# ============================================================
D_PAPER = 32
BETA = 1.0
EPOCHS = 200
LR = 0.05
TEST_FRAC = 0.1
SEEDS = [0, 1, 2, 3, 4]
N_SHARE_LEVELS = 3
N_JOBS = -1

GRAPH_DIR = "/scratch/santagata.l/Flexible model selection for mechanistic network models/real_graphs"
OUT_CSV = "/scratch/santagata.l/le_share3_final_reff_vs_stable.csv"

ORIGINAL_ALPHA_STABLE = {
    "Facebook": 1e6, "PPI": 1e5, "ca-HepTh": 1e5, "Wikipedia": 1e5, "LastFM": 1e5,
}

GRAPH_FILES = {
    "Facebook":  f"{GRAPH_DIR}/facebook.gz",
    "ca-HepTh":  f"{GRAPH_DIR}/ca-hepth.gz",
    "PPI":       f"{GRAPH_DIR}/ppi.mat",
    "Wikipedia": f"{GRAPH_DIR}/wikipedia.mat",
    "LastFM":    f"{GRAPH_DIR}/lastfm.zip",
}

def load_graph(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt") as f:
            G = nx.read_edgelist(f, comments="#")
    elif path.endswith(".mat"):
        mat = scipy.io.loadmat(path)
        G = nx.from_scipy_sparse_array(mat["network"])
    elif path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            csv_candidates = [n for n in z.namelist() if n.endswith(".csv") and "edges" in n.lower()]
            if not csv_candidates:
                csv_candidates = [n for n in z.namelist() if n.endswith(".csv")]
            with z.open(csv_candidates[0]) as f:
                df = pd.read_csv(f)
            G = nx.from_pandas_edgelist(df, source=df.columns[0], target=df.columns[1])
    else:
        raise ValueError(f"Formato non supportato: {path}")
    G.remove_edges_from(nx.selfloop_edges(G))
    return G

def train_test_split_graph(G, test_frac=TEST_FRAC, seed=0):
    rng = np.random.default_rng(seed)
    edges = list(G.edges())
    n_test = int(len(edges) * test_frac)
    perm = rng.permutation(len(edges))
    pos_raw = [edges[i] for i in perm[:n_test]]
    train_edges = [edges[i] for i in perm[n_test:]]

    G_train = nx.Graph()
    G_train.add_nodes_from(G.nodes())
    G_train.add_edges_from(train_edges)
    lcc_nodes = max(nx.connected_components(G_train), key=len)
    G_train = G_train.subgraph(lcc_nodes).copy()

    lcc_list = list(G_train.nodes())
    pos_test = [(u, v) for (u, v) in pos_raw if u in lcc_nodes and v in lcc_nodes]
    existing = set(G.edges()) | set((v, u) for (u, v) in G.edges())
    neg_test = []
    n_lcc = len(lcc_list)
    while len(neg_test) < len(pos_test):
        idx_pairs = rng.integers(0, n_lcc, size=(len(pos_test) - len(neg_test)) * 2).reshape(-1, 2)
        for i, j in idx_pairs:
            if i != j:
                u, v = lcc_list[i], lcc_list[j]
                if (u, v) not in existing:
                    neg_test.append((u, v))
                    existing.add((u, v))
                    existing.add((v, u))
                    if len(neg_test) == len(pos_test):
                        break
    return G_train, pos_test, neg_test

def find_cores(graph):
    core_numbers = nx.core_number(graph)
    max_k = max(core_numbers.values())
    return [graph.subgraph([n for n in core_numbers if core_numbers[n] >= k]).copy()
            for k in range(1, max_k + 1)]

def get_degenerate_nodes(graph):
    core_numbers = nx.core_number(graph)
    max_k = max(core_numbers.values())
    return [n for n in graph if core_numbers[n] == max_k]

def get_cores_subset(cores, subset_size=N_SHARE_LEVELS):
    if len(cores) <= subset_size:
        return cores
    idxs = [0, len(cores) // 2, len(cores) - 1]
    return [cores[i] for i in sorted(set(idxs))]

def safe_dim(n_nodes, requested_d):
    return min(requested_d, max(n_nodes - 1, 1))

def laplacian_eigenmaps(graph, d, seed, nodelist=None):
    adj = nx.to_numpy_array(graph, nodelist=nodelist)
    d_eff = safe_dim(adj.shape[0], d)
    return SpectralEmbedding(n_components=d_eff, affinity="precomputed", random_state=seed).fit_transform(adj)

def isolated_proximities_direct(graph, degenerate_nodes, d, seed):
    core = graph.subgraph(degenerate_nodes)
    emb = laplacian_eigenmaps(core, d, seed, nodelist=degenerate_nodes)
    emb_t = torch.as_tensor(emb, dtype=torch.float32)
    p = torch.sigmoid(emb_t @ emb_t.T)
    p.fill_diagonal_(1.0)
    return p.numpy()

def effective_resistance_matrix_core(graph, degenerate_nodes):
    core = graph.subgraph(degenerate_nodes)
    L = nx.laplacian_matrix(core, nodelist=degenerate_nodes).toarray().astype(np.float64)
    eigvals, eigvecs = np.linalg.eigh(L)
    eigvals_inv = np.where(eigvals > 1e-10, 1.0 / eigvals, 0.0)
    L_pinv = (eigvecs * eigvals_inv) @ eigvecs.T
    diag = np.diag(L_pinv)
    return np.clip(diag[:, None] + diag[None, :] - 2.0 * L_pinv, 0.0, None)

def effective_resistance_matrix_full(graph, nodes, degenerate_nodes):
    L = nx.laplacian_matrix(graph, nodelist=nodes).toarray().astype(np.float64)
    eigvals, eigvecs = np.linalg.eigh(L)
    eigvals_inv = np.where(eigvals > 1e-10, 1.0 / eigvals, 0.0)
    node2id = {n: i for i, n in enumerate(nodes)}
    idx = [node2id[n] for n in degenerate_nodes]
    U_sub = eigvecs[idx, :]
    sub = (U_sub * eigvals_inv) @ U_sub.T
    diag = np.diag(sub)
    return np.clip(diag[:, None] + diag[None, :] - 2.0 * sub, 0.0, None)

def train_le_distance(u_idx, v_idx, weights, degen_idx, M_norm, E0_np, alpha, beta=BETA,
                      epochs=EPOCHS, lr=LR, seed=0):
    torch.manual_seed(seed)
    E0 = torch.tensor(E0_np, dtype=torch.float32)
    E = E0.clone().requires_grad_(True)
    M_t = torch.as_tensor(M_norm, dtype=torch.float32)
    log_c = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([E, log_c], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        diff = E[u_idx] - E[v_idx]
        base_loss = (weights * (diff ** 2).sum(dim=1)).mean()
        E_degen = E[degen_idx]
        pdist_sq = ((E_degen.unsqueeze(1) - E_degen.unsqueeze(0)) ** 2).sum(-1)
        c = torch.exp(log_c)
        dist_loss = alpha * ((pdist_sq - c * M_t) ** 2).mean()
        dev_loss = beta * ((E - E0) ** 2).mean()
        loss = base_loss + dist_loss + dev_loss
        loss.backward()
        opt.step()
    return E.detach().numpy()

def train_le_stable(u_idx, v_idx, weights, degen_idx, target_prox_np, E0_np, alpha, beta=BETA,
                    epochs=EPOCHS, lr=LR, seed=0):
    torch.manual_seed(seed)
    E0 = torch.tensor(E0_np, dtype=torch.float32)
    E = E0.clone().requires_grad_(True)
    target_t = torch.as_tensor(target_prox_np, dtype=torch.float32)
    opt = torch.optim.Adam([E], lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        diff = E[u_idx] - E[v_idx]
        base_loss = (weights * (diff ** 2).sum(dim=1)).mean()
        E_degen = E[degen_idx]
        curr_prox = torch.sigmoid(E_degen @ E_degen.T)
        stab_loss = alpha * ((curr_prox - target_t) ** 2).mean()
        dev_loss = beta * ((E - E0) ** 2).mean()
        loss = base_loss + stab_loss + dev_loss
        loss.backward()
        opt.step()
    return E.detach().numpy()

def get_norm_pdist(emb, nodes, dn):
    node2id = {n: i for i, n in enumerate(nodes)}
    degen_emb = emb[[node2id[n] for n in dn]]
    d = pdist(degen_emb)
    return d / (d.mean() + 1e-12)

def link_prediction_auc_holdout(embedding, node2id, pos_test, neg_test):
    u_pos = np.array([node2id[u] for u, _ in pos_test], dtype=np.int64)
    v_pos = np.array([node2id[v] for _, v in pos_test], dtype=np.int64)
    u_neg = np.array([node2id[u] for u, _ in neg_test], dtype=np.int64)
    v_neg = np.array([node2id[v] for _, v in neg_test], dtype=np.int64)
    def cos_sim(u, v):
        num = np.sum(embedding[u] * embedding[v], axis=1)
        den = np.linalg.norm(embedding[u], axis=1) * np.linalg.norm(embedding[v], axis=1) + 1e-10
        return num / den
    pos_s = cos_sim(u_pos, v_pos)
    neg_s = cos_sim(u_neg, v_neg)
    y_true = np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_s))])
    return float(roc_auc_score(y_true, np.concatenate([pos_s, neg_s])))

def run_single_task(graph_name, path, seed):
    try:
        torch.set_num_threads(1)
        G_full = load_graph(path)
        G_train, pos_test, neg_test = train_test_split_graph(G_full, test_frac=TEST_FRAC, seed=seed)
        dn = get_degenerate_nodes(G_train)
        levels = get_cores_subset(find_cores(G_train), N_SHARE_LEVELS)
        d_eff = safe_dim(min(len(c) for c in levels), D_PAPER)
        alpha_stable = ORIGINAL_ALPHA_STABLE[graph_name]

        isolated_prox_np = isolated_proximities_direct(G_train, dn, d_eff, seed)
        R_core = effective_resistance_matrix_core(G_train, dn)
        R_core_norm = R_core / (R_core.mean() + 1e-8)

        methods = ["Base", "STABLE", "Reff_core", "Reff_full"]
        dists_by_method = {m: [] for m in methods}
        aucs = {}

        for lvl_idx, G_lvl in enumerate(levels):
            nodes = list(G_lvl.nodes())
            node2id = {n: i for i, n in enumerate(nodes)}
            edges = list(G_lvl.edges())
            u_idx = torch.tensor([node2id[e[0]] for e in edges], dtype=torch.long)
            v_idx = torch.tensor([node2id[e[1]] for e in edges], dtype=torch.long)
            weights = torch.tensor([G_lvl[e[0]][e[1]].get("weight", 1.0) for e in edges], dtype=torch.float32)
            degen_idx = torch.tensor([node2id[n] for n in dn], dtype=torch.long)

            E0_np = laplacian_eigenmaps(G_lvl, d_eff, seed, nodelist=nodes)
            dists_by_method["Base"].append(get_norm_pdist(E0_np, nodes, dn))
            if lvl_idx == 0:
                aucs["AUC_Base"] = link_prediction_auc_holdout(E0_np, node2id, pos_test, neg_test)

            R_full = effective_resistance_matrix_full(G_lvl, nodes, dn)
            R_full_norm = R_full / (R_full.mean() + 1e-8)

            E0_t = torch.tensor(E0_np, dtype=torch.float32)
            base_loss = (weights * ((E0_t[u_idx] - E0_t[v_idx]) ** 2).sum(dim=1)).mean().item() + 1e-12
            E_degen = E0_t[degen_idx]
            pdist_sq = ((E_degen.unsqueeze(1) - E_degen.unsqueeze(0)) ** 2).sum(-1)

            raw_s  = ((torch.sigmoid(E_degen @ E_degen.T) - torch.as_tensor(isolated_prox_np, dtype=torch.float32)) ** 2).mean().item() + 1e-12
            raw_rc = ((pdist_sq - torch.as_tensor(R_core_norm, dtype=torch.float32)) ** 2).mean().item() + 1e-12
            raw_rf = ((pdist_sq - torch.as_tensor(R_full_norm, dtype=torch.float32)) ** 2).mean().item() + 1e-12

            implied_ratio = alpha_stable * raw_s / base_loss
            a_rc = implied_ratio * base_loss / raw_rc
            a_rf = implied_ratio * base_loss / raw_rf

            emb_S  = train_le_stable(u_idx, v_idx, weights, degen_idx, isolated_prox_np, E0_np, alpha_stable, seed=seed)
            emb_Rc = train_le_distance(u_idx, v_idx, weights, degen_idx, R_core_norm, E0_np, a_rc, seed=seed)
            emb_Rf = train_le_distance(u_idx, v_idx, weights, degen_idx, R_full_norm, E0_np, a_rf, seed=seed)

            dists_by_method["STABLE"].append(get_norm_pdist(emb_S, nodes, dn))
            dists_by_method["Reff_core"].append(get_norm_pdist(emb_Rc, nodes, dn))
            dists_by_method["Reff_full"].append(get_norm_pdist(emb_Rf, nodes, dn))

            if lvl_idx == 0:
                aucs["AUC_STABLE"]    = link_prediction_auc_holdout(emb_S,  node2id, pos_test, neg_test)
                aucs["AUC_Reff_core"] = link_prediction_auc_holdout(emb_Rc, node2id, pos_test, neg_test)
                aucs["AUC_Reff_full"] = link_prediction_auc_holdout(emb_Rf, node2id, pos_test, neg_test)

        row = {"Graph": graph_name, "Seed": seed, "Core_Size": len(dn)}
        for m in methods:
            d0 = dists_by_method[m][0]
            row[f"EMD_{m}"] = float(np.mean([wasserstein_distance(d0, dl) for dl in dists_by_method[m][1:]]))
        row.update(aucs)
        return row, None
    except Exception as e:
        return None, f"[ERR] {graph_name} seed={seed}: {e}"

tasks = [(g, p, s) for g, p in GRAPH_FILES.items() for s in SEEDS]
gen = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
    delayed(run_single_task)(g, p, s) for g, p, s in tasks
)
rows = []
with tqdm(total=len(tasks), desc="LE SHARE 3-Level Final", unit="run") as pbar:
    for res, err in gen:
        if err:
            tqdm.write(err)
        else:
            rows.append(res)
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
        pbar.update(1)

df = pd.read_csv(OUT_CSV).sort_values(["Graph", "Seed"])
df.to_csv(OUT_CSV, index=False)


# ============================================================================
# LINE
# ============================================================================

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import gzip
import zipfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import networkx as nx
import scipy.io
from sklearn.metrics import roc_auc_score
from scipy.spatial.distance import pdist
from scipy.stats import wasserstein_distance, ttest_rel
from joblib import Parallel, delayed
from tqdm import tqdm

# ============================================================
# CONFIGURAZIONE FINALE LINE
# ============================================================
D_PAPER = 32
NEG_K = 5
TAU = 5.0
EPOCHS = 150
LR = 0.05
LAMBDA_REG = 10.0
BETA = 0.1
TEST_FRAC = 0.1
SEEDS = [0, 1, 2, 3, 4]
N_SHARE_LEVELS = 3
N_JOBS = -1

GRAPH_DIR = "/scratch/santagata.l/Flexible model selection for mechanistic network models/real_graphs"
OUT_CSV = "/scratch/santagata.l/line_share3_final_reff_vs_stable.csv"

GRAPH_FILES = {
    "Facebook":  f"{GRAPH_DIR}/facebook.gz",
    "ca-HepTh":  f"{GRAPH_DIR}/ca-hepth.gz",
    "PPI":       f"{GRAPH_DIR}/ppi.mat",
    "Wikipedia": f"{GRAPH_DIR}/wikipedia.mat",
    "LastFM":    f"{GRAPH_DIR}/lastfm.zip",
}

def load_graph(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt") as f:
            G = nx.read_edgelist(f, comments="#")
    elif path.endswith(".mat"):
        mat = scipy.io.loadmat(path)
        G = nx.from_scipy_sparse_array(mat["network"])
    elif path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            csv_candidates = [n for n in z.namelist() if n.endswith(".csv") and "edges" in n.lower()]
            if not csv_candidates:
                csv_candidates = [n for n in z.namelist() if n.endswith(".csv")]
            with z.open(csv_candidates[0]) as f:
                df = pd.read_csv(f)
            G = nx.from_pandas_edgelist(df, source=df.columns[0], target=df.columns[1])
    else:
        raise ValueError(f"Formato non supportato: {path}")
    G.remove_edges_from(nx.selfloop_edges(G))
    return G

def train_test_split_graph(G, test_frac=TEST_FRAC, seed=0):
    rng = np.random.default_rng(seed)
    edges = list(G.edges())
    n_test = int(len(edges) * test_frac)
    perm = rng.permutation(len(edges))
    pos_raw = [edges[i] for i in perm[:n_test]]
    train_edges = [edges[i] for i in perm[n_test:]]

    G_train = nx.Graph()
    G_train.add_nodes_from(G.nodes())
    G_train.add_edges_from(train_edges)
    lcc_nodes = max(nx.connected_components(G_train), key=len)
    G_train = G_train.subgraph(lcc_nodes).copy()

    lcc_list = list(G_train.nodes())
    pos_test = [(u, v) for (u, v) in pos_raw if u in lcc_nodes and v in lcc_nodes]
    existing = set(G.edges()) | set((v, u) for (u, v) in G.edges())
    neg_test = []
    n_lcc = len(lcc_list)
    while len(neg_test) < len(pos_test):
        idx_pairs = rng.integers(0, n_lcc, size=(len(pos_test) - len(neg_test)) * 2).reshape(-1, 2)
        for i, j in idx_pairs:
            if i != j:
                u, v = lcc_list[i], lcc_list[j]
                if (u, v) not in existing:
                    neg_test.append((u, v))
                    existing.add((u, v))
                    existing.add((v, u))
                    if len(neg_test) == len(pos_test):
                        break
    return G_train, pos_test, neg_test

def find_cores(graph):
    core_numbers = nx.core_number(graph)
    max_k = max(core_numbers.values())
    return [graph.subgraph([n for n in core_numbers if core_numbers[n] >= k]).copy()
            for k in range(1, max_k + 1)]

def get_degenerate_nodes(graph):
    core_numbers = nx.core_number(graph)
    max_k = max(core_numbers.values())
    return [n for n in graph if core_numbers[n] == max_k]

def get_cores_subset(cores, subset_size=N_SHARE_LEVELS):
    if len(cores) <= subset_size:
        return cores
    idxs = [0, len(cores) // 2, len(cores) - 1]
    return [cores[i] for i in sorted(set(idxs))]

def effective_resistance_matrix_core(graph, degenerate_nodes):
    core = graph.subgraph(degenerate_nodes)
    L = nx.laplacian_matrix(core, nodelist=degenerate_nodes).toarray().astype(np.float64)
    eigvals, eigvecs = np.linalg.eigh(L)
    eigvals_inv = np.where(eigvals > 1e-10, 1.0 / eigvals, 0.0)
    L_pinv = (eigvecs * eigvals_inv) @ eigvecs.T
    diag = np.diag(L_pinv)
    return np.clip(diag[:, None] + diag[None, :] - 2.0 * L_pinv, 0.0, None)

def effective_resistance_matrix_full(graph, nodes, degenerate_nodes):
    L = nx.laplacian_matrix(graph, nodelist=nodes).toarray().astype(np.float64)
    eigvals, eigvecs = np.linalg.eigh(L)
    eigvals_inv = np.where(eigvals > 1e-10, 1.0 / eigvals, 0.0)
    node2id = {n: i for i, n in enumerate(nodes)}
    idx = [node2id[n] for n in degenerate_nodes]
    U_sub = eigvecs[idx, :]
    sub = (U_sub * eigvals_inv) @ U_sub.T
    diag = np.diag(sub)
    return np.clip(diag[:, None] + diag[None, :] - 2.0 * sub, 0.0, None)

def line_base_loss(E_norm, u_idx, v_idx, neg_v_idx):
    pos_dot = TAU * (E_norm[u_idx] * E_norm[v_idx]).sum(dim=1)
    pos_loss = F.softplus(-pos_dot).mean()
    neg_dot = TAU * (E_norm[u_idx].unsqueeze(1) * E_norm[neg_v_idx]).sum(dim=-1)
    neg_loss = F.softplus(neg_dot).mean()
    return pos_loss + neg_loss

def train_line_base(graph, nodelist, d=D_PAPER, epochs=EPOCHS, lr=LR, seed=0):
    torch.manual_seed(seed)
    n = len(nodelist)
    node2id = {nd: i for i, nd in enumerate(nodelist)}
    edges = list(graph.edges())
    u_idx = torch.tensor([node2id[e[0]] for e in edges], dtype=torch.long)
    v_idx = torch.tensor([node2id[e[1]] for e in edges], dtype=torch.long)

    E = (torch.randn(n, d, dtype=torch.float32) * 0.1).requires_grad_(True)
    opt = torch.optim.Adam([E], lr=lr)
    n_edges = len(edges)
    for _ in range(epochs):
        opt.zero_grad()
        E_norm = F.normalize(E, p=2, dim=1)
        neg_v = torch.randint(0, n, (n_edges, NEG_K))
        loss = line_base_loss(E_norm, u_idx, v_idx, neg_v)
        loss.backward()
        opt.step()
    return F.normalize(E.detach(), p=2, dim=1).numpy()

def train_line_reg(u_idx, v_idx, n_nodes, degen_idx, E0_np, mode, target_np,
                   alpha, beta=BETA, epochs=EPOCHS, lr=LR, seed=0):
    torch.manual_seed(seed)
    E0 = torch.tensor(E0_np, dtype=torch.float32)
    E = E0.clone().requires_grad_(True)
    target_t = torch.as_tensor(target_np, dtype=torch.float32)
    params = [E]
    log_c = None
    if mode == "distance":
        log_c = torch.zeros(1, requires_grad=True)
        params.append(log_c)
    opt = torch.optim.Adam(params, lr=lr)
    n_edges = len(u_idx)

    for _ in range(epochs):
        opt.zero_grad()
        E_norm = F.normalize(E, p=2, dim=1)
        neg_v = torch.randint(0, n_nodes, (n_edges, NEG_K))
        b_loss = line_base_loss(E_norm, u_idx, v_idx, neg_v)
        E_degen = E_norm[degen_idx]
        if mode == "stable":
            curr_prox = torch.sigmoid(TAU * (E_degen @ E_degen.T))
            reg_loss = alpha * ((curr_prox - target_t) ** 2).mean()
        else:
            pdist_sq = ((E_degen.unsqueeze(1) - E_degen.unsqueeze(0)) ** 2).sum(-1)
            c = torch.exp(log_c)
            reg_loss = alpha * ((pdist_sq - c * target_t) ** 2).mean()
        dev_loss = beta * ((E_norm - E0) ** 2).mean()
        loss = b_loss + reg_loss + dev_loss
        loss.backward()
        opt.step()
    return F.normalize(E.detach(), p=2, dim=1).numpy()

def get_norm_pdist(emb, nodes, dn):
    node2id = {n: i for i, n in enumerate(nodes)}
    degen_emb = emb[[node2id[n] for n in dn]]
    d = pdist(degen_emb)
    return d / (d.mean() + 1e-12)

def link_prediction_auc_holdout(embedding, node2id, pos_test, neg_test):
    u_pos = np.array([node2id[u] for u, _ in pos_test], dtype=np.int64)
    v_pos = np.array([node2id[v] for _, v in pos_test], dtype=np.int64)
    u_neg = np.array([node2id[u] for u, _ in neg_test], dtype=np.int64)
    v_neg = np.array([node2id[v] for _, v in neg_test], dtype=np.int64)
    pos_s = np.sum(embedding[u_pos] * embedding[v_pos], axis=1)
    neg_s = np.sum(embedding[u_neg] * embedding[v_neg], axis=1)
    y_true = np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_s))])
    return float(roc_auc_score(y_true, np.concatenate([pos_s, neg_s])))

def run_single_task(graph_name, path, seed):
    try:
        torch.set_num_threads(1)
        G_full = load_graph(path)
        G_train, pos_test, neg_test = train_test_split_graph(G_full, test_frac=TEST_FRAC, seed=seed)
        dn = get_degenerate_nodes(G_train)
        levels = get_cores_subset(find_cores(G_train), N_SHARE_LEVELS)

        core_iso = G_train.subgraph(dn)
        emb_iso = train_line_base(core_iso, dn, d=D_PAPER, epochs=EPOCHS, lr=LR, seed=seed)
        emb_iso_t = torch.as_tensor(emb_iso, dtype=torch.float32)
        isolated_prox = torch.sigmoid(TAU * (emb_iso_t @ emb_iso_t.T))
        isolated_prox.fill_diagonal_(1.0)
        isolated_prox_np = isolated_prox.numpy()

        R_core = effective_resistance_matrix_core(G_train, dn)
        R_core_norm = R_core / (R_core.mean() + 1e-8)

        methods = ["Base", "STABLE", "Reff_core", "Reff_full"]
        dists_by_method = {m: [] for m in methods}
        aucs = {}

        for lvl_idx, G_lvl in enumerate(levels):
            nodes = list(G_lvl.nodes())
            n_nodes = len(nodes)
            node2id = {n: i for i, n in enumerate(nodes)}
            edges = list(G_lvl.edges())
            u_idx = torch.tensor([node2id[e[0]] for e in edges], dtype=torch.long)
            v_idx = torch.tensor([node2id[e[1]] for e in edges], dtype=torch.long)
            degen_idx = torch.tensor([node2id[n] for n in dn], dtype=torch.long)

            E0_np = train_line_base(G_lvl, nodes, d=D_PAPER, epochs=EPOCHS, lr=LR, seed=seed + lvl_idx * 100)
            dists_by_method["Base"].append(get_norm_pdist(E0_np, nodes, dn))
            if lvl_idx == 0:
                aucs["AUC_Base"] = link_prediction_auc_holdout(E0_np, node2id, pos_test, neg_test)

            R_full = effective_resistance_matrix_full(G_lvl, nodes, dn)
            R_full_norm = R_full / (R_full.mean() + 1e-8)

            E0_t = torch.tensor(E0_np, dtype=torch.float32)
            torch.manual_seed(seed)
            neg_s = torch.randint(0, n_nodes, (len(edges), NEG_K))
            base_raw = line_base_loss(E0_t, u_idx, v_idx, neg_s).item()
            E_degen = E0_t[degen_idx]
            pdist_sq = ((E_degen.unsqueeze(1) - E_degen.unsqueeze(0)) ** 2).sum(-1)

            raw_s  = ((torch.sigmoid(TAU * (E_degen @ E_degen.T)) - isolated_prox) ** 2).mean().item() + 1e-12
            raw_rc = ((pdist_sq - torch.as_tensor(R_core_norm, dtype=torch.float32)) ** 2).mean().item() + 1e-12
            raw_rf = ((pdist_sq - torch.as_tensor(R_full_norm, dtype=torch.float32)) ** 2).mean().item() + 1e-12

            configs = [
                ("STABLE",    "stable",   isolated_prox_np, LAMBDA_REG * base_raw / raw_s),
                ("Reff_core", "distance", R_core_norm,      LAMBDA_REG * base_raw / raw_rc),
                ("Reff_full", "distance", R_full_norm,      LAMBDA_REG * base_raw / raw_rf),
            ]
            for m_name, mode, target_np, alpha_val in configs:
                emb_m = train_line_reg(u_idx, v_idx, n_nodes, degen_idx, E0_np, mode, target_np,
                                       alpha_val, seed=seed + lvl_idx * 100)
                dists_by_method[m_name].append(get_norm_pdist(emb_m, nodes, dn))
                if lvl_idx == 0:
                    aucs[f"AUC_{m_name}"] = link_prediction_auc_holdout(emb_m, node2id, pos_test, neg_test)

        row = {"Graph": graph_name, "Seed": seed, "Core_Size": len(dn)}
        for m in methods:
            d0 = dists_by_method[m][0]
            row[f"EMD_{m}"] = float(np.mean([wasserstein_distance(d0, dl) for dl in dists_by_method[m][1:]]))
        row.update(aucs)
        return row, None
    except Exception as e:
        return None, f"[ERR] {graph_name} seed={seed}: {e}"

tasks = [(g, p, s) for g, p in GRAPH_FILES.items() for s in SEEDS]
gen = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
    delayed(run_single_task)(g, p, s) for g, p, s in tasks
)
rows = []
with tqdm(total=len(tasks), desc="LINE SHARE 3-Level Final", unit="run") as pbar:
    for res, err in gen:
        if err:
            tqdm.write(err)
        else:
            rows.append(res)
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
        pbar.update(1)

df = pd.read_csv(OUT_CSV).sort_values(["Graph", "Seed"])
df.to_csv(OUT_CSV, index=False)


# ============================================================================
# Curve complete LE + LINE
# ============================================================================

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import gzip
import random
import zipfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import networkx as nx
import scipy.io
import scipy.sparse as sp
from scipy.sparse.linalg import splu
from sklearn.manifold import SpectralEmbedding
from sklearn.metrics import roc_auc_score
from scipy.spatial.distance import pdist
from scipy.stats import wasserstein_distance
from joblib import Parallel, delayed
from tqdm import tqdm

# ============================================================
# SWITCH VELOCITÀ (modifica solo qui)
# ============================================================
SEEDS = [0]                # 1 seed per curva veloce (~5x più veloce); [0,1,2,3,4] per multi-seed
MAX_K_POINTS = 20          # Max livelli k per grafo (None = letteralmente tutti i k)
INCLUDE_REFF_FULL = False  # Metti True se vuoi includere anche Reff_full nella curva

N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
print(f"Worker paralleli attivi: {N_JOBS}")

# ============================================================
# CONFIGURAZIONE MODELLI (identica agli script finali)
# ============================================================
D_PAPER = 32
TEST_FRAC = 0.1

BETA_LE = 1.0
EPOCHS_LE = 200
LR_LE = 0.05
ORIGINAL_ALPHA_STABLE = {
    "Facebook": 1e6, "PPI": 1e5, "ca-HepTh": 1e5, "Wikipedia": 1e5, "LastFM": 1e5,
}

NEG_K = 5
TAU = 5.0
EPOCHS_LINE = 150
LR_LINE = 0.05
LAMBDA_REG = 10.0
BETA_LINE = 0.1

GRAPH_DIR = "/scratch/santagata.l/Flexible model selection for mechanistic network models/real_graphs"
OUT_CURVE_CSV = "/scratch/santagata.l/all_levels_share_curve_raw.csv"
OUT_SUMMARY_CSV = "/scratch/santagata.l/all_levels_share_summary.csv"

GRAPH_FILES = {
    "Facebook":  f"{GRAPH_DIR}/facebook.gz",
    "ca-HepTh":  f"{GRAPH_DIR}/ca-hepth.gz",
    "PPI":       f"{GRAPH_DIR}/ppi.mat",
    "Wikipedia": f"{GRAPH_DIR}/wikipedia.mat",
    "LastFM":    f"{GRAPH_DIR}/lastfm.zip",
}

METHODS = ["Base", "STABLE", "Reff_core"] + (["Reff_full"] if INCLUDE_REFF_FULL else [])

# ============================================================
# 1. CARICAMENTO & SPLIT 90/10
# ============================================================
def load_graph(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt") as f:
            G = nx.read_edgelist(f, comments="#")
    elif path.endswith(".mat"):
        mat = scipy.io.loadmat(path)
        G = nx.from_scipy_sparse_array(mat["network"])
    elif path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            csv_candidates = [n for n in z.namelist() if n.endswith(".csv") and "edges" in n.lower()]
            if not csv_candidates:
                csv_candidates = [n for n in z.namelist() if n.endswith(".csv")]
            with z.open(csv_candidates[0]) as f:
                df = pd.read_csv(f)
            G = nx.from_pandas_edgelist(df, source=df.columns[0], target=df.columns[1])
    else:
        raise ValueError(f"Formato non supportato: {path}")
    G.remove_edges_from(nx.selfloop_edges(G))
    return G

def train_test_split_graph(G, test_frac=TEST_FRAC, seed=0):
    rng = np.random.default_rng(seed)
    edges = list(G.edges())
    n_test = int(len(edges) * test_frac)
    perm = rng.permutation(len(edges))
    pos_raw = [edges[i] for i in perm[:n_test]]
    train_edges = [edges[i] for i in perm[n_test:]]

    G_train = nx.Graph()
    G_train.add_nodes_from(G.nodes())
    G_train.add_edges_from(train_edges)
    lcc_nodes = max(nx.connected_components(G_train), key=len)
    G_train = G_train.subgraph(lcc_nodes).copy()

    lcc_list = list(G_train.nodes())
    pos_test = [(u, v) for (u, v) in pos_raw if u in lcc_nodes and v in lcc_nodes]
    existing = set(G.edges()) | set((v, u) for (u, v) in G.edges())
    neg_test = []
    n_lcc = len(lcc_list)
    while len(neg_test) < len(pos_test):
        idx_pairs = rng.integers(0, n_lcc, size=(len(pos_test) - len(neg_test)) * 2).reshape(-1, 2)
        for i, j in idx_pairs:
            if i != j:
                u, v = lcc_list[i], lcc_list[j]
                if (u, v) not in existing:
                    neg_test.append((u, v))
                    existing.add((u, v))
                    existing.add((v, u))
                    if len(neg_test) == len(pos_test):
                        break
    return G_train, pos_test, neg_test

def safe_dim(n_nodes, requested_d):
    return min(requested_d, max(n_nodes - 1, 1))

# ============================================================
# 2. EFFECTIVE RESISTANCE & METRICHE
# ============================================================
def effective_resistance_matrix_core(graph, degenerate_nodes):
    core = graph.subgraph(degenerate_nodes)
    L = nx.laplacian_matrix(core, nodelist=degenerate_nodes).toarray().astype(np.float64)
    eigvals, eigvecs = np.linalg.eigh(L)
    eigvals_inv = np.where(eigvals > 1e-10, 1.0 / eigvals, 0.0)
    L_pinv = (eigvecs * eigvals_inv) @ eigvecs.T
    diag = np.diag(L_pinv)
    return np.clip(diag[:, None] + diag[None, :] - 2.0 * L_pinv, 0.0, None)

def effective_resistance_matrix_full_fast(graph, nodes, degenerate_nodes):
    n = len(nodes)
    if n <= 350 or not nx.is_connected(graph):
        L = nx.laplacian_matrix(graph, nodelist=nodes).toarray().astype(np.float64)
        eigvals, eigvecs = np.linalg.eigh(L)
        eigvals_inv = np.where(eigvals > 1e-10, 1.0 / eigvals, 0.0)
        node2id = {nd: i for i, nd in enumerate(nodes)}
        idx = [node2id[nd] for nd in degenerate_nodes]
        U_sub = eigvecs[idx, :]
        sub = (U_sub * eigvals_inv) @ U_sub.T
        diag = np.diag(sub)
        return np.clip(diag[:, None] + diag[None, :] - 2.0 * sub, 0.0, None)

    node2id = {nd: i for i, nd in enumerate(nodes)}
    t_idx = np.array([node2id[nd] for nd in degenerate_nodes], dtype=np.int32)
    L = nx.laplacian_matrix(graph, nodelist=nodes).tocsc().astype(np.float64)
    lu = splu(L[:-1, :-1])

    m = len(t_idx)
    G_mat = np.zeros((m, m), dtype=np.float64)
    rhs = np.zeros(n - 1, dtype=np.float64)
    valid_mask = t_idx < (n - 1)
    valid_pos = np.where(valid_mask)[0]
    valid_nodes = t_idx[valid_mask]

    for a, node_i in zip(valid_pos, valid_nodes):
        rhs[node_i] = 1.0
        sol = lu.solve(rhs)
        rhs[node_i] = 0.0
        G_mat[a, valid_pos] = sol[valid_nodes]

    diag = np.diag(G_mat)
    return np.clip(diag[:, None] + diag[None, :] - 2.0 * G_mat, 0.0, None)

def fast_pdist_sq(X):
    sq = (X * X).sum(dim=1, keepdim=True)
    return (sq + sq.T - 2.0 * (X @ X.T)).clamp_min(0.0)

def get_norm_pdist(emb, node2id, dn):
    degen_emb = emb[[node2id[n] for n in dn]]
    d = pdist(degen_emb)
    return d / (d.mean() + 1e-12)

def link_prediction_auc_holdout(embedding, node2id, pos_test, neg_test, unit_norm=False):
    u_pos = np.array([node2id[u] for u, _ in pos_test], dtype=np.int64)
    v_pos = np.array([node2id[v] for _, v in pos_test], dtype=np.int64)
    u_neg = np.array([node2id[u] for u, _ in neg_test], dtype=np.int64)
    v_neg = np.array([node2id[v] for _, v in neg_test], dtype=np.int64)
    if unit_norm:
        pos_s = np.sum(embedding[u_pos] * embedding[v_pos], axis=1)
        neg_s = np.sum(embedding[u_neg] * embedding[v_neg], axis=1)
    else:
        def cos_sim(u, v):
            num = np.sum(embedding[u] * embedding[v], axis=1)
            den = np.linalg.norm(embedding[u], axis=1) * np.linalg.norm(embedding[v], axis=1) + 1e-10
            return num / den
        pos_s = cos_sim(u_pos, v_pos)
        neg_s = cos_sim(u_neg, v_neg)
    y_true = np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_s))])
    return float(roc_auc_score(y_true, np.concatenate([pos_s, neg_s])))

# ============================================================
# 3. MODELLI: LE & LINE
# ============================================================
def laplacian_eigenmaps(graph, d, seed, nodelist=None):
    adj = sp.csr_matrix(nx.adjacency_matrix(graph, nodelist=nodelist), dtype=np.float64)
    n = adj.shape[0]
    d_eff = safe_dim(n, d)
    if n <= 300 or d_eff + 2 >= n:
        adj = adj.toarray()
    else:
        adj.indices = adj.indices.astype(np.int32, copy=False)
        adj.indptr = adj.indptr.astype(np.int32, copy=False)
    return SpectralEmbedding(
        n_components=d_eff, affinity="precomputed", random_state=seed
    ).fit_transform(adj)

def train_le_distance(u_idx, v_idx, weights, degen_idx, M_norm, E0_np, alpha, seed=0):
    torch.manual_seed(seed)
    E0 = torch.tensor(E0_np, dtype=torch.float32)
    E = E0.clone().requires_grad_(True)
    M_t = torch.as_tensor(M_norm, dtype=torch.float32)
    log_c = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([E, log_c], lr=LR_LE)
    for _ in range(EPOCHS_LE):
        opt.zero_grad(set_to_none=True)
        diff = E[u_idx] - E[v_idx]
        base_loss = (weights * (diff * diff).sum(dim=1)).mean()
        pdist_sq = fast_pdist_sq(E[degen_idx])
        dist_loss = alpha * ((pdist_sq - torch.exp(log_c) * M_t) ** 2).mean()
        dev_loss = BETA_LE * ((E - E0) ** 2).mean()
        (base_loss + dist_loss + dev_loss).backward()
        opt.step()
    return E.detach().numpy()

def train_le_stable(u_idx, v_idx, weights, degen_idx, target_prox_np, E0_np, alpha, seed=0):
    torch.manual_seed(seed)
    E0 = torch.tensor(E0_np, dtype=torch.float32)
    E = E0.clone().requires_grad_(True)
    target_t = torch.as_tensor(target_prox_np, dtype=torch.float32)
    opt = torch.optim.Adam([E], lr=LR_LE)
    for _ in range(EPOCHS_LE):
        opt.zero_grad(set_to_none=True)
        diff = E[u_idx] - E[v_idx]
        base_loss = (weights * (diff * diff).sum(dim=1)).mean()
        E_degen = E[degen_idx]
        curr_prox = torch.sigmoid(E_degen @ E_degen.T)
        stab_loss = alpha * ((curr_prox - target_t) ** 2).mean()
        dev_loss = BETA_LE * ((E - E0) ** 2).mean()
        (base_loss + stab_loss + dev_loss).backward()
        opt.step()
    return E.detach().numpy()

def line_base_loss(E_norm, u_idx, v_idx, neg_v_idx):
    pos_dot = TAU * (E_norm[u_idx] * E_norm[v_idx]).sum(dim=1)
    neg_dot = TAU * torch.einsum("ed,ekd->ek", E_norm[u_idx], E_norm[neg_v_idx])
    return F.softplus(-pos_dot).mean() + F.softplus(neg_dot).mean()

def train_line_base(u_idx, v_idx, n_nodes, d=D_PAPER, seed=0):
    torch.manual_seed(seed)
    E = (torch.randn(n_nodes, d, dtype=torch.float32) * 0.1).requires_grad_(True)
    opt = torch.optim.Adam([E], lr=LR_LINE)
    n_edges = len(u_idx)
    for _ in range(EPOCHS_LINE):
        opt.zero_grad(set_to_none=True)
        E_norm = F.normalize(E, p=2, dim=1)
        neg_v = torch.randint(0, n_nodes, (n_edges, NEG_K))
        line_base_loss(E_norm, u_idx, v_idx, neg_v).backward()
        opt.step()
    return F.normalize(E.detach(), p=2, dim=1).numpy()

def train_line_reg(u_idx, v_idx, n_nodes, degen_idx, E0_np, mode, target_np, alpha, seed=0):
    torch.manual_seed(seed)
    E0 = torch.tensor(E0_np, dtype=torch.float32)
    E = E0.clone().requires_grad_(True)
    target_t = torch.as_tensor(target_np, dtype=torch.float32)
    params = [E]
    log_c = None
    if mode == "distance":
        log_c = torch.zeros(1, requires_grad=True)
        params.append(log_c)
    opt = torch.optim.Adam(params, lr=LR_LINE)
    n_edges = len(u_idx)
    for _ in range(EPOCHS_LINE):
        opt.zero_grad(set_to_none=True)
        E_norm = F.normalize(E, p=2, dim=1)
        neg_v = torch.randint(0, n_nodes, (n_edges, NEG_K))
        b_loss = line_base_loss(E_norm, u_idx, v_idx, neg_v)
        E_degen = E_norm[degen_idx]
        if mode == "stable":
            curr_prox = torch.sigmoid(TAU * (E_degen @ E_degen.T))
            reg_loss = alpha * ((curr_prox - target_t) ** 2).mean()
        else:
            pdist_sq = fast_pdist_sq(E_degen)
            reg_loss = alpha * ((pdist_sq - torch.exp(log_c) * target_t) ** 2).mean()
        dev_loss = BETA_LINE * ((E_norm - E0) ** 2).mean()
        (b_loss + reg_loss + dev_loss).backward()
        opt.step()
    return F.normalize(E.detach(), p=2, dim=1).numpy()

# ============================================================
# 4. FASE 1: PRE-CALCOLO TARGET PER (GRAFO, SEED)
# ============================================================
def prepare_graph_seed(graph_name, path, seed):
    torch.set_num_threads(1)
    G_full = load_graph(path)
    G_train, pos_test, neg_test = train_test_split_graph(G_full, test_frac=TEST_FRAC, seed=seed)
    core_numbers = nx.core_number(G_train)
    max_k = max(core_numbers.values())
    dn = [n for n in G_train if core_numbers[n] == max_k]

    unique_levels = []
    sig_to_ks = {}
    for k in range(1, max_k + 1):
        nodes_k = [n for n in core_numbers if core_numbers[n] >= k]
        G_k = G_train.subgraph(nodes_k)
        sig = (G_k.number_of_nodes(), G_k.number_of_edges())
        if sig not in sig_to_ks:
            sig_to_ks[sig] = [k]
            unique_levels.append((sig, k, G_k.copy()))
        else:
            sig_to_ks[sig].append(k)

    # Sottocampionamento uniforme se MAX_K_POINTS è impostato (include sempre k=1 e k_max)
    if MAX_K_POINTS is not None and len(unique_levels) > MAX_K_POINTS:
        idxs = sorted(set(np.linspace(0, len(unique_levels) - 1, MAX_K_POINTS, dtype=int).tolist()))
        unique_levels = [unique_levels[i] for i in idxs]

    d_eff = safe_dim(min(g.number_of_nodes() for _, _, g in unique_levels), D_PAPER)
    R_core = effective_resistance_matrix_core(G_train, dn)
    R_core_norm = R_core / (R_core.mean() + 1e-8)

    core_iso = G_train.subgraph(dn)
    emb_iso_le = laplacian_eigenmaps(core_iso, d_eff, seed, nodelist=dn)
    t_le = torch.as_tensor(emb_iso_le, dtype=torch.float32)
    iso_prox_le = torch.sigmoid(t_le @ t_le.T)
    iso_prox_le.fill_diagonal_(1.0)

    iso_map = {n: i for i, n in enumerate(dn)}
    iso_edges = list(core_iso.edges())
    u_iso = torch.tensor([iso_map[e[0]] for e in iso_edges], dtype=torch.long)
    v_iso = torch.tensor([iso_map[e[1]] for e in iso_edges], dtype=torch.long)
    emb_iso_line = train_line_base(u_iso, v_iso, len(dn), d=D_PAPER, seed=seed)
    t_line = torch.as_tensor(emb_iso_line, dtype=torch.float32)
    iso_prox_line = torch.sigmoid(TAU * (t_line @ t_line.T))
    iso_prox_line.fill_diagonal_(1.0)

    meta = {
        "graph_name": graph_name, "seed": seed, "max_k": max_k, "dn": dn,
        "d_eff": d_eff, "R_core_norm": R_core_norm,
        "iso_prox_le": iso_prox_le.numpy(), "iso_prox_line": iso_prox_line.numpy(),
        "pos_test": pos_test, "neg_test": neg_test, "sig_to_ks": sig_to_ks,
    }
    return [(meta, lvl_idx, sig, k_rep, G_lvl) for lvl_idx, (sig, k_rep, G_lvl) in enumerate(unique_levels)]

# ============================================================
# 5. FASE 2: WORKER PER SINGOLO LIVELLO k (LE + LINE)
# ============================================================
def run_single_level_worker(meta, lvl_idx, sig, k_rep, G_lvl):
    try:
        torch.set_num_threads(1)
        g_name = meta["graph_name"]
        seed = meta["seed"]
        dn = meta["dn"]
        d_eff = meta["d_eff"]
        R_core_norm = meta["R_core_norm"]
        iso_prox_le = meta["iso_prox_le"]
        iso_prox_line = meta["iso_prox_line"]
        alpha_stable = ORIGINAL_ALPHA_STABLE[g_name]

        nodes = list(G_lvl.nodes())
        n_nodes = len(nodes)
        node2id = {n: i for i, n in enumerate(nodes)}
        edges = list(G_lvl.edges())
        u_idx = torch.tensor([node2id[e[0]] for e in edges], dtype=torch.long)
        v_idx = torch.tensor([node2id[e[1]] for e in edges], dtype=torch.long)
        degen_idx = torch.tensor([node2id[n] for n in dn], dtype=torch.long)

        R_core_t = torch.as_tensor(R_core_norm, dtype=torch.float32)
        if INCLUDE_REFF_FULL:
            R_full = effective_resistance_matrix_full_fast(G_lvl, nodes, dn)
            R_full_norm = R_full / (R_full.mean() + 1e-8)
            R_full_t = torch.as_tensor(R_full_norm, dtype=torch.float32)

        out = {}

        # --- A) LE ---
        weights = torch.tensor([G_lvl[e[0]][e[1]].get("weight", 1.0) for e in edges], dtype=torch.float32)
        E0_le = laplacian_eigenmaps(G_lvl, d_eff, seed, nodelist=nodes)
        E0_t = torch.tensor(E0_le, dtype=torch.float32)
        base_loss = (weights * ((E0_t[u_idx] - E0_t[v_idx]) ** 2).sum(dim=1)).mean().item() + 1e-12
        E_deg = E0_t[degen_idx]
        pdist_sq = fast_pdist_sq(E_deg)

        raw_s  = ((torch.sigmoid(E_deg @ E_deg.T) - torch.as_tensor(iso_prox_le, dtype=torch.float32)) ** 2).mean().item() + 1e-12
        raw_rc = ((pdist_sq - R_core_t) ** 2).mean().item() + 1e-12
        imp_r  = alpha_stable * raw_s / base_loss

        emb_S_le  = train_le_stable(u_idx, v_idx, weights, degen_idx, iso_prox_le, E0_le, alpha_stable, seed=seed)
        emb_Rc_le = train_le_distance(u_idx, v_idx, weights, degen_idx, R_core_norm, E0_le, imp_r * base_loss / raw_rc, seed=seed)

        le_dists = {
            "Base":      get_norm_pdist(E0_le,     node2id, dn),
            "STABLE":    get_norm_pdist(emb_S_le,  node2id, dn),
            "Reff_core": get_norm_pdist(emb_Rc_le, node2id, dn),
        }
        le_aucs = None
        if INCLUDE_REFF_FULL:
            raw_rf = ((pdist_sq - R_full_t) ** 2).mean().item() + 1e-12
            emb_Rf_le = train_le_distance(u_idx, v_idx, weights, degen_idx, R_full_norm, E0_le, imp_r * base_loss / raw_rf, seed=seed)
            le_dists["Reff_full"] = get_norm_pdist(emb_Rf_le, node2id, dn)

        if lvl_idx == 0:
            le_aucs = {
                "AUC_Base":      link_prediction_auc_holdout(E0_le,     node2id, meta["pos_test"], meta["neg_test"], False),
                "AUC_STABLE":    link_prediction_auc_holdout(emb_S_le,  node2id, meta["pos_test"], meta["neg_test"], False),
                "AUC_Reff_core": link_prediction_auc_holdout(emb_Rc_le, node2id, meta["pos_test"], meta["neg_test"], False),
            }
            if INCLUDE_REFF_FULL:
                le_aucs["AUC_Reff_full"] = link_prediction_auc_holdout(emb_Rf_le, node2id, meta["pos_test"], meta["neg_test"], False)
        out["LE"] = {"dists": le_dists, "aucs": le_aucs}

        # --- B) LINE ---
        lvl_seed = seed + lvl_idx * 100
        E0_ln = train_line_base(u_idx, v_idx, n_nodes, d=D_PAPER, seed=lvl_seed)
        E0_t = torch.tensor(E0_ln, dtype=torch.float32)
        torch.manual_seed(seed)
        neg_s = torch.randint(0, n_nodes, (len(edges), NEG_K))
        base_raw = line_base_loss(E0_t, u_idx, v_idx, neg_s).item()
        E_deg = E0_t[degen_idx]
        pdist_sq = fast_pdist_sq(E_deg)

        raw_s  = ((torch.sigmoid(TAU * (E_deg @ E_deg.T)) - torch.as_tensor(iso_prox_line, dtype=torch.float32)) ** 2).mean().item() + 1e-12
        raw_rc = ((pdist_sq - R_core_t) ** 2).mean().item() + 1e-12

        emb_S_ln  = train_line_reg(u_idx, v_idx, n_nodes, degen_idx, E0_ln, "stable",   iso_prox_line, LAMBDA_REG * base_raw / raw_s,  seed=lvl_seed)
        emb_Rc_ln = train_line_reg(u_idx, v_idx, n_nodes, degen_idx, E0_ln, "distance", R_core_norm,   LAMBDA_REG * base_raw / raw_rc, seed=lvl_seed)

        ln_dists = {
            "Base":      get_norm_pdist(E0_ln,     node2id, dn),
            "STABLE":    get_norm_pdist(emb_S_ln,  node2id, dn),
            "Reff_core": get_norm_pdist(emb_Rc_ln, node2id, dn),
        }
        ln_aucs = None
        if INCLUDE_REFF_FULL:
            raw_rf = ((pdist_sq - R_full_t) ** 2).mean().item() + 1e-12
            emb_Rf_ln = train_line_reg(u_idx, v_idx, n_nodes, degen_idx, E0_ln, "distance", R_full_norm, LAMBDA_REG * base_raw / raw_rf, seed=lvl_seed)
            ln_dists["Reff_full"] = get_norm_pdist(emb_Rf_ln, node2id, dn)

        if lvl_idx == 0:
            ln_aucs = {
                "AUC_Base":      link_prediction_auc_holdout(E0_ln,     node2id, meta["pos_test"], meta["neg_test"], True),
                "AUC_STABLE":    link_prediction_auc_holdout(emb_S_ln,  node2id, meta["pos_test"], meta["neg_test"], True),
                "AUC_Reff_core": link_prediction_auc_holdout(emb_Rc_ln, node2id, meta["pos_test"], meta["neg_test"], True),
            }
            if INCLUDE_REFF_FULL:
                ln_aucs["AUC_Reff_full"] = link_prediction_auc_holdout(emb_Rf_ln, node2id, meta["pos_test"], meta["neg_test"], True)
        out["LINE"] = {"dists": ln_dists, "aucs": ln_aucs}

        ks_out = [k_rep] if MAX_K_POINTS is not None else meta["sig_to_ks"][sig]
        return (g_name, seed, meta["max_k"], lvl_idx, ks_out, n_nodes, len(edges), out), None
    except Exception as e:
        return None, f"[ERR] {meta['graph_name']} seed={meta['seed']} k={k_rep}: {e}"

# ============================================================
# 6. ESECUZIONE PARALLELA (CON SHUFFLE PER ETA REALISTICA)
# ============================================================
prep_tasks = [(g, p, s) for g, p in GRAPH_FILES.items() for s in SEEDS]
prep_out = Parallel(n_jobs=N_JOBS)(
    delayed(prepare_graph_seed)(g, p, s) for g, p, s in tqdm(prep_tasks, desc="Prep targets")
)
all_level_tasks = [t for sub in prep_out for t in sub]
random.Random(42).shuffle(all_level_tasks)
print(f"Lancio {len(all_level_tasks)} livelli k in parallelo su {N_JOBS} worker...")

gen = Parallel(n_jobs=N_JOBS, return_as="generator_unordered")(
    delayed(run_single_level_worker)(*t) for t in all_level_tasks
)

results_by_gs = {}
with tqdm(total=len(all_level_tasks), desc="SHARE Curve (LE + LINE)", unit="lvl") as pbar:
    for res, err in gen:
        if err:
            tqdm.write(err)
        else:
            results_by_gs.setdefault((res[0], res[1]), []).append(res)
        pbar.update(1)

curve_rows = []
for (g_name, seed), lvl_results in results_by_gs.items():
    lvl_results.sort(key=lambda x: x[3])
    d0_ref = {m_name: lvl_results[0][7][m_name]["dists"] for m_name in ["LE", "LINE"]}
    aucs_ref = {m_name: lvl_results[0][7][m_name]["aucs"] for m_name in ["LE", "LINE"]}

    for _, _, max_k, lvl_idx, ks_list, n_nd, n_ed, out in lvl_results:
        for model_name in ["LE", "LINE"]:
            dists_k = out[model_name]["dists"]
            emds = {
                f"EMD_{m}": (0.0 if lvl_idx == 0 else float(wasserstein_distance(d0_ref[model_name][m], dists_k[m])))
                for m in METHODS
            }
            for k in ks_list:
                row = {
                    "Graph": g_name, "Model": model_name, "Seed": seed,
                    "k": k, "k_max": max_k, "k_norm": k / max_k,
                    "n_nodes": n_nd, "n_edges": n_ed,
                }
                row.update(emds)
                row.update(aucs_ref[model_name])
                curve_rows.append(row)

df_curve = pd.DataFrame(curve_rows).sort_values(["Model", "Graph", "Seed", "k"])
df_curve.to_csv(OUT_CURVE_CSV, index=False)

emd_cols = [f"EMD_{m}" for m in METHODS]
auc_cols = [f"AUC_{m}" for m in METHODS]
df_summary = df_curve[df_curve["k"] > 1].groupby(["Model", "Graph"])[emd_cols + auc_cols].agg(["mean", "std"])
df_summary.to_csv(OUT_SUMMARY_CSV)
print(f"[OK] Salvati:\n - {OUT_CURVE_CSV}\n - {OUT_SUMMARY_CSV}")
df_summary
