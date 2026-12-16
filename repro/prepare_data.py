"""
Convert the raw downloads in data_raw/extracted into the integer-labelled
edgelists the STABLE code expects in node2vec/graph/, and generate the
ER/BA synthetic graphs (Appendix A.1). Prints the Table 2 statistics.

Usage: .venv/bin/python repro/prepare_data.py
"""
import os
import networkx as nx
import scipy.io as sio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data_raw", "extracted")
RAW_MAT = os.path.join(ROOT, "data_raw")
OUT = os.path.join(ROOT, "node2vec", "graph")
os.makedirs(OUT, exist_ok=True)

SEED = 1


def write(G, name):
    G = nx.Graph(G)
    G.remove_edges_from(nx.selfloop_edges(G))
    G = nx.convert_node_labels_to_integers(G)
    nx.write_edgelist(G, os.path.join(OUT, name), data=False)
    return G


def from_mat(path):
    A = sio.loadmat(path)["network"]
    return nx.from_scipy_sparse_matrix(A)


def table2_row(name, G):
    G = nx.Graph(G)
    G.remove_edges_from(nx.selfloop_edges(G))
    # Nodes whose only edge was a self-loop are not in the written edgelist, so the
    # pipeline never sees them; leave them out of n too (ca-HepTh: 2 such nodes, PPI: 30).
    G.remove_nodes_from(list(nx.isolates(G)))
    cn = nx.core_number(G)
    kmax = max(cn.values())
    D = [v for v in cn if cn[v] == kmax]
    core = G.subgraph(D)
    print("{:<16} n={:>6} m={:>7} kmax={:>4} %D={:>5.1f} GD_D={:.3f}".format(
        name, G.number_of_nodes(), G.number_of_edges(), kmax,
        100 * len(D) / len(G), nx.density(core)))


graphs = {
    "facebook_combined.edgelist": nx.read_edgelist(os.path.join(RAW, "facebook_combined.txt")),
    "ca-HepTh.edgelist": nx.read_edgelist(os.path.join(RAW, "CA-HepTh.txt")),
    "Email-Enron.edgelist": nx.read_edgelist(os.path.join(RAW, "Email-Enron.txt")),
    "lastfm_asia_edges.edgelist": nx.read_edgelist(
        os.path.join(RAW, "lasftm_asia", "lastfm_asia_edges.csv"), delimiter=",",
        comments="node_"),
    "AS.edgelist": nx.read_gml(os.path.join(RAW, "as-22july06.gml"), label="id"),
    "ppi.edgelist": from_mat(os.path.join(RAW_MAT, "Homo_sapiens.mat")),
    "wikipedia.edgelist": from_mat(os.path.join(RAW_MAT, "POS.mat")),
    # Appendix A.1. The original random_graphs.py did not seed BA, so these differ.
    "BA_5000_5.edgelist": nx.barabasi_albert_graph(n=5000, m=5, seed=SEED),
    "BA_5000_10.edgelist": nx.barabasi_albert_graph(n=5000, m=10, seed=SEED),
    "ER_5000_2.edgelist": nx.erdos_renyi_graph(n=5000, p=0.002, seed=1),
    "ER_5000_4.edgelist": nx.erdos_renyi_graph(n=5000, p=0.004, seed=1),
}

for fname, G in graphs.items():
    G = write(G, fname)
    table2_row(fname.replace(".edgelist", ""), G)
