"""
02_graph_construction.py
========================
NeuralContagionFinal — Step 2
Reads returns, builds the pairwise Pearson correlation matrix, thresholds
it into a binary adjacency matrix, and saves two visualisations.

Inputs  →  data/returns.csv
Outputs →  data/
               correlation_matrix.csv
               adjacency_matrix.csv
               adjacency_matrix.npy      ← used by model
           outputs/graphs/
               correlation_heatmap.png
               currency_graph.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx

# ── Config ────────────────────────────────────────────────────────────────────
CORR_THRESHOLD = 0.4
DATA_DIR       = "data"
GRAPH_DIR      = "outputs/graphs"
BG             = "#0d1117"
BLUE           = "#58a6ff"
GREEN          = "#3fb950"
RED            = "#f85149"
NODE_C         = "#1f6feb"


# ── Helpers ───────────────────────────────────────────────────────────────────
def load_returns():
    print("[1/5] Loading returns …")
    df = pd.read_csv(f"{DATA_DIR}/returns.csv", index_col=0, parse_dates=True)
    print(f"   ✓  {df.shape}")
    return df


def build_graph_data(returns, threshold):
    print("[2/5] Computing correlation matrix …")
    corr = returns.corr(method="pearson")
    print(corr.round(3).to_string())

    print(f"\n[3/5] Building adjacency (|ρ| ≥ {threshold}) …")
    adj = (corr.abs() >= threshold).astype(float).values
    np.fill_diagonal(adj, 0)
    n_edges = int(adj.sum()) // 2
    print(f"   ✓  {len(corr)} nodes,  {n_edges} edges")
    return corr, adj


def plot_heatmap(corr, path):
    fig, ax = plt.subplots(figsize=(11, 9))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    cmap = sns.diverging_palette(0, 230, s=100, l=40, as_cmap=True)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
                square=True, linewidths=0.4, linecolor="#21262d",
                annot=True, fmt=".2f", annot_kws={"size": 8, "color": "white"},
                ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Currency Correlation Matrix",
                 fontsize=16, fontweight="bold", color="white", pad=14)
    ax.tick_params(colors="white", labelsize=9)
    ax.xaxis.set_tick_params(rotation=45)
    ax.yaxis.set_tick_params(rotation=0)
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(colors="white", labelsize=8)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"   ✓  {path}")


def plot_network(corr, adj, threshold, path):
    labels = list(corr.columns)
    G = nx.Graph()
    G.add_nodes_from(labels)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            if adj[i, j] == 1:
                G.add_edge(labels[i], labels[j],
                           weight=abs(round(corr.iloc[i, j], 3)),
                           color=GREEN if corr.iloc[i, j] > 0 else RED)

    fig, ax = plt.subplots(figsize=(13, 9))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    pos = nx.spring_layout(G, seed=42, k=2.5)
    deg = dict(G.degree())
    sizes  = [400 + deg[n] * 200 for n in G.nodes()]
    ecolors = [G[u][v]["color"] for u, v in G.edges()]
    ewidths = [G[u][v]["weight"] * 4 for u, v in G.edges()]
    nx.draw_networkx_nodes(G, pos, node_size=sizes,
                           node_color=NODE_C, alpha=0.9, ax=ax)
    nx.draw_networkx_labels(G, pos, font_color="white",
                            font_size=9, font_weight="bold", ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color=ecolors,
                           width=ewidths, alpha=0.7, ax=ax)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0],[0],color=GREEN,lw=2,label="Positive ρ"),
                        Line2D([0],[0],color=RED,  lw=2,label="Negative ρ")],
              loc="lower left", framealpha=0.3, labelcolor="white",
              facecolor=BG, edgecolor="#30363d")
    ax.set_title(f"Currency Contagion Network  (|ρ| ≥ {threshold})",
                 fontsize=16, fontweight="bold", color="white", pad=14)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()
    print(f"   ✓  {path}")


def save_matrices(corr, adj):
    print("[5/5] Saving matrices …")
    labels = list(corr.columns)
    corr.to_csv(f"{DATA_DIR}/correlation_matrix.csv")
    pd.DataFrame(adj, index=labels, columns=labels).to_csv(
        f"{DATA_DIR}/adjacency_matrix.csv")
    np.save(f"{DATA_DIR}/adjacency_matrix.npy", adj)
    print(f"   ✓  correlation_matrix.csv")
    print(f"   ✓  adjacency_matrix.csv")
    print(f"   ✓  adjacency_matrix.npy")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  NeuralContagionFinal — Step 2: Graph Construction")
    print("=" * 60)
    os.makedirs(DATA_DIR,  exist_ok=True)
    os.makedirs(GRAPH_DIR, exist_ok=True)

    returns      = load_returns()
    corr, adj    = build_graph_data(returns, CORR_THRESHOLD)

    print("[4/5] Plotting …")
    plot_heatmap(corr, f"{GRAPH_DIR}/correlation_heatmap.png")
    plot_network(corr, adj, CORR_THRESHOLD, f"{GRAPH_DIR}/currency_graph.png")
    save_matrices(corr, adj)

    print("\n✅  Done — run 03_stgnn_model.py next\n")
    return corr, adj


if __name__ == "__main__":
    main()
