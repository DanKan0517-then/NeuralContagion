"""
03_stgnn_model.py
=================
NeuralContagionFinal — Step 3
Spatio-Temporal GNN:  GCN (spatial) + LSTM (temporal) → risk probability

Inputs  →  data/features.csv
            data/adjacency_matrix.npy
Outputs →  outputs/models/stgnn_model.pt
            outputs/results/predictions.csv
            outputs/graphs/training_loss.png
            outputs/graphs/risk_timeline.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import roc_auc_score

# ── Config ────────────────────────────────────────────────────────────────────
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN      = 20
BATCH_SIZE   = 32
EPOCHS       = 80
LR           = 1e-3
HIDDEN_GCN   = 32
HIDDEN_LSTM  = 64
DROPOUT      = 0.3
RISK_THR     = 0.5
TRAIN_SPLIT  = 0.8

DATA_DIR     = "data"
MODEL_DIR    = "outputs/models"
RESULT_DIR   = "outputs/results"
GRAPH_DIR    = "outputs/graphs"
BG           = "#0d1117"
BLUE         = "#58a6ff"


# ── Dataset ───────────────────────────────────────────────────────────────────
class CurrencyDataset(Dataset):
    def __init__(self, X, y, seq_len):
        self.X, self.y, self.seq_len = (torch.tensor(X, dtype=torch.float32),
                                        torch.tensor(y, dtype=torch.float32),
                                        seq_len)
    def __len__(self):
        return len(self.X) - self.seq_len
    def __getitem__(self, i):
        return self.X[i:i + self.seq_len], self.y[i + self.seq_len]


# ── Model ─────────────────────────────────────────────────────────────────────
class GCNLayer(nn.Module):
    def __init__(self, in_f, out_f, drop):
        super().__init__()
        self.W   = nn.Linear(in_f, out_f)
        self.bn  = nn.BatchNorm1d(out_f)
        self.drop= nn.Dropout(drop)
    def forward(self, x, adj):          # x:(B,N,F)  adj:(N,N)
        agg = torch.bmm(adj.unsqueeze(0).expand(x.size(0),-1,-1), x)
        h   = self.W(agg)
        B,N,C = h.shape
        h = self.bn(h.view(B*N,C)).view(B,N,C)
        return F.relu(self.drop(h))


class STGNN(nn.Module):
    def __init__(self, n_nodes, n_feat, h_gcn, h_lstm, drop):
        super().__init__()
        self.gcn1 = GCNLayer(n_feat,  h_gcn, drop)
        self.gcn2 = GCNLayer(h_gcn,   h_gcn, drop)
        self.lstm = nn.LSTM(n_nodes * h_gcn, h_lstm,
                            num_layers=2, batch_first=True, dropout=drop)
        self.fc   = nn.Sequential(
            nn.Linear(h_lstm, 64), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(64, n_nodes), nn.Sigmoid()
        )
    def forward(self, x_seq, adj):      # x_seq:(B,T,N,F)
        B, T, N, F = x_seq.shape
        outs = []
        for t in range(T):
            h = self.gcn1(x_seq[:, t], adj)
            h = self.gcn2(h, adj)
            outs.append(h.view(B, -1))
        seq = torch.stack(outs, dim=1)  # (B,T,N*h_gcn)
        _, (hn, _) = self.lstm(seq)
        return self.fc(hn[-1])          # (B,N)


# ── Adjacency normalisation ───────────────────────────────────────────────────
def norm_adj(adj_np):
    A  = adj_np + np.eye(adj_np.shape[0])
    D  = np.diag(A.sum(1) ** -0.5)
    An = D @ A @ D
    return torch.tensor(An, dtype=torch.float32).to(DEVICE)


# ── Data loading ─────────────────────────────────────────────────────────────
def load_data():
    print("[1/6] Loading features …")
    feat = pd.read_csv(f"{DATA_DIR}/features.csv",
                       header=[0,1], index_col=0, parse_dates=True)
    adj  = np.load(f"{DATA_DIR}/adjacency_matrix.npy")
    currencies = feat.columns.get_level_values(0).unique().tolist()
    n_nodes    = len(currencies)
    n_feat     = len(feat.columns.get_level_values(1).unique())
    print(f"   ✓  {currencies}")
    print(f"   ✓  rows={len(feat)}  nodes={n_nodes}  features={n_feat}")
    return feat, adj, currencies, n_nodes, n_feat


def build_tensors(feat, currencies,
                  order=("return","volatility","lagged_return","shock")):
    T, N, F = len(feat), len(currencies), len(order)
    X = np.zeros((T, N, F), dtype=np.float32)
    for i, c in enumerate(currencies):
        for j, f in enumerate(order):
            X[:, i, j] = feat[(c, f)].values
    for j in range(F):
        sc = MinMaxScaler()
        X[:, :, j] = sc.fit_transform(X[:, :, j].reshape(-1,1)).reshape(T, N)
    y = X[:, :, 3]          # shock column = target
    return X, y, feat.index.tolist()


# ── Training ─────────────────────────────────────────────────────────────────
def train(model, tr_l, va_l, adj_hat, epochs, lr, path):
    opt  = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sch  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.BCELoss()
    best = float("inf")
    tr_hist, va_hist = [], []

    print(f"\n[4/6] Training on {DEVICE} …")
    for ep in range(1, epochs+1):
        model.train()
        tl = sum(
            (lambda p, l: (opt.zero_grad(), (loss:=crit(model(x.to(DEVICE), adj_hat),
             y.to(DEVICE))), loss.backward(),
             nn.utils.clip_grad_norm_(model.parameters(),1.0),
             opt.step(), l.item())[-1])(x,y)
            for x, y in tr_l
        ) / len(tr_l)

        model.eval()
        with torch.no_grad():
            vl = sum(crit(model(x.to(DEVICE),adj_hat), y.to(DEVICE)).item()
                     for x, y in va_l) / len(va_l)

        tr_hist.append(tl); va_hist.append(vl); sch.step()
        if vl < best:
            best = vl; torch.save(model.state_dict(), path)
        if ep % 10 == 0 or ep == 1:
            print(f"   ep {ep:3d}/{epochs}  train={tl:.4f}  val={vl:.4f}")

    print(f"   ✓  Best val={best:.4f}  saved → {path}")
    return tr_hist, va_hist


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate(model, loader, adj_hat, currencies):
    model.eval()
    preds, tgts = [], []
    with torch.no_grad():
        for x, y in loader:
            preds.append(model(x.to(DEVICE), adj_hat).cpu().numpy())
            tgts.append(y.numpy())
    preds = np.vstack(preds); tgts = np.vstack(tgts)
    print("\n  AUC-ROC per currency:")
    for i, c in enumerate(currencies):
        try:
            auc = roc_auc_score(tgts[:,i], preds[:,i])
            print(f"    {c:<10}  {auc:.4f}")
        except Exception:
            print(f"    {c:<10}  N/A")
    return preds, tgts


# ── Plots ─────────────────────────────────────────────────────────────────────
def plot_loss(tr, va, path):
    fig, ax = plt.subplots(figsize=(10,5))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    e = range(1, len(tr)+1)
    ax.plot(e, tr, color=BLUE,      lw=2, label="Train")
    ax.plot(e, va, color="#f78166", lw=2, label="Val", ls="--")
    ax.set_xlabel("Epoch",color="white"); ax.set_ylabel("BCE",color="white")
    ax.set_title("Training Curve", color="white", fontweight="bold")
    ax.tick_params(colors="white"); ax.spines[:].set_color("#30363d")
    ax.legend(facecolor=BG,labelcolor="white",edgecolor="#30363d")
    ax.grid(True,color="#21262d",ls="--",alpha=0.5)
    plt.tight_layout(); plt.savefig(path,dpi=150,bbox_inches="tight",facecolor=BG)
    plt.close(); print(f"   ✓  {path}")


def plot_timeline(preds, currencies, path):
    n = len(currencies); cols = 2; rows = (n+1)//cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, rows*3))
    fig.patch.set_facecolor(BG); axes = axes.flatten()
    for i, c in enumerate(currencies):
        ax = axes[i]; ax.set_facecolor(BG)
        ax.plot(preds[:,i], color=BLUE, lw=1.5)
        ax.axhline(RISK_THR, color="#f85149", lw=1, ls="--")
        ax.fill_between(range(len(preds)), preds[:,i], RISK_THR,
                        where=(preds[:,i]>RISK_THR), alpha=0.25, color="#f85149")
        ax.set_title(c,color="white",fontsize=10,fontweight="bold")
        ax.tick_params(colors="white",labelsize=7); ax.spines[:].set_color("#30363d")
        ax.set_ylim(0,1); ax.set_ylabel("Risk",color="white",fontsize=8)
    for j in range(i+1, len(axes)): axes[j].set_visible(False)
    fig.suptitle("Predicted Risk Timeline (Validation Set)",
                 color="white",fontsize=14,fontweight="bold")
    plt.tight_layout(); plt.savefig(path,dpi=150,bbox_inches="tight",facecolor=BG)
    plt.close(); print(f"   ✓  {path}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  NeuralContagionFinal — Step 3: ST-GNN Training")
    print("=" * 60)
    for d in [MODEL_DIR, RESULT_DIR, GRAPH_DIR]: os.makedirs(d, exist_ok=True)

    feat, adj_np, currencies, n_nodes, n_feat = load_data()

    print("\n[2/6] Building tensors …")
    X, y, dates = build_tensors(feat, currencies)
    adj_hat = norm_adj(adj_np)

    split = int(len(X) * TRAIN_SPLIT)
    tr_ds = CurrencyDataset(X[:split],  y[:split],  SEQ_LEN)
    va_ds = CurrencyDataset(X[split:],  y[split:],  SEQ_LEN)
    tr_l  = DataLoader(tr_ds, BATCH_SIZE, shuffle=True,  drop_last=True)
    va_l  = DataLoader(va_ds, BATCH_SIZE, shuffle=False, drop_last=True)
    print(f"   ✓  train={len(tr_ds)}  val={len(va_ds)}")

    print("\n[3/6] Initialising model …")
    model = STGNN(n_nodes, n_feat, HIDDEN_GCN, HIDDEN_LSTM, DROPOUT).to(DEVICE)
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   ✓  Parameters: {total:,}")

    model_path = f"{MODEL_DIR}/stgnn_model.pt"
    tr_h, va_h = train(model, tr_l, va_l, adj_hat, EPOCHS, LR, model_path)

    print("\n[5/6] Evaluating …")
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    preds, tgts = evaluate(model, va_l, adj_hat, currencies)

    print("\n[6/6] Saving outputs …")
    plot_loss(tr_h, va_h, f"{GRAPH_DIR}/training_loss.png")
    plot_timeline(preds, currencies, f"{GRAPH_DIR}/risk_timeline.png")

    # Save predictions CSV
    val_dates = dates[split + SEQ_LEN: split + SEQ_LEN + len(preds)]
    rows = []
    for t in range(len(preds)):
        row = {"date": str(val_dates[t])[:10] if t < len(val_dates) else "N/A"}
        for i, c in enumerate(currencies):
            row[f"{c}_pred_risk"]     = round(float(preds[t,i]), 4)
            row[f"{c}_actual_shock"]  = int(tgts[t,i])
        rows.append(row)
    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(f"{RESULT_DIR}/predictions.csv", index=False)
    print(f"   ✓  predictions.csv  ({len(pred_df)} rows)")

    # Snapshot
    last = pred_df.iloc[-1]
    print(f"\n  Risk snapshot — {last['date']}")
    for c in currencies:
        r = last[f"{c}_pred_risk"]; s = last[f"{c}_actual_shock"]
        print(f"    {c:<10} risk={r:.3f}  shock={s}  "
              f"{'🔴 HIGH' if r > RISK_THR else '🟢 low '}")

    print("\n✅  Done — run 04_rl_agent.py next\n")
    return preds, currencies


if __name__ == "__main__":
    main()
