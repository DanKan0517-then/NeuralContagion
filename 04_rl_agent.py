"""
04_rl_agent.py
==============
NeuralContagionFinal — Step 4
DQN Reinforcement Learning agent that converts predicted risk scores
into per-currency trading decisions (HOLD / REDUCE_EXPOSURE).

Inputs  →  outputs/results/predictions.csv
Outputs →  outputs/models/rl_agent.pt
            outputs/results/rl_decisions.json
            outputs/graphs/rl_rewards.png
            outputs/graphs/rl_decisions_heatmap.png
"""

import os, json, random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque

# ── Config ────────────────────────────────────────────────────────────────────
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GAMMA        = 0.95
LR_RL        = 1e-3
BATCH_RL     = 64
MEMORY_SIZE  = 5_000
TARGET_SYNC  = 20
EPISODES     = 200
EPS_START    = 1.0
EPS_END      = 0.05
EPS_DECAY    = 0.97
RISK_THR     = 0.5

RESULT_DIR   = "outputs/results"
MODEL_DIR    = "outputs/models"
GRAPH_DIR    = "outputs/graphs"
BG           = "#0d1117"
BLUE         = "#58a6ff"


# ── Environment ───────────────────────────────────────────────────────────────
class CurrencyRiskEnv:
    """
    State  : 10-dim risk vector
    Actions: 0=HOLD, 1=REDUCE  (per currency, so 10 decisions per step)
    Reward : +1.0 correct hedge | +0.5 correct hold |
             -1.0 missed shock  | -0.3 over-hedge
    """
    def __init__(self, risks, shocks, currencies):
        self.risks = risks; self.shocks = shocks
        self.currencies = currencies; self.N = len(currencies)
    def reset(self):
        self.t = 0; return self.risks[0]
    def step(self, actions):
        s = self.shocks[self.t]
        r = np.zeros(self.N, dtype=np.float32)
        for i in range(self.N):
            hedged, shock = bool(actions[i]), bool(s[i])
            if   hedged and shock:      r[i] = +1.0
            elif not hedged and not shock: r[i] = +0.5
            elif not hedged and shock:  r[i] = -1.0
            else:                       r[i] = -0.3
        self.t += 1
        done = self.t >= len(self.risks) - 1
        nxt  = self.risks[self.t] if not done else self.risks[-1]
        return nxt, r, done


# ── DQN Network ───────────────────────────────────────────────────────────────
class DQN(nn.Module):
    def __init__(self, state_dim, n_ccy):
        super().__init__()
        self.n_ccy = n_ccy
        self.net = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 128),       nn.ReLU(),
            nn.Linear(128, n_ccy * 2)
        )
    def forward(self, x): return self.net(x)
    def act(self, state, eps):
        if random.random() < eps:
            return np.random.randint(0, 2, self.n_ccy)
        with torch.no_grad():
            q = self.forward(
                torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEVICE))
            return q.view(self.n_ccy, 2).argmax(1).cpu().numpy()


# ── Replay Buffer ─────────────────────────────────────────────────────────────
class ReplayBuffer:
    def __init__(self, cap): self.buf = deque(maxlen=cap)
    def push(self, *args): self.buf.append(args)
    def sample(self, n):
        b = random.sample(self.buf, n)
        s,a,r,ns,d = zip(*b)
        return (np.array(s), np.array(a),
                np.array(r,dtype=np.float32),
                np.array(ns), np.array(d,dtype=np.float32))
    def __len__(self): return len(self.buf)


# ── Training ─────────────────────────────────────────────────────────────────
def train_rl(env, state_dim, n_ccy, episodes):
    online = DQN(state_dim, n_ccy).to(DEVICE)
    target = DQN(state_dim, n_ccy).to(DEVICE)
    target.load_state_dict(online.state_dict())
    opt    = torch.optim.Adam(online.parameters(), lr=LR_RL)
    mem    = ReplayBuffer(MEMORY_SIZE)
    eps    = EPS_START; step = 0; ep_rews = []

    print(f"\n[2/4] Training DQN for {episodes} episodes on {DEVICE} …")
    for ep in range(1, episodes+1):
        state = env.reset(); ep_rew = 0; done = False
        while not done:
            acts             = online.act(state, eps)
            nxt, rews, done  = env.step(acts)
            tot              = float(rews.sum())
            ep_rew          += tot
            mem.push(state, acts, tot, nxt, done)
            state = nxt; step += 1

            if len(mem) >= BATCH_RL:
                s,a,r,ns,d = mem.sample(BATCH_RL)
                s_t  = torch.tensor(s,  dtype=torch.float32).to(DEVICE)
                a_t  = torch.tensor(a,  dtype=torch.long).to(DEVICE)
                r_t  = torch.tensor(r,  dtype=torch.float32).to(DEVICE)
                ns_t = torch.tensor(ns, dtype=torch.float32).to(DEVICE)
                d_t  = torch.tensor(d,  dtype=torch.float32).to(DEVICE)
                q    = online(s_t).view(BATCH_RL, n_ccy, 2)
                q_sa = q.gather(2, a_t.unsqueeze(-1)).squeeze(-1)
                with torch.no_grad():
                    qn   = target(ns_t).view(BATCH_RL, n_ccy, 2).max(2).values
                    tgt  = r_t.unsqueeze(1) + GAMMA * qn * (1 - d_t.unsqueeze(1))
                loss = F.mse_loss(q_sa, tgt)
                opt.zero_grad(); loss.backward(); opt.step()

            if step % TARGET_SYNC == 0:
                target.load_state_dict(online.state_dict())

        eps = max(EPS_END, eps * EPS_DECAY)
        ep_rews.append(ep_rew)
        if ep % 20 == 0 or ep == 1:
            avg = np.mean(ep_rews[-20:])
            print(f"   ep {ep:4d}/{episodes}  rew={ep_rew:7.2f}"
                  f"  avg20={avg:7.2f}  ε={eps:.3f}")

    return online, ep_rews


# ── Inference ─────────────────────────────────────────────────────────────────
def run_inference(agent, env, currencies, dates):
    print("\n[3/4] Running inference …")
    agent.eval(); state = env.reset()
    all_acts, all_rews = [], []
    done = False
    while not done:
        acts = agent.act(state, 0.0)
        nxt, rews, done = env.step(acts)
        all_acts.append(acts.copy()); all_rews.append(float(rews.sum()))
        state = nxt

    output = []
    for t, (acts, rew) in enumerate(zip(all_acts, all_rews)):
        date = str(dates[t])[:10] if t < len(dates) else "N/A"
        rec  = {"date": date, "step_reward": round(rew,4), "decisions": {}}
        for i, c in enumerate(currencies):
            rec["decisions"][c] = {
                "action": int(acts[i]),
                "label" : "REDUCE_EXPOSURE" if acts[i] == 1 else "HOLD"
            }
        output.append(rec)
    print(f"   ✓  {len(output)} steps | cumulative reward = {sum(all_rews):.2f}")
    return output, all_acts, all_rews


# ── Plots ─────────────────────────────────────────────────────────────────────
def plot_rewards(ep_rews, path):
    fig, ax = plt.subplots(figsize=(11,5))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    e = range(1, len(ep_rews)+1)
    roll = pd.Series(ep_rews).rolling(10).mean()
    ax.plot(e, ep_rews, color=BLUE,      lw=0.8, alpha=0.5, label="Episode Reward")
    ax.plot(e, roll,    color="#f78166", lw=2,              label="10-ep Avg")
    ax.set_xlabel("Episode",color="white"); ax.set_ylabel("Reward",color="white")
    ax.set_title("RL Training Rewards", color="white", fontweight="bold")
    ax.tick_params(colors="white"); ax.spines[:].set_color("#30363d")
    ax.legend(facecolor=BG,labelcolor="white",edgecolor="#30363d")
    ax.grid(True,color="#21262d",ls="--",alpha=0.5)
    plt.tight_layout(); plt.savefig(path,dpi=150,bbox_inches="tight",facecolor=BG)
    plt.close(); print(f"   ✓  {path}")


def plot_heatmap(all_acts, currencies, path):
    import matplotlib as mpl
    mat = np.array(all_acts).T
    fig, ax = plt.subplots(figsize=(14,5))
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    cmap = mpl.colors.ListedColormap(["#238636","#da3633"])
    sns.heatmap(mat, ax=ax, cmap=cmap, linewidths=0,
                yticklabels=currencies, xticklabels=False,
                cbar_kws={"ticks":[0,1]})
    ax.set_title("RL Decisions  (🟢 HOLD  |  🔴 REDUCE)",
                 color="white",fontweight="bold")
    ax.tick_params(colors="white",labelsize=9)
    cbar = ax.collections[0].colorbar
    cbar.set_ticklabels(["HOLD","REDUCE"])
    cbar.ax.tick_params(colors="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(),color="white")
    plt.tight_layout(); plt.savefig(path,dpi=150,bbox_inches="tight",facecolor=BG)
    plt.close(); print(f"   ✓  {path}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  NeuralContagionFinal — Step 4: RL Agent")
    print("=" * 60)
    for d in [MODEL_DIR, RESULT_DIR, GRAPH_DIR]: os.makedirs(d, exist_ok=True)

    print("[1/4] Loading predictions …")
    df   = pd.read_csv(f"{RESULT_DIR}/predictions.csv")
    dates= df["date"].tolist()
    rcols= [c for c in df.columns if c.endswith("_pred_risk")]
    scols= [c for c in df.columns if c.endswith("_actual_shock")]
    ccys = [c.replace("_pred_risk","") for c in rcols]
    risks  = df[rcols].values.astype(np.float32)
    shocks = df[scols].values.astype(np.int32)
    N      = len(ccys)
    print(f"   ✓  {N} currencies,  {len(risks)} steps")

    env = CurrencyRiskEnv(risks, shocks, ccys)
    agent, ep_rews = train_rl(env, N, N, EPISODES)

    agent_path = f"{MODEL_DIR}/rl_agent.pt"
    torch.save(agent.state_dict(), agent_path)
    print(f"\n   ✓  Saved → {agent_path}")

    env.reset()
    decisions, all_acts, all_rews = run_inference(agent, env, ccys, dates)

    dec_path = f"{RESULT_DIR}/rl_decisions.json"
    with open(dec_path,"w") as f: json.dump(decisions,f,indent=2)
    print(f"   ✓  Saved → {dec_path}")

    print("\n[4/4] Plotting …")
    plot_rewards(ep_rews,  f"{GRAPH_DIR}/rl_rewards.png")
    plot_heatmap(all_acts, ccys, f"{GRAPH_DIR}/rl_decisions_heatmap.png")

    reduce_pct = np.mean(all_acts) * 100
    print(f"\n  REDUCE rate : {reduce_pct:.1f}%")
    print(f"  Cum reward  : {sum(all_rews):.2f}")
    print("\n✅  Done — full pipeline complete!\n")


if __name__ == "__main__":
    main()
