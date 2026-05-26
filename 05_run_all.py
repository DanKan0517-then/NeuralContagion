"""
05_run_all.py
=============
NeuralContagionFinal — Master Runner
Runs all 4 steps in sequence. All outputs are saved automatically.

Usage:
    python 05_run_all.py
"""

import sys, time, traceback
from datetime import datetime

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║         NeuralContagionFinal  —  Full Pipeline               ║
║    ST-GNN + RL for Currency Contagion Risk Prediction        ║
╚══════════════════════════════════════════════════════════════╝
"""

STEPS = [
    ("Data Collection & Feature Engineering", "01_data_collection",   "main"),
    ("Correlation Graph Construction",         "02_graph_construction","main"),
    ("ST-GNN Model Training",                  "03_stgnn_model",       "main"),
    ("RL Agent Training & Decisions",           "04_rl_agent",          "main"),
]


def run_step(num, title, mod_name, fn_name):
    print(f"\n{'═'*62}")
    print(f"  STEP {num}/{len(STEPS)}: {title}")
    print(f"{'═'*62}")
    t0 = time.time()
    try:
        mod = __import__(mod_name)
        getattr(mod, fn_name)()
        print(f"\n  ✅  Step {num} done in {time.time()-t0:.1f}s")
        return True
    except Exception:
        print(f"\n  ❌  Step {num} FAILED:")
        traceback.print_exc()
        return False


def main():
    print(BANNER)
    print(f"  Started : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Python  : {sys.version.split()[0]}")

    t0      = time.time()
    results = []
    for i, (title, mod, fn) in enumerate(STEPS, 1):
        ok = run_step(i, title, mod, fn)
        results.append((title, ok))
        if not ok:
            print(f"\n⚠  Pipeline stopped at step {i}. Fix the error and re-run.\n")
            break

    print(f"\n{'═'*62}")
    print("  PIPELINE SUMMARY")
    print(f"{'═'*62}")
    for name, ok in results:
        print(f"  {'✅' if ok else '❌'}  {name}")

    if all(ok for _,ok in results):
        print(f"\n  🎉  All steps completed in {time.time()-t0:.1f}s")
        print("""
  Outputs:
    data/raw_prices.csv
    data/returns.csv
    data/features.csv
    data/correlation_matrix.csv
    data/adjacency_matrix.npy / .csv
    outputs/graphs/correlation_heatmap.png
    outputs/graphs/currency_graph.png
    outputs/graphs/training_loss.png
    outputs/graphs/risk_timeline.png
    outputs/graphs/rl_rewards.png
    outputs/graphs/rl_decisions_heatmap.png
    outputs/models/stgnn_model.pt
    outputs/models/rl_agent.pt
    outputs/results/predictions.csv
    outputs/results/rl_decisions.json
        """)


if __name__ == "__main__":
    main()
