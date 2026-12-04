"""Step 3: compare every controller on identical, unseen scenarios and seeds."""
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.config import RESULTS, SCENARIOS
from src.controllers import available, label
from src.runner import run_one

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=5, help="seeds per scenario")
    a = p.parse_args()
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for name in available():
        for scn in SCENARIOS:
            for i in range(a.episodes):
                m, _ = run_one(name, scn, seed=10_000 + i)      # seeds never used in training
                rows.append(dict(controller=name, scenario=scn, seed=i, **m))
                print(f"{name:14s} {scn:9s} seed {i}  wait {m['avg_wait']:.1f}s  travel {m['avg_travel']:.1f}s")
    raw = pd.DataFrame(rows)
    raw.to_csv(RESULTS / "results_raw.csv", index=False)
    res = raw.groupby(["controller", "scenario"], as_index=False).mean(numeric_only=True).drop(columns="seed")
    res.to_csv(RESULTS / "results.csv", index=False)
    piv = res.pivot(index="scenario", columns="controller", values="avg_wait")
    piv.rename(columns=label).plot.bar(figsize=(9, 4.5), rot=0)
    plt.ylabel("Average wait per vehicle (s)"); plt.title("Waiting time by controller (lower is better)")
    plt.tight_layout(); plt.savefig(RESULTS / "comparison.png", dpi=160)
    overall = res.groupby("controller")["avg_wait"].mean()
    print("\nOverall avg wait (s):\n", overall.round(1).to_string())
    print(f"\nBest vs fixed-time: {(overall.min() / overall['fixed'] - 1) * 100:.0f}%")
