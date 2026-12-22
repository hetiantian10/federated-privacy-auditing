import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

parser = argparse.ArgumentParser()
parser.add_argument("--results", required=True)
args = parser.parse_args()
root = Path(args.results)
data = pd.concat([pd.read_csv(p) for p in root.glob("metrics_seed_*.csv")], ignore_index=True)
sns.set_theme(context="paper", style="whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
sns.pointplot(data=data, x="method", y="model_accuracy", errorbar=("ci", 95), ax=axes[0])
sns.pointplot(data=data, x="method", y="roc_auc", errorbar=("ci", 95), ax=axes[1])
axes[0].tick_params(axis="x", rotation=20)
axes[1].tick_params(axis="x", rotation=20)
axes[0].set_ylabel("Held-out model accuracy")
axes[1].set_ylabel("Loss-MIA ROC-AUC")
fig.tight_layout()
fig.savefig(root / "utility_privacy.pdf", bbox_inches="tight")
fig.savefig(root / "utility_privacy.png", dpi=300, bbox_inches="tight")
summary = data.groupby("method").agg(model_accuracy_mean=("model_accuracy", "mean"), model_accuracy_std=("model_accuracy", "std"), roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"), advantage_mean=("attack_advantage", "mean"), runtime_mean_seconds=("runtime_seconds", "mean"), seeds=("seed", "nunique"))
summary.to_csv(root / "summary.csv")
print(summary.to_string())

