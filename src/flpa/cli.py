from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

from .audit import calibrated_accuracy, loss_scores, roc_metrics
from .data import partition, synthetic_dataset
from .federated import accuracy, train
from .privacy import calibrate_noise, epsilon_for


def labels(dataset) -> np.ndarray:
    return np.array([int(dataset[i][1]) for i in range(len(dataset))])


def datasets(cfg: dict):
    total_test = cfg["test_samples"] + 2 * cfg["calibration_samples"] + 2 * cfg["audit_samples"]
    if cfg["dataset"] == "synthetic":
        return synthetic_dataset(cfg["train_samples"], cfg["seed"]), synthetic_dataset(total_test, cfg["seed"] + 1000)
    train = FashionMNIST(cfg.get("data_dir", "data"), train=True, download=True, transform=ToTensor())
    test = FashionMNIST(cfg.get("data_dir", "data"), train=False, download=True, transform=ToTensor())
    return torch.utils.data.Subset(train, range(cfg["train_samples"])), torch.utils.data.Subset(test, range(total_test))


def run(config_path: str, seed: int | None = None) -> Path:
    cfg = yaml.safe_load(Path(config_path).read_text())
    if seed is not None:
        cfg["seed"] = seed
    trainset, pool = datasets(cfg)
    parts = partition(labels(trainset), cfg["num_clients"], cfg["partition"], cfg["dirichlet_alpha"], cfg["seed"])
    rng = np.random.default_rng(cfg["seed"] + 99)
    member_pool = rng.permutation(len(trainset))
    nonmember_pool = rng.permutation(len(pool))
    c, a = cfg["calibration_samples"], cfg["audit_samples"]
    cal_member, audit_member = member_pool[:c].tolist(), member_pool[c : c + a].tolist()
    cal_nonmember, audit_nonmember = nonmember_pool[:c].tolist(), nonmember_pool[c : c + a].tolist()
    eval_idx = nonmember_pool[2 * c + 2 * a : 2 * c + 2 * a + cfg["test_samples"]].tolist()
    evalset = torch.utils.data.Subset(pool, eval_idx)
    methods = [("non_private", None, float("nan"))]
    for target in cfg["epsilons"]:
        sigma = calibrate_noise(target, cfg["rounds"], cfg["client_fraction"], cfg["delta"])
        methods.append((f"dp_eps_{target:g}", sigma, epsilon_for(sigma, cfg["rounds"], cfg["client_fraction"], cfg["delta"])))
    rows = []
    for method, noise, epsilon in methods:
        model, runtime, communication = train(trainset, parts, cfg["rounds"], cfg["client_fraction"], cfg["local_epochs"], cfg["batch_size"], cfg["learning_rate"], cfg["clip_norm"], noise, cfg["seed"])
        cm, am = loss_scores(model, trainset, cal_member), loss_scores(model, trainset, audit_member)
        cn, an = loss_scores(model, pool, cal_nonmember), loss_scores(model, pool, audit_nonmember)
        threshold, attack_accuracy = calibrated_accuracy(cm, cn, am, an)
        rows.append({"method": method, "seed": cfg["seed"], "partition": cfg["partition"], "dirichlet_alpha": cfg["dirichlet_alpha"], "model_accuracy": accuracy(model, evalset), "attack_threshold": threshold, "attack_accuracy": attack_accuracy, **roc_metrics(am, an, cfg["fprs"]), "epsilon": epsilon, "delta": cfg["delta"] if noise is not None else float("nan"), "noise_multiplier": noise, "runtime_seconds": runtime, "communication_bytes": communication})
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"metrics_seed_{cfg['seed']}.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    (output / f"config_seed_{cfg['seed']}.json").write_text(json.dumps(cfg, indent=2))
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    print(run(args.config, args.seed))


if __name__ == "__main__":
    main()

