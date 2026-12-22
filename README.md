# Federated Privacy Auditing

A reproducible, local-only research repository for comparing empirical record-membership leakage from non-private and client-level differentially private federated learning (FL). It implements PyTorch FedAvg, IID and Dirichlet label-skew partitions, a controlled loss-threshold membership inference attack (MIA), sampled-Gaussian RDP accounting, uncertainty across seeds, CSV outputs, and publication-quality plots.

This is a compact research scaffold, not a claim of novelty and not an adversarial tool for third-party systems. It uses public Fashion-MNIST or deterministic synthetic data and models trained locally by the experimenter.

## Threat model and audit protocol

The attacker has black-box access sufficient to obtain the target model's class probabilities (the implementation has local model access only to compute per-example cross-entropy). It knows each candidate's input and label and scores it by negative loss: larger scores indicate membership. The attacker does not observe client updates, change training, poison data, or query third-party systems.

Four strictly disjoint sets are sampled:

1. calibration members from the FL training set;
2. audit members from different FL training records;
3. calibration non-members from a separate same-generator/test pool;
4. audit non-members from different records in that pool.

The decision threshold is selected only on calibration data and evaluated only on audit data. ROC-AUC, maximum empirical advantage `max(TPR-FPR)`, and TPR at configured FPRs are threshold-free/audit-set summaries. Held-out model accuracy uses further disjoint non-member records. The same-distribution assumption is important: distribution shift can dominate loss scores and create misleading apparent leakage.

## Formal DP versus empirical leakage

The DP mechanism protects one entire client's contribution under add/remove-client adjacency. Each round independently Poisson-samples clients with probability `q`, clips every selected full client update to L2 norm `C`, adds `N(0, sigma^2 C^2 I)` to the clipped **sum**, then divides by expected cohort size `qN`. Opacus' `RDPAccountant` composes sampled-Gaussian mechanisms and converts RDP to `(epsilon, delta)`; binary search calibrates `sigma` to the requested total epsilon.

The MIA tests individual-record membership, while the accountant states client-level DP for the released model trajectory under the documented mechanism. ROC-AUC near 0.5 does not prove DP, and ROC-AUC above 0.5 is not by itself a violation of a claimed DP bound. Empirical leakage and formal guarantees answer different questions. Non-private FL has no epsilon or delta.

Empty Poisson cohorts are skipped, which is data-independent and incurs no mechanism release that round; the current CSV reports the conservative planned-round epsilon rather than a realized-step epsilon. This is documented and should be refined for publication-scale studies.

## Reproduction

```bash
python -m venv .venv
.venv/Scripts/activate  # Windows; source .venv/bin/activate on Linux/macOS
pip install -e .[test]
ruff check src tests
pytest -q
python experiments/run_seeds.py --config configs/smoke.yaml --seeds 1 2 3
python experiments/plot_results.py --results results/smoke
```

Fashion-MNIST (downloads the public dataset):

```bash
python experiments/run_seeds.py --config configs/fashion_mnist.yaml --seeds 1 2 3
python experiments/plot_results.py --results results/fashion_mnist
```

The smoke configuration is an execution check on synthetic images, not scientific evidence about Fashion-MNIST. For IID comparisons set `partition: iid`; for stronger label skew reduce `dirichlet_alpha`. Configuration snapshots are saved with results.

## Metrics and limitations

Outputs include model accuracy, calibrated attack accuracy/threshold, ROC-AUC, advantage, TPR at 1% and 5% FPR, epsilon, delta, noise multiplier, runtime, and estimated client-upload bytes. Plot confidence intervals bootstrap across seeds; CSV summaries report sample standard deviations. Three seeds are minimal and low-FPR estimates from 200 audit non-members are extremely coarse (1% represents only two false positives).

Loss MIA is deliberately simple and can understate leakage relative to stronger reference-model attacks. Training-set and non-member difficulty, class balance, overfitting, client size, heterogeneity, stochastic optimization, clipping, and model utility all confound comparisons. The implementation has no secure aggregation, malicious-server protection, distributed/local DP, client dropout model, GPU determinism guarantee, hyperparameter search, or formal implementation audit. Communication excludes broadcasts and metadata. Runtime is hardware-specific.

## References

- Shokri et al. “Membership Inference Attacks Against Machine Learning Models.” IEEE S&P, 2017.
- Yeom et al. “Privacy Risk in Machine Learning: Analyzing the Connection to Overfitting.” CSF, 2018.
- Mironov, Talwar, and Zhang. “Rényi Differential Privacy of the Sampled Gaussian Mechanism.” 2019.
- McMahan et al. “Communication-Efficient Learning of Deep Networks from Decentralized Data.” AISTATS, 2017.
- Nasr et al. “Tight Auditing of Differentially Private Machine Learning.” USENIX Security, 2023. Their stronger white-box auditing threat model can observe training updates and is relevant to FL, but is not implemented here.
- Duan, Dziedzic, Yaghini, Papernot, and Boenisch. “On the Privacy Risk of In-Context Learning.” ACL, 2024. This SprintML-associated work demonstrates how confidence-based membership signals require an explicit threat model; it concerns prompted LLMs, not FL.
- Rossi, Marek, Boenisch, and Dziedzic. “Privacy Auditing for Large Language Models with Natural Identifiers.” ICLR workshop, 2025. This SprintML work emphasizes matched non-member construction and post-hoc audit limitations; its NID method is not implemented here.

## Disclosure

The initial implementation and documentation were AI-assisted. All committed numerical results are produced by commands recorded in `docs/EXPERIMENT_LOG.md`; no unexecuted configuration is presented as evidence. Released under MIT.

