# Experiment log

## Validation — 2026-12-22

Windows, Python 3.11.1, CPU; PyTorch 2.16.0, Opacus 1.6.0, NumPy 1.26.4, pandas 2.2.3.

```text
set PYTHONPATH=src&& ruff check src tests
All checks passed!

set PYTHONPATH=src&& pytest -q
4 passed in 23.61s
```

The editable install attempt encountered a local user-site permission error; direct source execution was used. CI installs the package in a clean environment.

## Three-seed smoke experiment — 2026-12-22

```text
set PYTHONPATH=src&& python experiments/run_seeds.py --config configs/smoke.yaml --seeds 1 2 3
python experiments/plot_results.py --results results/smoke
```

Mean ± sample SD:

| Method | Accuracy | ROC-AUC | Advantage | TPR@1% FPR | TPR@5% FPR | Runtime (s) |
|---|---:|---:|---:|---:|---:|---:|
| Non-private | 0.0908 ± 0.0184 | 0.5409 ± 0.0084 | 0.1083 ± 0.0153 | 0.0383 ± 0.0247 | 0.0733 ± 0.0208 | 0.337 ± 0.052 |
| DP, ε=4 | 0.1100 ± 0.0090 | 0.4803 ± 0.0209 | 0.0533 ± 0.0355 | 0.0000 ± 0.0000 | 0.0267 ± 0.0275 | 0.312 ± 0.023 |
| DP, ε=8 | 0.1025 ± 0.0175 | 0.4816 ± 0.0143 | 0.0333 ± 0.0208 | 0.0133 ± 0.0076 | 0.0433 ± 0.0202 | 0.286 ± 0.015 |

Private runs used δ=1e-5 and accountant-reported ε exactly 4 or 8 within numerical tolerance. These six-round synthetic models have chance-level utility and only 200 member/non-member audit examples per seed. Results validate execution, not comparative privacy efficacy. Fashion-MNIST was not run.

