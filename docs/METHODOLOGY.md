# Methodology

The study varies DP epsilon, IID/Dirichlet heterogeneity, and training settings while pairing seeds. The primary utility outcome is held-out accuracy. Audit outcomes are loss-MIA ROC-AUC, empirical advantage, and TPR at fixed FPR. The calibrated operating-point accuracy is secondary.

Each seed fixes initialization, partitioning, participation, and audit splits. Members used for calibration and evaluation are disjoint; non-members and held-out utility examples are also disjoint. Because the synthetic train and non-member pools use independent draws from the same generator, the smoke study avoids deliberate distribution shift.

For publishable comparisons, use at least 10 seeds, larger audit sets (especially for 1% FPR), stratified split checks, IID and several Dirichlet alphas, multiple epsilons, matched utility comparisons, and stronger reference-model MIAs. Report confidence intervals without selecting attacks or seeds based on the test outcomes.

This is empirical privacy measurement, not the canary-based statistical estimation of a lower bound on epsilon used by formal DP auditing frameworks. The repository does not claim to validate the accountant or detect arbitrary DP implementation bugs.

