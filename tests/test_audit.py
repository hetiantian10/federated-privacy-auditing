import numpy as np
import pytest

from flpa.audit import calibrated_accuracy, roc_metrics


def test_perfect_attack_metrics():
    metrics = roc_metrics(np.array([3.0, 4.0]), np.array([1.0, 2.0]), [0.01, 0.05])
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["attack_advantage"] == pytest.approx(1.0)


def test_calibration_is_separate():
    threshold, accuracy = calibrated_accuracy(np.array([2.0, 3.0]), np.array([0.0, 1.0]), np.array([2.5]), np.array([0.5]))
    assert 1.0 < threshold <= 2.0
    assert accuracy == 1.0

