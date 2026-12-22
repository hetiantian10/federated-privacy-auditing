import pytest

from flpa.privacy import calibrate_noise, epsilon_for


def test_noise_calibration():
    sigma = calibrate_noise(5.0, 5, 0.2, 1e-5)
    assert epsilon_for(sigma, 5, 0.2, 1e-5) == pytest.approx(5.0, abs=1e-3)

