from __future__ import annotations

from opacus.accountants import RDPAccountant


def epsilon_for(noise_multiplier: float, rounds: int, sample_rate: float, delta: float) -> float:
    accountant = RDPAccountant()
    for _ in range(rounds):
        accountant.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)
    return float(accountant.get_epsilon(delta))


def calibrate_noise(target_epsilon: float, rounds: int, sample_rate: float, delta: float) -> float:
    if target_epsilon <= 0 or rounds < 1 or not 0 < sample_rate <= 1 or not 0 < delta < 1:
        raise ValueError("invalid privacy parameters")
    low, high = 1e-3, 1.0
    while epsilon_for(high, rounds, sample_rate, delta) > target_epsilon:
        high *= 2
    for _ in range(70):
        mid = (low + high) / 2
        if epsilon_for(mid, rounds, sample_rate, delta) > target_epsilon:
            low = mid
        else:
            high = mid
    return high

