"""Tests for the arrival processes (development, H1 age-decay, H2 bursty)."""

import numpy as np
import pytest

from src.simulator.arrival_processes import (MIN_SIZE_BYTES, AgeDecayProcess, BurstyProcess,
                                             DevelopmentProcess, generate_cohort)

WINDOW = 45


def cohort(process, n=2000, seed=1, params=None):
    return generate_cohort("c", {"process": process, "n_objects": n, "params": params or {}},
                           WINDOW, seed)


@pytest.mark.parametrize("process", ["development", "age_decay", "bursty"])
def test_shapes_and_sizes(process):
    c = cohort(process, n=500)
    assert c.gets.shape == (500, WINDOW)
    assert (c.gets >= 0).all()
    assert (c.size_bytes >= MIN_SIZE_BYTES).all()  # every object > 128 KB


def test_same_seed_reproduces_and_new_seed_differs():
    a, b, c = cohort("age_decay", seed=3), cohort("age_decay", seed=3), cohort("age_decay", seed=4)
    assert np.array_equal(a.gets, b.gets) and np.array_equal(a.size_bytes, b.size_bytes)
    assert not np.array_equal(a.gets, c.gets)


def test_unknown_process_rejected():
    with pytest.raises(ValueError):
        cohort("uniform")


def test_development_rates_are_flat_over_time():
    rates = DevelopmentProcess({}).daily_rates(np.random.default_rng(0), 100, WINDOW)
    assert np.allclose(rates, rates[:, :1])


def test_h1_instantaneous_decay_matches_f4():
    # f4: week-old content is read about ten times less than day-old content.
    p = AgeDecayProcess({"alpha": 1.1, "tau_days": 1.0})
    assert (1 + 7 / p.tau_days) ** (-p.alpha) == pytest.approx(0.1, abs=0.01)


def test_h1_daily_counts_follow_the_decay():
    p = AgeDecayProcess({"never_accessed_fraction": 0.0})
    rates = p.daily_rates(np.random.default_rng(0), 1, WINDOW)[0]
    assert np.all(np.diff(rates) < 0)  # strictly decreasing with age
    c = cohort("age_decay", n=20000, params={"never_accessed_fraction": 0.0})
    observed = c.gets[:, 7].sum() / c.gets[:, 0].sum()
    assert observed == pytest.approx(rates[7] / rates[0], rel=0.15)


def test_h1_never_accessed_fraction():
    c = cohort("age_decay", n=5000, params={"never_accessed_fraction": 0.2})
    assert (c.gets.sum(axis=1) == 0).mean() >= 0.2


def test_h2_on_periods_are_short_bursts():
    p = BurstyProcess({"on_mean_days_range": [1.0, 2.0]})
    rates = p.daily_rates(np.random.default_rng(0), 3000, WINDOW)
    on = rates > p.off_rate
    runs = []
    for row in on:
        length = 0
        for state in row:
            if state:
                length += 1
            elif length:
                runs.append(length)
                length = 0
    assert 1.2 <= np.mean(runs) <= 1.9  # mean ON stay of 1-2 days
    assert on.mean() < 0.2  # objects are quiet most of the time
