"""
Access-arrival processes for the Standard vs Standard-IA study.

Every process produces a Cohort: one row per object, holding its size and its
GET count for each day of the observation window (day 0 = upload day). Three
structurally different processes are provided:

- DevelopmentProcess (training): class-based homogeneous Poisson. Each object is
  hot, warm or cold and keeps a constant daily rate for the whole window. This is
  the shape of the original project generator.
- AgeDecayProcess (holdout H1): non-homogeneous Poisson whose rate falls with
  object age, lambda_i(t) = lambda_i * (1 + t / tau) ** (-alpha). alpha ~ 1.1
  follows Muralidhar et al. (2014, f4), where week-old BLOBs are read about ten
  times less than day-old ones; per-object base rates are Zipf-like
  (Breslau et al., 1999).
- BurstyProcess (holdout H2): two-state Markov-modulated Poisson process (long
  quiet periods broken by short bursts of reads). Parameters are chosen to stress
  the recommender and are not taken from a trace.

Object sizes are log-normal and truncated above 128 KB in all processes, so the
Standard-IA and Intelligent-Tiering size limits never apply.
"""

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

MIN_SIZE_BYTES = 128 * 1024 + 1


@dataclass
class Cohort:
    """Objects of one cohort: sizes and a (n_objects x window_days) GET matrix."""

    name: str
    process: str
    object_ids: List[str]
    size_bytes: np.ndarray
    gets: np.ndarray
    params: Dict = field(default_factory=dict)

    @property
    def n_objects(self) -> int:
        return len(self.object_ids)

    @property
    def window_days(self) -> int:
        return self.gets.shape[1]

    def to_records(self) -> List[Dict]:
        """Plain-dict form (used for export to the live access schedule)."""
        return [
            {
                "object_id": oid,
                "size_bytes": int(size),
                "daily_gets": [int(g) for g in row],
            }
            for oid, size, row in zip(self.object_ids, self.size_bytes, self.gets)
        ]


def sample_sizes(rng: np.random.Generator, n: int, config: Dict) -> np.ndarray:
    """Log-normal object sizes, clipped to (128 KB, max_mb]."""
    median_mb = config.get("median_mb", 4.0)
    sigma = config.get("sigma", 1.0)
    max_mb = config.get("max_mb", 64.0)
    sizes_mb = rng.lognormal(mean=np.log(median_mb), sigma=sigma, size=n)
    sizes = np.clip(sizes_mb * 1024 ** 2, MIN_SIZE_BYTES, max_mb * 1024 ** 2)
    return np.round(sizes).astype(np.int64)


class DevelopmentProcess:
    """Class-based homogeneous Poisson arrivals (training workload)."""

    name = "development"

    def __init__(self, config: Dict):
        self.mix = config.get("mix", {"hot": 0.2, "warm": 0.3, "cold": 0.5})
        self.rates = config.get("daily_rate_ranges", {
            "hot": [1.0, 10.0],
            "warm": [0.05, 0.5],
            "cold": [0.0, 0.02],
        })

    def daily_rates(self, rng: np.random.Generator, n: int, window_days: int) -> np.ndarray:
        classes = list(self.mix)
        probs = np.array([self.mix[c] for c in classes], dtype=float)
        chosen = rng.choice(len(classes), size=n, p=probs / probs.sum())
        lam = np.empty(n)
        for k, cls in enumerate(classes):
            idx = chosen == k
            low, high = self.rates[cls]
            lam[idx] = rng.uniform(low, high, size=idx.sum())
        return np.repeat(lam[:, None], window_days, axis=1)


class AgeDecayProcess:
    """Holdout H1: age-decaying non-homogeneous Poisson arrivals."""

    name = "age_decay"

    def __init__(self, config: Dict):
        self.alpha = config.get("alpha", 1.1)
        self.tau_days = config.get("tau_days", 1.0)
        self.zipf_exponent = config.get("zipf_exponent", 0.7)
        self.max_initial_rate = config.get("max_initial_rate", 20.0)
        self.never_accessed_fraction = config.get("never_accessed_fraction", 0.2)

    def _expected_count(self, lam0: np.ndarray, start: float, end: float) -> np.ndarray:
        """Integral of lambda_i(t) over [start, end) (closed form)."""
        a, tau = self.alpha, self.tau_days
        if abs(a - 1.0) < 1e-9:
            integral = tau * (np.log1p(end / tau) - np.log1p(start / tau))
        else:
            integral = tau / (1 - a) * ((1 + end / tau) ** (1 - a) - (1 + start / tau) ** (1 - a))
        return lam0 * integral

    def daily_rates(self, rng: np.random.Generator, n: int, window_days: int) -> np.ndarray:
        ranks = rng.permutation(n) + 1
        lam0 = self.max_initial_rate / ranks.astype(float) ** self.zipf_exponent
        never = rng.random(n) < self.never_accessed_fraction
        lam0[never] = 0.0
        return np.stack(
            [self._expected_count(lam0, t, t + 1) for t in range(window_days)], axis=1
        )


class BurstyProcess:
    """Holdout H2: two-state (OFF/ON) Markov-modulated Poisson arrivals."""

    name = "bursty"

    def __init__(self, config: Dict):
        self.off_rate = config.get("off_rate", 0.01)
        self.on_rate_range = config.get("on_rate_range", [2.0, 10.0])
        self.off_mean_days = config.get("off_mean_days_range", [10.0, 25.0])
        self.on_mean_days = config.get("on_mean_days_range", [1.0, 2.0])

    def daily_rates(self, rng: np.random.Generator, n: int, window_days: int) -> np.ndarray:
        on_rate = rng.uniform(*self.on_rate_range, size=n)
        mean_off = rng.uniform(*self.off_mean_days, size=n)
        mean_on = rng.uniform(*self.on_mean_days, size=n)
        p_leave_off = 1.0 / mean_off
        p_leave_on = 1.0 / mean_on
        # Start each object in its stationary state distribution.
        on = rng.random(n) < mean_on / (mean_on + mean_off)
        lam = np.empty((n, window_days))
        for t in range(window_days):
            lam[:, t] = np.where(on, on_rate, self.off_rate)
            switch = rng.random(n) < np.where(on, p_leave_on, p_leave_off)
            on = np.where(switch, ~on, on)
        return lam


PROCESSES = {
    DevelopmentProcess.name: DevelopmentProcess,
    AgeDecayProcess.name: AgeDecayProcess,
    BurstyProcess.name: BurstyProcess,
}


def generate_cohort(name: str, config: Dict, window_days: int, seed: int) -> Cohort:
    """Generate one cohort from a config block ({"process": ..., "n_objects": ...})."""
    process_name = config["process"]
    if process_name not in PROCESSES:
        raise ValueError(f"Unknown process '{process_name}'; expected one of {list(PROCESSES)}")
    process = PROCESSES[process_name](config.get("params", {}))
    rng = np.random.default_rng(seed)
    n = int(config["n_objects"])

    sizes = sample_sizes(rng, n, config.get("sizes", {}))
    rates = process.daily_rates(rng, n, window_days)
    gets = rng.poisson(rates).astype(np.int64)

    return Cohort(
        name=name,
        process=process_name,
        object_ids=[f"{name}-{i:05d}" for i in range(n)],
        size_bytes=sizes,
        gets=gets,
        params={"seed": seed, **config},
    )
