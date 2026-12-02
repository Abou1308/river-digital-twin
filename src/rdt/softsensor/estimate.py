"""The output of every soft sensor: a joint estimate of all metals at one station and time, in log space.

Working in natural-log space keeps concentrations positive, makes errors multiplicative (which is
how they behave in the data) and lets correlated metals (Cd/Pb/Zn) share one covariance matrix.

Shape of the uncertainty (`tail_df`):
  None   normal in log space (log-normal concentrations).
  df     multivariate Student-t in log space with `df` degrees of freedom: big misses are more common
         than a normal allows, as observed for lab results (analysis/06_interval_shape_check.py). The t is
         rescaled so that its central 90% interval equals the normal one with the same `cov_log`: the
         90% range does not change; narrower ranges get narrower and wider ranges get wider.
  `cov_log` is therefore a scale matrix, not the covariance, when `tail_df` is set.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from statistics import NormalDist

import numpy as np
from scipy import stats

_Z90 = NormalDist().inv_cdf(0.95)


def tail_quantile(p: float, tail_df: float | None) -> float:
    """Standardised p-quantile of the log-space error shape (normal, or the 90%-matched Student-t)."""
    if tail_df is None:
        return NormalDist().inv_cdf(p)
    return float(stats.t.ppf(p, tail_df) * _Z90 / stats.t.ppf(0.95, tail_df))


def tail_cdf(z: float, tail_df: float | None) -> float:
    """Probability below the standardised value `z` under the error shape; the inverse of `tail_quantile`."""
    if tail_df is None:
        return NormalDist().cdf(z)
    return float(stats.t.cdf(z * stats.t.ppf(0.95, tail_df) / _Z90, tail_df))


def tail_draws(n: int, m: int, tail_df: float | None, rng: np.random.Generator) -> np.ndarray:
    """(n, m) independent standardised draws; multiply by a Cholesky factor of `cov_log` for joint draws.
    For a Student-t, all metals of one draw share one chi-square factor, so the result is a multivariate t
    (correlation between metals kept; a big miss tends to hit correlated metals together)."""
    z = rng.standard_normal((n, m))
    if tail_df is None:
        return z
    w = np.sqrt(rng.chisquare(tail_df, size=(n, 1)) / tail_df)
    return z / w * (_Z90 / stats.t.ppf(0.95, tail_df))


@dataclass(frozen=True)
class MetalEstimate:
    station: str
    time_utc: datetime
    metals: tuple[str, ...]
    mean_log: np.ndarray        # shape (n_metals,), ln(mg/kg dw)
    cov_log: np.ndarray         # shape (n_metals, n_metals)
    model: str = ""
    tail_df: float | None = None    # None = normal in log space; else Student-t degrees of freedom

    def __post_init__(self) -> None:
        n = len(self.metals)
        if self.mean_log.shape != (n,) or self.cov_log.shape != (n, n):
            raise ValueError("mean_log / cov_log shapes do not match metals")
        if self.tail_df is not None and not self.tail_df > 0:
            raise ValueError("tail_df must be positive or None")

    def sd_log(self) -> dict[str, float]:
        return dict(zip(self.metals, np.sqrt(np.diag(self.cov_log)), strict=True))

    def median(self) -> dict[str, float]:
        """Median concentration (mg/kg dw) per metal."""
        return dict(zip(self.metals, np.exp(self.mean_log), strict=True))

    def interval(self, level: float = 0.9) -> tuple[dict[str, float], dict[str, float]]:
        """Central `level` prediction interval per metal, as (lower, upper) dicts in mg/kg dw."""
        z = tail_quantile(0.5 + level / 2, self.tail_df)
        sd = np.sqrt(np.diag(self.cov_log))
        lo = np.exp(self.mean_log - z * sd)
        hi = np.exp(self.mean_log + z * sd)
        return dict(zip(self.metals, lo, strict=True)), dict(zip(self.metals, hi, strict=True))

    def sample(self, n: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draw `n` joint samples in mg/kg dw, shape (n, n_metals). Used for class probabilities."""
        rng = rng or np.random.default_rng()
        # eigen-decomposition instead of Cholesky: also works for a singular (zero-variance) matrix
        vals, vecs = np.linalg.eigh(self.cov_log)
        root = vecs * np.sqrt(np.clip(vals, 0, None))
        return np.exp(self.mean_log + tail_draws(n, len(self.metals), self.tail_df, rng) @ root.T)
