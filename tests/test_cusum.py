"""CUSUM drift detector (rdt.monitoring.cusum) and the detector choice in the config."""

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from rdt.config import MonitoringConfig
from rdt.monitoring import IntervalExceedanceDetector
from rdt.monitoring.cusum import CusumDetector, normal_score
from rdt.runtime import make_drift_detector
from rdt.softsensor import MetalEstimate

T0 = datetime(2022, 1, 1, tzinfo=timezone.utc)


def _prior(k: int, station: str = "lobith") -> MetalEstimate:
    """Standard-normal prediction in log space, so an observation exp(z) has innovation z."""
    return MetalEstimate(station, T0 + timedelta(days=7 * k), ("cd", "zn"), np.zeros(2), np.eye(2))


def _run(det: CusumDetector, zs, metal="cd", station="lobith"):
    return [det.observe(_prior(k, station), metal, math.exp(z), False) for k, z in enumerate(zs)]


def test_small_persistent_bias_raises_alarm():
    # z = +1 adds 0.5 per result: the sum passes 5 on the 11th result.
    alerts = _run(CusumDetector(), [1.0] * 11)
    assert alerts[:10] == [None] * 10
    assert alerts[10].kind == "drift" and "higher" in alerts[10].message and alerts[10].metal == "cd"


def test_downward_drift_and_reset():
    det = CusumDetector()
    alerts = _run(det, [-1.5] * 6)                  # -1.5 adds 1.0 per result: alarm on the 6th
    assert alerts[5] is not None and "lower" in alerts[5].message
    assert _run(det, [-1.5] * 5) == [None] * 5      # sums were reset after the alarm


def test_unbiased_noise_stays_quiet():
    zs = np.random.default_rng(0).normal(0, 1, 200)
    assert sum(a is not None for a in _run(CusumDetector(), zs)) <= 1


def test_state_is_per_station_and_metal():
    det = CusumDetector()
    _run(det, [1.0] * 10, metal="cd")
    assert _run(det, [1.0], metal="zn") == [None]
    assert _run(det, [1.0], station="eijsden") == [None]
    assert _run(det, [1.0], metal="cd")[0] is not None


def test_censored_results_are_ignored():
    det = CusumDetector()
    assert all(det.observe(_prior(k), "cd", math.exp(3.0), True) is None for k in range(20))


def test_heavy_tailed_miss_counts_less_than_under_a_normal():
    # Under a Student-t the same miss is less surprising, so its normal score is smaller; inside the 90%
    # range the two shapes agree at the 5% / 95% points.
    normal = MetalEstimate("lobith", T0, ("cd", "zn"), np.zeros(2), np.eye(2))
    heavy = MetalEstimate("lobith", T0, ("cd", "zn"), np.zeros(2), np.eye(2), tail_df=3.5)
    assert normal_score(heavy, "cd", math.exp(4.0)) < normal_score(normal, "cd", math.exp(4.0)) == 4.0
    assert normal_score(heavy, "cd", math.exp(1.6448536)) == pytest.approx(1.6448536, abs=1e-6)


def test_extreme_miss_gives_finite_score():
    heavy = MetalEstimate("lobith", T0, ("cd", "zn"), np.zeros(2), np.eye(2), tail_df=3.5)
    assert math.isfinite(normal_score(heavy, "cd", math.exp(50.0)))


def test_config_selects_detector():
    assert isinstance(make_drift_detector(MonitoringConfig()), CusumDetector)
    assert isinstance(make_drift_detector(MonitoringConfig(drift="interval_exceedance")), IntervalExceedanceDetector)
    with pytest.raises(ValueError, match="Unknown monitoring.drift"):
        MonitoringConfig(drift="page_hinkley")
