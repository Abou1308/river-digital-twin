from datetime import datetime, timedelta, timezone

import pytest

from rdt.dashboard import caches, text
from rdt.quality.classify import QualityAssessment
from rdt.sampling import FixedIntervalPolicy, UncertaintyPolicy

T0 = datetime(2022, 1, 1, tzinfo=timezone.utc)


def _q(water: dict[str, float]) -> QualityAssessment:
    return QualityAssessment(station="eijsden", time_utc=T0, lutum_pct=20, om_pct=10, properties_from_lab=True,
                             water_class=water, land_class={"clean": 1.0}, allowed={})


SURE = _q({"clean": 0.0, "slightly": 0.95, "moderately": 0.05, "heavily": 0.0})
UNSURE = _q({"clean": 0.0, "slightly": 0.55, "moderately": 0.45, "heavily": 0.0})


def test_first_sample_is_always_taken():
    pol = UncertaintyPolicy(confidence=0.7)
    assert pol.should_sample("eijsden", T0, None, SURE)


def test_samples_only_when_class_unclear():
    pol = UncertaintyPolicy(confidence=0.7)
    pol.set_last_sample("eijsden", T0)
    assert not pol.should_sample("eijsden", T0 + timedelta(days=7), None, SURE)
    assert pol.should_sample("eijsden", T0 + timedelta(days=14), None, UNSURE)


def test_max_gap_forces_a_sample_even_when_sure():
    pol = UncertaintyPolicy(confidence=0.7, max_gap=timedelta(days=28))
    pol.set_last_sample("eijsden", T0)
    assert not pol.should_sample("eijsden", T0 + timedelta(days=21), None, SURE)
    assert pol.should_sample("eijsden", T0 + timedelta(days=28), None, SURE)
    # the gap restarts from the sample just taken
    assert not pol.should_sample("eijsden", T0 + timedelta(days=35), None, SURE)


def test_stations_are_independent():
    pol = UncertaintyPolicy(confidence=0.7)
    pol.set_last_sample("eijsden", T0)
    assert pol.should_sample("lobith", T0 + timedelta(days=1), None, SURE)   # never sampled
    assert not pol.should_sample("eijsden", T0 + timedelta(days=1), None, SURE)


def test_recommendation_explains_the_reason():
    pol = UncertaintyPolicy(confidence=0.7)
    unclear = pol.recommend(T0 + timedelta(days=3), UNSURE, T0)
    assert unclear.sample and "55%" in unclear.reason and "moderately" in unclear.reason
    sure = pol.recommend(T0 + timedelta(days=3), SURE, T0)
    assert not sure.sample and "95%" in sure.reason
    assert "30 days" in pol.recommend(T0 + timedelta(days=30), SURE, T0).reason


def test_invalid_confidence_rejected():
    with pytest.raises(ValueError):
        UncertaintyPolicy(confidence=0)


def test_fixed_interval_policy_unchanged():
    pol = FixedIntervalPolicy(timedelta(days=7))
    assert pol.should_sample("lobith", T0, None)
    assert not pol.should_sample("lobith", T0 + timedelta(days=6), None)
    assert pol.should_sample("lobith", T0 + timedelta(days=7), None)


def test_dashboard_advice_text():
    pol = UncertaintyPolicy(confidence=0.7)
    head, body, css, rule = text.sampling_advice(pol, UNSURE, T0 + timedelta(days=10), T0)
    assert head == "Lab sample recommended" and css == "advice go"
    assert "10 days ago" in body and "70%" in rule
    head, _, css, _ = text.sampling_advice(pol, SURE, T0 + timedelta(days=10), T0)
    assert head == "No lab sample needed now" and css == "advice ok"
    assert text.sampling_advice(None, SURE, T0, T0)[2] == "advice hidden"


def test_dashboard_series_cache_has_no_duplicates_under_parallel_redraws():
    """Dash answers requests in parallel threads; overlapping redraws must not add estimates twice."""
    import threading

    import numpy as np

    from rdt.softsensor.estimate import MetalEstimate

    ests = [MetalEstimate(station="eijsden", time_utc=T0 + timedelta(hours=6 * i), metals=("cd",),
                          mean_log=np.array([1.0]), cov_log=np.array([[0.1]])) for i in range(3000)]
    cache = caches.EstimateSeries()
    start = threading.Barrier(8)

    def redraw():
        start.wait()
        cache.get("eijsden", ests, "cd")

    threads = [threading.Thread(target=redraw) for _ in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    rows = cache.get("eijsden", ests, "cd")
    assert len(rows) == len(ests) == len({r[0] for r in rows})
