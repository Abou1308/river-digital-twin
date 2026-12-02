"""Live class evaluation (rdt.monitoring.classes) and its place in the twin."""

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from rdt.data.schema import METALS
from rdt.messaging import InMemoryBroker
from rdt.monitoring.classes import ClassEvaluator, score_class_comparisons
from rdt.quality import QualityAssessor
from rdt.quality.classify import WATER_CLASSES, QualityAssessment
from rdt.replay import Replayer, SimClock
from rdt.softsensor import MetalEstimate, PersistenceSoftSensor
from rdt.state import InMemoryStateStore
from rdt.twin import DigitalTwin, RiverNetwork

T = datetime(2022, 3, 1, tzinfo=timezone.utc)
# Cd at 3.5 mg/kg is slightly contaminated on standard soil (limit 4) but moderately contaminated once
# corrected from a sandy, low-organic sediment (lutum 2%, organic matter 2%: factor about 1.7). The other
# metals are clean in both cases.
SAMPLE = {"cd": 3.5, "cu": 10.0, "ni": 10.0, "pb": 10.0, "zn": 50.0, "lutum": 25.0, "corg": 5.0}


@pytest.fixture
def evaluator():
    return ClassEvaluator(METALS, QualityAssessor(n_draws=2000, corg_to_om=2.0))


def _certain(sample) -> MetalEstimate:
    return MetalEstimate("lobith", T, METALS, np.log([sample[m] for m in METALS]), np.eye(len(METALS)) * 1e-8)


def _shown(lutum: float, om: float) -> QualityAssessment:
    return QualityAssessment("lobith", T, lutum, om, True, {}, {}, {})


def test_sample_is_complete_with_all_metals_and_properties(evaluator):
    keys = list(SAMPLE)
    assert all(evaluator.observe("lobith", T, k, SAMPLE[k]) is None for k in keys[:-1])
    assert evaluator.observe("lobith", T, "spm_daily", 1.0) is None           # not part of a sample
    assert evaluator.observe("lobith", T, keys[-1], SAMPLE[keys[-1]]) == SAMPLE
    assert evaluator.observe("eijsden", T, "cd", 1.0) is None                 # other station: separate


def test_live_probabilities_use_the_properties_shown_then(evaluator):
    cmp = evaluator.compare("lobith", T, SAMPLE, _certain(SAMPLE), shown=_shown(2.0, 2.0))
    assert cmp.observed == "slightly contaminated"
    assert cmp.probabilities_own_properties["slightly contaminated"] == pytest.approx(1.0)
    assert cmp.probabilities["moderately contaminated"] == pytest.approx(1.0)


def test_no_live_probabilities_before_the_first_assessment(evaluator):
    cmp = evaluator.compare("lobith", T, SAMPLE, _certain(SAMPLE), shown=None, reference=_certain(SAMPLE))
    assert cmp.probabilities is None and cmp.reference_probabilities is None
    s = score_class_comparisons([cmp], "own_properties")
    assert s["n"] == 1 and s["brier"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="No class comparisons"):
        score_class_comparisons([cmp], "live")
    with pytest.raises(ValueError, match="Unknown score"):
        score_class_comparisons([cmp], "persistence")


def test_twin_records_one_comparison_per_complete_sample(cfg, catalog, train_table):
    """Two lab samples, only the first with lutum and organic carbon: one class comparison, at its sample
    time, scored for the twin (live and own properties) and the reference."""
    sensors = [PersistenceSoftSensor(METALS) for _ in range(2)]
    for s in sensors:
        s.fit(train_table, pd.Timestamp("2021-01-01", tz="UTC"))
    store, broker = InMemoryStateStore(), InMemoryBroker()
    quality = QualityAssessor(n_draws=500)
    DigitalTwin(RiverNetwork.from_config(cfg, catalog), catalog, sensors[0], store, reference=sensors[1],
                quality=quality, class_evaluator=ClassEvaluator(METALS, quality)).attach(broker)
    start = pd.Timestamp("2021-01-01", tz="UTC")
    t3, t10 = (start + pd.Timedelta(days=d, minutes=30) for d in (3, 10))
    rows = [(start + pd.Timedelta(hours=h), "lobith_turbidity", 20.0, False, "00") for h in range(24 * 14)]
    for t in (t3, t10):
        rows += [(t, f"lobith_spm_{m}", v, False, "00") for m, v in zip(METALS, [1.2, 60, 46, 75, 450])]
    rows += [(t3, "lobith_spm_lutum", 20.0, False, "00"), (t3, "lobith_spm_corg", 3.0, False, "00")]
    r = pd.DataFrame(rows, columns=["time_utc", "sensor_id", "value", "censored", "qc"])
    Replayer(r.sort_values("time_utc", kind="stable").reset_index(drop=True), catalog, broker,
             SimClock(start, speed=None)).run()

    (cmp,) = store.class_comparisons("lobith")
    assert cmp.time_utc == t3.to_pydatetime() and cmp.observed in WATER_CLASSES
    for probs in (cmp.probabilities, cmp.probabilities_own_properties, cmp.reference_probabilities):
        assert sum(probs.values()) == pytest.approx(1.0)
