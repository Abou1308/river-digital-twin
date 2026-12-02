"""Quality classes and dredging use cases (Rbk 2022 / Bal): correction formula, class boundaries, rules."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from rdt.data.schema import METALS
from rdt.messaging import InMemoryBroker
from rdt.quality import LAND_CLASSES, USE_CASES, WATER_CLASSES, QualityAssessor, load_thresholds
from rdt.replay import Replayer, SimClock
from rdt.softsensor import PersistenceSoftSensor
from rdt.softsensor.estimate import MetalEstimate
from rdt.state import InMemoryStateStore
from rdt.twin import DigitalTwin, RiverNetwork

M = ("cd", "cu", "ni", "pb", "zn")
T0 = datetime(2021, 1, 1, tzinfo=timezone.utc)


@pytest.fixture
def qa():
    return QualityAssessor(n_draws=20_000, seed=1)


def _one(values) -> np.ndarray:
    return np.array([values], float)


def test_table_matches_regulation():
    t = load_thresholds()
    # spot checks against Rbk 2022 bijlage B and G (values in mg/kg dw, standard soil)
    assert t.at["cd", "water_matig"] == 14 and t.at["zn", "water_licht"] == 563
    assert t.at["pb", "land_matig"] == 530 and t.at["cu", "spread_salt"] == 60
    assert t.at["zn", "emissiearm"] == 430 and t.at["ni", "spread_land"] == 58
    assert tuple(t.loc["zn", ["A", "B", "C"]]) == (50, 3, 1.5)
    assert set(t.index[~t["krw_priority"]]) == {"as", "cr", "cu", "zn"}
    # boundaries are increasing within each scheme
    for cols in (("aw2000", "water_licht", "water_matig"), ("aw2000", "land_wonen", "land_industrie", "land_matig")):
        assert (t[list(cols)].diff(axis=1).iloc[:, 1:] >= 0).all().all()


def test_soil_correction(qa):
    assert qa.correction_factors(M, 25, 10) == pytest.approx(np.ones(5))
    # Zn: (50 + 3*25 + 1.5*10) / (50 + 3*35 + 1.5*16) = 140 / 179
    assert qa.correction_factors(("zn",), 35, 16)[0] == pytest.approx(140 / 179)
    # below 2% lutum / organic matter counts as 2%
    assert qa.correction_factors(M, 0.5, 1) == pytest.approx(qa.correction_factors(M, 2, 2))
    # a limit expressed as measured value, corrected back, is the limit again
    y = qa.measured_limit("pb", "water_licht", 35, 16)
    assert y * qa.correction_factors(("pb",), 35, 16)[0] == pytest.approx(138)


def test_class_boundaries_inclusive(qa):
    t = qa.table.loc[list(M)]
    at_aw = t["aw2000"].to_numpy(float)
    water, land, allowed, _ = qa.assess_draws(_one(at_aw), M, 25, 10)
    assert water[WATER_CLASSES[0]] == 1 and land[LAND_CLASSES[0]] == 1     # "<=" is still in the class
    assert all(p == 1 for p in allowed.values())
    over = at_aw.copy()
    over[0] *= 1.01                                                        # Cd just above AW2000
    water, land, allowed, limiting = qa.assess_draws(_one(over), M, 25, 10)
    assert water["slightly contaminated"] == 1 and land["residential"] == 1
    assert allowed["land_landbouw"] == 0 and limiting["land_landbouw"] == ("cd", 1.0)
    assert allowed["spread_fresh"] == 1


def test_worst_metal_decides(qa):
    x = qa.table.loc[list(M), "aw2000"].to_numpy(float).copy()     # pandas 3 returns a read-only view
    x[4] = 2500                                       # Zn above water_matig (2000) -> sterk
    water, land, allowed, _ = qa.assess_draws(_one(x), M, 25, 10)
    assert water["heavily contaminated"] == 1 and land["heavily contaminated"] == 1
    assert allowed["water_bed"] == 0 and allowed["gbt_water"] == 0


def test_salt_water_allowance(qa):
    base = qa.table.loc[list(M), "spread_salt"].to_numpy(float)
    ok = base.copy()
    ok[1] *= 1.4                                      # Cu (non-priority) up to 1.5x: allowed
    ok[4] *= 1.4                                      # Zn (non-priority) too: two is the maximum
    assert qa.assess_draws(_one(ok), M, 25, 10)[2]["spread_salt"] == 1
    too_far = base.copy()
    too_far[1] *= 1.6                                 # beyond 1.5x
    assert qa.assess_draws(_one(too_far), M, 25, 10)[2]["spread_salt"] == 0
    prio = base.copy()
    prio[0] *= 1.1                                    # Cd is a priority substance: no allowance
    assert qa.assess_draws(_one(prio), M, 25, 10)[2]["spread_salt"] == 0
    # salt kolom 4 uses measured values: correction (here for clay-rich sediment) does not help
    over = base.copy()
    over[3] *= 1.05                                   # Pb just above
    assert qa.assess_draws(_one(over), M, 40, 20)[2]["spread_salt"] == 0
    # ... whereas kolom 3 (fresh water) is on standard soil, where the same sediment passes
    assert qa.assess_draws(_one(qa.table.loc[list(M), "spread_fresh"].to_numpy(float) * 1.05), M, 40, 20)[2][
        "spread_fresh"] == 1


def test_probability_from_estimate(qa):
    # every metal far below AW2000 except Cd, centred on the licht/matig boundary (4): about 50/50
    med = np.array([4.0, 20, 15, 25, 80])
    est = MetalEstimate("lobith", T0, M, np.log(med), np.diag([0.2**2, 0.01, 0.01, 0.01, 0.01]))
    q = qa.assess(est, lutum_pct=None, corg_pct=None)           # standard soil assumed
    assert not q.properties_from_lab and q.lutum_pct == 25
    assert q.water_class["slightly contaminated"] == pytest.approx(0.5, abs=0.02)
    assert q.water_class["moderately contaminated"] == pytest.approx(0.5, abs=0.02)
    assert sum(q.water_class.values()) == pytest.approx(1) and sum(q.land_class.values()) == pytest.approx(1)
    assert set(q.allowed) == {u.id for u in USE_CASES}
    q2 = qa.assess(est, lutum_pct=35, corg_pct=8)             # clay-rich, OM ~16%: lower standard-soil values
    assert q2.properties_from_lab and q2.om_pct == pytest.approx(qa.corg_to_om * 8)
    assert q2.water_class["slightly contaminated"] > 0.6


def test_twin_records_quality(cfg, catalog, train_table):
    start = pd.Timestamp(T0)
    rows = [(start + pd.Timedelta(hours=h), "lobith_turbidity", 20.0, False, "00") for h in range(24 * 7)]
    t = start + pd.Timedelta(days=3)
    rows += [(t, f"lobith_spm_{m}", v, False, "00") for m, v in zip(METALS, [0.5, 60, 46, 75, 450])]
    rows += [(t, "lobith_spm_lutum", 40.0, False, "00"), (t, "lobith_spm_corg", 6.0, False, "00")]
    readings = pd.DataFrame(rows, columns=["time_utc", "sensor_id", "value", "censored", "qc"])
    readings = readings.sort_values("time_utc", kind="stable").reset_index(drop=True)

    sensor = PersistenceSoftSensor(METALS)
    sensor.fit(train_table, start)
    store, broker = InMemoryStateStore(), InMemoryBroker()
    twin = DigitalTwin(RiverNetwork.from_config(cfg, catalog), catalog, sensor, store,
                       estimate_interval=timedelta(hours=6), quality=QualityAssessor(n_draws=2000),
                       alert_min_prob=0.55)
    twin.preload_properties("lobith", "lutum", [30.0, 32.0, 34.0])
    twin.attach(broker)
    Replayer(readings, catalog, broker, SimClock(start, speed=None)).run()

    qs = store.quality("lobith")
    assert len(qs) == len(store.estimates("lobith"))
    assert not qs[0].properties_from_lab                 # lutum preloaded, but no organic carbon yet
    assert qs[-1].properties_from_lab
    assert qs[-1].lutum_pct == pytest.approx(33.0)       # median of 30, 32, 34, 40
    assert qs[-1].om_pct == pytest.approx(twin.quality.corg_to_om * 6)   # factor x 6% organic carbon
    # the synthetic training data start the twin at 'moderately contaminated' (Cd ~ 4-5); a lab result with Cd 0.5 and Zn 450
    # moves it to 'slightly contaminated': an improvement, reported as an info alert
    assert qs[0].most_likely("water") == "moderately contaminated"
    assert qs[-1].most_likely("water") == "slightly contaminated"
    changes = [a for a in store.alerts(limit=100) if a.kind == "class_change"]
    assert len(changes) == 1 and changes[0].severity == "info"
