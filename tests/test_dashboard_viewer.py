"""Day viewer: every panel shows only what the twin knew at the end of the viewed day."""

from datetime import datetime, timedelta, timezone

from rdt.dashboard import caches, charts, text
from rdt.dashboard.caches import EstimateRow
from rdt.quality.classify import QualityAssessment
from rdt.state import Alert, LabComparison

START = datetime(2021, 1, 1, tzinfo=timezone.utc)


def test_day_cutoff_is_midnight_after_the_viewed_day():
    assert caches.day_cutoff(START, 0) == datetime(2021, 1, 2, tzinfo=timezone.utc)
    assert caches.day_cutoff(START + timedelta(hours=7), 31) == datetime(2021, 2, 2, tzinfo=timezone.utc)


def test_rows_and_series_are_cut_at_the_viewed_day():
    rows = [EstimateRow((START + timedelta(hours=6 * i)).isoformat(), float(i), 0.0, 0.0) for i in range(12)]   # 3 days
    cut = caches.day_cutoff(START, 1)
    kept = caches.rows_until(rows, cut)
    assert len(kept) == 8 and kept[-1].time < cut.isoformat()
    cols = {"t": [r.time for r in rows], "water:clean": list(range(12))}
    assert caches.series_until(cols, cut) == {"t": cols["t"][:8], "water:clean": list(range(8))}


def test_lab_based_alerts_and_results_appear_only_when_they_arrived():
    sample, arrived = START + timedelta(days=3), START + timedelta(days=17)
    cmp = LabComparison(time_utc=sample, station="eijsden", metal="cd", observed=1, predicted_median=1,
                        lower=0.5, upper=2, censored=False, known_utc=arrived)
    assert cmp.arrival_utc == arrived
    drift = Alert(time_utc=sample, station="eijsden", kind="drift", message="x", severity="warning",
                  known_utc=arrived)
    assert text.alerts_until([drift], caches.day_cutoff(START, 10)) == []
    assert text.alerts_until([drift], caches.day_cutoff(START, 17)) == [drift]


def test_alert_light_counts_recent_warnings_only():
    cut = caches.day_cutoff(START, 60)
    old = Alert(time_utc=cut - timedelta(days=45), station="lobith", kind="drift", message="old", severity="warning")
    info = Alert(time_utc=cut - timedelta(days=2), station="lobith", kind="class_change", message="better")
    assert text.alert_light([old, info], cut) == ("No alerts", "light green")
    new = Alert(time_utc=cut - timedelta(days=3), station="lobith", kind="class_change", message="worse",
                severity="warning")
    assert text.alert_light([old, info, new], cut) == ("1 alert in the last 30 days", "light red")


def test_class_bars_have_no_legend_and_name_the_likely_class():
    q = QualityAssessment(station="eijsden", time_utc=START, lutum_pct=20, om_pct=10, properties_from_lab=True,
                          water_class={"clean": 0.1, "slightly contaminated": 0.6, "moderately contaminated": 0.3,
                                       "heavily contaminated": 0.0},
                          land_class={"agriculture/nature": 1.0}, allowed={})
    fig = charts.class_bars(q)
    assert fig["layout"]["showlegend"] is False
    assert any("slightly contaminated 60%" in tr["text"][0] for tr in fig["data"])
    assert "slightly contaminated' (60% chance)" in text.class_summary(q)


def test_water_and_land_use_charts_cover_every_use_case_once():
    from rdt.quality import USE_CASES

    ids = list(text.WATER_USES) + list(text.LAND_USES)
    assert sorted(ids) == sorted(u.id for u in USE_CASES)
