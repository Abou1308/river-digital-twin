"""Overview card: map, headline tiles and the per-metal limit meter."""

from datetime import datetime, timezone

import pytest

from rdt.dashboard import overview, theme
from rdt.quality.classify import QualityAssessment
from rdt.twin.network import Station

T = datetime(2022, 5, 1, tzinfo=timezone.utc)
LIMITS = [100.0, 400.0, 800.0]


def _q(water: dict[str, float]) -> QualityAssessment:
    return QualityAssessment(station="eijsden", time_utc=T, lutum_pct=20, om_pct=10, properties_from_lab=True,
                             water_class=water, land_class={"industrial": 0.9, "agriculture/nature": 0.1},
                             allowed={})


def test_meter_gives_each_class_one_zone():
    assert overview.meter_position(50, LIMITS) == pytest.approx(0.5)
    assert overview.meter_position(100, LIMITS) == pytest.approx(1)
    assert overview.meter_position(200, LIMITS) == pytest.approx(1.5)            # log scale between limits
    assert overview.meter_position(800, LIMITS) == pytest.approx(3)
    assert overview.meter_position(1600, LIMITS) == pytest.approx(4)
    assert overview.meter_position(1e6, LIMITS) == 4                               # capped


def test_meter_colours_the_dot_by_its_zone_and_skips_metals_without_limits():
    fig = overview.limit_meter({"zn": (600.0, 300.0, 900.0), "cu": (10.0, 5.0, 20.0)}, {"zn": LIMITS})
    dots = [tr for tr in fig["data"] if tr["mode"] == "markers+text"]
    assert [d["y"][0] for d in dots] == ["ZN"]
    assert "moderately contaminated" in dots[0]["hovertext"][0]


def test_meter_writes_each_metals_own_limits_and_stars_the_worst():
    fig = overview.limit_meter({"zn": (600.0, 300.0, 900.0), "cd": (0.3, 0.2, 0.4)},
                               {"zn": LIMITS, "cd": [0.6, 4.0, 14.0]})
    numbers = [a["text"] for a in fig["layout"]["annotations"] if a.get("yref") == "y"]
    assert sorted(numbers) == sorted(["100", "400", "800", "0.6", "4.0", "14"])
    assert fig["layout"]["yaxis"]["ticktext"] == ["Cd", "<b>Zn ★</b>"]          # Zn is furthest right


def test_tiles_read_plainly():
    q = _q({"clean": 0.1, "slightly contaminated": 0.7, "moderately contaminated": 0.2, "heavily contaminated": 0.0})
    t = overview.class_tile(q)
    assert (t.value, t.tone) == ("Slightly Contaminated", "warn")
    assert t.sub == "Can be used in water: on a water bed that is just as contaminated or worse, with a 70% chance."
    heavy = _q({"clean": 0.0, "slightly contaminated": 0.0, "moderately contaminated": 0.1, "heavily contaminated": 0.9})
    assert overview.class_tile(heavy).sub.startswith("Cannot be used in water") and overview.class_tile(heavy).tone == "bad"
    land = overview.class_tile(q, "land")
    assert (land.label, land.value) == ("Land class", "Industrial")
    assert land.sub == "Can be used on land: for industrial use, with a 90% chance."
    assert overview.class_tile(None).value == "–"
    assert overview.lab_tile(17, True) == overview.Tile("Last lab sample", "17 days ago", "New sample advised",
                                                        "warn")


def test_river_near_the_station_is_coloured_and_clickable():
    stations = [Station(id="eijsden", river="Maas", lat=50.777, lon=5.702, role="modelled"),
                Station(id="kampen", river="IJssel", lat=52.6, lon=5.9, role="downstream")]
    q = _q({"clean": 0.0, "slightly contaminated": 0.1, "moderately contaminated": 0.9, "heavily contaminated": 0.0})
    fig = overview.station_map(stations, {"eijsden": q}, "eijsden")
    stretch = [tr for tr in fig["data"] if tr["mode"] == "lines" and "customdata" in tr]
    assert stretch and stretch[-1]["line"]["color"] == theme.WATER_CLASS_COLOURS["moderately contaminated"]
    assert set(stretch[-1]["customdata"]) == {"eijsden"}
    grey = overview.station_map(stations, {"eijsden": None}, "eijsden")
    assert [tr for tr in grey["data"] if tr["mode"] == "lines" and "customdata" in tr][-1]["line"]["color"] \
        == theme.GREY                                                           # no estimate yet


def test_map_follows_the_section_4_choice():
    q = _q({"clean": 0.1, "slightly contaminated": 0.7, "moderately contaminated": 0.2, "heavily contaminated": 0.0})
    q = QualityAssessment(**{**q.__dict__, "allowed": {"water_bed": 0.95}})
    assert overview.map_colour(q, "water_bed")[0] == theme.VERDICT_COLOURS["likely"]
    assert overview.map_colour(q, "land")[0] == theme.LAND_CLASS_COLOURS["industrial"]
    assert overview.map_legend("water")[1][0] == ("Clean", theme.WATER_CLASS_COLOURS["clean"])


def test_river_stretch_stays_near_the_station():
    pts = overview.river_stretch("Maas", 50.777, 5.702, km=10)
    assert pts and all(overview.distance_km(p, (50.777, 5.702)) <= 10 for p in pts)
    assert overview.river_stretch("Seine", 50.777, 5.702) == []


def test_selected_station_gets_the_thick_outline():
    stations = [Station(id="eijsden", river="Maas", lat=50.8, lon=5.7, role="modelled"),
                Station(id="lobith", river="Rijn", lat=51.9, lon=6.1, role="modelled")]
    fig = overview.station_map(stations, {"eijsden": None, "lobith": None}, "lobith")
    dots = next(tr for tr in fig["data"] if tr["mode"] == "markers+text" and "customdata" in tr)
    assert dots["marker"]["line"]["width"] == [2, 5]


def test_limit_table_lists_every_use_with_ticks():
    from rdt.dashboard import text
    from rdt.quality import QualityAssessor
    a = QualityAssessor()
    q = _q({"clean": 1.0, "slightly contaminated": 0.0, "moderately contaminated": 0.0, "heavily contaminated": 0.0})
    rows, cols, note = text.limit_table(a, q, {"zn": (500.0, 400.0, 600.0)}, ("zn",))
    assert len(rows) == 1 + len(text.WATER_USES) + len(text.LAND_USES)
    by_use = {r["use"]: r for r in rows}
    water_bed = a.measured_limit("zn", "water_matig", 20, 10)
    assert by_use["On the water bed"]["zn"] == f"{water_bed:,.0f} ✓"              # 500 is below it
    assert by_use["Farmland / nature"]["zn"].endswith("✗")
    assert "clay (20%)" in note and [c["id"] for c in cols][-1] == "source"
