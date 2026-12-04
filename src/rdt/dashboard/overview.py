"""Overview card at the top of the dashboard: a map of the stations, headline tiles and a per-metal
"how close to the limit" meter. Everything is for the viewed day (the caller passes data cut at the end
of that day). Figures are plain dicts, like those in charts.py."""

from __future__ import annotations

import math
from dataclasses import dataclass

from rdt.dashboard.text import USE_CASE_LABELS, VERDICT_TEXT, format_concentration, plural, probability_verdict
from rdt.dashboard.theme import (AXIS, FONT, GREY, INK, LAND_CLASS_COLOURS, MUTED, THEME, VERDICT_COLOURS,
                                 WATER_CLASS_COLOURS, ZONE_TINTS)
from rdt.quality import LAND_CLASSES, WATER_CLASSES
from rdt.quality.classify import QualityAssessment
from rdt.twin.network import Station

SHORT_CLASS = dict(zip(WATER_CLASSES, ("clean", "slightly", "moderately", "heavily")))


def display_class_name(cls: str) -> str:
    """Class name as shown in tiles and on the map: 'slightly contaminated' -> 'Slightly Contaminated'."""
    return cls.replace("/", " / ").title()


# --- map ------------------------------------------------------------------------------------------

# Towns shown on the map for orientation only.
TOWNS = {"Amsterdam": (52.37, 4.90), "Rotterdam": (51.92, 4.48), "Nijmegen": (51.84, 5.86),
         "Maastricht": (50.85, 5.69), "Cologne": (50.94, 6.96), "Liège": (50.63, 5.57)}
# Simplified river courses (lat, lon) through a few known places, for display only: approximate, like the
# station coordinates. (Natural Earth's built-in rivers at this scale include the Rhine but not the Maas.)
RIVERS = {
    "Maas": [(50.40, 5.45), (50.64, 5.58), (50.74, 5.69), (50.777, 5.702), (50.85, 5.69), (51.09, 5.79),
             (51.19, 5.98), (51.37, 6.17), (51.70, 5.97), (51.76, 5.74), (51.80, 5.43), (51.74, 5.14),
             (51.717, 4.89), (51.70, 4.60)],
    "Rijn": [(50.70, 7.15), (50.94, 6.96), (51.23, 6.77), (51.43, 6.73), (51.66, 6.62), (51.83, 6.25),
             (51.862, 6.11), (51.87, 6.02)],
    "Waal": [(51.87, 6.02), (51.85, 5.86), (51.88, 5.43), (51.81, 5.25), (51.83, 4.97), (51.81, 4.67),
             (51.90, 4.48), (51.98, 4.12)],
    "Nederrijn / Lek": [(51.87, 6.02), (51.92, 5.98), (51.96, 5.97), (51.98, 5.90), (51.96, 5.66),
                        (51.97, 5.34), (51.95, 4.85), (51.88, 4.64)],
    "IJssel": [(51.96, 5.97), (52.14, 6.20), (52.25, 6.16), (52.53, 6.05), (52.555, 5.912), (52.59, 5.80)],
}
RIVER_LABELS = {"Maas": (51.45, 6.20), "Rijn": (51.55, 6.80), "Waal": (51.92, 5.20), "IJssel": (52.35, 6.27)}
STRETCH_KM = 30             # river coloured this far downstream of a modelled station (along the river)
BRANCH_KM = 1.0             # a river that starts this close to a point of another river branches off there


def distance_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Approximate distance in km between two (lat, lon) points (fine at this scale)."""
    dy = (a[0] - b[0]) * 111.2
    dx = (a[1] - b[1]) * 111.2 * math.cos(math.radians((a[0] + b[0]) / 2))
    return math.hypot(dx, dy)


def _dense_course(course: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """A river course (upstream to downstream) with points filled in about 1 km apart."""
    dense: list[tuple[float, float]] = []
    for start, end in zip(course, course[1:]):
        steps = max(1, int(distance_km(start, end)))
        for i in range(steps):
            fraction = i / steps
            dense.append((start[0] + (end[0] - start[0]) * fraction, start[1] + (end[1] - start[1]) * fraction))
    if course:
        dense.append(course[-1])
    return dense


def river_downstream(river: str, lat: float, lon: float, km: float = STRETCH_KM) -> list[list[tuple[float, float]]]:
    """The river from the point nearest to (lat, lon) to `km` further downstream, measured along the river.
    Where another river branches off (the Rhine into the Waal and Nederrijn, the IJssel from the
    Nederrijn), the stretch continues into every branch. Returns one list of (lat, lon) per piece; empty if
    the river is not drawn or does not pass within `km` of the point."""
    dense = _dense_course(RIVERS.get(river, []))
    if not dense:
        return []
    distances = [distance_km(point, (lat, lon)) for point in dense]
    start = distances.index(min(distances))
    if distances[start] > km:
        return []
    pieces: list[list[tuple[float, float]]] = []
    _walk_downstream(dense, start, km, pieces, visited={river})
    return pieces


def _walk_downstream(dense: list[tuple[float, float]], start: int, km_left: float,
                     pieces: list[list[tuple[float, float]]], visited: set[str]) -> None:
    piece = [dense[start]]
    pieces.append(piece)
    i = start
    while i + 1 < len(dense):
        step = distance_km(dense[i], dense[i + 1])
        if step > km_left:
            break
        km_left -= step
        i += 1
        piece.append(dense[i])
        for other, course in RIVERS.items():
            if other not in visited and distance_km(course[0], dense[i]) <= BRANCH_KM:
                visited.add(other)
                _walk_downstream(_dense_course(course), 0, km_left, pieces, visited)


def map_colour(q: QualityAssessment | None, view: str) -> tuple[str, str]:
    """Colour of a station's river stretch and a short hover text, for a view of the "Colour the map by" dropdown:
    'water' / 'land' (most likely class) or a use-case id (chance it is allowed)."""
    if q is None:
        return GREY, "no estimate yet"
    if view in ("water", "land"):
        probabilities = q.water_class if view == "water" else q.land_class
        colours = WATER_CLASS_COLOURS if view == "water" else LAND_CLASS_COLOURS
        where = "water bed" if view == "water" else "land"
        cls = q.most_likely(view)
        return colours[cls], f"{where}: most likely {display_class_name(cls)} ({probabilities[cls]:.0%} chance)"
    p = q.allowed.get(view)
    if p is None:
        return GREY, "no estimate yet"
    verdict = probability_verdict(p)
    return VERDICT_COLOURS[verdict], f"{USE_CASE_LABELS[view]}: {p:.0%} chance · {VERDICT_TEXT[verdict]}"


def map_legend(view: str) -> tuple[str, list[tuple[str, str]]]:
    """(what the colour means, [(label, colour)]) for the note on the map."""
    if view == "water":
        return "most likely water-bed class", [(display_class_name(c), WATER_CLASS_COLOURS[c]) for c in WATER_CLASSES]
    if view == "land":
        return "most likely land class", [(display_class_name(c), LAND_CLASS_COLOURS[c]) for c in LAND_CLASSES]
    label = USE_CASE_LABELS.get(view, view)
    return (f"can it be used for '{label}'?",
            [("yes (90% chance or more)", VERDICT_COLOURS["likely"]), ("not sure", VERDICT_COLOURS["uncertain"]),
             ("no (10% or less)", VERDICT_COLOURS["unlikely"])])


def station_map(stations: list[Station], latest: dict[str, QualityAssessment | None], selected: str | None,
                view: str = "water") -> dict:
    """Stations on a map of the Netherlands with its rivers (Plotly's built-in Natural Earth map: drawn as
    SVG, no internet and no WebGL needed, and it redraws reliably during fast replay; a street-map version
    stopped updating after many quick steps). Downstream of each modelled station a stretch of its river is
    coloured by `map_colour` for `view` (grey: no estimate yet); the station itself is a white dot, the
    selected one bigger with a thick outline. Stretch and dot carry the station id in `customdata` (click
    to select). Other stations (no twin there yet) are small grey dots."""
    modelled = [s for s in stations if s.id in latest]
    others = [s for s in stations if s.id not in latest]
    data = [{"type": "scattergeo", "lat": [p[0] for p in course], "lon": [p[1] for p in course], "mode": "lines",
             "line": {"color": "#4f8fc9", "width": 3}, "hoverinfo": "skip", "showlegend": False}
            for course in RIVERS.values()]
    data.append({"type": "scattergeo", "lat": [v[0] for v in RIVER_LABELS.values()],
                 "lon": [v[1] for v in RIVER_LABELS.values()], "mode": "text", "text": list(RIVER_LABELS),
                 "textfont": {"size": 12, "color": "#2f6ea8"}, "hoverinfo": "skip", "showlegend": False})
    data.append({"type": "scattergeo", "lat": [v[0] for v in TOWNS.values()], "lon": [v[1] for v in TOWNS.values()],
                 "mode": "markers+text", "marker": {"size": 4, "color": "#7d8b99"}, "text": list(TOWNS),
                 "textposition": "top center", "textfont": {"size": 11, "color": "#7d8b99"}, "hoverinfo": "skip",
                 "showlegend": False})
    if others:
        data.append({"type": "scattergeo", "lat": [s.lat for s in others], "lon": [s.lon for s in others],
                     "mode": "markers+text", "marker": {"size": 10, "color": "#8a9aab",
                                                        "line": {"color": "#ffffff", "width": 1.5}},
                     "text": [s.id.capitalize() for s in others], "textposition": "bottom right",
                     "textfont": {"color": MUTED, "size": 12},
                     "hovertemplate": "%{text}<br>no twin here yet<extra></extra>", "showlegend": False})
    hovers = {}
    for s in modelled:
        colour, text = map_colour(latest[s.id], view)
        hovers[s.id] = f"<b>{s.id.capitalize()}</b> ({s.river})<br>{text}<br><i>click to show this station</i>"
        for points in river_downstream(s.river, s.lat, s.lon):
            # the river itself changes colour here: drawn over the blue course, only a little wider
            data.append({"type": "scattergeo", "lat": [p[0] for p in points], "lon": [p[1] for p in points],
                         "mode": "lines", "line": {"color": colour, "width": 6}, "showlegend": False,
                         "customdata": [s.id] * len(points), "hovertext": [hovers[s.id]] * len(points),
                         "hovertemplate": "%{hovertext}<extra></extra>"})
    if modelled:
        is_selected = [s.id == selected for s in modelled]
        data.append({"type": "scattergeo", "lat": [s.lat for s in modelled], "lon": [s.lon for s in modelled],
                     "mode": "markers+text",
                     "marker": {"size": [20 if chosen else 14 for chosen in is_selected], "color": "#ffffff",
                                "line": {"color": INK, "width": [5 if chosen else 2 for chosen in is_selected]}},
                     "text": [f"<b>{s.id.capitalize()}</b>" for s in modelled], "textposition": "middle right",
                     "textfont": {"size": 14, "color": INK}, "customdata": [s.id for s in modelled],
                     "hovertext": [hovers[s.id] for s in modelled], "hovertemplate": "%{hovertext}<extra></extra>",
                     "showlegend": False})
    # ranges chosen to fill a box about 1.15x wider than high (the map column at usual screen widths)
    geo = {"projection": {"type": "mercator"}, "resolution": 50,
           "lataxis": {"range": [50.45, 53.05]}, "lonaxis": {"range": [3.15, 8.05]},
           "showland": True, "landcolor": "#f1f4ec", "showocean": True, "oceancolor": "#cfe3f5",
           "showlakes": True, "lakecolor": "#cfe3f5", "showrivers": False, "showcountries": True,
           "countrycolor": "#a9b4bf", "countrywidth": 1, "showcoastlines": True, "coastlinecolor": "#9fb6cc",
           "showframe": False, "bgcolor": "#cfe3f5"}
    layout = {**THEME, "paper_bgcolor": "#f1f4ec", "margin": {"l": 0, "r": 0, "t": 0, "b": 0},
              "uirevision": "map", "clickmode": "event", "geo": geo, "dragmode": False}
    return {"data": data, "layout": layout}


# --- headline tiles -------------------------------------------------------------------------------

@dataclass(frozen=True)
class Tile:
    label: str
    value: str
    sub: str = ""
    tone: str = "neutral"          # neutral | good | warn | bad: colour of the tile's top edge


# What each most-likely land class means for using the sediment on land (sentence on the land tile).
LAND_USE_TEXT = {
    "agriculture/nature": "Can be used on land: for any use, even farmland or nature",
    "residential": "Can be used on land: for residential use",
    "industrial": "Can be used on land: for industrial use",
    "moderately contaminated": "Cannot be used on land as it is",
    "heavily contaminated": "Cannot be used on land as it is",
}


# What each most-likely water-bed class means for putting the sediment back in water (Bal art. 4.1272(2):
# at most moderately contaminated, and no worse than the water bed it is put on).
WATER_USE_TEXT = {
    "clean": "Can be used in water: on any water bed",
    "slightly contaminated": "Can be used in water: on a water bed that is just as contaminated or worse",
    "moderately contaminated": "Can be used in water: on a water bed that is just as contaminated or worse",
    "heavily contaminated": "Cannot be used in water as it is",
}


def class_tone(class_index: int) -> str:
    """Tile colour for a class, by its place in the class list (best first): the best class is good, the
    next two are a warning, anything worse is bad."""
    if class_index == 0:
        return "good"
    if class_index <= 2:
        return "warn"
    return "bad"


def class_tile(q: QualityAssessment | None, kind: str = "water") -> Tile:
    """Headline tile with the most likely class. `kind`: "water" (water-bed class) or "land"."""
    if kind == "water":
        label, classes, use_text = "Water-bed class", WATER_CLASSES, WATER_USE_TEXT
        probabilities = q.water_class if q is not None else {}
    else:
        label, classes, use_text = "Land class", LAND_CLASSES, LAND_USE_TEXT
        probabilities = q.land_class if q is not None else {}
    if not probabilities:
        return Tile(label, "–", "No estimate yet")
    cls = q.most_likely(kind)
    sentence = f"{use_text[cls]}, with a {probabilities[cls]:.0%} chance."
    return Tile(label, display_class_name(cls), sentence, class_tone(classes.index(cls)))


def lab_tile(days_since: int | None, advised: bool | None) -> Tile:
    if days_since is None:
        value = "None yet"
    elif days_since == 0:
        value = "Today"
    else:
        value = f"{plural(days_since, 'day')} ago"
    if advised is None:
        return Tile("Last lab sample", value)
    if advised:
        return Tile("Last lab sample", value, "New sample advised", "warn")
    return Tile("Last lab sample", value, "No new sample needed", "good")


# --- limit meter ----------------------------------------------------------------------------------

def meter_position(c: float, limits: list[float]) -> float:
    """Position on the meter: each water-bed class gets one equal-width zone (0-1 clean, 1-2 slightly,
    2-3 moderately, 3-4 heavily contaminated). Inside the clean zone the scale is linear from 0; between two
    limits it is logarithmic; above the last limit a doubling fills the heavily zone (capped at 4)."""
    l1, l2, l3 = limits
    if c <= l1:
        return max(c, 0) / l1
    if c <= l2:
        return 1 + math.log(c / l1) / math.log(l2 / l1)
    if c <= l3:
        return 2 + math.log(c / l2) / math.log(l3 / l2)
    return min(3 + math.log(c / l3) / math.log(2), 4)


def limit_meter(estimates: dict[str, tuple[float, float, float]], limits: dict[str, list[float]],
                unit: str = "mg/kg") -> dict:
    """One row per metal: the twin's median (dot) and 90% range (line) on the viewed day, against the
    water-bed class zones. Every metal has its own limits (written under its row at the zone borders);
    each row is stretched so that its limits line up with the zones. The metal furthest right decides the
    class and is marked with a star. `estimates`: metal -> (median, lower, upper); `limits`: metal -> the
    three class limits as measured concentrations (clean | slightly | moderately | heavily)."""
    metals = [m for m in estimates if m in limits and all(v > 0 for v in limits[m])
              and limits[m] == sorted(limits[m])]
    rows = list(reversed(metals))                         # first metal at the top
    shapes, notes = [], []
    for i, cls in enumerate(WATER_CLASSES):
        shapes.append({"type": "rect", "xref": "x", "yref": "paper", "x0": i, "x1": i + 1, "y0": 0, "y1": 1,
                       "fillcolor": ZONE_TINTS[cls], "line": {"width": 0}, "layer": "below"})
        notes.append({"text": SHORT_CLASS[cls], "x": i + 0.5, "y": 1, "xref": "x", "yref": "paper",
                      "yanchor": "bottom", "showarrow": False, "font": {"size": 12, "color": MUTED}})
    for x in (1, 2, 3):                                   # zone borders
        shapes.append({"type": "line", "xref": "x", "yref": "paper", "x0": x, "x1": x, "y0": 0, "y1": 1,
                       "line": {"color": "#ffffff", "width": 2}, "layer": "below"})
    positions = {m: meter_position(estimates[m][0], limits[m]) for m in rows}
    worst = max(rows, key=lambda m: positions[m]) if rows else None
    data = []
    for m in rows:
        median, lower, upper = estimates[m]
        x_median = positions[m]
        zone = WATER_CLASSES[min(int(x_median), 3)]
        for x, limit in zip((1, 2, 3), limits[m]):        # this metal's own limits, under its row
            notes.append({"text": format_concentration(limit), "x": x, "y": m.upper(), "xref": "x", "yref": "y",
                          "yshift": -13, "showarrow": False, "font": {"size": 10, "color": MUTED}})
        hover = (f"<b>{m.capitalize()}</b>: {median:,.1f} {unit} (90% range {lower:,.1f}–{upper:,.1f})<br>"
                 f"in the '{zone}' zone")
        data.append({"type": "scatter", "x": [meter_position(lower, limits[m]), meter_position(upper, limits[m])],
                     "y": [m.upper()] * 2, "mode": "lines", "line": {"color": INK, "width": 3}, "hoverinfo": "skip",
                     "showlegend": False})
        data.append({"type": "scatter", "x": [x_median], "y": [m.upper()], "mode": "markers+text",
                     "marker": {"size": 16, "color": WATER_CLASS_COLOURS[zone], "line": {"color": INK, "width": 2}},
                     "text": [format_concentration(median)], "textposition": "top center",
                     "textfont": {"size": 11, "color": INK},
                     "hovertext": [hover], "hovertemplate": "%{hovertext}<extra></extra>", "showlegend": False})
    tick_labels = []
    for m in rows:
        if m == worst:
            tick_labels.append(f"<b>{m.capitalize()} ★</b>")
        else:
            tick_labels.append(m.capitalize())
    layout = {**THEME, "plot_bgcolor": "#ffffff", "shapes": shapes, "annotations": notes,
              "margin": {"l": 56, "r": 12, "t": 26, "b": 8},
              "xaxis": {**AXIS, "range": [0, 4], "showgrid": False, "fixedrange": True, "mirror": False,
                        "showticklabels": False, "ticks": "", "zeroline": False},
              "yaxis": {**AXIS, "showgrid": False, "fixedrange": True, "ticks": "", "mirror": False,
                        "range": [-0.6, len(rows) - 0.4], "tickvals": [m.upper() for m in rows],
                        "ticktext": tick_labels, "tickfont": {"family": FONT, "size": 13}},
              "uirevision": "meter"}
    return {"data": data, "layout": layout}
