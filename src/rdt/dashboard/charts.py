"""Chart builders: data in, plotly figure out. No Dash and no state, so they are easy to test and reuse in
notebooks.

Every figure is a plain dict ({"data": [...], "layout": {...}}), which Dash accepts as it is. Building
`go.Figure` objects instead validates every data point, which took ~0.1 s per trace with a few years of
history and, with the dashboard redrawing every second in the same process, slowed the replay down.
"""

from __future__ import annotations

from datetime import datetime
from typing import NamedTuple

from rdt.dashboard.caches import EstimateRow
from rdt.dashboard.text import (USE_CASE_LABELS, USE_CASE_SOURCES, VERDICT_TEXT, comparison_table,
                                probability_verdict)
from rdt.dashboard.theme import (AXIS, DAY_MARKER, INK, LAND_CLASS_COLOURS, LIGHT_CLASS_COLOURS, REFERENCE_GREY,
                                 SENSOR_COLOURS, THEME, TWIN_BAND, TWIN_BLUE, VERDICT_COLOURS, WATER_CLASS_COLOURS)
from rdt.messaging.messages import SensorMessage
from rdt.quality import USE_CASES, QualityAssessment

USE_CASE_CAVEATS = {u.id: u.caveat for u in USE_CASES}


# --- main chart: metal estimate with sensor panels below ---------------------------------------------

def metal_timeseries(
    metal: str,
    estimates: list[EstimateRow],
    lab: list[SensorMessage],
    limits: list[tuple[str, float]] | None = None,
    level: float = 0.9,
    reference: list[EstimateRow] | None = None,
    ref_name: str = "reference",
    ref_steps: bool = False,
) -> dict:
    """The twin's median with its `level` range, lab results as points, class limits [(label, value)] as
    dotted lines and (optional) the reference model's median as a dashed line. `ref_steps`: draw the
    reference as a staircase, for a model that only changes when a lab result arrives."""
    data: list[dict] = []
    if estimates:
        times = [row.time for row in estimates]
        medians = [row.median for row in estimates]
        lowers = [row.lower for row in estimates]
        uppers = [row.upper for row in estimates]
        # the range as one closed shape: along the upper edge, then back along the lower edge
        data.append({"type": "scatter", "x": times + times[::-1], "y": uppers + lowers[::-1], "fill": "toself",
                     "line": {"width": 0}, "fillcolor": TWIN_BAND,
                     "name": f"{int(level * 100)}% range for a lab result", "hoverinfo": "skip"})
        data.append({"type": "scatter", "x": times, "y": medians, "mode": "lines", "line": {"color": TWIN_BLUE},
                     "name": "twin estimate"})
    if reference:
        line_shape = "hv" if ref_steps else "linear"
        data.append({"type": "scatter", "x": [row.time for row in reference], "y": [row.median for row in reference],
                     "mode": "lines", "line": {"color": REFERENCE_GREY, "dash": "dash", "shape": line_shape},
                     "name": ref_name})
    if lab:
        # white points: below the detection limit
        point_colours = ["#ffffff" if m.censored else "#111111" for m in lab]
        data.append({"type": "scatter", "x": [m.time_utc for m in lab], "y": [m.value for m in lab],
                     "mode": "markers", "name": "lab",
                     "marker": {"color": point_colours, "line": {"color": "#111111", "width": 1}, "size": 7}})
    shapes, notes = [], []
    for label, value in limits or []:
        shapes.append({"type": "line", "xref": "paper", "x0": 0, "x1": 1, "y0": value, "y1": value,
                       "line": {"color": REFERENCE_GREY, "dash": "dot"}})
        notes.append({"xref": "paper", "x": 0, "y": value, "text": label, "font": {"size": 11, "color": "#555"},
                      "showarrow": False, "xanchor": "left", "yanchor": "bottom"})
    layout = {"yaxis": {"title": {"text": f"{metal.upper()} in SPM (mg/kg dw)"}},
              "margin": {"l": 50, "r": 10, "t": 30, "b": 30}, "legend": {"orientation": "h", "y": 1.1},
              "uirevision": metal, "shapes": shapes, "annotations": notes}
    return {"data": data, "layout": layout}


class SensorPanel(NamedTuple):
    kind: str           # sensor kind, e.g. "discharge" (picks the colour)
    title: str
    x: list[str]
    y: list[float]


def with_sensor_panels(metal_fig: dict, panels: list[SensorPanel], metal_share: float = 0.46) -> dict:
    """Stack sensor panels under the metal chart on one shared time axis, so a flood or turbidity peak
    lines up with the metal estimate above it; zooming one zooms all. Every panel is boxed and titled,
    with a gap between panels. The metal chart takes the top `metal_share` of the height."""
    n_panels = len(panels)
    gap = 0.075
    panel_height = (1 - metal_share - gap * n_panels) / max(n_panels, 1)
    data = list(metal_fig["data"])
    layout = {**metal_fig["layout"], **THEME}
    metal_title = layout["yaxis"]["title"]["text"]
    layout["yaxis"] = {**AXIS, "domain": [1 - metal_share, 1]}
    layout["xaxis"] = {**AXIS, "anchor": "y", "showticklabels": n_panels == 0}
    notes = list(layout.get("annotations", []))
    notes.append(_panel_title(metal_title, 1, TWIN_BLUE))
    for i, panel in enumerate(panels):
        axis_number = i + 2                                  # the metal chart uses axis 1
        top = 1 - metal_share - gap - i * (panel_height + gap)
        colour = SENSOR_COLOURS.get(panel.kind, "#555")
        is_bottom_panel = i == n_panels - 1
        data.append({"type": "scatter", "x": panel.x, "y": panel.y, "mode": "lines",
                     "line": {"color": colour, "width": 1.6}, "name": panel.title,
                     "xaxis": f"x{axis_number}", "yaxis": f"y{axis_number}", "showlegend": False,
                     "hovertemplate": "%{y:.4g}<extra></extra>"})
        layout[f"yaxis{axis_number}"] = {**AXIS, "domain": [top - panel_height, top], "anchor": f"x{axis_number}"}
        layout[f"xaxis{axis_number}"] = {**AXIS, "anchor": f"y{axis_number}", "matches": "x",
                                         "showticklabels": is_bottom_panel}
        notes.append(_panel_title(panel.title, top, colour))
    layout["annotations"] = notes
    layout["legend"] = {"orientation": "h", "y": 1, "yanchor": "bottom", "x": 1, "xanchor": "right",
                        "bgcolor": "rgba(0,0,0,0)"}
    layout["margin"] = {"l": 64, "r": 16, "t": 48, "b": 36}
    layout["hovermode"] = "x"
    return {"data": data, "layout": layout}


def _panel_title(text: str, top: float, colour: str) -> dict:
    """Bold title written just above a panel's top edge."""
    return {"text": f"<b>{text}</b>", "xref": "paper", "yref": "paper", "x": 0, "y": top,
            "xanchor": "left", "yanchor": "bottom", "yshift": 4, "showarrow": False,
            "font": {"size": 13, "color": colour}}


def mark_day(fig: dict, day_end: datetime) -> dict:
    """Vertical line at the end of the viewed day, across all panels of the figure."""
    layout = fig["layout"]
    line = {"type": "line", "xref": "x", "yref": "paper", "x0": day_end.isoformat(), "x1": day_end.isoformat(),
            "y0": 0, "y1": 1, "line": {"color": DAY_MARKER, "width": 1.5}}
    layout["shapes"] = [*layout.get("shapes", []), line]
    return fig


# --- accuracy ---------------------------------------------------------------------------------------------

def running_error(comparisons, metal: str, ref_name: str = "reference") -> dict:
    """Median % error over all lab results received so far, twin vs reference, as results come in."""
    df = comparison_table(comparisons)
    data = []
    results = df[df["metal"] == metal] if not df.empty else df
    if not results.empty:
        times = [f"{t:%Y-%m-%dT%H:%M:%S}" for t in results["time"]]     # UTC, written without the offset
        data.append({"type": "scatter", "x": times, "y": results["twin_error"].expanding().median().tolist(),
                     "mode": "lines", "line": {"color": TWIN_BLUE}, "name": "twin"})
        data.append({"type": "scatter", "x": times, "y": results["reference_error"].expanding().median().tolist(),
                     "mode": "lines", "line": {"color": REFERENCE_GREY, "dash": "dash"}, "name": ref_name})
    layout = {**THEME, "margin": {"l": 60, "r": 16, "t": 30, "b": 36}, "legend": {"orientation": "h", "y": 1.15},
              "uirevision": f"run-{metal}",
              "xaxis": {**AXIS, "automargin": True},
              "yaxis": {**AXIS, "automargin": True, "rangemode": "tozero",
                        "title": {"text": f"{metal.upper()}: median % error so far"}}}
    return {"data": data, "layout": layout}


# --- quality classes and dredging use cases ----------------------------------------------------------------

# The two bars of the class chart: (kind, label, the Rbk table it comes from), bottom bar first.
CLASS_BARS = (("land", "On land", "Rbk table 1 (land)"), ("water", "In water", "Rbk table 2 (water bed)"))


def class_bars(q: QualityAssessment | None) -> dict:
    """Class probabilities on one day as two 100% bars: one for putting the sediment back in water (Rbk
    tabel 2), one for using it on land (tabel 1). Both use the same colour order, green (cleanest class) to
    red (most contaminated); the class names are written inside the segments, so there is no legend."""
    data = []
    if q is not None:
        for kind, label, table in CLASS_BARS:
            if kind == "water":
                probabilities, colours = q.water_class, WATER_CLASS_COLOURS
            else:
                probabilities, colours = q.land_class, LAND_CLASS_COLOURS
            for cls, p in probabilities.items():
                text_colour = INK if colours[cls] in LIGHT_CLASS_COLOURS else "#ffffff"
                data.append({
                    "type": "bar", "y": [label], "x": [p * 100], "orientation": "h",
                    "marker": {"color": colours[cls], "line": {"color": "#ffffff", "width": 1}},
                    "text": [_segment_text(cls, p)], "textposition": "inside", "insidetextanchor": "middle",
                    "textangle": 0, "textfont": {"color": text_colour},
                    "hovertemplate": f"<b>{label}</b> ({table})<br>{cls}: %{{x:.0f}}% chance<extra></extra>"})
    layout = {**THEME, "barmode": "stack", "showlegend": False, "margin": {"l": 80, "r": 16, "t": 6, "b": 36},
              "uirevision": "bars", "bargap": 0.3,
              "xaxis": {**AXIS, "automargin": True, "range": [0, 100], "title": {"text": "chance (%)"}},
              "yaxis": {**AXIS, "automargin": True, "ticks": ""}}
    return {"data": data, "layout": layout}


def _segment_text(cls: str, p: float) -> str:
    """Text inside a class segment: name and chance if wide, the chance only if narrow, nothing if tiny."""
    if p >= 0.25:
        return f"{cls} {p:.0%}"
    if p >= 0.06:
        return f"{p:.0%}"
    return ""


def quality_timeline(columns: dict[str, list], view: str, day_end: datetime | None = None) -> dict:
    """For view 'water' / 'land': class probabilities as stacked areas over time (best class at the
    bottom). For a use-case id: the probability that the use is allowed, as a line."""
    times = columns.get("t", [])
    data: list[dict] = []
    if view in ("water", "land"):
        colours = WATER_CLASS_COLOURS if view == "water" else LAND_CLASS_COLOURS
        for cls, colour in colours.items():
            percent = [p * 100 for p in columns.get(f"{view}:{cls}", [])]
            data.append({"type": "scatter", "x": times, "y": percent, "mode": "lines", "stackgroup": "p",
                         "name": cls, "line": {"width": 0.5, "color": colour}, "fillcolor": colour,
                         "hovertemplate": f"{cls}: %{{y:.0f}}%<extra></extra>"})
        y_title = "probability of class (%)"
    else:
        percent = [p * 100 for p in columns.get(view, [])]
        data.append({"type": "scatter", "x": times, "y": percent, "mode": "lines",
                     "line": {"color": TWIN_BLUE}, "fill": "tozeroy", "fillcolor": "rgba(92,143,191,0.2)",
                     "name": "P(allowed)", "hovertemplate": "%{y:.0f}%<extra></extra>"})
        y_title = "probability allowed (%)"
    layout = {**THEME, "xaxis": dict(AXIS), "yaxis": {**AXIS, "range": [0, 100], "title": {"text": y_title}},
              "margin": {"l": 60, "r": 16, "t": 30, "b": 36}, "hovermode": "x unified",
              "legend": {"orientation": "h", "y": 1.02, "yanchor": "bottom", "font": {"size": 11}},
              "uirevision": view}
    fig = {"data": data, "layout": layout}
    if day_end is not None:
        fig = mark_day(fig, day_end)
    return fig


def use_case_bars(q: QualityAssessment | None, uses: dict[str, str]) -> dict:
    """Per dredging use case: probability that a sample taken now meets the metal requirements, coloured by
    verdict (likely >= 90%, unlikely <= 10%). Hover: the metal most likely to block it and the legal rule.
    `uses`: {use case id: name on the chart}, top to bottom."""
    data = []
    if q is not None:
        names, percents, colours, texts, hovers = [], [], [], [], []
        for use_id, name in reversed(list(uses.items())):   # plotly draws the first bar at the bottom
            p = q.allowed[use_id]
            verdict = probability_verdict(p)
            names.append(name)
            percents.append(p * 100)
            colours.append(VERDICT_COLOURS[verdict])
            texts.append(_use_case_text(p, verdict, q.limiting.get(use_id)))
            hovers.append(_use_case_hover(use_id, p, q.limiting.get(use_id)))
        data.append({"type": "bar", "y": names, "x": percents, "orientation": "h", "marker": {"color": colours},
                     "text": texts, "textposition": "outside", "cliponaxis": False, "customdata": hovers,
                     "hovertemplate": "%{customdata}<extra></extra>"})
    layout = {**THEME, "margin": {"l": 8, "r": 190, "t": 10, "b": 36}, "uirevision": "use-cases",
              "showlegend": False, "bargap": 0.35,
              "xaxis": {**AXIS, "automargin": True, "range": [0, 100],
                        "title": {"text": "chance within the limits (%)"}},
              "yaxis": {**AXIS, "ticks": "", "automargin": True}}
    return {"data": data, "layout": layout}


def _use_case_text(p: float, verdict: str, limiting: tuple[str, float] | None) -> str:
    """Text next to a use-case bar, e.g. '45% · not sure · too much Zn'."""
    text = f"{p:.0%} · {VERDICT_TEXT[verdict]}"
    if limiting is not None and p < 0.9:
        text += f" · too much {limiting[0].capitalize()}"
    return text


def _use_case_hover(use_id: str, p: float, limiting: tuple[str, float] | None) -> str:
    if limiting is None:
        blocker = "no metal fails"
    else:
        metal, fail_share = limiting
        blocker = f"{metal.upper()} fails in {fail_share:.0%}"
    hover = (f"<b>{USE_CASE_LABELS[use_id]}</b><br>{p:.0%} chance the metals are within the limits<br>"
             f"{blocker}<br>{USE_CASE_SOURCES[use_id]}")
    if USE_CASE_CAVEATS[use_id]:
        hover += f"<br><i>{USE_CASE_CAVEATS[use_id]}</i>"
    return hover
