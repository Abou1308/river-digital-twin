"""Dash app. Reads only from the `StateStore` (never from the twin directly), polling on an interval.

What the dashboard shows (kept here rather than as text on the page):

Main chart, top panel: the twin's estimate of the selected metal in suspended sediment at the selected
station (median, solid line), lab results (points; white = below detection limit), the reference model
(dashed; config `softsensor.reference`, by default `ridge_log`: a ridge regression on the same sensor
inputs plus the last known lab value and its age, see rdt/softsensor/baselines.py) and the water-bed
class limits (dotted; Rbk 2022 tabel 2, converted from standard soil to the sediment's current lutum /
organic matter, so they can be compared with the measured values directly). Lab results become known `softsensor.lab_delay_d` days after sampling.
The shaded band is the 90% range for a lab result: where a sample taken at that moment is expected to
fall 9 times out of 10, given the sensor data and the lab results received so far. On the log scale it
is mean +- 1.645 sd, with variance P (level uncertainty) + Q * days since the last result (drift) +
R (sample-to-sample noise), widened by a per-metal factor calibrated on the training period
(see rdt/softsensor/kalman.py). It widens between lab results and narrows when one arrives.
The error shape beyond the 90% range is heavier-tailed than a normal (Student-t fitted on training,
`MetalEstimate.tail_df`): the band itself is unchanged, but the class probabilities below allow for
big misses as often as they happened in the past.

Main chart, lower panels: the sensor inputs on the same time axis (zooming one zooms all). Each panel
has a selector for the window statistic shown (e.g. 24-h / 7-day / 30-day mean, 30-day max), computed
from the readings as the twin receives them (arrival rules applied) at day resolution and plotted at
the end of the window. Options marked "model input" are the ones the soft sensor uses.

Accuracy table: each lab result, when it arrives, is compared with what the twin predicted for the
sample time and with what the reference model predicted for it (both before the result was known).
Error = |prediction - lab| / lab; "about equal" = less than 1 percentage point apart. This is a running
tally, not a significance test: the statistical tests are in analysis/04_soft_sensor_evaluation.py.

Dredging use cases: probability that a lab sample of the suspended sediment taken now would fall in each
quality class and meet the metal requirements of each use case (Regeling bodemkwaliteit 2022 / Bal),
from joint Monte Carlo draws of the twin's estimate (rdt/quality, docs/DREDGING_THRESHOLDS.md). Only
the metals measured here are assessed, so this is a necessary condition, not a full classification.
"""

from __future__ import annotations

from pathlib import Path

from dash import Dash, Input, Output, dash_table, dcc, html

from rdt.dashboard import views
from rdt.data.cleaning import passes_arrival_rules
from rdt.quality import WATER_BOUNDS, WATER_CLASSES, QualityAssessor
from rdt.state import StateStore
from rdt.twin.network import RiverNetwork

TITLE = "Digital Twin of Heavy-Metal Transport Via Suspended Sediments: In the Rhine & Maas"

# Sensor panels under the metal chart: kind -> (title, feature prefix, {option value: label}).
# Option values are "<stat>_<days>"; they mirror the model's window features (rdt/features/windows.py).
SENSOR_PANELS: dict[str, tuple[str, str, dict[str, str]]] = {
    "discharge": ("Discharge", "q", {"mean_1": "24-h mean", "mean_3": "3-day mean", "mean_7": "7-day mean",
                                     "mean_30": "30-day mean", "max_7": "7-day max", "max_30": "30-day max"}),
    "turbidity": ("Turbidity", "turb", {"mean_1": "24-h mean", "mean_3": "3-day mean", "mean_7": "7-day mean",
                                        "mean_30": "30-day mean", "max_7": "7-day max", "max_30": "30-day max"}),
    "spm_daily": ("Suspended matter", "spm", {"mean_1": "24-h sample", "mean_7": "7-day mean",
                                              "mean_30": "30-day mean", "max_30": "30-day max"}),
}
_DAYS_TO_WINDOW = {1: "24h", 3: "3d", 7: "7d", 30: "30d"}
_TABLE_CELL = {"textAlign": "left", "fontSize": "0.85em", "fontFamily": views.FONT, "padding": "6px 8px"}
_TABLE_HEADER = {"fontWeight": "600", "backgroundColor": "#e8f0f8", "borderBottom": "1px solid #7d93a8"}


def _feature_name(prefix: str, option: str) -> str:
    stat, days = option.split("_")
    return f"{prefix}_{stat}_{_DAYS_TO_WINDOW[int(days)]}"


def _control(label: str, component) -> html.Div:
    return html.Div(className="control", children=[html.Label(label), component])


def create_app(
    store: StateStore,
    network: RiverNetwork,
    metals: tuple[str, ...],
    quality: QualityAssessor | None = None,
    refresh_ms: int = 1000,
    units: dict[str, str] | None = None,
    features: tuple[str, ...] = (),
    reference: str | None = None,
    property_window: int = 5,
) -> Dash:
    """`quality`: the twin's quality assessor; only its (static) regulation table and settings are read here,
    to draw the class limits and label the panel. The assessments themselves come from the store.
    `units`: sensor_id -> unit (panel titles; a station without a sensor gets its selector disabled).
    `features`: the soft sensor's inputs, marked as "model input" in the sensor selectors.
    `reference`: kind of the reference model run alongside the twin (config `softsensor.reference`)."""
    ref_name = views.reference_name(reference)
    modelled = [s.id for s in network.modelled_stations()]
    series = views.EstimateSeries()
    qseries = views.QualitySeries()
    daily = views.DailyStats()
    units = units or {}
    app = Dash(__name__, title=TITLE, assets_folder=str(Path(__file__).parent / "assets"))

    def default_option(kind: str) -> str:
        """The longest-window option that is a model input, else the first option."""
        title, prefix, options = SENSOR_PANELS[kind]
        used = [o for o in options if _feature_name(prefix, o) in features]
        return used[-1] if used else next(iter(options))

    sensor_controls = [
        _control(title, dcc.Dropdown(id=f"view-{kind}", value=default_option(kind), clearable=False,
                                     style={"width": "230px"}))
        for kind, (title, _, _) in SENSOR_PANELS.items()
    ]

    app.layout = html.Div(className="page", children=[
        html.Header(className="header", children=[
            html.H1(TITLE),
            html.Div(id="sim-clock", className="clock"),
        ]),
        html.Section(className="card", children=[
            html.Div(className="controls", children=[
                _control("Station", dcc.Dropdown(
                    id="station", options=[{"label": s.capitalize(), "value": s} for s in modelled],
                    value=modelled[0] if modelled else None, clearable=False, style={"width": "170px"})),
                _control("Metal", dcc.Dropdown(
                    id="metal", options=[{"label": m.upper(), "value": m} for m in metals],
                    value=metals[0], clearable=False, style={"width": "110px"})),
                html.Div(className="divider"),
                *sensor_controls,
            ]),
            dcc.Graph(id="metal-ts", style={"height": "900px"}, config={"displaylogo": False}),
        ]),
        html.Section(className="card", children=[
            html.H3(f"Accuracy so far: twin vs. {ref_name}"),
            html.Div(className="grid-2", children=[
                dash_table.DataTable(
                    id="scoreboard", style_cell=_TABLE_CELL, style_header=_TABLE_HEADER,
                    style_table={"overflowX": "auto"},
                    style_data_conditional=[
                        {"if": {"filter_query": '{verdict} = "twin better"'}, "backgroundColor": "#e6f4ea"},
                        {"if": {"filter_query": f'{{verdict}} = "{ref_name} better"'},
                         "backgroundColor": "#fdecea"}]),
                dcc.Graph(id="running-error", style={"height": "300px"}, config={"displaylogo": False}),
            ]),
        ]),
        html.Section(className="card", children=[
            html.H3("Dredging use cases: quality class and what the sediment may be used for"),
            html.P(id="quality-summary", className="muted"),
            html.Div(className="grid-2", children=[
                html.Div(children=[
                    html.Div("Now: probability per quality class", className="subhead"),
                    dcc.Graph(id="class-bars", style={"height": "290px"}, config={"displaylogo": False}),
                ]),
                html.Div(children=[
                    html.Div(className="controls compact", children=[_control("Over time", dcc.Dropdown(
                        id="quality-view", value="water", clearable=False, style={"width": "380px"},
                        options=[{"label": v, "value": k} for k, v in views.QUALITY_VIEWS.items()]))]),
                    dcc.Graph(id="quality-ts", style={"height": "260px"}, config={"displaylogo": False}),
                ]),
            ]),
            dash_table.DataTable(
                id="use-cases",
                columns=[{"name": c, "id": c} for c in ("use case", "P(allowed)", "verdict", "blocking metal",
                                                       "rule", "note")],
                style_cell={**_TABLE_CELL, "whiteSpace": "normal", "height": "auto"},
                style_header=_TABLE_HEADER, style_table={"overflowX": "auto"},
                style_cell_conditional=[{"if": {"column_id": c}, "minWidth": w} for c, w in
                                        (("use case", "220px"), ("rule", "320px"), ("note", "220px"))],
                style_data_conditional=[
                    {"if": {"filter_query": '{verdict} = "likely"'}, "backgroundColor": "#e6f4ea"},
                    {"if": {"filter_query": '{verdict} = "uncertain"'}, "backgroundColor": "#fff6dc"},
                    {"if": {"filter_query": '{verdict} = "unlikely"'}, "backgroundColor": "#fdecea"}]),
            html.P(className="muted note", children=(
                "Probability that a lab sample of the suspended sediment taken now would meet the metal limits "
                "(Cd, Cu, Ni, Pb, Zn only) of the Dutch Soil Quality Regulation 2022 (Rbk) and Environmental "
                "Activities Decree (Bal). A real batch is also tested for other substances (and, depending on the use, "
                "leaching or toxic pressure), so 'likely' is necessary, not sufficient. Rules per use case "
                "and sources: docs/DREDGING_THRESHOLDS.md.")),
        ]),
        html.Section(className="card", children=[
            html.H3("Alerts"),
            dash_table.DataTable(
                id="alerts",
                columns=[{"name": c, "id": c} for c in ("time", "station", "metal", "kind", "severity", "message")],
                page_size=10, style_cell=_TABLE_CELL, style_header=_TABLE_HEADER,
                style_table={"overflowX": "auto"},
            ),
        ]),
        dcc.Interval(id="tick", interval=refresh_ms),
        dcc.Store(id="live-tick"),
    ])

    # Redrawing a chart while the user drags a zoom box cancels the drag, and with a refresh every second
    # that happened almost every time. The tick therefore passes through this browser-side gate, which
    # holds it back while a mouse button / finger is down on a chart (flag set in assets/interaction.js).
    # After release the zoom is applied, and `uirevision` keeps it across later refreshes.
    app.clientside_callback(
        """function (n) {
            const t = window.rdtPointerDownSince;
            if (t && Date.now() - t < 15000) { return window.dash_clientside.no_update; }
            return n;
        }""",
        Output("live-tick", "data"),
        Input("tick", "n_intervals"),
    )

    @app.callback(
        *[Output(f"view-{kind}", "options") for kind in SENSOR_PANELS],
        *[Output(f"view-{kind}", "disabled") for kind in SENSOR_PANELS],
        Input("station", "value"),
    )
    def sensor_options(station):
        """Options for the selected station: model inputs marked, selector off if the station lacks the sensor."""
        opts, disabled = [], []
        for kind, (_, prefix, options) in SENSOR_PANELS.items():
            opts.append([{"label": f"{label}  · model input" if _feature_name(prefix, o) in features else label,
                          "value": o} for o, label in options.items()])
            disabled.append(bool(units) and f"{station}_{kind}" not in units)
        return *opts, *disabled

    def class_lines(station: str, metal: str) -> list[tuple[str, float]]:
        """Water-bed class limits as measured concentrations for the latest lutum / organic matter."""
        if quality is None or metal not in quality.table.index:
            return []
        qs = store.quality(station)
        lut, om = (qs[-1].lutum_pct, qs[-1].om_pct) if qs else (25.0, 10.0)
        lines = []
        for i, (cls, col) in enumerate(zip(WATER_CLASSES, WATER_BOUNDS)):
            label = f"limit {cls}" + (f"  (at {lut:.0f}% clay, {om:.0f}% organic matter)" if i == 0 else "")
            lines.append((label, quality.measured_limit(metal, col, lut, om)))
        return lines

    @app.callback(
        Output("quality-summary", "children"),
        Output("class-bars", "figure"),
        Output("quality-ts", "figure"),
        Output("use-cases", "data"),
        Input("live-tick", "data"),
        Input("station", "value"),
        Input("quality-view", "value"),
    )
    def refresh_quality(_n, station, view):
        qs = store.quality(station)
        last = qs[-1] if qs else None
        corg_to_om = quality.corg_to_om if quality is not None else float("nan")
        return (views.quality_summary(last, property_window, corg_to_om), views.class_bars(last),
                views.quality_timeline(qseries.get(station, qs), view), views.use_case_rows(last))

    @app.callback(
        Output("sim-clock", "children"),
        Output("metal-ts", "figure"),
        Output("alerts", "data"),
        Output("scoreboard", "data"),
        Output("scoreboard", "columns"),
        Output("running-error", "figure"),
        Input("live-tick", "data"),
        Input("station", "value"),
        Input("metal", "value"),
        *[Input(f"view-{kind}", "value") for kind in SENSOR_PANELS],
    )
    def refresh(_n, station, metal, *sensor_views):
        choices = dict(zip(SENSOR_PANELS, sensor_views))
        now = store.sim_time()
        clock = f"Simulated time  {now:%Y-%m-%d %H:%M} UTC" if now else "Waiting for data..."
        metal_fig = views.metal_timeseries(
            metal, series.get(f"twin/{station}", store.estimates(station), metal),
            store.readings(f"{station}_spm_{metal}"), class_lines(station, metal),
            reference=series.get(f"ref/{station}", store.reference_estimates(station), metal),
            ref_name=ref_name, ref_steps=reference == "persistence",
        )
        comparisons = store.comparisons(station)
        board = views.scoreboard_rows(comparisons, metals, ref_name)
        cols = [{"name": c, "id": c} for c in dict.fromkeys(k for row in board for k in row)]
        panels = []
        for kind, (title, _, options) in SENSOR_PANELS.items():
            sid = f"{station}_{kind}"
            if units and sid not in units:
                continue
            option = choices[kind] if choices[kind] in options else default_option(kind)
            stat, days = option.split("_")
            bins = daily.get(sid, lambda since, sid=sid: store.readings(sid, since=since),
                             keep=lambda v, kind=kind: passes_arrival_rules(kind, v))
            x, y = views.window_series(bins, stat, int(days))
            unit = units.get(sid)
            panels.append((kind, f"{title}, {options[option]}" + (f" ({unit})" if unit else ""), x, y))
        fig = views.with_sensor_panels(metal_fig, panels)
        fig["layout"]["uirevision"] = station          # keep the zoom when switching metal or sensor view
        return (clock, fig, views.alerts_rows(store.alerts()), board, cols,
                views.running_error(comparisons, metal, ref_name))

    return app
