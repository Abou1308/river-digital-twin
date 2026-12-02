"""Dash app. Reads only from the `StateStore` (never from the twin directly), polling on an interval.

What the dashboard shows (kept here rather than as text on the page):

Overview card (top, rdt/dashboard/overview.py): a map of the stations and rivers (simplified courses, display
only); around each modelled station a stretch of river is coloured by what the section-4 dropdown shows
(most likely water-bed or land class, or the chance a use is allowed) on the viewed day; clicking a station
selects it. Next to it three tiles for the selected station: most likely water-bed class, most likely land
class (in words: what it can be used for) and the age of the newest lab sample with the sampling advice.
Below the tiles, per metal, the twin's median and 90% range against the water-bed class zones: each metal's
own limits are written at the zone borders, and each row is stretched so that they line up (one
equal-width zone per class, log scale between the limits; see `overview.meter_position`). The metal
furthest right decides the class (★). Under the dredging use-case charts, "Check the numbers" lists the
limit of every metal for every use (`views.limit_table`).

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

Day viewer (top bar): the replay is computed in the background (as fast as possible) and the dashboard
shows one day at a time: play / pause, step a day or a week, or drag the slider to any day computed so
far. Every panel shows what the twin knew at the end of that day: estimates up to then, lab results only
once they had arrived (`softsensor.lab_delay_d` after sampling), alerts once raised. The orange line marks
the viewed day. The alert light counts warnings raised in the 30 days before; the full log opens on click.

Accuracy table: each lab result, when it arrives, is compared with what the twin predicted for the
sample time and with what the reference model predicted for it (both before the result was known).
Error = |prediction - lab| / lab; "about equal" = less than 1 percentage point apart. This is a running
tally, not a significance test: the statistical tests are in analysis/04_soft_sensor_evaluation.py.

Dredging use cases: probability that a lab sample of the suspended sediment taken on the viewed day would fall in each
quality class and meet the metal requirements of each use case (Regeling bodemkwaliteit 2022 / Bal),
from joint Monte Carlo draws of the twin's estimate (rdt/quality, docs/DREDGING_THRESHOLDS.md). Only
the metals measured here are assessed, so this is a necessary condition, not a full classification.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update

from rdt.dashboard import overview, views
from rdt.data.cleaning import passes_arrival_rules
from rdt.quality import WATER_BOUNDS, WATER_CLASSES, QualityAssessor
from rdt.sampling import UncertaintyPolicy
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
# Day viewer: step buttons (id -> (days, label)) and play speeds (days per refresh -> label).
STEP_BUTTONS = {"back-7": (-7, "« week"), "back-1": (-1, "‹ day"), "fwd-1": (1, "day ›"), "fwd-7": (7, "week »")}
PLAY_SPEEDS = {1: "1 day / sec", 7: "1 week / sec", 30: "1 month / sec"}
# Headline tiles in the overview card: slot -> label.
TILES = {"class": "Water-bed class", "land": "Land class", "lab": "Last lab sample"}
_TABLE_CELL = {"textAlign": "left", "fontSize": "0.85em", "fontFamily": views.FONT, "padding": "6px 8px"}
_TABLE_HEADER = {"fontWeight": "600", "backgroundColor": "#e8f0f8", "borderBottom": "1px solid #7d93a8"}


def _feature_name(prefix: str, option: str) -> str:
    stat, days = option.split("_")
    return f"{prefix}_{stat}_{_DAYS_TO_WINDOW[int(days)]}"


def _control(label: str, component) -> html.Div:
    return html.Div(className="control", children=[html.Label(label), component])


def _tile(slot: str, label: str) -> html.Div:
    children = [html.Div(label, className="tile-label"), html.Div(id=f"tile-{slot}-value", className="tile-value"),
                html.Div(id=f"tile-{slot}-sub", className="tile-sub")]
    return html.Div(id=f"tile-{slot}", className="tile neutral", children=children)


def _heading(icon: str, text: str, **kw) -> html.H3:
    return html.H3(children=[html.Span(icon, className="icon"), html.Span(text, **kw)])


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
    sampling: UncertaintyPolicy | None = None,
    replay_start: datetime | None = None,
    replay_finished: Callable[[], bool] | None = None,
) -> Dash:
    """`quality`: the twin's quality assessor; only its (static) regulation table and settings are read here,
    to draw the class limits and label the panel. The assessments themselves come from the store.
    `units`: sensor_id -> unit (panel titles; a station without a sensor gets its selector disabled).
    `features`: the soft sensor's inputs, marked as "model input" in the sensor selectors.
    `reference`: kind of the reference model run alongside the twin (config `softsensor.reference`).
    `sampling`: policy behind the "take a lab sample now?" advice (config `sampling`); None hides it.
    `replay_start`: first day of the day viewer (config `periods.replay_start`); None shows everything
    received so far. `replay_finished`: tells the viewer the replay is complete (so the last day is too)."""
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
        html.Header(className="viewer", children=[
            html.Div(className="viewer-row", children=[
                html.Button(STEP_BUTTONS["back-7"][1], id="back-7", className="step", title="Back 7 days"),
                html.Button(STEP_BUTTONS["back-1"][1], id="back-1", className="step", title="Back 1 day"),
                html.Button("▶ Play", id="play", className="play"),
                html.Button(STEP_BUTTONS["fwd-1"][1], id="fwd-1", className="step", title="Forward 1 day"),
                html.Button(STEP_BUTTONS["fwd-7"][1], id="fwd-7", className="step", title="Forward 7 days"),
                dcc.Dropdown(id="speed", value=1, clearable=False, searchable=False, style={"width": "190px"},
                             options=[{"label": v, "value": k} for k, v in PLAY_SPEEDS.items()]),
                html.Div(id="view-date", className="view-date"),
                html.Div(id="view-status", className="view-status"),
                html.Details(className="alert-box", children=[
                    html.Summary(id="alert-light", className="light green", children="No alerts"),
                    html.Div(className="alert-log", children=[
                        html.Div("All alerts up to this day, newest first. Red = warning, grey = for information.",
                                 className="alert-help"),
                        html.Div(id="alert-log")]),
                ]),
            ]),
            dcc.Slider(id="day-slider", min=0, max=0, step=1, value=0, marks=None, updatemode="mouseup",
                       allow_direct_input=False),
        ]),
        html.Section(className="card", children=[
            _heading("◉", "", id="overview-heading"),
            html.Div(className="overview", children=[
                html.Div(className="map-box", children=[
                    dcc.Graph(id="station-map", style={"height": "100%"},
                              config={"displaylogo": False, "scrollZoom": True,
                                      "modeBarButtonsToRemove": ["select2d", "lasso2d"]}),
                    html.Div(id="map-note", className="map-note"),
                ]),
                html.Div(children=[
                    html.Div(className="tiles", children=[_tile(k, v) for k, v in TILES.items()]),
                    dcc.Graph(id="limit-meter", style={"height": "310px"}, config={"displaylogo": False}),
                    html.Div("The metal furthest to the right (★) decides the water-bed class.", className="key"),
                ]),
            ]),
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
            _heading("⛏", "Dredged sediment", id="quality-heading"),
            html.Div(id="sampling-advice", className="advice hidden", children=[
                html.Div(id="sampling-headline", className="advice-head"),
                html.Div(id="sampling-reason", className="advice-body"),
            ]),
            html.Div("1. Which quality class would the sediment get?", className="subhead"),
            html.Div(id="class-summary", className="summary"),
            dcc.Graph(id="class-bars", style={"height": "170px"}, config={"displaylogo": False}),
            html.Div(className="grid-2 even", children=[
                html.Div(children=[
                    html.Div("2. Can it be used in water?", className="subhead", title=views.USE_CASE_NOTE),
                    dcc.Graph(id="use-water", style={"height": "230px"}, config={"displaylogo": False}),
                ]),
                html.Div(children=[
                    html.Div("3. Can it be used on land?", className="subhead", title=views.USE_CASE_NOTE),
                    dcc.Graph(id="use-land", style={"height": "270px"}, config={"displaylogo": False}),
                ]),
            ]),
            html.Details(className="check", children=[
                html.Summary("Check the numbers: the limit of each metal for each use"),
                html.Div(id="limits-note", className="key"),
                dash_table.DataTable(id="limits-table", style_cell=_TABLE_CELL, style_header=_TABLE_HEADER,
                                     style_table={"overflowX": "auto"},
                                     style_data_conditional=[{"if": {"row_index": 0},
                                                              "backgroundColor": "#eef4fa", "fontWeight": "600"}]),
            ]),
            html.Div(className="controls compact", children=[_control(
                "4. How this changed up to this day (this choice also colours the map at the top)", dcc.Dropdown(
                    id="quality-view", value="water", clearable=False, style={"width": "380px"},
                    options=[{"label": v, "value": k} for k, v in views.QUALITY_VIEWS.items()]))]),
            dcc.Graph(id="quality-ts", style={"height": "260px"}, config={"displaylogo": False}),
        ]),
        html.Section(className="card", children=[
            _heading("◎", f"Accuracy up to this day: twin vs. {ref_name}"),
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
        dcc.Interval(id="tick", interval=refresh_ms),
        dcc.Store(id="live-tick"),
        dcc.Store(id="playing", data=False),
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

    def last_day() -> tuple[int, bool]:
        """(last viewable replay day, replay finished). While the replay is still being computed, the day in
        progress is not viewable yet, so a day never changes once it can be viewed."""
        sim = store.sim_time()
        done = bool(replay_finished and replay_finished())
        if sim is None or replay_start is None:
            return 0, done
        days = (sim.date() - replay_start.date()).days
        return max(0, days if done else days - 1), done

    def cutoff(day) -> datetime:
        """End of the viewed day: panels show what was known before this moment."""
        if replay_start is None:                         # no viewer: everything received so far
            sim = store.sim_time()
            return sim + timedelta(seconds=1) if sim else datetime.max
        return views.day_cutoff(replay_start, int(day or 0))

    def year_marks(last: int) -> dict[int, str]:
        if replay_start is None:
            return {}
        marks, d0 = {}, replay_start.date()
        for year in range(d0.year + 1, d0.year + last // 365 + 2):
            i = (datetime(year, 1, 1).date() - d0).days
            if 0 <= i <= last:
                marks[i] = str(year)
        return {0: f"{d0:%b %Y}", **marks}

    @app.callback(
        Output("day-slider", "value"),
        Output("day-slider", "max"),
        Output("day-slider", "marks"),
        Output("playing", "data"),
        Output("play", "children"),
        Output("view-date", "children"),
        Output("view-status", "children"),
        Input("live-tick", "data"),
        Input("play", "n_clicks"),
        *[Input(b, "n_clicks") for b in STEP_BUTTONS],
        Input("day-slider", "value"),
        State("day-slider", "max"),
        State("playing", "data"),
        State("speed", "value"),
    )
    def navigate(_tick, _play, *rest):
        """Moves the viewed day: play (one step per refresh), the step buttons, or the slider.
        Any manual move pauses playback."""
        *_, day, old_max, playing, speed = rest
        trig = ctx.triggered_id
        last, done = last_day()
        old = int(day or 0)
        day = min(old, last)
        if trig == "play":
            playing = not playing
            if playing and day >= last and done:          # at the end: play again from the start
                day = 0
        elif trig in STEP_BUTTONS:
            day, playing = min(max(day + STEP_BUTTONS[trig][0], 0), last), False
        elif trig == "day-slider":
            playing = False
        elif playing:                                    # refresh tick
            day = min(day + int(speed or 1), last)
            if day >= last and done:
                playing = False
        if replay_start is None:
            viewed, status = "", ""
        else:
            viewed = f"{replay_start.date() + timedelta(days=day):%a %d %b %Y}"
            status = (f"day {day + 1} of {last + 1}" if done else
                      f"computing the replay: ready up to {replay_start.date() + timedelta(days=last):%d %b %Y}")
        return (day if day != old or trig != "live-tick" else no_update,
                last if last != old_max else no_update,
                year_marks(last) if last != old_max else no_update,
                playing, "❚❚ Pause" if playing else "▶ Play", viewed, status)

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

    def quality_until(station: str, cut: datetime) -> list:
        qs = store.quality(station)
        return qs[:bisect_left(qs, cut, key=lambda q: q.time_utc)]

    def class_lines(station: str, metal: str, cut: datetime) -> list[tuple[str, float]]:
        """Water-bed class limits as measured concentrations for the latest lutum / organic matter."""
        if quality is None or metal not in quality.table.index:
            return []
        qs = quality_until(station, cut)
        lut, om = (qs[-1].lutum_pct, qs[-1].om_pct) if qs else (25.0, 10.0)
        lines = []
        for i, (cls, col) in enumerate(zip(WATER_CLASSES, WATER_BOUNDS)):
            label = f"limit {cls}" + (f"  (at {lut:.0f}% clay, {om:.0f}% organic matter)" if i == 0 else "")
            lines.append((label, quality.measured_limit(metal, col, lut, om)))
        return lines

    @app.callback(
        Output("quality-heading", "children"),
        Output("quality-heading", "title"),
        Output("class-summary", "children"),
        Output("class-bars", "figure"),
        Output("quality-ts", "figure"),
        Output("use-water", "figure"),
        Output("use-land", "figure"),
        Output("sampling-headline", "children"),
        Output("sampling-reason", "children"),
        Output("sampling-advice", "className"),
        Output("sampling-advice", "title"),
        Output("limits-table", "data"),
        Output("limits-table", "columns"),
        Output("limits-note", "children"),
        Input("day-slider", "value"),
        Input("day-slider", "max"),
        Input("station", "value"),
        Input("quality-view", "value"),
    )
    def refresh_quality(day, _max, station, view):
        cut = cutoff(day)
        qs = quality_until(station, cut)
        last = qs[-1] if qs else None
        corg_to_om = quality.corg_to_om if quality is not None else float("nan")
        known = [c for c in store.comparisons(station) if c.arrival_utc < cut]
        last_sample = max((c.time_utc for c in known), default=None)
        now = cut if replay_start is not None else store.sim_time()
        advice = views.sampling_advice(sampling, last, now, last_sample)
        when = f" on {replay_start.date() + timedelta(days=int(day or 0)):%d %b %Y}" if replay_start else ""
        timeline = views.series_until(qseries.get(station, store.quality(station)), cut)
        return (f"Dredged sediment at {(station or '').capitalize()}{when}",
                views.quality_summary(last, property_window, corg_to_om), views.class_summary(last),
                views.class_bars(last), views.quality_timeline(timeline, view, cut if replay_start else None),
                views.use_case_bars(last, views.WATER_USES), views.use_case_bars(last, views.LAND_USES), *advice,
                *views.limit_table(quality, last, latest_estimates(station, cut), metals))

    def latest_estimates(station: str, cut: datetime) -> dict[str, tuple[float, float, float]]:
        """The twin's last (median, lower, upper) per metal up to the viewed day."""
        out = {}
        for m in metals:
            rows = views.rows_until(series.get(f"twin/{station}", store.estimates(station), m), cut)
            if rows:
                out[m] = tuple(rows[-1][1:4])
        return out

    @app.callback(
        Output("station", "value"),
        Input("station-map", "clickData"),
        prevent_initial_call=True,
    )
    def pick_station(click):
        """Clicking a station dot on the map selects that station everywhere."""
        pts = (click or {}).get("points") or [{}]
        sid = pts[0].get("customdata")
        return sid if sid in modelled else no_update

    @app.callback(
        Output("overview-heading", "children"),
        Output("station-map", "figure"),
        *[Output(f"tile-{k}", "className") for k in TILES],
        *[Output(f"tile-{k}-value", "children") for k in TILES],
        *[Output(f"tile-{k}-sub", "children") for k in TILES],
        Output("limit-meter", "figure"),
        Output("map-note", "children"),
        Input("day-slider", "value"),
        Input("day-slider", "max"),
        Input("station", "value"),
        Input("quality-view", "value"),
    )
    def refresh_overview(day, _max, station, view):
        cut = cutoff(day)
        latest = {s: (qs[-1] if (qs := quality_until(s, cut)) else None) for s in modelled}
        q = latest.get(station)
        tiles = {"class": overview.class_tile(q), "land": overview.land_tile(q)}
        known = [c for c in store.comparisons(station) if c.arrival_utc < cut]
        last_sample = max((c.time_utc for c in known), default=None)
        now = cut if replay_start is not None else store.sim_time()
        advised = (sampling.recommend(now, q, last_sample).sample
                   if sampling is not None and now is not None else None)
        days_since = (now - last_sample).days if last_sample is not None and now is not None else None
        tiles["lab"] = overview.lab_tile(days_since, advised)
        lut, om = (q.lutum_pct, q.om_pct) if q is not None else (25.0, 10.0)
        estimates = latest_estimates(station, cut)
        limits = {m: [quality.measured_limit(m, col, lut, om) for col in WATER_BOUNDS] for m in estimates
                  if quality is not None and m in quality.table.index}
        _, legend = overview.map_legend(view)
        note = [html.Div(className="legend", children=[
                    html.Span(className="swatch", children=[html.I(style={"background": c}), label])
                    for label, c in legend])]
        when = f" on {replay_start.date() + timedelta(days=int(day or 0)):%d %b %Y}" if replay_start else ""
        heading = f"{(station or '').capitalize()}{when} at a glance"
        return (heading, overview.station_map(list(network.stations.values()), latest, station, view),
                *[f"tile {tiles[k].tone}" for k in TILES], *[tiles[k].value for k in TILES],
                *[tiles[k].sub for k in TILES], overview.limit_meter(estimates, limits), note)

    @app.callback(
        Output("metal-ts", "figure"),
        Output("alert-light", "children"),
        Output("alert-light", "className"),
        Output("alert-log", "children"),
        Output("scoreboard", "data"),
        Output("scoreboard", "columns"),
        Output("running-error", "figure"),
        Input("day-slider", "value"),
        Input("day-slider", "max"),
        Input("station", "value"),
        Input("metal", "value"),
        *[Input(f"view-{kind}", "value") for kind in SENSOR_PANELS],
    )
    def refresh(day, _max, station, metal, *sensor_views):
        choices = dict(zip(SENSOR_PANELS, sensor_views))
        cut = cutoff(day)
        lab = [m for m in store.readings(f"{station}_spm_{metal}") if m.arrival_utc < cut]
        metal_fig = views.metal_timeseries(
            metal, views.rows_until(series.get(f"twin/{station}", store.estimates(station), metal), cut),
            lab, class_lines(station, metal, cut),
            reference=views.rows_until(series.get(f"ref/{station}", store.reference_estimates(station), metal),
                                       cut),
            ref_name=ref_name, ref_steps=reference == "persistence",
        )
        comparisons = [c for c in store.comparisons(station) if c.arrival_utc < cut]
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
            bins = {d: b for d, b in bins.items() if d < cut.date()}
            x, y = views.window_series(bins, stat, int(days))
            unit = units.get(sid)
            panels.append((kind, f"{title}, {options[option]}" + (f" ({unit})" if unit else ""), x, y))
        fig = views.with_sensor_panels(metal_fig, panels)
        if replay_start is not None:
            fig = views.mark_day(fig, cut)
        fig["layout"]["uirevision"] = station          # keep the zoom when switching metal or sensor view
        alerts = views.alerts_until(store.alerts(limit=10_000), cut)
        light, light_css = views.alert_light(alerts, cut)
        log = [html.Div(className=f"alert-item {a.severity}", children=[
                   html.Span(f"{a.raised_utc:%d %b %Y}", className="alert-time"),
                   html.Span(a.station.capitalize(), className="alert-station"),
                   html.Span(a.message)]) for a in alerts] or [html.Div("Nothing flagged up to this day.")]
        return (fig, light, light_css, log, board, cols, views.running_error(comparisons, metal, ref_name))

    return app
