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
limit of every metal for every use (`text.limit_table`).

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
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import NamedTuple

from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update

from rdt.dashboard import charts, overview, text
from rdt.dashboard.caches import (DailyStats, EstimateRow, EstimateSeries, QualitySeries, day_cutoff, rows_until,
                                  series_until, window_series)
from rdt.dashboard.theme import FONT
from rdt.data.cleaning import passes_arrival_rules
from rdt.quality import WATER_BOUNDS, WATER_CLASSES, QualityAssessment, QualityAssessor
from rdt.quality.classify import STANDARD_LUTUM_PCT, STANDARD_OM_PCT
from rdt.sampling import UncertaintyPolicy
from rdt.state import LabComparison, StateStore
from rdt.twin.network import RiverNetwork

TITLE = "Digital Twin of Heavy-Metal Transport Via Suspended Sediments: In the Rhine & Maas"
GRAPH_CONFIG = {"displaylogo": False}


# --- sensor panels under the metal chart ------------------------------------------------------------

class SensorPanelOptions(NamedTuple):
    title: str
    feature_prefix: str             # prefix of the model's window features for this sensor (rdt/features)
    options: dict[str, str]         # option value "<stat>_<days>" -> label in the selector


SENSOR_PANELS: dict[str, SensorPanelOptions] = {
    "discharge": SensorPanelOptions("Discharge", "q", {
        "mean_1": "24-h mean", "mean_3": "3-day mean", "mean_7": "7-day mean", "mean_30": "30-day mean",
        "max_7": "7-day max", "max_30": "30-day max"}),
    "turbidity": SensorPanelOptions("Turbidity", "turb", {
        "mean_1": "24-h mean", "mean_3": "3-day mean", "mean_7": "7-day mean", "mean_30": "30-day mean",
        "max_7": "7-day max", "max_30": "30-day max"}),
    "spm_daily": SensorPanelOptions("Suspended matter", "spm", {
        "mean_1": "24-h sample", "mean_7": "7-day mean", "mean_30": "30-day mean", "max_30": "30-day max"}),
}
WINDOW_NAMES = {1: "24h", 3: "3d", 7: "7d", 30: "30d"}     # days -> window name in the feature names


def parse_sensor_option(option: str) -> tuple[str, int]:
    """'mean_7' -> ('mean', 7)."""
    stat, days = option.split("_")
    return stat, int(days)


def feature_name(prefix: str, option: str) -> str:
    """The model feature an option corresponds to: ('q', 'mean_7') -> 'q_mean_7d'."""
    stat, days = parse_sensor_option(option)
    return f"{prefix}_{stat}_{WINDOW_NAMES[days]}"


# --- day viewer controls -----------------------------------------------------------------------------

class StepButton(NamedTuple):
    days: int
    label: str
    tooltip: str


STEP_BUTTONS = {
    "back-7": StepButton(-7, "« week", "Back 7 days"),
    "back-1": StepButton(-1, "‹ day", "Back 1 day"),
    "fwd-1": StepButton(1, "day ›", "Forward 1 day"),
    "fwd-7": StepButton(7, "week »", "Forward 7 days"),
}
PLAY_SPEEDS = {1: "1 day / sec", 7: "1 week / sec", 30: "1 month / sec"}     # days per refresh -> label

# Headline tiles in the overview card: slot -> label.
TILES = {"class": "Water-bed class", "land": "Land class", "lab": "Last lab sample"}

TABLE_CELL = {"textAlign": "left", "fontSize": "0.85em", "fontFamily": FONT, "padding": "6px 8px"}
TABLE_HEADER = {"fontWeight": "600", "backgroundColor": "#e8f0f8", "borderBottom": "1px solid #7d93a8"}


# --- layout ------------------------------------------------------------------------------------------

def _control(label: str, component) -> html.Div:
    return html.Div(className="control", children=[html.Label(label), component])


def _tile(slot: str, label: str) -> html.Div:
    return html.Div(id=f"tile-{slot}", className="tile neutral", children=[
        html.Div(label, className="tile-label"),
        html.Div(id=f"tile-{slot}-value", className="tile-value"),
        html.Div(id=f"tile-{slot}-sub", className="tile-sub"),
    ])


def _heading(icon: str, heading_text: str, **kwargs) -> html.H3:
    return html.H3(children=[html.Span(icon, className="icon"), html.Span(heading_text, **kwargs)])


def _step_button(button_id: str) -> html.Button:
    button = STEP_BUTTONS[button_id]
    return html.Button(button.label, id=button_id, className="step", title=button.tooltip)


def _viewer_bar() -> html.Header:
    """Top bar: step / play buttons, speed, the viewed date, the alert light and the day slider."""
    return html.Header(className="viewer", children=[
        html.Div(className="viewer-row", children=[
            _step_button("back-7"),
            _step_button("back-1"),
            html.Button("▶ Play", id="play", className="play"),
            _step_button("fwd-1"),
            _step_button("fwd-7"),
            dcc.Dropdown(id="speed", value=1, clearable=False, searchable=False, style={"width": "190px"},
                         options=[{"label": label, "value": days} for days, label in PLAY_SPEEDS.items()]),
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
    ])


def _overview_card() -> html.Section:
    """Map, headline tiles and the per-metal limit meter."""
    return html.Section(className="card", children=[
        _heading("◉", "", id="overview-heading"),
        html.Div(className="overview", children=[
            html.Div(className="map-box", children=[
                dcc.Graph(id="station-map", style={"height": "100%"},
                          config={**GRAPH_CONFIG, "scrollZoom": True,
                                  "modeBarButtonsToRemove": ["select2d", "lasso2d"]}),
                html.Div(id="map-note", className="map-note"),
            ]),
            html.Div(children=[
                html.Div(className="tiles", children=[_tile(slot, label) for slot, label in TILES.items()]),
                dcc.Graph(id="limit-meter", style={"height": "310px"}, config=GRAPH_CONFIG),
                html.Div("The metal furthest to the right (★) decides the water-bed class.", className="key"),
            ]),
        ]),
    ])


def _metal_card(stations: list[str], metals: tuple[str, ...], sensor_controls: list[html.Div]) -> html.Section:
    """Station and metal selectors, sensor view selectors and the main chart."""
    return html.Section(className="card", children=[
        html.Div(className="controls", children=[
            _control("Station", dcc.Dropdown(
                id="station", options=[{"label": s.capitalize(), "value": s} for s in stations],
                value=stations[0] if stations else None, clearable=False, style={"width": "170px"})),
            _control("Metal", dcc.Dropdown(
                id="metal", options=[{"label": m.upper(), "value": m} for m in metals],
                value=metals[0], clearable=False, style={"width": "110px"})),
            html.Div(className="divider"),
            *sensor_controls,
        ]),
        dcc.Graph(id="metal-ts", style={"height": "900px"}, config=GRAPH_CONFIG),
    ])


def _dredging_card() -> html.Section:
    """Sampling advice, class probabilities, use cases, the limit table and the probability timeline."""
    return html.Section(className="card", children=[
        _heading("⛏", "Dredged sediment", id="quality-heading"),
        html.Div(id="sampling-advice", className="advice hidden", children=[
            html.Div(id="sampling-headline", className="advice-head"),
            html.Div(id="sampling-reason", className="advice-body"),
        ]),
        html.Div("1. Which quality class would the sediment get?", className="subhead"),
        html.Div(id="class-summary", className="summary"),
        dcc.Graph(id="class-bars", style={"height": "170px"}, config=GRAPH_CONFIG),
        html.Div(className="grid-2 even", children=[
            html.Div(children=[
                html.Div("2. Can it be used in water?", className="subhead", title=text.USE_CASE_NOTE),
                dcc.Graph(id="use-water", style={"height": "230px"}, config=GRAPH_CONFIG),
            ]),
            html.Div(children=[
                html.Div("3. Can it be used on land?", className="subhead", title=text.USE_CASE_NOTE),
                dcc.Graph(id="use-land", style={"height": "270px"}, config=GRAPH_CONFIG),
            ]),
        ]),
        html.Details(className="check", children=[
            html.Summary("Check the numbers: the limit of each metal for each use"),
            html.Div(id="limits-note", className="key"),
            dash_table.DataTable(id="limits-table", style_cell=TABLE_CELL, style_header=TABLE_HEADER,
                                 style_table={"overflowX": "auto"},
                                 style_data_conditional=[{"if": {"row_index": 0},
                                                          "backgroundColor": "#eef4fa", "fontWeight": "600"}]),
        ]),
        html.Div(className="controls compact", children=[_control(
            "4. How this changed up to this day (this choice also colours the map at the top)", dcc.Dropdown(
                id="quality-view", value="water", clearable=False, style={"width": "380px"},
                options=[{"label": label, "value": value} for value, label in text.QUALITY_VIEWS.items()]))]),
        dcc.Graph(id="quality-ts", style={"height": "260px"}, config=GRAPH_CONFIG),
    ])


def _accuracy_card(ref_name: str) -> html.Section:
    """Running comparison of the twin with the reference model."""
    return html.Section(className="card", children=[
        _heading("◎", f"Accuracy up to this day: twin vs. {ref_name}"),
        html.Div(className="grid-2", children=[
            dash_table.DataTable(
                id="scoreboard", style_cell=TABLE_CELL, style_header=TABLE_HEADER,
                style_table={"overflowX": "auto"},
                style_data_conditional=[
                    {"if": {"filter_query": '{verdict} = "twin better"'}, "backgroundColor": "#e6f4ea"},
                    {"if": {"filter_query": f'{{verdict}} = "{ref_name} better"'}, "backgroundColor": "#fdecea"}]),
            dcc.Graph(id="running-error", style={"height": "300px"}, config=GRAPH_CONFIG),
        ]),
    ])


# --- the data behind the callbacks, and the callbacks themselves --------------------------------------

class Dashboard:
    """Reads the store for the viewed day and turns it into what each callback returns.

    `quality`: the twin's quality assessor; only its (static) regulation table and settings are read here,
    to draw the class limits and label the panel. The assessments themselves come from the store.
    `units`: sensor_id -> unit (panel titles; a station without a sensor gets its selector disabled).
    `features`: the soft sensor's inputs, marked as "model input" in the sensor selectors.
    `reference`: kind of the reference model run alongside the twin (config `softsensor.reference`).
    `sampling`: policy behind the "take a lab sample now?" advice (config `sampling`); None hides it.
    `replay_start`: first day of the day viewer (config `periods.replay_start`); None shows everything
    received so far. `replay_finished`: tells the viewer the replay is complete (so the last day is too)."""

    def __init__(self, store: StateStore, network: RiverNetwork, metals: tuple[str, ...],
                 quality: QualityAssessor | None, units: dict[str, str], features: tuple[str, ...],
                 reference: str | None, property_window: int, sampling: UncertaintyPolicy | None,
                 replay_start: datetime | None, replay_finished: Callable[[], bool] | None) -> None:
        self.store = store
        self.network = network
        self.metals = metals
        self.quality = quality
        self.units = units
        self.features = features
        self.reference = reference
        self.ref_name = text.reference_name(reference)
        self.property_window = property_window
        self.sampling = sampling
        self.replay_start = replay_start
        self.replay_finished = replay_finished
        self.stations = [s.id for s in network.modelled_stations()]
        self.estimate_series = EstimateSeries()
        self.quality_series = QualitySeries()
        self.daily_stats = DailyStats()

    # -- sensor selectors ----------------------------------------------------------------------------
    def default_sensor_option(self, kind: str) -> str:
        """The longest-window option that is a model input, else the first option."""
        panel = SENSOR_PANELS[kind]
        model_inputs = [o for o in panel.options if feature_name(panel.feature_prefix, o) in self.features]
        if model_inputs:
            return model_inputs[-1]
        return next(iter(panel.options))

    def sensor_controls(self) -> list[html.Div]:
        return [_control(panel.title, dcc.Dropdown(id=f"view-{kind}", value=self.default_sensor_option(kind),
                                                   clearable=False, style={"width": "230px"}))
                for kind, panel in SENSOR_PANELS.items()]

    def station_has_sensor(self, station: str, kind: str) -> bool:
        """Without unit information every sensor is assumed to exist."""
        if not self.units:
            return True
        return f"{station}_{kind}" in self.units

    # -- the viewed day -----------------------------------------------------------------------------
    def last_viewable_day(self) -> tuple[int, bool]:
        """(last viewable replay day, replay finished). While the replay is still being computed, the day in
        progress is not viewable yet, so a day never changes once it can be viewed."""
        sim_time = self.store.sim_time()
        finished = self.replay_finished is not None and self.replay_finished()
        if sim_time is None or self.replay_start is None:
            return 0, finished
        days = (sim_time.date() - self.replay_start.date()).days
        if finished:
            return max(0, days), finished
        return max(0, days - 1), finished

    def day_end(self, day: int | None) -> datetime:
        """End of the viewed day: panels show what was known before this moment."""
        if self.replay_start is None:                 # no viewer: everything received so far
            sim_time = self.store.sim_time()
            if sim_time is None:
                return datetime.max
            return sim_time + timedelta(seconds=1)
        return day_cutoff(self.replay_start, int(day or 0))

    def day_date(self, day: int | None) -> date:
        return self.replay_start.date() + timedelta(days=int(day or 0))

    def on_day_text(self, day: int | None) -> str:
        """' on 02 Dec 2024' for headings, or '' without a day viewer."""
        if self.replay_start is None:
            return ""
        return f" on {self.day_date(day):%d %b %Y}"

    def now(self, day_end: datetime) -> datetime | None:
        """The moment the sampling advice is given for."""
        if self.replay_start is None:
            return self.store.sim_time()
        return day_end

    def year_marks(self, last_day: int) -> dict[int, str]:
        """Slider labels: the start month, then each 1 January."""
        if self.replay_start is None:
            return {}
        first = self.replay_start.date()
        marks = {0: f"{first:%b %Y}"}
        for year in range(first.year + 1, first.year + last_day // 365 + 2):
            day = (date(year, 1, 1) - first).days
            if 0 <= day <= last_day:
                marks[day] = str(year)
        return marks

    # -- data known at the end of the viewed day ---------------------------------------------------
    def assessments_until(self, station: str, day_end: datetime) -> list[QualityAssessment]:
        assessments = self.store.quality(station)
        return assessments[:bisect_left(assessments, day_end, key=lambda q: q.time_utc)]

    def latest_assessment(self, station: str, day_end: datetime) -> QualityAssessment | None:
        assessments = self.assessments_until(station, day_end)
        if assessments:
            return assessments[-1]
        return None

    def lab_results_until(self, station: str, day_end: datetime) -> list[LabComparison]:
        """Lab results that had arrived before `day_end` (each with the twin's prediction for it)."""
        return [c for c in self.store.comparisons(station) if c.arrival_utc < day_end]

    def last_lab_sample(self, station: str, day_end: datetime) -> datetime | None:
        """Sample time of the newest lab result that had arrived."""
        results = self.lab_results_until(station, day_end)
        if not results:
            return None
        return max(c.time_utc for c in results)

    def latest_estimates(self, station: str, day_end: datetime) -> dict[str, tuple[float, float, float]]:
        """The twin's last (median, lower, upper) per metal up to the viewed day."""
        latest = {}
        for metal in self.metals:
            rows = self.twin_rows(station, metal, day_end)
            if rows:
                latest[metal] = (rows[-1].median, rows[-1].lower, rows[-1].upper)
        return latest

    def twin_rows(self, station: str, metal: str, day_end: datetime) -> list[EstimateRow]:
        """The twin's estimates of `metal` up to `day_end`."""
        rows = self.estimate_series.get(f"twin/{station}", self.store.estimates(station), metal)
        return rows_until(rows, day_end)

    def reference_rows(self, station: str, metal: str, day_end: datetime) -> list[EstimateRow]:
        """The reference model's estimates of `metal` up to `day_end`."""
        rows = self.estimate_series.get(f"ref/{station}", self.store.reference_estimates(station), metal)
        return rows_until(rows, day_end)

    # -- class limits ----------------------------------------------------------------------------------
    @staticmethod
    def soil_properties(assessment: QualityAssessment | None) -> tuple[float, float]:
        """(clay %, organic matter %) used for the soil-type correction; standard soil before any estimate."""
        if assessment is None:
            return STANDARD_LUTUM_PCT, STANDARD_OM_PCT
        return assessment.lutum_pct, assessment.om_pct

    def has_limits(self, metal: str) -> bool:
        return self.quality is not None and metal in self.quality.table.index

    def water_class_limits(self, metal: str, lutum_pct: float, om_pct: float) -> list[float]:
        """The three water-bed class limits of a metal as measured concentrations."""
        return [self.quality.measured_limit(metal, column, lutum_pct, om_pct) for column in WATER_BOUNDS]

    def class_lines(self, station: str, metal: str, day_end: datetime) -> list[tuple[str, float]]:
        """Water-bed class limits as (label, measured concentration) for the latest clay / organic matter."""
        if not self.has_limits(metal):
            return []
        lutum_pct, om_pct = self.soil_properties(self.latest_assessment(station, day_end))
        lines = []
        for cls, limit in zip(WATER_CLASSES, self.water_class_limits(metal, lutum_pct, om_pct)):
            lines.append((f"limit {cls}", limit))
        first_label, first_limit = lines[0]
        lines[0] = (f"{first_label}  (at {lutum_pct:.0f}% clay, {om_pct:.0f}% organic matter)", first_limit)
        return lines

    # -- sensor panels -------------------------------------------------------------------------------
    def daily_bins(self, sensor_id: str, kind: str):
        def fetch(since):
            return self.store.readings(sensor_id, since=since)

        def keep(value):
            return passes_arrival_rules(kind, value)

        return self.daily_stats.get(sensor_id, fetch, keep)

    def sensor_panels(self, station: str, chosen: dict[str, str], day_end: datetime) -> list[charts.SensorPanel]:
        panels = []
        for kind, panel in SENSOR_PANELS.items():
            if not self.station_has_sensor(station, kind):
                continue
            sensor_id = f"{station}_{kind}"
            option = chosen.get(kind)
            if option not in panel.options:
                option = self.default_sensor_option(kind)
            stat, days = parse_sensor_option(option)
            bins = {d: b for d, b in self.daily_bins(sensor_id, kind).items() if d < day_end.date()}
            x, y = window_series(bins, stat, days)
            title = f"{panel.title}, {panel.options[option]}"
            unit = self.units.get(sensor_id)
            if unit:
                title += f" ({unit})"
            panels.append(charts.SensorPanel(kind, title, x, y))
        return panels

    # -- callbacks ---------------------------------------------------------------------------------------
    def navigate(self, tick, play_clicks, step_clicks, day, slider_max, playing, speed) -> dict:
        """Moves the viewed day: play (one step per refresh), the step buttons, or the slider. Any manual
        move pauses playback. `tick`, `play_clicks` and `step_clicks` only trigger the callback."""
        trigger = ctx.triggered_id
        last_day, finished = self.last_viewable_day()
        old_day = int(day or 0)
        day = min(old_day, last_day)
        if trigger == "play":
            playing = not playing
            if playing and day >= last_day and finished:      # at the end: play again from the start
                day = 0
        elif trigger in STEP_BUTTONS:
            day = min(max(day + STEP_BUTTONS[trigger].days, 0), last_day)
            playing = False
        elif trigger == "day-slider":
            playing = False
        elif playing:                                         # refresh tick
            day = min(day + int(speed or 1), last_day)
            if day >= last_day and finished:
                playing = False

        if self.replay_start is None:
            viewed_date, status = "", ""
        else:
            viewed_date = f"{self.day_date(day):%a %d %b %Y}"
            if finished:
                status = f"day {day + 1} of {last_day + 1}"
            else:
                status = f"computing the replay: ready up to {self.day_date(last_day):%d %b %Y}"

        # Setting the slider on every tick would redraw every panel every second, so only when it moved.
        day_changed = day != old_day or trigger != "live-tick"
        max_changed = last_day != slider_max
        return {
            "day": day if day_changed else no_update,
            "slider_max": last_day if max_changed else no_update,
            "marks": self.year_marks(last_day) if max_changed else no_update,
            "playing": playing,
            "play_label": "❚❚ Pause" if playing else "▶ Play",
            "viewed_date": viewed_date,
            "status": status,
        }

    def sensor_options(self, station) -> dict:
        """Options for the selected station: model inputs marked, selector off if the station lacks the sensor."""
        options, disabled = [], []
        for kind, panel in SENSOR_PANELS.items():
            kind_options = []
            for value, label in panel.options.items():
                if feature_name(panel.feature_prefix, value) in self.features:
                    label = f"{label}  · model input"
                kind_options.append({"label": label, "value": value})
            options.append(kind_options)
            disabled.append(not self.station_has_sensor(station, kind))
        return {"options": options, "disabled": disabled}

    def pick_station(self, click) -> str:
        """Clicking a station on the map selects that station everywhere."""
        if not click or not click.get("points"):
            return no_update
        station = click["points"][0].get("customdata")
        if station in self.stations:
            return station
        return no_update

    def refresh_overview(self, day, slider_max, station, view) -> dict:
        day_end = self.day_end(day)
        latest = {s: self.latest_assessment(s, day_end) for s in self.stations}
        assessment = latest.get(station)

        now = self.now(day_end)
        last_sample = self.last_lab_sample(station, day_end)
        advised = None
        days_since = None
        if self.sampling is not None and now is not None:
            advised = self.sampling.recommend(now, assessment, last_sample).sample
        if last_sample is not None and now is not None:
            days_since = (now - last_sample).days
        tiles = {"class": overview.class_tile(assessment, "water"),
                 "land": overview.class_tile(assessment, "land"),
                 "lab": overview.lab_tile(days_since, advised)}

        lutum_pct, om_pct = self.soil_properties(assessment)
        estimates = self.latest_estimates(station, day_end)
        limits = {m: self.water_class_limits(m, lutum_pct, om_pct) for m in estimates if self.has_limits(m)}

        _, legend = overview.map_legend(view)
        swatches = [html.Span(className="swatch", children=[html.I(style={"background": colour}), label])
                    for label, colour in legend]
        return {
            "heading": f"{(station or '').capitalize()}{self.on_day_text(day)} at a glance",
            "map": overview.station_map(list(self.network.stations.values()), latest, station, view),
            "tile_classes": [f"tile {tiles[slot].tone}" for slot in TILES],
            "tile_values": [tiles[slot].value for slot in TILES],
            "tile_subs": [tiles[slot].sub for slot in TILES],
            "meter": overview.limit_meter(estimates, limits),
            "map_note": [html.Div(className="legend", children=swatches)],
        }

    def refresh_dredging(self, day, slider_max, station) -> dict:
        day_end = self.day_end(day)
        assessment = self.latest_assessment(station, day_end)
        corg_to_om = self.quality.corg_to_om if self.quality is not None else float("nan")
        rows, columns, note = text.limit_table(self.quality, assessment, self.latest_estimates(station, day_end),
                                               self.metals)
        return {
            "heading": f"Dredged sediment at {(station or '').capitalize()}{self.on_day_text(day)}",
            "heading_hover": text.quality_summary(assessment, self.property_window, corg_to_om),
            "class_summary": text.class_summary(assessment),
            "class_bars": charts.class_bars(assessment),
            "use_water": charts.use_case_bars(assessment, text.WATER_USES),
            "use_land": charts.use_case_bars(assessment, text.LAND_USES),
            "limits_rows": rows,
            "limits_columns": columns,
            "limits_note": note,
        }

    def refresh_sampling_advice(self, day, slider_max, station) -> dict:
        day_end = self.day_end(day)
        headline, reason, css_class, rule = text.sampling_advice(
            self.sampling, self.latest_assessment(station, day_end), self.now(day_end),
            self.last_lab_sample(station, day_end))
        return {"headline": headline, "reason": reason, "css_class": css_class, "rule": rule}

    def refresh_quality_timeline(self, day, slider_max, station, view) -> dict:
        day_end = self.day_end(day)
        columns = series_until(self.quality_series.get(station, self.store.quality(station)), day_end)
        marker = day_end if self.replay_start is not None else None
        return charts.quality_timeline(columns, view, marker)

    def refresh_metal_chart(self, day, slider_max, station, metal, sensor_views) -> dict:
        day_end = self.day_end(day)
        lab = [m for m in self.store.readings(f"{station}_spm_{metal}") if m.arrival_utc < day_end]
        metal_fig = charts.metal_timeseries(
            metal,
            self.twin_rows(station, metal, day_end),
            lab,
            self.class_lines(station, metal, day_end),
            reference=self.reference_rows(station, metal, day_end),
            ref_name=self.ref_name,
            ref_steps=self.reference == "persistence",
        )
        chosen = dict(zip(SENSOR_PANELS, sensor_views))
        fig = charts.with_sensor_panels(metal_fig, self.sensor_panels(station, chosen, day_end))
        if self.replay_start is not None:
            fig = charts.mark_day(fig, day_end)
        fig["layout"]["uirevision"] = station         # keep the zoom when switching metal or sensor view
        return fig

    def refresh_alerts(self, day, slider_max) -> dict:
        day_end = self.day_end(day)
        alerts = text.alerts_until(self.store.alerts(limit=10_000), day_end)
        light_text, light_class = text.alert_light(alerts, day_end)
        log = []
        for alert in alerts:
            log.append(html.Div(className=f"alert-item {alert.severity}", children=[
                html.Span(f"{alert.raised_utc:%d %b %Y}", className="alert-time"),
                html.Span(alert.station.capitalize(), className="alert-station"),
                html.Span(alert.message)]))
        if not log:
            log = [html.Div("Nothing flagged up to this day.")]
        return {"light_text": light_text, "light_class": light_class, "log": log}

    def refresh_accuracy(self, day, slider_max, station, metal) -> dict:
        results = self.lab_results_until(station, self.day_end(day))
        rows = text.scoreboard_rows(results, self.metals, self.ref_name)
        return {"rows": rows, "columns": text.table_columns(rows),
                "running_error": charts.running_error(results, metal, self.ref_name)}


# --- wiring ---------------------------------------------------------------------------------------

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
    """Build the Dash app. Arguments: see `Dashboard`."""
    dashboard = Dashboard(store, network, metals, quality, units or {}, features, reference, property_window,
                          sampling, replay_start, replay_finished)
    app = Dash(__name__, title=TITLE, assets_folder=str(Path(__file__).parent / "assets"))
    app.layout = html.Div(className="page", children=[
        _viewer_bar(),
        _overview_card(),
        _metal_card(dashboard.stations, metals, dashboard.sensor_controls()),
        _dredging_card(),
        _accuracy_card(dashboard.ref_name),
        dcc.Interval(id="tick", interval=refresh_ms),
        dcc.Store(id="live-tick"),
        dcc.Store(id="playing", data=False),
    ])
    _register_callbacks(app, dashboard)
    return app


def _register_callbacks(app: Dash, dashboard: Dashboard) -> None:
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

    # Every panel redraws when the viewed day changes (or the slider grows while the replay is computed).
    viewed_day = {"day": Input("day-slider", "value"), "slider_max": Input("day-slider", "max")}

    app.callback(
        output={"day": Output("day-slider", "value"), "slider_max": Output("day-slider", "max"),
                "marks": Output("day-slider", "marks"), "playing": Output("playing", "data"),
                "play_label": Output("play", "children"), "viewed_date": Output("view-date", "children"),
                "status": Output("view-status", "children")},
        inputs={"tick": Input("live-tick", "data"), "play_clicks": Input("play", "n_clicks"),
                "step_clicks": [Input(button_id, "n_clicks") for button_id in STEP_BUTTONS],
                "day": Input("day-slider", "value")},
        state={"slider_max": State("day-slider", "max"), "playing": State("playing", "data"),
               "speed": State("speed", "value")},
    )(dashboard.navigate)

    app.callback(
        output={"options": [Output(f"view-{kind}", "options") for kind in SENSOR_PANELS],
                "disabled": [Output(f"view-{kind}", "disabled") for kind in SENSOR_PANELS]},
        inputs={"station": Input("station", "value")},
    )(dashboard.sensor_options)

    app.callback(
        Output("station", "value"),
        Input("station-map", "clickData"),
        prevent_initial_call=True,
    )(dashboard.pick_station)

    app.callback(
        output={"heading": Output("overview-heading", "children"), "map": Output("station-map", "figure"),
                "tile_classes": [Output(f"tile-{slot}", "className") for slot in TILES],
                "tile_values": [Output(f"tile-{slot}-value", "children") for slot in TILES],
                "tile_subs": [Output(f"tile-{slot}-sub", "children") for slot in TILES],
                "meter": Output("limit-meter", "figure"), "map_note": Output("map-note", "children")},
        inputs={**viewed_day, "station": Input("station", "value"), "view": Input("quality-view", "value")},
    )(dashboard.refresh_overview)

    app.callback(
        output={"heading": Output("quality-heading", "children"),
                "heading_hover": Output("quality-heading", "title"),
                "class_summary": Output("class-summary", "children"),
                "class_bars": Output("class-bars", "figure"),
                "use_water": Output("use-water", "figure"), "use_land": Output("use-land", "figure"),
                "limits_rows": Output("limits-table", "data"), "limits_columns": Output("limits-table", "columns"),
                "limits_note": Output("limits-note", "children")},
        inputs={**viewed_day, "station": Input("station", "value")},
    )(dashboard.refresh_dredging)

    app.callback(
        output={"headline": Output("sampling-headline", "children"),
                "reason": Output("sampling-reason", "children"),
                "css_class": Output("sampling-advice", "className"), "rule": Output("sampling-advice", "title")},
        inputs={**viewed_day, "station": Input("station", "value")},
    )(dashboard.refresh_sampling_advice)

    app.callback(
        output=Output("quality-ts", "figure"),
        inputs={**viewed_day, "station": Input("station", "value"), "view": Input("quality-view", "value")},
    )(dashboard.refresh_quality_timeline)

    app.callback(
        output=Output("metal-ts", "figure"),
        inputs={**viewed_day, "station": Input("station", "value"), "metal": Input("metal", "value"),
                "sensor_views": [Input(f"view-{kind}", "value") for kind in SENSOR_PANELS]},
    )(dashboard.refresh_metal_chart)

    app.callback(
        output={"light_text": Output("alert-light", "children"), "light_class": Output("alert-light", "className"),
                "log": Output("alert-log", "children")},
        inputs=viewed_day,
    )(dashboard.refresh_alerts)

    app.callback(
        output={"rows": Output("scoreboard", "data"), "columns": Output("scoreboard", "columns"),
                "running_error": Output("running-error", "figure")},
        inputs={**viewed_day, "station": Input("station", "value"), "metal": Input("metal", "value")},
    )(dashboard.refresh_accuracy)
