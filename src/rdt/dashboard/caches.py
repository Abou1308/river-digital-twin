"""Data prepared for the charts, kept between redraws, and cut at the day the viewer shows.

The dashboard redraws every second in the same process as the replay. Recomputing years of history on
every redraw slowed the replay down, so these caches only process what is new since the last call
(estimates, assessments and readings are append-only).

Dash answers requests in parallel threads, so every cache holds a lock: without it two overlapping
redraws would both append the same new items.
"""

from __future__ import annotations

import threading
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import NamedTuple

import pandas as pd

from rdt.messaging.messages import SensorMessage
from rdt.quality import QualityAssessment
from rdt.softsensor.estimate import MetalEstimate


# --- soft-sensor estimates -------------------------------------------------------------------------

class EstimateRow(NamedTuple):
    """One estimate of one metal. `time` is an ISO string: formatted once here, because Dash serialises
    strings much faster than datetimes, every second."""

    time: str
    median: float
    lower: float
    upper: float


class EstimateSeries:
    """Per estimate stream and metal: the median and interval of every estimate, computed once each."""

    def __init__(self, level: float = 0.9) -> None:
        self.level = level
        self._lock = threading.Lock()
        self._processed: dict[str, int] = {}                          # stream -> estimates done
        self._rows: dict[str, dict[str, list[EstimateRow]]] = {}      # stream -> metal -> rows

    def get(self, stream: str, estimates: list[MetalEstimate], metal: str) -> list[EstimateRow]:
        """Rows for `metal`, oldest first. `stream` names the estimate list (e.g. "twin/eijsden")."""
        with self._lock:
            self._add_new(stream, estimates)
            return list(self._rows[stream].get(metal, []))

    def _add_new(self, stream: str, estimates: list[MetalEstimate]) -> None:
        done = self._processed.get(stream, 0)
        if len(estimates) < done:                    # the stream restarted or was truncated: start over
            done = 0
            self._rows[stream] = {}
        rows_by_metal = self._rows.setdefault(stream, {})
        for estimate in estimates[done:]:
            medians = estimate.median()
            lowers, uppers = estimate.interval(self.level)
            when = estimate.time_utc.isoformat()
            for metal in estimate.metals:
                row = EstimateRow(when, float(medians[metal]), float(lowers[metal]), float(uppers[metal]))
                rows_by_metal.setdefault(metal, []).append(row)
        self._processed[stream] = len(estimates)


# --- quality assessments ----------------------------------------------------------------------------

class QualitySeries:
    """Per station: class and use-case probabilities over time, as columns."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processed: dict[str, int] = {}
        self._columns: dict[str, dict[str, list]] = {}

    def get(self, station: str, assessments: list[QualityAssessment]) -> dict[str, list]:
        """Columns {"t": [ISO times], "water:<class>": [p], "land:<class>": [p], "<use case id>": [p]}."""
        with self._lock:
            self._add_new(station, assessments)
            return {name: list(values) for name, values in self._columns[station].items()}

    def _add_new(self, station: str, assessments: list[QualityAssessment]) -> None:
        done = self._processed.get(station, 0)
        if len(assessments) < done:
            done = 0
            self._columns[station] = {}
        columns = self._columns.setdefault(station, {})
        for assessment in assessments[done:]:
            columns.setdefault("t", []).append(assessment.time_utc.isoformat())
            for cls, p in assessment.water_class.items():
                columns.setdefault(f"water:{cls}", []).append(p)
            for cls, p in assessment.land_class.items():
                columns.setdefault(f"land:{cls}", []).append(p)
            for use_case, p in assessment.allowed.items():
                columns.setdefault(use_case, []).append(p)
        self._processed[station] = len(assessments)


# --- sensor readings ---------------------------------------------------------------------------------

@dataclass
class DayBin:
    """Sum, count and maximum of one sensor's readings on one day."""

    total: float = 0.0
    count: int = 0
    maximum: float = float("-inf")

    def add(self, value: float) -> None:
        self.total += value
        self.count += 1
        self.maximum = max(self.maximum, value)


def keep_every_value(value: float) -> bool:
    return True


class DailyStats:
    """Per sensor: a `DayBin` per day. Each call re-reads only the readings from the start of the last
    (possibly still incomplete) day onward, so the cost stays small however long the history is.
    Readings that arrive later for an already completed day are ignored."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._bins: dict[str, dict[date, DayBin]] = {}
        self._last_day_start: dict[str, datetime] = {}

    def get(self, sensor_id: str, fetch: Callable[[datetime | None], list[SensorMessage]],
            keep: Callable[[float], bool] = keep_every_value) -> dict[date, DayBin]:
        """`fetch(since)` returns the readings with time >= since (all of them if None); `keep` filters
        values (e.g. the twin's arrival rules)."""
        with self._lock:
            self._add_new(sensor_id, fetch, keep)
            return dict(self._bins[sensor_id])

    def _add_new(self, sensor_id: str, fetch: Callable[[datetime | None], list[SensorMessage]],
                 keep: Callable[[float], bool]) -> None:
        bins = self._bins.setdefault(sensor_id, {})
        since = self._last_day_start.get(sensor_id)
        readings = fetch(since)
        if not readings:
            return
        fresh: dict[date, DayBin] = {}
        for reading in readings:
            if keep(reading.value):
                fresh.setdefault(reading.time_utc.date(), DayBin()).add(reading.value)
        if since is not None:
            bins.pop(since.date(), None)             # that day is recounted in `fresh`
        bins.update(fresh)
        last = readings[-1].time_utc
        self._last_day_start[sensor_id] = datetime.combine(last.date(), time(), tzinfo=last.tzinfo)


def window_series(bins: dict[date, DayBin], stat: str, days: int) -> tuple[list[str], list[float]]:
    """Trailing `days`-day mean or max from daily bins, at day resolution, plotted at the end of each
    window (midnight after the last day): the value the soft sensor would see at that moment.
    Same definition as the model inputs (rdt/features/windows.py), rounded to whole days."""
    if not bins:
        return [], []
    sorted_days = sorted(bins)
    df = pd.DataFrame({"total": [bins[d].total for d in sorted_days],
                       "count": [bins[d].count for d in sorted_days],
                       "maximum": [bins[d].maximum for d in sorted_days]},
                      index=pd.DatetimeIndex(sorted_days))
    df = df.asfreq("D")                              # missing days become NaN, so windows stay in days
    window = df.rolling(days, min_periods=1)
    if stat == "max":
        values = window["maximum"].max()
    else:
        counts = window["count"].sum().replace(0, float("nan"))
        values = window["total"].sum() / counts
    values = values.dropna()
    window_ends = (values.index + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00")
    return list(window_ends), [float(v) for v in values]


# --- day viewer: every panel shows what the twin knew at the end of the viewed day ----------------------

def day_cutoff(start: datetime, day: int) -> datetime:
    """End of replay day `day` (0 = the first day). Panels show only what was known before this moment."""
    first_midnight = datetime.combine(start.date(), time(), tzinfo=start.tzinfo)
    return first_midnight + timedelta(days=day + 1)


def rows_until(rows: list[EstimateRow], day_end: datetime) -> list[EstimateRow]:
    """The rows (sorted by time) before `day_end`."""
    return rows[:bisect_left(rows, day_end.isoformat(), key=lambda row: row.time)]


def series_until(columns: dict[str, list], day_end: datetime) -> dict[str, list]:
    """Columns from `QualitySeries.get`, cut at the first time >= `day_end`."""
    n = bisect_left(columns.get("t", []), day_end.isoformat())
    return {name: values[:n] for name, values in columns.items()}
