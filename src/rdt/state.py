"""Live state of the twin, shared between the twin (writer) and the dashboard (reader).

`StateStore` is the boundary between the two. The in-memory implementation works when everything
runs in one process; a persistent implementation (e.g. SQLite / a time-series DB) can replace it
once the twin and dashboard run as separate processes over MQTT.
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Protocol

from rdt.messaging.messages import SensorMessage
from rdt.softsensor.estimate import MetalEstimate

if TYPE_CHECKING:
    from rdt.quality import QualityAssessment


@dataclass(frozen=True)
class Alert:
    time_utc: datetime
    station: str
    kind: str              # e.g. "drift", "class_change", "data_gap"
    message: str
    metal: str | None = None
    severity: str = "info"  # info | warning | critical
    known_utc: datetime | None = None   # when the twin could raise it (lab-based alerts: when the result
                                        # arrived); None = at time_utc

    @property
    def raised_utc(self) -> datetime:
        return self.known_utc or self.time_utc


@dataclass(frozen=True)
class LabComparison:
    """A lab result next to what the soft sensor predicted for that moment (before assimilating it)."""

    time_utc: datetime
    station: str
    metal: str
    observed: float
    predicted_median: float
    lower: float
    upper: float
    censored: bool
    reference_median: float | None = None   # what the reference model (config softsensor.reference) predicted
    known_utc: datetime | None = None       # when the lab result arrived (time_utc is the sample time)

    @property
    def arrival_utc(self) -> datetime:
        return self.known_utc or self.time_utc


@dataclass(frozen=True)
class ClassComparison:
    """A lab sample's water-bed class against the class probabilities predicted for its sample time
    (rdt/monitoring/classes.py). `probabilities`: as the twin showed them (the lutum / organic matter it was
    using then; None before the first quality assessment); `probabilities_own_properties`: with the sample's
    own lutum / organic matter; `reference_probabilities`: the reference model, as `probabilities`."""

    time_utc: datetime
    station: str
    observed: str
    probabilities: dict[str, float] | None
    probabilities_own_properties: dict[str, float]
    reference_probabilities: dict[str, float] | None = None
    known_utc: datetime | None = None       # when the last result of the sample arrived


class StateStore(Protocol):
    def record_reading(self, msg: SensorMessage) -> None: ...
    def record_estimate(self, est: MetalEstimate) -> None: ...
    def record_reference_estimate(self, est: MetalEstimate) -> None: ...
    def record_comparison(self, cmp: LabComparison) -> None: ...
    def record_class_comparison(self, cmp: ClassComparison) -> None: ...
    def record_alert(self, alert: Alert) -> None: ...
    def record_quality(self, q: QualityAssessment) -> None: ...
    def set_sim_time(self, t: datetime) -> None: ...

    def sim_time(self) -> datetime | None: ...
    def readings(self, sensor_id: str, since: datetime | None = None) -> list[SensorMessage]: ...
    def latest_reading(self, sensor_id: str) -> SensorMessage | None: ...
    def estimates(self, station: str) -> list[MetalEstimate]: ...
    def reference_estimates(self, station: str) -> list[MetalEstimate]: ...
    def comparisons(self, station: str) -> list[LabComparison]: ...
    def class_comparisons(self, station: str) -> list[ClassComparison]: ...
    def alerts(self, limit: int = 50) -> list[Alert]: ...
    def quality(self, station: str) -> list[QualityAssessment]: ...


class InMemoryStateStore:
    """Thread-safe, bounded in-memory store."""

    def __init__(self, history_maxlen: int = 100_000) -> None:
        self._lock = threading.Lock()
        self._readings: dict[str, deque[SensorMessage]] = defaultdict(lambda: deque(maxlen=history_maxlen))
        self._estimates: dict[str, deque[MetalEstimate]] = defaultdict(lambda: deque(maxlen=history_maxlen))
        self._ref_estimates: dict[str, deque[MetalEstimate]] = defaultdict(lambda: deque(maxlen=history_maxlen))
        self._comparisons: dict[str, list[LabComparison]] = defaultdict(list)
        self._class_comparisons: dict[str, list[ClassComparison]] = defaultdict(list)
        self._alerts: deque[Alert] = deque(maxlen=1000)
        self._quality: dict[str, deque[QualityAssessment]] = defaultdict(lambda: deque(maxlen=history_maxlen))
        self._sim_time: datetime | None = None

    # -- writes ---------------------------------------------------------------------------
    def record_reading(self, msg: SensorMessage) -> None:
        with self._lock:
            self._readings[msg.sensor_id].append(msg)

    def record_estimate(self, est: MetalEstimate) -> None:
        with self._lock:
            self._estimates[est.station].append(est)

    def record_reference_estimate(self, est: MetalEstimate) -> None:
        with self._lock:
            self._ref_estimates[est.station].append(est)

    def record_comparison(self, cmp: LabComparison) -> None:
        with self._lock:
            self._comparisons[cmp.station].append(cmp)

    def record_class_comparison(self, cmp: ClassComparison) -> None:
        with self._lock:
            self._class_comparisons[cmp.station].append(cmp)

    def record_alert(self, alert: Alert) -> None:
        with self._lock:
            self._alerts.append(alert)

    def record_quality(self, q: QualityAssessment) -> None:
        with self._lock:
            self._quality[q.station].append(q)

    def set_sim_time(self, t: datetime) -> None:
        with self._lock:
            self._sim_time = t

    # -- reads (return copies so readers never see a deque being mutated) -------------------
    def sim_time(self) -> datetime | None:
        with self._lock:
            return self._sim_time

    def readings(self, sensor_id: str, since: datetime | None = None) -> list[SensorMessage]:
        """All readings, or only those with time_utc >= since (read from the newest end, so cheap for
        a recent window even with a long history)."""
        with self._lock:
            q = self._readings.get(sensor_id, ())
            if since is None:
                return list(q)
            out = []
            for m in reversed(q):
                if m.time_utc < since:
                    break
                out.append(m)
        return out[::-1]

    def latest_reading(self, sensor_id: str) -> SensorMessage | None:
        with self._lock:
            q = self._readings.get(sensor_id)
            return q[-1] if q else None

    def estimates(self, station: str) -> list[MetalEstimate]:
        with self._lock:
            return list(self._estimates.get(station, ()))

    def reference_estimates(self, station: str) -> list[MetalEstimate]:
        with self._lock:
            return list(self._ref_estimates.get(station, ()))

    def comparisons(self, station: str) -> list[LabComparison]:
        with self._lock:
            return list(self._comparisons.get(station, ()))

    def class_comparisons(self, station: str) -> list[ClassComparison]:
        with self._lock:
            return list(self._class_comparisons.get(station, ()))

    def alerts(self, limit: int = 50) -> list[Alert]:
        with self._lock:
            return list(self._alerts)[-limit:][::-1]

    def quality(self, station: str) -> list[QualityAssessment]:
        with self._lock:
            return list(self._quality.get(station, ()))
