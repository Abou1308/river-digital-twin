"""The orchestrator: consumes sensor messages, keeps state, runs the soft sensor and monitoring."""

from __future__ import annotations

import logging
import dataclasses
import statistics
from collections import deque
from datetime import datetime, timedelta

from rdt.data.schema import SensorInfo, SensorKind
from rdt.features.windows import FeatureBuilder
from rdt.messaging.broker import Broker
from rdt.messaging.messages import SensorMessage
from rdt.monitoring.classes import ClassEvaluator
from rdt.monitoring.drift import DriftDetector
from rdt.monitoring.sensor_health import SensorHealthMonitor
from rdt.softsensor.base import NotReadyError, SoftSensor
from rdt.softsensor.estimate import MetalEstimate
from rdt.twin.network import RiverNetwork
from rdt.quality import QualityAssessment, QualityAssessor
from rdt.state import Alert, LabComparison, StateStore

log = logging.getLogger(__name__)
_INPUT_KINDS = (SensorKind.TURBIDITY, SensorKind.DISCHARGE, SensorKind.SPM_DAILY)


class DigitalTwin:
    """Subscribes to all sensor topics and keeps the `StateStore` up to date.

    Per message:
      1. record the reading and advance simulated time to the message's arrival time;
      2. if it is a turbidity / discharge / SPM reading: pass it to the feature builder;
      3. if it is a lab metal result at a modelled station (arriving after the lab turnaround, with
         time_utc = sample time): compare it with what the twin predicted *for the sample time using
         only results known at the sample time* (-> drift detector, stored comparison), then let the
         soft sensor assimilate it at the sample time;
      4. if it is a lab lutum / organic-carbon result: keep it (median of the last `property_window`
         results is used for the soil-type correction of the quality class) and pass it to the soft sensor;
      5. every `estimate_interval` of simulated time per station, produce a fresh estimate and, with a
         `quality` assessor, the probabilities of each quality class / dredging use case (with an alert
         when the most likely water-bed class changes, if `class_alerts`);
      6. once all metals, lutum and organic carbon of a lab sample are in: compare the sample's water-bed
         class with the probabilities predicted for its sample time (`class_evaluator`).
    With `sensor_health`, every reading of discharge / turbidity / daily SPM is also checked, and sensors
    that went silent, are stuck on one value or sent impossible values raise alerts.
    """

    def __init__(
        self,
        network: RiverNetwork,
        catalog: dict[str, SensorInfo],
        soft_sensor: SoftSensor,
        store: StateStore,
        feature_builder: FeatureBuilder | None = None,
        drift_detector: DriftDetector | None = None,
        estimate_interval: timedelta = timedelta(hours=6),
        reference: SoftSensor | None = None,
        quality: QualityAssessor | None = None,
        property_window: int = 5,
        class_alerts: bool = True,
        alert_min_prob: float = 0.6,
        class_evaluator: ClassEvaluator | None = None,
        sensor_health: SensorHealthMonitor | None = None,
    ) -> None:
        """`reference`: a second soft sensor run alongside (same messages, same lab delays), only so
        the dashboard can show how the twin compares with it live. It does not affect the twin."""
        self.network = network
        self.catalog = catalog
        self.soft_sensor = soft_sensor
        self.store = store
        self.feature_builder = feature_builder
        self.drift_detector = drift_detector
        self.estimate_interval = estimate_interval
        self.reference = reference
        self._modelled = {s.id for s in network.modelled_stations()}
        self._last_estimate: dict[str, datetime] = {}
        self.quality = quality
        self.class_alerts = class_alerts
        self.alert_min_prob = alert_min_prob
        self._props: dict[str, dict[str, deque[float]]] = {}
        self._property_window = property_window
        self._alerted_class: dict[str, str] = {}
        self.class_evaluator = class_evaluator
        self.sensor_health = sensor_health

    def preload_properties(self, station: str, prop: str, values: list[float]) -> None:
        """Lab lutum / organic-carbon results from before the replay (oldest first), so the first quality
        assessments use the sediment's own properties instead of standard soil. Past data: no leakage."""
        for v in values:
            self._observe_property(station, prop, v)

    def _observe_property(self, station: str, prop: str, value: float) -> None:
        props = self._props.setdefault(station, {})
        props.setdefault(prop, deque(maxlen=self._property_window)).append(value)

    def sediment_properties(self, station: str) -> dict[str, float]:
        """Median of the recent lab results per property ({} until there are any)."""
        return {k: statistics.median(v) for k, v in self._props.get(station, {}).items() if v}

    def attach(self, broker: Broker, pattern: str = "rws/#") -> None:
        broker.subscribe(pattern, self.on_message)

    # ------------------------------------------------------------------------------------------
    def on_message(self, topic: str, msg: SensorMessage) -> None:
        info = self.catalog.get(msg.sensor_id)
        if info is None:
            log.warning("Message for unknown sensor %s on %s", msg.sensor_id, topic)
            return
        now = msg.arrival_utc
        self.store.record_reading(msg)
        self.store.set_sim_time(now)
        if self.sensor_health is not None:
            for alert in self.sensor_health.observe(info.station, info.kind.value, msg) + self.sensor_health.check(now):
                self.store.record_alert(alert)

        if info.station not in self._modelled:
            return
        if info.kind in _INPUT_KINDS and self.feature_builder is not None:
            self.feature_builder.observe(msg, info.station, info.kind.value)
        elif info.kind is SensorKind.SPM_METAL:
            self._handle_lab_metal(info, msg)
        elif info.kind is SensorKind.SPM_PROPERTY:
            if not msg.censored:
                self._observe_property(info.station, info.prop, msg.value)
            self.soft_sensor.assimilate_property(info.station, msg.time_utc, info.prop, msg.value, msg.censored)
        if info.kind in (SensorKind.SPM_METAL, SensorKind.SPM_PROPERTY):
            self._evaluate_class(info, msg)
        self._maybe_estimate(info.station, now)

    def _handle_lab_metal(self, info: SensorInfo, msg: SensorMessage) -> None:
        station, metal, t = info.station, info.metal, msg.time_utc
        feats = self._features(station, t)
        prior = self._predict(station, t, feats, as_of=t)
        ref = self._predict(station, t, feats, as_of=t, sensor=self.reference) if self.reference else None
        if prior is not None and metal in prior.metals:
            lo, hi = prior.interval(0.9)
            cmp = LabComparison(
                time_utc=msg.time_utc,
                station=station,
                metal=metal,
                observed=msg.value,
                predicted_median=prior.median()[metal],
                lower=lo[metal],
                upper=hi[metal],
                censored=msg.censored,
                reference_median=ref.median()[metal] if ref is not None else None,
                known_utc=msg.arrival_utc,
            )
            self.store.record_comparison(cmp)
            if self.drift_detector is not None:
                alert = self.drift_detector.observe(prior, metal, msg.value, msg.censored)
                if alert is not None:
                    self.store.record_alert(dataclasses.replace(alert, known_utc=msg.arrival_utc))
        for s in (self.soft_sensor, self.reference):
            if s is not None:
                s.assimilate(station, t, metal, msg.value, msg.censored, features=feats,
                             available_utc=msg.arrival_utc)

    def _evaluate_class(self, info: SensorInfo, msg: SensorMessage) -> None:
        if self.class_evaluator is None:
            return
        station, t = info.station, msg.time_utc
        sample = self.class_evaluator.observe(station, t, info.metal or info.prop, msg.value)
        if sample is None:
            return
        feats = self._features(station, t)
        prior = self._predict(station, t, feats, as_of=t)
        if prior is None:
            return
        ref = self._predict(station, t, feats, as_of=t, sensor=self.reference) if self.reference else None
        self.store.record_class_comparison(self.class_evaluator.compare(
            station, t, sample, prior, self._shown_quality(station, t), ref, known_utc=msg.arrival_utc))

    def _shown_quality(self, station: str, t: datetime) -> QualityAssessment | None:
        """The latest quality assessment at or before `t`: what the twin was showing then."""
        return next((q for q in reversed(self.store.quality(station)) if q.time_utc <= t), None)

    def _maybe_estimate(self, station: str, t: datetime) -> None:
        last = self._last_estimate.get(station)
        if last is not None and t - last < self.estimate_interval:
            return
        feats = self._features(station, t)
        est = self._predict(station, t, feats)
        if est is not None:
            self.store.record_estimate(est)
            self._last_estimate[station] = t
            self._assess_quality(est)
            if self.reference is not None:
                ref = self._predict(station, t, feats, sensor=self.reference)
                if ref is not None:
                    self.store.record_reference_estimate(ref)

    def _assess_quality(self, est: MetalEstimate) -> None:
        if self.quality is None:
            return
        props = self.sediment_properties(est.station)
        q = self.quality.assess(est, props.get("lutum"), props.get("corg"))
        self.store.record_quality(q)
        if not self.class_alerts:
            return
        cls = q.most_likely("water")
        prev = self._alerted_class.get(est.station)
        if cls == prev or q.water_class[cls] < self.alert_min_prob:
            return
        self._alerted_class[est.station] = cls
        if prev is None:                      # first confident class: the baseline, not a change
            return
        order = list(q.water_class)
        worse = order.index(cls) > order.index(prev)
        self.store.record_alert(Alert(
            time_utc=est.time_utc, station=est.station, kind="class_change",
            message=(f"Sediment quality got {'worse' if worse else 'better'}: now most likely '{cls}' "
                     f"({q.water_class[cls]:.0%} chance), was '{prev}'"),
            severity="warning" if worse else "info",
        ))

    def _features(self, station: str, t: datetime) -> dict[str, float]:
        return self.feature_builder.features(station, t) if self.feature_builder else {}

    def _predict(self, station: str, t: datetime, features: dict[str, float],
                 as_of: datetime | None = None, sensor: SoftSensor | None = None) -> MetalEstimate | None:
        try:
            return (sensor or self.soft_sensor).predict(station, t, features, as_of=as_of)
        except NotReadyError:
            return None
