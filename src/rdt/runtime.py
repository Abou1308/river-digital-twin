"""Wires all components together from a `Config`. Used by the CLI, notebooks and tests."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import timedelta

import pandas as pd

from rdt.config import Config, MonitoringConfig
from rdt.data import load_model_table, load_readings, load_sensors, sensor_catalog
from rdt.data.schema import SEDIMENT_PROPERTIES, SensorInfo, SensorKind
from rdt.features import LiveFeatureBuilder, max_window
from rdt.messaging import Broker, make_broker
from rdt.monitoring import CusumDetector, DriftDetector, IntervalExceedanceDetector, SensorHealthMonitor
from rdt.monitoring.classes import ClassEvaluator
from rdt.quality import QualityAssessor
from rdt.replay import Replayer, SimClock
from rdt.softsensor import SoftSensor, build_table, make_soft_sensor
from rdt.state import InMemoryStateStore
from rdt.twin import DigitalTwin, RiverNetwork

log = logging.getLogger(__name__)


@dataclass
class System:
    cfg: Config
    catalog: dict[str, SensorInfo]
    network: RiverNetwork
    quality: QualityAssessor
    store: InMemoryStateStore
    broker: Broker
    soft_sensor: SoftSensor
    twin: DigitalTwin
    replayer: Replayer | None = None     # None in the twin process of a split (MQTT) run


def make_drift_detector(cfg: MonitoringConfig) -> DriftDetector:
    if cfg.drift == "cusum":
        return CusumDetector(cfg.cusum_delta, cfg.cusum_threshold)
    return IntervalExceedanceDetector()


def build_system(cfg: Config, speed: float | None | str = "config") -> System:
    """Load data, fit the soft sensor on pre-replay data and connect replay -> broker -> twin -> store.

    `speed="config"` uses cfg.replay.speed; pass None to replay as fast as possible.
    """
    broker = make_broker(cfg.broker)
    system = build_twin(cfg, broker)
    system.replayer = build_replayer(cfg, system.catalog, broker, speed)
    return system


def build_twin(cfg: Config, broker: Broker) -> System:
    """Fit the soft sensor on pre-replay data and subscribe the twin to `broker` (no replayer)."""
    catalog = sensor_catalog(load_sensors(cfg.data_dir))
    network = RiverNetwork.from_config(cfg, catalog)

    sc, cut, start = cfg.softsensor, cfg.periods.train_end, cfg.periods.replay_start
    modelled = [s.id for s in network.modelled_stations()]

    # --- leakage boundary: fit strictly before train_end, replay from replay_start -------------
    table = load_model_table(cfg.data_dir)
    lab = table[(table["sample_time_utc"] < cut) & table["station"].isin(modelled)]
    train = build_table(lab, load_readings(cfg.data_dir, end=cut), sc.metals, sc.features, training=True)
    soft_sensor = make_soft_sensor(sc.kind, sc.metals, sc.features, lab_delay_d=sc.lab_delay_d)
    soft_sensor.fit(train, cutoff=cut)
    log.info("Fitted %s soft sensor on %d lab samples", soft_sensor.name, len(train))
    reference = None
    if sc.reference:
        reference = make_soft_sensor(sc.reference, sc.metals, sc.features, lab_delay_d=sc.lab_delay_d)
        reference.fit(train, cutoff=cut)

    # Sensor inputs: warm start with the week before the replay (past data, no leakage), so 7-day
    # windows are complete from the first message.
    features = LiveFeatureBuilder(sc.features)
    input_ids = [sid for sid, info in catalog.items() if info.station in modelled
                 and info.kind in (SensorKind.TURBIDITY, SensorKind.DISCHARGE, SensorKind.SPM_DAILY)]
    warm = max_window(sc.features) + pd.Timedelta(days=1)
    features.preload(load_readings(cfg.data_dir, start - warm, start, input_ids))

    qc = cfg.quality
    quality = QualityAssessor(n_draws=qc.n_draws, corg_to_om=qc.corg_to_om)

    store = InMemoryStateStore(history_maxlen=cfg.twin.history_maxlen)
    twin = DigitalTwin(
        network=network,
        catalog=catalog,
        soft_sensor=soft_sensor,
        store=store,
        feature_builder=features,
        drift_detector=make_drift_detector(cfg.monitoring),
        estimate_interval=timedelta(hours=cfg.twin.estimate_interval_h),
        reference=reference,
        quality=quality,
        property_window=qc.property_window,
        class_alerts=qc.class_alerts,
        alert_min_prob=qc.alert_min_prob,
        class_evaluator=ClassEvaluator(sc.metals, quality),
        sensor_health=SensorHealthMonitor() if cfg.monitoring.sensor_health else None,
    )
    # Lutum / organic carbon for the soil-type correction: the lab results already received before the
    # replay starts (sampled more than the lab turnaround earlier), so the first assessments use them.
    known = table[table["station"].isin(modelled)
                  & (table["sample_time_utc"] + pd.Timedelta(days=sc.lab_delay_d) < start)]
    for station, g in known.sort_values("sample_time_utc").groupby("station"):
        for prop in SEDIMENT_PROPERTIES:
            censored = g[f"{prop}_censored"].isin([True, 1, "True", "true"]) if f"{prop}_censored" in g else False
            ok = g[prop].notna() & ~censored
            twin.preload_properties(station, prop, g.loc[ok, prop].tail(qc.property_window).tolist())
    twin.attach(broker)
    return System(cfg=cfg, catalog=catalog, network=network, quality=quality, store=store, broker=broker,
                  soft_sensor=soft_sensor, twin=twin)


def build_replayer(cfg: Config, catalog: dict[str, SensorInfo], broker: Broker,
                   speed: float | None | str = "config") -> Replayer:
    """Load the readings of the replay window and pace them onto `broker`."""
    streamed = [sid for sid, info in catalog.items() if info.tier in cfg.replay.tiers]
    readings = load_readings(cfg.data_dir, cfg.periods.replay_start, cfg.periods.replay_end, streamed)
    # Lab results are published after the (assumed) lab turnaround; time_utc stays the sample time.
    # Results whose arrival falls after replay_end are not streamed.
    lab_delay_d = cfg.softsensor.lab_delay_d
    is_lab = readings["sensor_id"].map(lambda s: catalog[s].is_lab).astype(bool)
    readings["available_utc"] = readings["time_utc"] + is_lab.astype(int) * pd.Timedelta(days=lab_delay_d)
    readings = (readings[readings["available_utc"] < cfg.periods.replay_end]
                .sort_values("available_utc", kind="stable").reset_index(drop=True))
    log.info("Loaded %d readings to replay from %d sensors (lab turnaround %.0f d)",
             len(readings), len(streamed), lab_delay_d)
    clock = SimClock(cfg.periods.replay_start, cfg.replay.speed if speed == "config" else speed)
    return Replayer(readings, catalog, broker, clock)
