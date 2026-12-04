"""Typed configuration loaded from YAML (see config/default.yaml)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "default.yaml"


@dataclass(frozen=True)
class Periods:
    train_end: pd.Timestamp
    replay_start: pd.Timestamp
    replay_end: pd.Timestamp

    def __post_init__(self) -> None:
        if self.replay_start < self.train_end:
            raise ValueError("replay_start must not be before train_end (data leakage).")
        if self.replay_end <= self.replay_start:
            raise ValueError("replay_end must be after replay_start.")


@dataclass(frozen=True)
class ReplayConfig:
    speed: float | None
    tiers: tuple[str, ...]


@dataclass(frozen=True)
class BrokerConfig:
    kind: str
    mqtt: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TwinConfig:
    estimate_interval_h: float
    history_maxlen: int


@dataclass(frozen=True)
class SoftSensorConfig:
    kind: str
    metals: tuple[str, ...]
    features: tuple[str, ...]
    lab_delay_d: float                  # assumed lab turnaround used in the live replay
    eval_lab_delays_d: tuple[float, ...]  # turnarounds compared in offline evaluation
    reference: str | None = None        # model run alongside for the live comparison (None = off)


@dataclass(frozen=True)
class QualityConfig:
    """Quality classes and dredging use cases (rdt/quality, docs/DREDGING_THRESHOLDS.md)."""
    corg_to_om: float = 1.97            # organic matter = factor x organic carbon (assumption, see docs)
    property_window: int = 5            # lutum / OM used = median of the last N lab results per station
    n_draws: int = 4000                 # Monte Carlo draws per assessment
    class_alerts: bool = True           # alert when the most likely water-bed class changes
    alert_min_prob: float = 0.6         # ... and the new class has at least this probability


@dataclass(frozen=True)
class MonitoringConfig:
    """Drift detection on incoming lab results (rdt/monitoring)."""
    drift: str = "cusum"                # cusum (small persistent bias) | interval_exceedance (3 large misses)
    cusum_delta: float = 0.5            # bias ignored per result, in standard deviations
    cusum_threshold: float = 5.0        # accumulated bias that raises an alarm, in standard deviations
    sensor_health: bool = True          # alert when a sensor goes silent, gets stuck or sends impossible values

    def __post_init__(self) -> None:
        if self.drift not in ("cusum", "interval_exceedance"):
            raise ValueError(f"Unknown monitoring.drift '{self.drift}'. Options: cusum, interval_exceedance")


@dataclass(frozen=True)
class SamplingConfig:
    """Lab-sampling advice (rdt/sampling, analysis/07_sampling_policy.py; values chosen on 2018-2020)."""
    confidence: float = 0.7             # advise a sample when the most likely water-bed class is below this
    max_gap_d: float = 28               # ... or when the last lab sample is this many days old


@dataclass(frozen=True)
class DashboardConfig:
    host: str
    port: int
    refresh_ms: int


@dataclass(frozen=True)
class Config:
    data_dir: Path
    periods: Periods
    replay: ReplayConfig
    broker: BrokerConfig
    twin: TwinConfig
    softsensor: SoftSensorConfig
    stations: dict[str, dict[str, Any]]
    reaches: list[dict[str, Any]]
    dashboard: DashboardConfig
    quality: QualityConfig = QualityConfig()
    sampling: SamplingConfig = SamplingConfig()
    monitoring: MonitoringConfig = MonitoringConfig()


def _ts(value: str) -> pd.Timestamp:
    return pd.Timestamp(value).tz_convert("UTC") if pd.Timestamp(value).tzinfo else pd.Timestamp(value, tz="UTC")


def load_config(path: str | Path | None = None) -> Config:
    """Load a YAML config file (defaults to config/default.yaml)."""
    path = Path(path) if path else DEFAULT_CONFIG
    raw = yaml.safe_load(path.read_text())
    root = path.resolve().parent.parent

    data_dir = Path(raw["paths"]["data_dir"])
    if not data_dir.is_absolute():
        data_dir = root / data_dir

    p = raw["periods"]
    return Config(
        data_dir=data_dir,
        periods=Periods(_ts(p["train_end"]), _ts(p["replay_start"]), _ts(p["replay_end"])),
        replay=ReplayConfig(speed=raw["replay"].get("speed"), tiers=tuple(raw["replay"]["tiers"])),
        broker=BrokerConfig(kind=raw["broker"]["kind"], mqtt=raw["broker"].get("mqtt", {})),
        twin=TwinConfig(**raw["twin"]),
        softsensor=SoftSensorConfig(
            kind=raw["softsensor"]["kind"],
            metals=tuple(raw["softsensor"]["metals"]),
            features=tuple(raw["softsensor"]["features"]),
            lab_delay_d=float(raw["softsensor"]["lab_delay_d"]),
            eval_lab_delays_d=tuple(raw["softsensor"]["eval_lab_delays_d"]),
            reference=raw["softsensor"].get("reference"),
        ),
        stations=raw["stations"],
        reaches=raw.get("reaches", []),
        dashboard=DashboardConfig(**raw["dashboard"]),
        quality=QualityConfig(**(raw.get("quality") or {})),
        sampling=SamplingConfig(**(raw.get("sampling") or {})),
        monitoring=MonitoringConfig(**(raw.get("monitoring") or {})),
    )
