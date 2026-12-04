"""Data cleaning rules for the arrival stream and for training data.

Post-hoc validation flags are not available live, so they are only applied to training data."""

from __future__ import annotations

import math

import pandas as pd

POSITIVE_KINDS = ("turbidity", "discharge", "spm_daily")
TRAINING_DROP_QC = frozenset({"50", "20", "25"})


def passes_arrival_rules(kind: str, value: float) -> bool:
    if value is None or not math.isfinite(value):
        return False
    if kind in POSITIVE_KINDS and value <= 0:
        return False
    return True


def _kind(sensor_id: pd.Series) -> pd.Series:
    return sensor_id.astype(str).str.split("_", n=1).str[1]


def apply_arrival_rules(readings: pd.DataFrame) -> pd.DataFrame:
    """Offline version of `passes_arrival_rules` for a long-format readings frame."""
    kind = _kind(readings["sensor_id"])
    v = readings["value"].astype(float)
    ok = v.notna() & ~(kind.isin(POSITIVE_KINDS) & (v <= 0))
    return readings[ok.to_numpy()]


def clean_training_readings(readings: pd.DataFrame) -> pd.DataFrame:
    """Arrival rules plus removal of readings with post-hoc validation flags (training data only)."""
    r = apply_arrival_rules(readings)
    return r[~r["qc"].astype("string").isin(TRAINING_DROP_QC).fillna(False).to_numpy()]
