"""CUSUM drift detector on incoming lab results (from Nic's port-mvp branch, originally the MVP).

Two-sided tabular CUSUM (Page) on the innovations of incoming lab results, kept per station and metal:

    up   = max(0, up   + z - delta)        down = max(0, down - z - delta)

An alarm is raised when either sum exceeds `threshold`; both sums then reset. Unlike
`IntervalExceedanceDetector`, which needs several large misses in a row, CUSUM also detects a small but
persistent bias. The defaults are the textbook settings (delta = 0.5 sd, threshold = 5 sd).

The textbook settings assume z ~ N(0, 1). With a Student-t error shape (`MetalEstimate.tail_df`) the
standardised innovation has heavier tails, so a single large miss would weigh more than intended. z is
therefore replaced by its normal score: the standard-normal value with the same probability below it.
"""

from __future__ import annotations

from statistics import NormalDist

from rdt.monitoring.drift import DriftDetector, standardised_innovation
from rdt.softsensor.estimate import MetalEstimate, tail_cdf
from rdt.state import Alert

_P_MIN = 1e-12      # keeps the normal score finite for extreme misses (|score| <= about 7)


def normal_score(prior: MetalEstimate, metal: str, observed: float) -> float:
    """Standardised innovation mapped to N(0, 1) through the estimate's error shape."""
    z = standardised_innovation(prior, metal, observed)
    if prior.tail_df is None:
        return z
    p = min(max(tail_cdf(z, prior.tail_df), _P_MIN), 1 - _P_MIN)
    return NormalDist().inv_cdf(p)


class Cusum:
    """One two-sided CUSUM; `update` returns "up", "down" or None and resets both sums after an alarm."""

    def __init__(self, delta: float = 0.5, threshold: float = 5.0) -> None:
        self.delta = delta
        self.threshold = threshold
        self.up = self.down = 0.0

    def update(self, z: float) -> str | None:
        self.up = max(0.0, self.up + z - self.delta)
        self.down = max(0.0, self.down - z - self.delta)
        direction = "up" if self.up > self.threshold else "down" if self.down > self.threshold else None
        if direction is not None:
            self.up = self.down = 0.0
        return direction


class CusumDetector(DriftDetector):
    def __init__(self, delta: float = 0.5, threshold: float = 5.0) -> None:
        self.delta = delta
        self.threshold = threshold
        self._sums: dict[tuple[str, str], Cusum] = {}

    def observe(self, prior: MetalEstimate, metal: str, observed: float, censored: bool) -> Alert | None:
        if censored or observed <= 0:
            return None
        z = normal_score(prior, metal, observed)
        cusum = self._sums.setdefault((prior.station, metal), Cusum(self.delta, self.threshold))
        direction = cusum.update(z)
        if direction is None:
            return None
        side = "higher" if direction == "up" else "lower"
        return Alert(
            time_utc=prior.time_utc,
            station=prior.station,
            metal=metal,
            kind="drift",
            severity="warning",
            message=(f"{metal.upper()}: recent lab results have been persistently {side} than the twin predicted "
                     f"(CUSUM; last one {z:+.1f} standard deviations off). The model may need a check."),
        )
