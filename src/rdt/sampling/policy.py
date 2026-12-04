"""Policies that decide when to take a lab sample."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timedelta

from rdt.quality.classify import QualityAssessment
from rdt.softsensor.estimate import MetalEstimate


@dataclass(frozen=True)
class Recommendation:
    sample: bool
    reason: str


class SamplingPolicy(ABC):
    @abstractmethod
    def should_sample(self, station: str, t: datetime, estimate: MetalEstimate | None,
                      assessment: QualityAssessment | None = None) -> bool:
        """Return True if a lab sample should be taken at `station` now."""


class FixedIntervalPolicy(SamplingPolicy):
    def __init__(self, interval: timedelta) -> None:
        self.interval = interval
        self._last: dict[str, datetime] = {}

    def should_sample(self, station: str, t: datetime, estimate: MetalEstimate | None,
                      assessment: QualityAssessment | None = None) -> bool:
        last = self._last.get(station)
        if last is None or t - last >= self.interval:
            self._last[station] = t
            return True
        return False


class UncertaintyPolicy(SamplingPolicy):
    """Sample when the top class probability is below `confidence` or `max_gap` has passed."""

    def __init__(self, confidence: float = 0.8, max_gap: timedelta = timedelta(days=28), kind: str = "water") -> None:
        if not 0 < confidence <= 1:
            raise ValueError("confidence must be in (0, 1]")
        self.confidence, self.max_gap, self.kind = confidence, max_gap, kind
        self._last: dict[str, datetime] = {}

    def recommend(self, t: datetime, assessment: QualityAssessment | None,
                  last_sample: datetime | None) -> Recommendation:
        """Stateless decision with an explanation (used by the dashboard)."""
        if last_sample is None:
            return Recommendation(True, "no lab sample known yet")
        gap = t - last_sample
        if gap >= self.max_gap:
            return Recommendation(True, f"{gap.days} days since the last sample (maximum {self.max_gap.days})")
        if assessment is None:
            return Recommendation(False, "no quality estimate yet")
        probs = assessment.water_class if self.kind == "water" else assessment.land_class
        cls = max(probs, key=probs.get)
        p = probs[cls]
        if p < self.confidence:
            runner = max((c for c in probs if c != cls), key=probs.get)
            return Recommendation(True, f"class unclear: '{cls}' {p:.0%} vs '{runner}' {probs[runner]:.0%}")
        return Recommendation(False, f"{p:.0%} sure the class is '{cls}'")

    def should_sample(self, station: str, t: datetime, estimate: MetalEstimate | None,
                      assessment: QualityAssessment | None = None) -> bool:
        rec = self.recommend(t, assessment, self._last.get(station))
        if rec.sample:
            self._last[station] = t
        return rec.sample

    def set_last_sample(self, station: str, t: datetime) -> None:
        """Last sample taken before the policy started (e.g. the end of the training period)."""
        self._last[station] = t
