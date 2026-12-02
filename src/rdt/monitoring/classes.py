"""Live class evaluation: the water-bed class of each lab sample against the class probabilities the twin
predicted for its sample time (from Nic's port-mvp branch, rewritten for `QualityAssessor`).

A lab sample arrives as separate messages (one per metal, lutum and organic carbon) with the same sample
time. `ClassEvaluator.observe` collects them; once a sample is complete, the twin passes the prediction made
for the sample time with only the results known then, and `ClassEvaluator.compare` scores it.

The observed class uses the sample's own metals, lutum and organic matter. The predicted probabilities are
computed twice from the same draws:
  live            with the lutum / organic matter the twin was using at the sample time (the latest stored
                  quality assessment): what a user would have seen, so this is the score of the twin;
  own properties  with the sample's own lutum / organic matter: measures the metal predictions alone.
The gap between the two is the error caused by not knowing the sediment's properties in advance.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

import numpy as np

from rdt.monitoring.evaluation import class_scores
from rdt.quality.classify import WATER_CLASSES, QualityAssessment, QualityAssessor, organic_matter_pct
from rdt.softsensor.estimate import MetalEstimate
from rdt.state import ClassComparison

_PROPERTIES = ("lutum", "corg")
# Score name -> ClassComparison field holding those probabilities.
SCORED = {"live": "probabilities", "own_properties": "probabilities_own_properties",
          "reference": "reference_probabilities"}


class ClassEvaluator:
    def __init__(self, metals: Sequence[str], assessor: QualityAssessor, seed: int = 0) -> None:
        self.metals = tuple(metals)
        self.assessor = assessor
        self._rng = np.random.default_rng(seed)
        self._required = set(self.metals) | set(_PROPERTIES)
        self._pending: dict[tuple[str, datetime], dict[str, float]] = {}

    def observe(self, station: str, t: datetime, key: str, value: float) -> dict[str, float] | None:
        """Add one lab value (a metal, 'lutum' or 'corg'); return the sample's values once it is complete.

        Censored values are used as reported: in this dataset only lutum / organic carbon are ever below
        detection, and the soil-type correction raises them to its 2% minimum either way.
        """
        if key not in self._required:
            return None
        if not np.isfinite(value):
            raise ValueError(f"Lab value {key}={value} at {station} {t} is not a number.")
        sample = self._pending.setdefault((station, t), {})
        sample[key] = float(value)
        if not self._required <= sample.keys():
            return None
        return self._pending.pop((station, t))

    def compare(
        self,
        station: str,
        t: datetime,
        sample: dict[str, float],
        prior: MetalEstimate,
        shown: QualityAssessment | None,
        reference: MetalEstimate | None = None,
        known_utc: datetime | None = None,
    ) -> ClassComparison:
        """`shown`: the quality assessment the twin was showing at `t` (None before the first one)."""
        lutum, om = sample["lutum"], organic_matter_pct(sample["corg"], self.assessor.corg_to_om)
        measured = np.array([[sample[m] for m in prior.metals]])
        observed = self._most_likely(self.assessor.assess_draws(measured, prior.metals, lutum, om)[0])

        def water(est: MetalEstimate, lut: float, org: float, draws: np.ndarray | None = None) -> dict[str, float]:
            draws = est.sample(self.assessor.n_draws, self._rng) if draws is None else draws
            return self.assessor.assess_draws(draws, est.metals, lut, org)[0]

        draws = prior.sample(self.assessor.n_draws, self._rng)
        live = water(prior, shown.lutum_pct, shown.om_pct, draws) if shown is not None else None
        ref = water(reference, shown.lutum_pct, shown.om_pct) if reference is not None and shown is not None else None
        return ClassComparison(
            time_utc=t,
            station=station,
            observed=observed,
            probabilities=live,
            probabilities_own_properties=water(prior, lutum, om, draws),
            reference_probabilities=ref,
            known_utc=known_utc,
        )

    @staticmethod
    def _most_likely(probs: dict[str, float]) -> str:
        return max(probs, key=probs.get)


def score_class_comparisons(comparisons: Sequence[ClassComparison], which: str = "live") -> dict:
    """`class_scores` over the comparisons that have probabilities of kind `which` (see `SCORED`)."""
    if which not in SCORED:
        raise ValueError(f"Unknown score '{which}'. Options: {', '.join(SCORED)}")
    field = SCORED[which]
    rows = [(getattr(c, field), c.observed) for c in comparisons if getattr(c, field) is not None]
    if not rows:
        raise ValueError(f"No class comparisons with '{which}' probabilities to score.")
    probs = np.array([[p[k] for k in WATER_CLASSES] for p, _ in rows])
    observed = np.array([WATER_CLASSES.index(obs) for _, obs in rows])
    return class_scores(probs, observed)
