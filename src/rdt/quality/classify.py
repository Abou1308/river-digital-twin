"""From a joint metal estimate to Dutch quality classes and dredging use cases, with probabilities.

Pipeline (per estimate):
    MetalEstimate --sample--> joint metal draws (measured basis, mg/kg dw)
    --soil-type correction (Rbk 2022 bijlage G) with the recent lab lutum / organic matter-->
    standard-soil draws --compare with the limits in rbk2022_metals.csv--> class / pass-fail per draw
    --> share of draws = probability.

Joint draws (not per-metal probabilities) are used, so the correlation between metals (Cd/Pb/Zn move
together) is respected when "the worst metal decides". The estimate's covariance is the spread of a *lab
result* (level uncertainty + drift + sample-to-sample noise), so a probability answers: "if a sample of
this suspended sediment were analysed now, how likely would it meet this requirement?"

Sources, column meanings and what is not covered: rbk2022_metals.csv header and docs/DREDGING_THRESHOLDS.md.
Only metals are assessed. A real batch is also tested for organic substances, asbestos, leaching (large-scale
application) and toxic pressure (spreading on land), so a high probability here is necessary, not sufficient.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from rdt.softsensor.estimate import MetalEstimate, tail_draws

THRESHOLDS_CSV = Path(__file__).with_name("rbk2022_metals.csv")

STANDARD_LUTUM_PCT = 25.0
STANDARD_OM_PCT = 10.0
MIN_PCT = 2.0           # bijlage G tabel 3: inorganic substances, minimum lutum and organic matter; no maximum

# Quality classes, best to worst (English names of the Rbk classes). Water bed: Rbk B tabel 2 (algemeen
# toepasbaar, licht / matig / sterk verontreinigd); land: Rbk B tabel 1 (landbouw/natuur, wonen, industrie, ...).
WATER_CLASSES: tuple[str, ...] = ("clean", "slightly contaminated", "moderately contaminated",
                                  "heavily contaminated")
LAND_CLASSES: tuple[str, ...] = ("agriculture/nature", "residential", "industrial",
                                 "moderately contaminated", "heavily contaminated")
# Threshold column holding the upper limit of each class (the worst class has none).
WATER_BOUNDS = ("aw2000", "water_licht", "water_matig")
LAND_BOUNDS = ("aw2000", "land_wonen", "land_industrie", "land_matig")
SALT_ALLOWANCE = 1.5    # Rbk B tabel 3c, tabelnoot 2a: at most two non-priority substances up to 1.5x kolom 4
SALT_MAX_ALLOWED = 2


@dataclass(frozen=True)
class UseCase:
    id: str
    label: str
    legal: str          # where the rule is
    caveat: str = ""


USE_CASES: tuple[UseCase, ...] = (
    UseCase("spread_fresh", "Spread in fresh surface water",
            "Bal art. 4.1269(3b), 4.1278 · Rbk annex B, table 3c, col. 3"),
    UseCase("spread_salt", "Spread in salt surface water",
            "Bal art. 4.1278 · Rbk annex B, table 3c, col. 4-5",
            "col. 4 is tested on measured (uncorrected) concentrations"),
    UseCase("spread_land", "Spread on adjacent land (max. 10 km)",
            "Bal art. 4.1269(3a), 4.1278 · Rbk annex B, table 3b",
            "only for dredged material from regional waters; toxic-pressure test not covered"),
    UseCase("water_bed", "Apply in surface water",
            "Bal art. 4.1272(2) · Rbk annex B, table 2 (at most moderately contaminated)",
            "also no worse than the class of the receiving water bed"),
    UseCase("land_landbouw", "Apply on land: agriculture / nature",
            "Bal art. 4.1272(1) · Rbk annex B, table 1, col. 2",
            "also no worse than the quality class of the receiving soil"),
    UseCase("land_wonen", "Apply on land: residential",
            "Bal art. 4.1272(1) · Rbk annex B, table 1, col. 3",
            "also no worse than the quality class of the receiving soil"),
    UseCase("land_industrie", "Apply on land: industrial",
            "Bal art. 4.1272(1) · Rbk annex B, table 1, col. 4",
            "also no worse than the quality class of the receiving soil"),
    UseCase("gbt_land", "Large-scale application on land",
            "Bal art. 4.1274(2) · Rbk annex B, table 3a, col. 2 + table 1, col. 4",
            "leaching test (table 3a, col. 3) not covered; needs a cover layer"),
    UseCase("gbt_water", "Large-scale application in water",
            "Bal art. 4.1274(2) · Rbk annex B, table 3a, col. 2 + table 2, col. 4",
            "leaching test (table 3a, col. 3) not covered"),
)
# Use cases that are simple "every metal at or below these standard-soil limits" tests.
_LIMIT_TESTS: dict[str, tuple[str, ...]] = {
    "spread_fresh": ("spread_fresh",),
    "spread_land": ("spread_land",),
    "water_bed": ("water_matig",),
    "land_landbouw": ("aw2000",),
    "land_wonen": ("land_wonen",),
    "land_industrie": ("land_industrie",),
    "gbt_land": ("emissiearm", "land_industrie"),
    "gbt_water": ("emissiearm", "water_matig"),
}


def load_thresholds(path: str | Path = THRESHOLDS_CSV) -> pd.DataFrame:
    """The regulation table, indexed by lower-case metal symbol (cd, cu, ...)."""
    df = pd.read_csv(path, comment="#")
    df["krw_priority"] = df["krw_priority"].astype(str).str.lower() == "true"
    return df.set_index("metal")


def organic_matter_pct(corg_pct: float, factor: float) -> float:
    """Organic matter from organic carbon. The regulation wants organic matter (NEN 5754, loss on
    ignition); the lab reports organic carbon. `factor` is an assumption (config quality.corg_to_om)."""
    return corg_pct * factor


@dataclass(frozen=True)
class QualityAssessment:
    """Probabilities for one station at one time. `limiting`: per use case, the metal most likely to fail
    it on its own and that probability (None if no metal fails in any draw)."""

    station: str
    time_utc: datetime
    lutum_pct: float
    om_pct: float
    properties_from_lab: bool       # False: no lab lutum / organic carbon yet, standard soil assumed
    water_class: dict[str, float]
    land_class: dict[str, float]
    allowed: dict[str, float]
    limiting: dict[str, tuple[str, float] | None] = field(default_factory=dict)

    def most_likely(self, kind: str = "water") -> str:
        probs = self.water_class if kind == "water" else self.land_class
        return max(probs, key=probs.get)


class QualityAssessor:
    def __init__(self, thresholds: pd.DataFrame | None = None, n_draws: int = 4000,
                 corg_to_om: float = 2.0, seed: int | None = 0) -> None:
        self.table = thresholds if thresholds is not None else load_thresholds()
        self.n_draws = n_draws
        self.corg_to_om = corg_to_om
        self.rng = np.random.default_rng(seed)
        self._arrays: dict[tuple[str, ...], dict[str, np.ndarray]] = {}

    def _columns(self, metals: tuple[str, ...]) -> dict[str, np.ndarray]:
        """Table columns as arrays in the order of `metals` (cached: looked up for every estimate)."""
        arr = self._arrays.get(metals)
        if arr is None:
            missing = [m for m in metals if m not in self.table.index]
            if missing:
                raise KeyError(f"No thresholds for {missing}")
            t = self.table.loc[list(metals)]
            arr = {col: t[col].to_numpy(bool if col == "krw_priority" else float) for col in t.columns}
            self._arrays[metals] = arr
        return arr

    # -- soil-type correction ---------------------------------------------------------------------
    def correction_factors(self, metals: tuple[str, ...], lutum_pct: float, om_pct: float) -> np.ndarray:
        """Multiply a measured concentration by this to get the standard-soil concentration (bijlage G):
        G_standard = G_measured * (A + 25 B + 10 C) / (A + B lutum + C OM), lutum and OM at least 2%."""
        col = self._columns(tuple(metals))
        a, b, c = col["A"], col["B"], col["C"]
        lut, om = max(lutum_pct, MIN_PCT), max(om_pct, MIN_PCT)
        return (a + b * STANDARD_LUTUM_PCT + c * STANDARD_OM_PCT) / (a + b * lut + c * om)

    def measured_limit(self, metal: str, column: str, lutum_pct: float, om_pct: float) -> float:
        """A standard-soil limit expressed as a measured concentration for this lutum / OM (for charts)."""
        return float(self.table.at[metal, column]) / float(self.correction_factors((metal,), lutum_pct, om_pct)[0])

    # -- classification ---------------------------------------------------------------------------
    def assess(self, est: MetalEstimate, lutum_pct: float | None, corg_pct: float | None) -> QualityAssessment:
        from_lab = lutum_pct is not None and corg_pct is not None
        lutum = lutum_pct if lutum_pct is not None else STANDARD_LUTUM_PCT
        om = organic_matter_pct(corg_pct, self.corg_to_om) if corg_pct is not None else STANDARD_OM_PCT
        draws = self._sample(est)
        water, land, allowed, limiting = self.assess_draws(draws, est.metals, lutum, om)
        return QualityAssessment(est.station, est.time_utc, lutum, om, from_lab, water, land, allowed, limiting)

    def _sample(self, est: MetalEstimate) -> np.ndarray:
        """Joint draws in mg/kg dw, (n_draws, n_metals). Same distribution as `est.sample` (including the
        heavy-tailed error shape, `est.tail_df`), but via a Cholesky factor (faster than an eigen- or SVD
        decomposition each call)."""
        try:
            chol = np.linalg.cholesky(est.cov_log)
        except np.linalg.LinAlgError:                     # not positive definite (e.g. a zero variance)
            return est.sample(self.n_draws, self.rng)
        z = tail_draws(self.n_draws, len(est.metals), est.tail_df, self.rng)
        return np.exp(est.mean_log + z @ chol.T)

    def assess_draws(self, measured: np.ndarray, metals: tuple[str, ...], lutum_pct: float, om_pct: float):
        """`measured`: (n, n_metals) concentrations in mg/kg dw. Returns (water_class, land_class, allowed,
        limiting) as in `QualityAssessment`.

        Internally metal-major (n_metals, n): "every metal passes" is then an element-wise AND of a few
        rows, much faster than reducing over the short axis of an (n, 5) array."""
        metals = tuple(metals)
        lim = {k: v[:, None] for k, v in self._columns(metals).items()}           # (n_metals, 1)
        meas = np.ascontiguousarray(np.asarray(measured, float).T)
        std = meas * self.correction_factors(metals, lutum_pct, om_pct)[:, None]
        n = meas.shape[1]

        # class index per draw = number of (increasing) class limits exceeded by the worst metal
        water_n = np.bincount(_n_exceeded(std, lim, WATER_BOUNDS), minlength=len(WATER_CLASSES)) / n
        land_n = np.bincount(_n_exceeded(std, lim, LAND_BOUNDS), minlength=len(LAND_CLASSES)) / n
        water = {k: float(p) for k, p in zip(WATER_CLASSES, water_n)}
        land = {k: float(p) for k, p in zip(LAND_CLASSES, land_n)}

        allowed: dict[str, float] = {}
        limiting: dict[str, tuple[str, float] | None] = {}
        for uc, cols in _LIMIT_TESTS.items():
            ok_metal = std <= lim[cols[0]]
            for c in cols[1:]:
                ok_metal &= std <= lim[c]
            allowed[uc] = np.count_nonzero(np.logical_and.reduce(ok_metal, axis=0)) / n
            limiting[uc] = _worst(metals, ok_metal)
        ok_metal, ok_all = self._salt(meas, std, lim)
        allowed["spread_salt"] = np.count_nonzero(ok_all) / n
        limiting["spread_salt"] = _worst(metals, ok_metal)
        return water, land, {u.id: float(allowed[u.id]) for u in USE_CASES}, limiting

    @staticmethod
    def _salt(measured, std, lim):
        """Rbk B tabel 3c, tabelnoot 2: every substance at or below kolom 4 (measured concentrations), except
        that at most two non-priority substances may go up to 1.5x kolom 4; and nothing above kolom 5.
        Arrays are metal-major (n_metals, n)."""
        nonprio = ~lim["krw_priority"]
        base = lim["spread_salt"]
        over = measured > base
        within_allowance = measured <= base * SALT_ALLOWANCE
        ok_metal = (~over | (nonprio & within_allowance)) & (std <= lim["spread_salt_max"])
        n_using_allowance = (over & nonprio).sum(axis=0)
        return ok_metal, np.logical_and.reduce(ok_metal, axis=0) & (n_using_allowance <= SALT_MAX_ALLOWED)


def _n_exceeded(std: np.ndarray, lim: dict[str, np.ndarray], bounds: tuple[str, ...]) -> np.ndarray:
    """Per draw: how many of the (increasing) class limits the worst metal exceeds. `std`: (n_metals, n)."""
    out = np.zeros(std.shape[1], dtype=np.int64)
    for c in bounds:
        out += np.logical_or.reduce(std > lim[c], axis=0)
    return out


def _worst(metals: tuple[str, ...], ok_metal: np.ndarray) -> tuple[str, float] | None:
    """The metal failing most often on its own. `ok_metal`: (n_metals, n)."""
    fail = 1.0 - np.count_nonzero(ok_metal, axis=1) / ok_metal.shape[1]
    i = int(np.argmax(fail))
    return (metals[i], float(fail[i])) if fail[i] > 0 else None
