"""Words and tables on the dashboard: summaries, verdicts, the accuracy scoreboard and the sampling
advice. Data in, strings / table rows out."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from rdt.quality import USE_CASES, QualityAssessment
from rdt.state import Alert, LabComparison

# --- names -----------------------------------------------------------------------------------------

# Display names of the reference models (config `softsensor.reference`), see rdt/softsensor/baselines.py.
REFERENCE_NAMES = {"ridge_log": "regression model", "persistence": "last lab value"}

USE_CASE_LABELS = {u.id: u.label for u in USE_CASES}
USE_CASE_SOURCES = {u.id: u.legal for u in USE_CASES}

# The two use-case charts: uses in water and uses on land (use case id -> short name on the chart; the
# full name and legal rule are in the hover).
WATER_USES = {"water_bed": "On the water bed", "spread_fresh": "Spread in fresh water",
              "spread_salt": "Spread in salt water", "gbt_water": "Large-scale fill in water"}
LAND_USES = {"land_landbouw": "Farmland / nature", "land_wonen": "Residential land",
             "land_industrie": "Industrial land", "spread_land": "Spread on nearby land",
             "gbt_land": "Large-scale fill on land"}

# Options of the "Colour the map by" dropdown: value -> label.
QUALITY_VIEWS = {"water": "Water-bed class", "land": "Land class",
                 **{use_id: f"Allowed: {label}" for use_id, label in USE_CASE_LABELS.items()}}

USE_CASE_NOTE = ("Chance that a lab sample of the suspended sediment taken on this day would meet the metal limits "
                 "(Cd, Cu, Ni, Pb, Zn only) of the Dutch Soil Quality Regulation 2022 (Rbk) and Environmental "
                 "Activities Decree (Bal). A real batch is also tested for other substances, so 'likely' is "
                 "necessary, not sufficient. Rules per use case: docs/DREDGING_THRESHOLDS.md.")

VERDICT_TEXT = {"likely": "yes", "uncertain": "not sure", "unlikely": "no"}


def reference_name(kind: str | None) -> str:
    if not kind:
        return "reference"
    return REFERENCE_NAMES.get(kind, kind)


def format_concentration(value: float) -> str:
    """A concentration in mg/kg with sensible digits: 2,186 · 56 · 4.2 · 0.6."""
    if value >= 10:
        return f"{value:,.0f}"
    return f"{value:,.1f}"


def probability_verdict(p: float) -> str:
    """'likely' (90% or more), 'unlikely' (10% or less) or 'uncertain'."""
    if p >= 0.9:
        return "likely"
    if p <= 0.1:
        return "unlikely"
    return "uncertain"


def plural(n: int, word: str) -> str:
    """'1 day', '2 days'."""
    if n == 1:
        return f"{n} {word}"
    return f"{n} {word}s"


# --- alerts --------------------------------------------------------------------------------------

RECENT_ALERTS = timedelta(days=30)


def alerts_until(alerts: list[Alert], day_end: datetime) -> list[Alert]:
    """Alerts the twin had raised before `day_end`, newest first."""
    raised = [a for a in alerts if a.raised_utc < day_end]
    return sorted(raised, key=lambda a: a.raised_utc, reverse=True)


def alert_light(alerts: list[Alert], day_end: datetime) -> tuple[str, str]:
    """(text, css class) of the alert light: red with a count when warnings were raised in the 30 days
    before `day_end`, green otherwise. Info alerts (e.g. the class got better) only go to the log."""
    window_start = day_end - RECENT_ALERTS
    recent_warnings = [a for a in alerts if a.severity != "info" and window_start <= a.raised_utc < day_end]
    if recent_warnings:
        return f"{plural(len(recent_warnings), 'alert')} in the last 30 days", "light red"
    return "No alerts", "light green"


# --- accuracy: twin vs reference, over the lab results received so far ---------------------------------

def comparison_table(comparisons: list[LabComparison]) -> pd.DataFrame:
    """One row per usable lab result (reference prediction known, not censored, above zero), with the
    % error of the twin and of the reference, sorted by sample time."""
    usable = [c for c in comparisons if c.reference_median is not None and not c.censored and c.observed > 0]
    df = pd.DataFrame([{"time": c.time_utc, "metal": c.metal, "observed": c.observed,
                        "twin": c.predicted_median, "reference": c.reference_median,
                        "lower": c.lower, "upper": c.upper} for c in usable])
    if df.empty:
        return df
    df["twin_error"] = (df["twin"] - df["observed"]).abs() / df["observed"] * 100
    df["reference_error"] = (df["reference"] - df["observed"]).abs() / df["observed"] * 100
    df["twin_closer"] = df["twin_error"] < df["reference_error"]
    df["inside_range"] = (df["observed"] >= df["lower"]) & (df["observed"] <= df["upper"])
    return df.sort_values("time")


def accuracy_verdict(twin_error: float, reference_error: float, ref_name: str) -> str:
    """A running tally, not a significance test (see analysis/04_soft_sensor_evaluation.py)."""
    if abs(twin_error - reference_error) < 1:
        return "about equal"
    if twin_error < reference_error:
        return "twin better"
    return f"{ref_name} better"


def scoreboard_rows(comparisons: list[LabComparison], metals: tuple[str, ...],
                    ref_name: str = "reference") -> list[dict[str, str]]:
    """Per metal: each lab result compared with what the twin and the reference predicted for the sample
    time, before the result was known."""
    df = comparison_table(comparisons)
    rows = []
    for metal in metals:
        results = df[df["metal"] == metal] if not df.empty else df
        if results.empty:
            rows.append({"metal": metal.upper(), "twin error (median)": "no lab results yet"})
            continue
        twin_error = results["twin_error"].median()
        reference_error = results["reference_error"].median()
        rows.append({
            "metal": metal.upper(),
            "twin error (median)": f"{twin_error:.1f}%",
            f"{ref_name} error (median)": f"{reference_error:.1f}%",
            "twin closer": f"{results['twin_closer'].mean() * 100:.0f}% of results",
            "inside twin's 90% range": f"{results['inside_range'].mean() * 100:.0f}%",
            "verdict": accuracy_verdict(twin_error, reference_error, ref_name),
        })
    return rows


def table_columns(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """DataTable columns: every key that appears in the rows, in order of first appearance."""
    names: list[str] = []
    for row in rows:
        for name in row:
            if name not in names:
                names.append(name)
    return [{"name": name, "id": name} for name in names]


# --- quality classes ------------------------------------------------------------------------------------

def class_summary(q: QualityAssessment | None) -> str:
    if q is None:
        return "No estimate yet for this day."
    water, land = q.most_likely("water"), q.most_likely("land")
    return (f"Most likely in water: '{water}' ({q.water_class[water]:.0%} chance). "
            f"On land: '{land}' ({q.land_class[land]:.0%} chance).")


def quality_summary(q: QualityAssessment | None, property_window: int, corg_to_om: float) -> str:
    """How the classes were reached: time, most likely classes and the soil-type correction used."""
    if q is None:
        return "No assessment yet: waiting for the first estimate."
    water, land = q.most_likely("water"), q.most_likely("land")
    if q.properties_from_lab:
        basis = f"median of the last {property_window} lab results, organic matter = {corg_to_om:g} x organic carbon"
    else:
        basis = "no lab results yet: standard soil assumed"
    return (f"{q.time_utc:%Y-%m-%d %H:%M} UTC · most likely water-bed class: {water} ({q.water_class[water]:.0%}) · "
            f"land class: {land} ({q.land_class[land]:.0%}) · soil-type correction with "
            f"{q.lutum_pct:.0f}% clay (<2 µm), {q.om_pct:.0f}% organic matter ({basis}).")


# --- lab-sampling advice ------------------------------------------------------------------------------

def sampling_advice(policy, q: QualityAssessment | None, now: datetime | None,
                    last_sample: datetime | None) -> tuple[str, str, str, str]:
    """(headline, explanation, css class, hover text with the rule) for the "take a lab sample now?" box.
    `last_sample`: sample time of the newest lab result received (samples at the lab are not yet known)."""
    if policy is None or now is None:
        return "", "", "advice hidden", ""
    recommendation = policy.recommend(now, q, last_sample)
    if last_sample is None:
        since = "no lab result yet"
    else:
        since = f"last lab sample {(now - last_sample).days} days ago"
    rule = (f"Rule: advise a sample when the twin is less than {policy.confidence:.0%} sure of the water-bed "
            f"class, or when the newest lab sample is {policy.max_gap.days} days old.")
    reason = recommendation.reason[0].upper() + recommendation.reason[1:]
    body = f"{reason} · {since}"
    if recommendation.sample:
        return "Lab sample recommended", body, "advice go", rule
    return "No lab sample needed now", body, "advice ok", rule
