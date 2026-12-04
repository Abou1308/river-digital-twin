"""Does the river's state (rising / falling water, time since the last flood) improve the Kalman soft sensor?

Same split and scoring as analysis/05 (the 2021-2024 test period is not touched):
    fit on        training lab samples before 2018-01-01
    validate on   training lab samples 2018-2020, lab results known after `lab_delay_d` days

New inputs, all derived from the station's own discharge sensor (no new data source, see docs/DATA_SOURCES.md):
    q_trend        mean discharge of the last 24 h / mean of the 24 h before that  (> 1: water rising)
                   Not covered by the base inputs: those only see the last 24 h and 7 d, not the day before.
    q_rising       2 if q_trend > 1.05 (rising more than 5% per day), else 1      (a yes/no switch)
    since_flood    days since discharge last exceeded the station's flood level, + 1 (capped at 366)
                   flood level = 90th percentile of discharge in the fit period (< 2018), per station
The model takes ln of every input: ln(q_trend) = trend, ln(q_rising) = 0 / 0.69, ln(since_flood) = ln(days + 1).

Physical idea: on the rising side of a flood the river first washes out fine, more polluted sediment
(hysteresis); after a long calm period polluted sediment that settled on the bed is stirred up again.

Besides the average errors, each input set is compared with base *sample by sample* (same lab results):
the difference in |log error| with a bootstrap 95% interval (resampling whole lab samples). If that interval
contains 0, the difference is within noise.

Usage: python analysis/08_river_state.py [config.yaml]  -> analysis/results/08_river_state.txt
"""
import sys
import warnings

import numpy as np
import pandas as pd

from rdt.config import load_config
from rdt.data import load_model_table, load_readings
from rdt.data.cleaning import apply_arrival_rules
from rdt.features import max_window
from rdt.softsensor import build_table, make_soft_sensor

warnings.filterwarnings("ignore")
cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
METALS = cfg.softsensor.metals
BASE = tuple(cfg.softsensor.features)
DELAY = cfg.softsensor.lab_delay_d
VAL_START = pd.Timestamp("2018-01-01", tz="UTC")
VAL_END = cfg.periods.train_end
STATIONS = ["eijsden", "lobith"]
Z90 = 1.6448536269514722
DAY = np.int64(86_400 * 10**9)
RISING = 1.05
CAP_D = 365

HYDRO = ("q_trend", "q_rising", "since_flood")
FEATURE_SETS = {
    "base": BASE,
    "+trend": BASE + ("q_trend",),
    "+rising": BASE + ("q_rising",),
    "+since_flood": BASE + ("since_flood",),
    "+river_state": BASE + HYDRO,
}

# --- discharge per station (arrival rules only: the same cleaning live and offline) -------------------------
readings = load_readings(cfg.data_dir, end=VAL_END)
q = apply_arrival_rules(readings[readings.sensor_id.isin([f"{s}_discharge" for s in STATIONS])])
series = {}
for s in STATIONS:
    g = q[q.sensor_id == f"{s}_discharge"].sort_values("time_utc")
    t = g.time_utc.astype("int64").to_numpy()
    v = g.value.to_numpy(float)
    flood = np.percentile(v[t < VAL_START.value], 90)          # fit period only
    series[s] = dict(t=t, cum=np.concatenate([[0.0], np.cumsum(v)]), flood=flood,
                     flood_t=t[v > flood])
    print(f"{s}: {len(t)} discharge readings, flood level {flood:.0f} m3/s (90th percentile before 2018)")


def window_mean(s: dict, t0: int, t1: int) -> float:
    """Mean discharge of readings with t0 < time <= t1."""
    i, j = np.searchsorted(s["t"], [t0, t1], side="right")
    return (s["cum"][j] - s["cum"][i]) / (j - i) if j > i else np.nan


def river_state(station: str, when: pd.Timestamp) -> dict[str, float]:
    s, t = series[station], when.value
    trend = window_mean(s, t - DAY, t) / window_mean(s, t - 2 * DAY, t - DAY)
    k = np.searchsorted(s["flood_t"], t, side="right")
    days = CAP_D if k == 0 else min((t - s["flood_t"][k - 1]) / DAY, CAP_D)
    return {"q_trend": trend, "q_rising": 2.0 if trend > RISING else 1.0, "since_flood": days + 1.0}


def add_river_state(table: pd.DataFrame) -> pd.DataFrame:
    extra = pd.DataFrame([river_state(r.station, r.sample_time_utc) for r in table.itertuples()],
                         index=table.index)
    return pd.concat([table, extra], axis=1)


# --- tables ----------------------------------------------------------------------------------------------
mt = load_model_table(cfg.data_dir)
mt = mt[mt.station.isin(STATIONS) & (mt.period == "training")]
train = add_river_state(build_table(mt[mt.sample_time_utc < VAL_START], readings[readings.time_utc < VAL_START],
                                    METALS, BASE, training=True))
val = add_river_state(build_table(mt[mt.sample_time_utc >= VAL_START],
                                  readings[readings.time_utc >= VAL_START - max_window(BASE) - pd.Timedelta(days=1)],
                                  METALS, BASE, training=False))
print(f"\nfit: {len(train)} samples before {VAL_START.date()}, validate: {len(val)} samples "
      f"{VAL_START.date()}..{VAL_END.date()}, lab delay {DELAY:g} d")
for name, tab in (("fit", train), ("validate", val)):
    print(f"  {name:8s} rising at {(tab.q_rising == 2).mean():4.0%} of samples, median days since flood "
          f"{tab.since_flood.median() - 1:.0f}, q_trend missing {tab.q_trend.isna().mean():.0%}")

# --- correlation of the new inputs with what the base model leaves unexplained is shown by the fit below --
rows = []
for fs, feats in FEATURE_SETS.items():
    s = make_soft_sensor("kalman", METALS, feats, lab_delay_d=DELAY)
    s.fit(train, VAL_START)
    for _, r in val.iterrows():
        for m in METALS:
            if pd.notna(r[m]):
                s.assimilate(r.station, r.sample_time_utc, m, r[m], False, features={k: r[k] for k in feats},
                             available_utc=r.sample_time_utc + pd.Timedelta(days=DELAY))
    for idx, r in val.iterrows():
        est = s.predict(r.station, r.sample_time_utc, {k: r[k] for k in feats}, as_of=r.sample_time_utc)
        sd = est.sd_log()
        for i, m in enumerate(METALS):
            if pd.notna(r[m]):
                rows.append(dict(set=fs, sample=idx, station=r.station, metal=m, obs=r[m],
                                 mu=est.mean_log[i], sd=sd[m]))

P = pd.DataFrame(rows)
P["ape"] = np.abs(np.exp(P.mu) - P.obs) / P.obs * 100
P["abs_log"] = np.abs(P.mu - np.log(P.obs))
P["in90"] = np.abs(np.log(P.obs) - P.mu) <= Z90 * P.sd
order = list(FEATURE_SETS)
pd.set_option("display.width", 250)

print("\n=== Median absolute % error on validation (2018-2020)")
tab = P.pivot_table(index="set", columns=["station", "metal"], values="ape", aggfunc="median").reindex(order)
tab["mean"] = tab.mean(axis=1)
print(tab.round(1).to_string())

print("\n=== Summary per input set (averaged over the 10 station/metal combinations)")
summ = P.groupby(["set", "station", "metal"]).agg(ape=("ape", "median"), abs_log=("abs_log", "mean"),
                                                  cov=("in90", "mean")).groupby("set").mean().reindex(order)
summ["cov"] *= 100
summ.columns = ["median % error", "mean |log error|", "90% coverage %"]
print(summ.round(3).to_string())

print("\n=== Sample by sample against base: change in |log error| (negative = better), bootstrap 95% interval")
rng = np.random.default_rng(0)
key = ["sample", "metal"]
b = P[P.set == "base"].set_index(key).abs_log
for fs in order[1:]:
    diff = (P[P.set == fs].set_index(key).abs_log - b).dropna()
    d = diff.to_numpy()
    # Resample whole lab samples: the 5 metals of one sample share its day and river state, so they are
    # not independent results.
    per_sample = diff.groupby(level="sample").agg(["sum", "count"]).to_numpy()
    boot = []
    for _ in range(5000):
        pick = per_sample[rng.integers(0, len(per_sample), len(per_sample))]
        boot.append(pick[:, 0].sum() / pick[:, 1].sum())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    verdict = "better" if hi < 0 else "worse" if lo > 0 else "within noise"
    print(f"  {fs:13s} {d.mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]  better on {(d < 0).mean():.0%} of results -> {verdict}")
