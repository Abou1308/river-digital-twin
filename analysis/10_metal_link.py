"""How strongly should the soft sensor link the lab errors of the five metals?

All five metals come from the same lab sample. When the sample holds more fine mud, all of them come out
higher than expected by about the same percentage, so the model learns that the metals' surprises move
together (noise correlation, fitted ~0.9 or more). Trusted that strongly, it over-reads differences between
metals: at Lobith in spring 2020 one high copper result (126) next to a low nickel result pushed the copper
estimate to ~155, and normal copper results (~53) for two months were explained away as "a clean sample".

Here the correlation is capped at different strengths (KalmanSoftSensor noise_corr_cap; None = as fitted)
and scored on the analysis/05 split: fit before 2018, validate 2018-2020 with a 14-day lab delay.
Plus a sample-by-sample comparison with the current model and the Lobith copper estimates of spring 2020.

Usage: python analysis/10_metal_link.py [config.yaml] -> analysis/results/10_metal_link.txt
"""
import sys
import warnings

import numpy as np
import pandas as pd

from rdt.config import load_config
from rdt.data import load_model_table, load_readings
from rdt.features import max_window
from rdt.softsensor import build_table, make_soft_sensor

warnings.filterwarnings("ignore")
cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
METALS = list(cfg.softsensor.metals)
FEATS = tuple(cfg.softsensor.features)
DELAY = cfg.softsensor.lab_delay_d
VAL_START = pd.Timestamp("2018-01-01", tz="UTC")
VAL_END = cfg.periods.train_end
Z90 = 1.6448536269514722
CAPS = {"current (as fitted)": None, "cap 0.8": 0.8, "cap 0.6": 0.6, "cap 0.3": 0.3, "off (0)": 0.0}
pd.set_option("display.width", 250)

readings = load_readings(cfg.data_dir, end=VAL_END)
mt = load_model_table(cfg.data_dir)
mt = mt[mt.station.isin(["eijsden", "lobith"]) & (mt.period == "training")]
train = build_table(mt[mt.sample_time_utc < VAL_START], readings[readings.time_utc < VAL_START], METALS, FEATS, True)
val = build_table(mt[mt.sample_time_utc >= VAL_START],
                  readings[readings.time_utc >= VAL_START - max_window(FEATS) - pd.Timedelta(days=1)],
                  METALS, FEATS, training=False)
print(f"fit: {len(train)} samples before {VAL_START.date()}, validate: {len(val)} samples to {VAL_END.date()}")

rows = []
for name, cap in CAPS.items():
    s = make_soft_sensor("kalman", METALS, FEATS, lab_delay_d=DELAY, noise_corr_cap=cap)
    s.fit(train, VAL_START)
    if cap is None:
        for st in ["eijsden", "lobith"]:
            R = s.diagnostics[st]["R"].to_numpy()
            sd = np.sqrt(np.diag(R))
            c = R / np.outer(sd, sd)
            print(f"  fitted link between metals at {st}: {c[np.triu_indices(len(METALS), 1)].mean():.2f} on average"
                  f" (range {c[np.triu_indices(len(METALS), 1)].min():.2f}-{c[np.triu_indices(len(METALS), 1)].max():.2f})")
    for _, r in val.iterrows():
        for m in METALS:
            if pd.notna(r[m]):
                s.assimilate(r.station, r.sample_time_utc, m, r[m], False, features={k: r[k] for k in FEATS},
                             available_utc=r.sample_time_utc + pd.Timedelta(days=DELAY))
    for idx, r in val.iterrows():
        est = s.predict(r.station, r.sample_time_utc, {k: r[k] for k in FEATS}, as_of=r.sample_time_utc)
        sd = est.sd_log()
        for i, m in enumerate(METALS):
            if pd.notna(r[m]):
                rows.append(dict(set=name, sample=idx, time=r.sample_time_utc, station=r.station, metal=m,
                                 obs=r[m], mu=est.mean_log[i], sd=sd[m]))

P = pd.DataFrame(rows)
P["ape"] = np.abs(np.exp(P.mu) - P.obs) / P.obs * 100
P["abs_log"] = np.abs(P.mu - np.log(P.obs))
P["in90"] = np.abs(np.log(P.obs) - P.mu) <= Z90 * P.sd
order = list(CAPS)

print("\n=== Median absolute % error on validation (2018-2020)")
tab = P.pivot_table(index="set", columns=["station", "metal"], values="ape", aggfunc="median").reindex(order)
tab["mean"] = tab.mean(axis=1)
print(tab.round(1).to_string())

print("\n=== Summary (averaged over the 10 station/metal combinations)")
summ = P.groupby(["set", "station", "metal"]).agg(ape=("ape", "median"), abs_log=("abs_log", "mean"),
                                                  cov=("in90", "mean")).groupby("set").mean().reindex(order)
summ["cov"] *= 100
summ.columns = ["median % error", "mean |log error|", "90% coverage %"]
print(summ.round(3).to_string())

print("\n=== Sample by sample against the current model: change in |log error| (negative = better),"
      " bootstrap 95% over lab samples")
rng = np.random.default_rng(0)
key = ["sample", "metal"]
b = P[P.set == order[0]].set_index(key).abs_log
for name in order[1:]:
    diff = (P[P.set == name].set_index(key).abs_log - b).dropna()
    per = diff.groupby(level="sample").agg(["sum", "count"]).to_numpy()
    boot = [per[i][:, 0].sum() / per[i][:, 1].sum() for i in (rng.integers(0, len(per), len(per)) for _ in range(5000))]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    v = "better" if hi < 0 else "worse" if lo > 0 else "within noise"
    print(f"  {name:20s} {diff.mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]  better on {(diff < 0).mean():.0%} of results -> {v}")

print("\n=== Lobith copper, spring 2020 (mg/kg): lab result and each version's estimate before the result was known")
sp = P[(P.station == "lobith") & (P.metal == "cu") & (P.time > "2020-03-01") & (P.time < "2020-07-15")]
w = sp.pivot_table(index="time", columns="set", values="mu").reindex(columns=order)
w = np.exp(w)
w.insert(0, "lab", sp.groupby("time").obs.first())
w.index = w.index.date
print(w.round(0).to_string())
