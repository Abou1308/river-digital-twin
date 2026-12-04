"""Final check on the untouched test period: old soft sensor vs. the one with this round's changes.

Changes (chosen on 2018-2020 only, analysis/10 and the gross-error rule in kalman.py):
  - lab values more than 10x above or below the station's normal value are ignored (reject_factor=10)
  - the link between the lab errors of the five metals is capped at 0.6 (noise_corr_cap=0.6)
Fit on everything before 2021-01-01, then 2021-2024 (period eval_primary) is streamed with a 14-day lab
delay; every lab result is predicted before it is known. Run once; do not tune on this result.

Usage: python analysis/11_final_test.py [config.yaml] -> analysis/results/11_final_test.txt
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
FIT_END = cfg.periods.train_end
TEST_END = cfg.periods.replay_end
Z90 = 1.6448536269514722
VERSIONS = {
    "old (before changes)": dict(reject_factor=np.inf, noise_corr_cap=None),
    "only ignore 10x values": dict(reject_factor=10.0, noise_corr_cap=None),
    "only metal-link cap": dict(reject_factor=np.inf, noise_corr_cap=0.6),
    "new (both changes)": dict(reject_factor=10.0, noise_corr_cap=0.6),
}
pd.set_option("display.width", 250)

readings = load_readings(cfg.data_dir, end=TEST_END)
mt = load_model_table(cfg.data_dir)
mt = mt[mt.station.isin(["eijsden", "lobith"])]
train = build_table(mt[mt.period == "training"], readings[readings.time_utc < FIT_END], METALS, FEATS, True)
test = build_table(mt[mt.period == "eval_primary"],
                   readings[readings.time_utc >= FIT_END - max_window(FEATS) - pd.Timedelta(days=1)],
                   METALS, FEATS, training=False)
print(f"fit: {len(train)} samples before {FIT_END.date()}, test: {len(test)} samples to {TEST_END.date()}")

rows = []
for name, kw in VERSIONS.items():
    s = make_soft_sensor("kalman", METALS, FEATS, lab_delay_d=DELAY, **kw)
    s.fit(train, FIT_END)
    for _, r in test.iterrows():
        for m in METALS:
            if pd.notna(r[m]):
                s.assimilate(r.station, r.sample_time_utc, m, r[m], False, features={k: r[k] for k in FEATS},
                             available_utc=r.sample_time_utc + pd.Timedelta(days=DELAY))
    for idx, r in test.iterrows():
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
order = list(VERSIONS)

print("\n=== Median absolute % error on the test period (2021-2024)")
tab = P.pivot_table(index="set", columns=["station", "metal"], values="ape", aggfunc="median").reindex(order)
tab["mean"] = tab.mean(axis=1)
print(tab.round(1).to_string())

print("\n=== Summary (averaged over the 10 station/metal combinations)")
summ = P.groupby(["set", "station", "metal"]).agg(ape=("ape", "median"), abs_log=("abs_log", "mean"),
                                                  cov=("in90", "mean")).groupby("set").mean().reindex(order)
summ["cov"] *= 100
summ.columns = ["median % error", "mean |log error|", "90% coverage %"]
print(summ.round(3).to_string())

print("\n=== Sample by sample against the old model: change in |log error| (negative = better),"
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
    print(f"  {name:24s} {diff.mean():+.4f}  [{lo:+.4f}, {hi:+.4f}]  better on {(diff < 0).mean():.0%} of results -> {v}")

print("\n=== Lab values the 10x rule ignores in the test period")
P0 = P[P.set == order[0]].copy()
med = {(st, m): train.loc[train.station == st, m].median() for st in ["eijsden", "lobith"] for m in METALS}
P0["ratio"] = [o / med[(st, m)] for o, st, m in zip(P0.obs, P0.station, P0.metal)]
g = P0[(P0.ratio > 10) | (P0.ratio < 0.1)]
print(g[["time", "station", "metal", "obs", "ratio"]].round(2).to_string(index=False) if len(g) else "  none")
