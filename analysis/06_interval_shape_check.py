"""Is the twin honest at every range width, not only at 90%? (eval_primary 2021-2024)

Question: when the twin says "I'm p% sure the lab result will be in this range", is the lab result inside
that range p% of the time? Checked at p = 50, 80, 90, 95, 99%: narrow ranges test the everyday misses,
wide ranges the rare big misses, which decide class probabilities near 0 / 100% on the dashboard.

Setup as in analysis/04: fitted on training (2012-2020); each prediction uses only the lab results that had
arrived `delay` days after sampling, before the sample time.

Two error shapes, both with the same 90% range:
  normal   bell curve in log space (the twin before the heavy-tail change, `heavy_tails=False`)
  t        Student-t in log space, tail weight fitted per station on training only (the twin now)
Result when this was added (14 d delay, pooled): normal 52/79/87/92/96% inside, far-high misses
(above the 99.5th percentile) 2.0% instead of 0.5%; with t the 95% and 99% ranges come close to target
and the 50% range becomes a little too narrow.

Usage: python analysis/06_interval_shape_check.py [config.yaml]
"""
import sys
import warnings

import numpy as np
import pandas as pd

from rdt.config import load_config
from rdt.data import load_model_table, load_readings
from rdt.features import max_window
from rdt.softsensor import KalmanSoftSensor, build_table
from rdt.softsensor.estimate import tail_quantile

warnings.filterwarnings("ignore")
cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
METALS, FEATS = cfg.softsensor.metals, cfg.softsensor.features
DELAYS = cfg.softsensor.eval_lab_delays_d
cut = cfg.periods.train_end
LEVELS = [0.50, 0.80, 0.90, 0.95, 0.99]
SHAPES = {"normal": False, "t": True}

mt = load_model_table(cfg.data_dir)
mt = mt[mt.station.isin(["eijsden", "lobith"])]
readings = load_readings(cfg.data_dir, end=cfg.periods.replay_end)
train = build_table(mt[mt.period == "training"], readings[readings.time_utc < cut], METALS, FEATS, training=True)
test = build_table(mt[mt.period == "eval_primary"],
                   readings[readings.time_utc >= cut - max_window(FEATS) - pd.Timedelta(days=1)], METALS, FEATS,
                   training=False)

rows = []
for shape, heavy in SHAPES.items():
    for delay in DELAYS:
        s = KalmanSoftSensor(METALS, FEATS, heavy_tails=heavy)
        s.fit(train, cut)
        if delay == DELAYS[0]:
            print(f"{shape}: tail_df per station (None = normal): "
                  + ", ".join(f"{st} {d['tail_df'] if d['tail_df'] is None else round(d['tail_df'], 1)}"
                              for st, d in s.diagnostics.items()))
        for _, r in test.iterrows():
            f = {k: r[k] for k in FEATS}
            for m in METALS:
                if pd.notna(r[m]):
                    s.assimilate(r.station, r.sample_time_utc, m, r[m], False, features=f,
                                 available_utc=r.sample_time_utc + pd.Timedelta(days=delay))
        for _, r in test.iterrows():
            est = s.predict(r.station, r.sample_time_utc, {k: r[k] for k in FEATS}, as_of=r.sample_time_utc)
            sd = est.sd_log()
            for i, m in enumerate(METALS):
                if pd.notna(r[m]):
                    # position of the lab result in the twin's predicted distribution, as a quantile-scale z
                    rows.append(dict(shape=shape, delay_d=delay, station=r.station, metal=m,
                                     z=(np.log(r[m]) - est.mean_log[i]) / sd[m], df=est.tail_df))

Z = pd.DataFrame(rows)
pd.set_option("display.width", 220)


def coverage(g: pd.DataFrame) -> pd.Series:
    z, df = g.z.to_numpy(), g.df.iloc[0]
    df = None if pd.isna(df) else float(df)
    out = {f"{int(p * 100)}%": 100 * np.mean(np.abs(z) <= tail_quantile(0.5 + p / 2, df)) for p in LEVELS}
    out["far high (target 0.5)"] = 100 * np.mean(z > tail_quantile(0.995, df))
    out["far low (target 0.5)"] = 100 * np.mean(z < tail_quantile(0.005, df))
    out["n"] = len(z)
    return pd.Series(out)


def by(keys):
    # tail_df differs per station, so compute per station first, then pool weighted by n
    per = Z.groupby(keys + ["station"]).apply(coverage).reset_index()
    cols = [c for c in per.columns if c not in keys + ["station", "n"]]
    return per.groupby(keys).apply(lambda g: pd.Series({c: np.average(g[c], weights=g.n) for c in cols}
                                                       | {"n": g.n.sum()}))


print("\n=== Share of lab results inside the twin's p% range, both stations and all metals (%)")
print("Targets: 50 / 80 / 90 / 95 / 99; 'far high/low' = beyond the 99.5th / 0.5th percentile\n")
print(by(["shape", "delay_d"]).round(1).to_string())

print("\n=== Per station and metal, 14 d delay")
g14 = Z[Z.delay_d == 14]
print(g14.groupby(["shape", "station", "metal"]).apply(coverage).round(1).to_string())
