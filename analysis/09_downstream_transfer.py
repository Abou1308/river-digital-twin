"""Can the upstream soft sensor estimate metals where the dredging happens, downstream?

    Lobith (Rhine)   --> Kampen (IJssel)            about 125 km
    Eijsden (Maas)   --> Keizersveer (Bergsche Maas) about 230 km

Keizersveer and Kampen have no sensors, only a lab sample about every 3 months. For each of those lab samples
we compare ways to guess the result (all on the log scale, scored as in analysis/05):

    previous        the previous downstream lab result (what you know without the twin)
    average         mean of the downstream lab results before 2018
    upstream lag L  upstream soft-sensor estimate L days earlier + a fixed upstream->downstream offset
    upstream 30d    mean of the daily upstream estimates over the 30 days before the sample (+ offset):
                    sediment collected downstream is a mix of what passed over weeks, not one moment

The upstream estimates are causal: the Kalman soft sensor fitted on upstream samples before 2015, then run
day by day from 2015, each day using only lab results already returned (14-day delay). The offset
(downstream minus upstream, per metal) is learned on downstream samples of 2015-2017, where the upstream
estimates are causal too. (A first version fitted the soft sensor up to 2018 and learned the offset on
2012-2017 estimates that were not causal and ran ~1.5x too high for Cu; the offset then was wrong.)
Scores are for 2018-2020 (the 2021+ test period is not touched). Few downstream samples exist, so
intervals are wide.

Usage: python analysis/09_downstream_transfer.py [config.yaml] -> analysis/results/09_downstream_transfer.txt
"""
import sys
import warnings

import numpy as np
import pandas as pd

from rdt.config import load_config
from rdt.data import load_model_table, load_readings
from rdt.softsensor import build_table, make_soft_sensor

warnings.filterwarnings("ignore")
cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
METALS = list(cfg.softsensor.metals)
FEATS = tuple(cfg.softsensor.features)
DELAY = pd.Timedelta(days=cfg.softsensor.lab_delay_d)
FIT_END = pd.Timestamp("2018-01-01", tz="UTC")          # end of everything learned; scoring starts here
SENSOR_END = pd.Timestamp("2015-01-01", tz="UTC")       # soft sensor fitted before, run causally after
VAL_END = cfg.periods.train_end
PAIRS = {"kampen": "lobith", "keizersveer": "eijsden"}
LAGS = [0, 1, 2, 3, 5, 7, 14]
pd.set_option("display.width", 250)

readings = load_readings(cfg.data_dir, end=VAL_END)

# --- downstream lab results (as delivered) ------------------------------------------------------------------
down = {}
for st in PAIRS:
    lab = readings[readings.sensor_id.isin([f"{st}_spm_{m}" for m in METALS])].copy()
    lab["metal"] = lab.sensor_id.str.rsplit("_", n=1).str[1]
    w = lab.pivot_table(index="time_utc", columns="metal", values="value", aggfunc="first")
    down[st] = np.log(w[w > 0])[METALS]
    print(f"{st}: {len(w)} lab samples ({(w.index < FIT_END).sum()} before 2018, {(w.index >= FIT_END).sum()} in 2018-2020)")

# --- daily causal upstream estimates ----------------------------------------------------------------------
mt = load_model_table(cfg.data_dir)
mt = mt[mt.station.isin(PAIRS.values()) & (mt.period == "training")]
train = build_table(mt[mt.sample_time_utc < SENSOR_END], readings[readings.time_utc < SENSOR_END], METALS, FEATS,
                    True)
labs = build_table(mt, readings, METALS, FEATS, training=False)
s = make_soft_sensor("kalman", METALS, FEATS, lab_delay_d=DELAY.days)
s.fit(train, SENSOR_END)
for _, r in labs[labs.sample_time_utc >= SENSOR_END].iterrows():
    for m in METALS:
        if pd.notna(r[m]):
            s.assimilate(r.station, r.sample_time_utc, m, r[m], False, features={k: r[k] for k in FEATS},
                         available_utc=r.sample_time_utc + DELAY)

start = min(d.index.min() for d in down.values()).normalize() - pd.Timedelta(days=45)
days = pd.date_range(max(start, pd.Timestamp("2012-02-01", tz="UTC")), VAL_END, freq="D") + pd.Timedelta(hours=12)
up = {}
for st in PAIRS.values():
    q = pd.DataFrame({"sample_time_utc": days, "station": st, "period": "training"})
    for m in METALS:
        q[m] = np.nan
    f = build_table(q, readings, METALS, FEATS, training=False)
    rows = []
    for _, r in f.iterrows():
        t = r.sample_time_utc
        try:
            est = s.predict(st, t, {k: r[k] for k in FEATS}, as_of=t)
            rows.append(est.mean_log)
        except Exception:
            rows.append(np.full(len(METALS), np.nan))
    up[st] = pd.DataFrame(rows, index=f.sample_time_utc.to_numpy(), columns=METALS)
    print(f"{st}: {up[st].notna().all(axis=1).sum()} daily estimates")


def upstream_at(st_up: str, times: pd.DatetimeIndex, lag_d: int | None) -> pd.DataFrame:
    """Upstream daily estimate `lag_d` days before each time, or the 30-day mean when lag_d is None."""
    u = up[st_up]
    out = []
    for t in times:
        if lag_d is None:
            out.append(u[(u.index <= t) & (u.index > t - pd.Timedelta(days=30))].mean())
        else:
            i = u.index.searchsorted(t - pd.Timedelta(days=lag_d), side="right") - 1
            out.append(u.iloc[i] if i >= 0 else pd.Series(np.nan, index=METALS))
    return pd.DataFrame(out, index=times)


# --- guesses for every downstream sample ------------------------------------------------------------------
rows = []
for st, st_up in PAIRS.items():
    obs = down[st]
    fit = obs.index < FIT_END
    guesses = {"previous": obs.shift(1), "average": pd.DataFrame([obs[fit].mean()] * len(obs), index=obs.index)}
    for lag in LAGS + [None]:
        u = upstream_at(st_up, obs.index, lag)
        causal = (obs.index >= SENSOR_END) & fit
        offset = (obs[causal] - u[causal]).mean()    # downstream sediment differs systematically
        guesses["upstream 30d" if lag is None else f"upstream lag {lag}d"] = u + offset
    for g, pred in guesses.items():
        e = pred - obs
        for t in obs.index:
            for m in METALS:
                if pd.notna(e.at[t, m]):
                    rows.append(dict(station=st, guess=g, time=t, metal=m, err=e.at[t, m],
                                     period="check 2018-20" if t >= FIT_END else "offset fit 2015-17" if t >= SENSOR_END else "<2015"))

E = pd.DataFrame(rows)
E["abs_log"] = E.err.abs()
E["ape"] = np.abs(np.exp(E.err) - 1) * 100
order = ["previous", "average"] + [f"upstream lag {l}d" for l in LAGS] + ["upstream 30d"]

for per in ["offset fit 2015-17", "check 2018-20"]:
    print(f"\n=== Median % error per guess, {per} (offsets learned on 2015-17)")
    tab = E[E.period == per].pivot_table(index="guess", columns=["station", "metal"], values="ape",
                                          aggfunc="median").reindex(order)
    for st in PAIRS:
        tab[(st, "mean")] = tab[st].mean(axis=1)
    print(tab.sort_index(axis=1).round(1).to_string())

print("\n=== check 2018-20: change in mean |log error| against 'previous' (negative = better),"
      " bootstrap 95% over lab samples")
rng = np.random.default_rng(0)
C = E[E.period == "check 2018-20"]
for st in PAIRS:
    base = C[(C.station == st) & (C.guess == "previous")].set_index(["time", "metal"]).abs_log
    for g in order[1:]:
        d = (C[(C.station == st) & (C.guess == g)].set_index(["time", "metal"]).abs_log - base).dropna()
        per = d.groupby(level="time").agg(["sum", "count"]).to_numpy()
        boot = [per[i][:, 0].sum() / per[i][:, 1].sum()
                for i in (rng.integers(0, len(per), len(per)) for _ in range(5000))]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        v = "better" if hi < 0 else "worse" if lo > 0 else "within noise"
        print(f"  {st:12s} {g:16s} {d.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  -> {v}")

print("\n=== Copper at Kampen, sample by sample (mg/kg): lab result, guesses, and Lobith over the 30 days before")
lob = readings[readings.sensor_id == "lobith_spm_cu"].set_index("time_utc").value
obs = np.exp(down["kampen"]["cu"]).dropna()
u30 = np.exp(upstream_at("lobith", obs.index, None)["cu"])
off = np.exp((down["kampen"]["cu"] - np.log(u30))[(obs.index >= SENSOR_END) & (obs.index < FIT_END)].mean())
obs, u30 = obs[obs.index >= SENSOR_END], u30[obs.index >= SENSOR_END]
w = pd.DataFrame({"kampen lab": obs,
                  "average guess": np.exp(down["kampen"]["cu"][down["kampen"].index < FIT_END].mean()),
                  "upstream 30d guess": u30 * off,
                  "lobith estimate 30d": u30,
                  "lobith lab 30d": [lob[(lob.index <= t) & (lob.index > t - pd.Timedelta(days=30))].mean()
                                     for t in obs.index]})
print(f"(offset factor kampen/lobith learned on 2015-17: {off:.2f})")
print(w.round(0).to_string())
