"""Can the twin decide when a lab sample is needed? (rdt.sampling.UncertaintyPolicy)

Question: if lab samples were only taken when the twin asks for one, would it still know the sediment's
water-bed quality class (Rbk 2022 tabel 2) as well as with the fixed schedule, using fewer samples?

Method: replay history at the real sample times. At each sample time the twin first predicts the class (using
only lab results that had arrived: `lab_delay_d` after sampling), then the policy decides whether that sample
is "taken". Only taken samples are revealed to the twin (metals and lutum / organic carbon). Every lab result,
taken or not, is the answer key: the true class is computed from the lab's own metals, lutum and organic carbon.
Only skipping can be tested (the data has no samples at other moments), so this measures savings.

Policies:
  all        every sample is taken (the current schedule)
  rule c     UncertaintyPolicy: sample if the most likely class has probability < c, or 28 days have passed
  regular    the same number of samples as the rule, evenly spread (is the rule smarter than plain thinning?)

No peeking: the confidence setting c is chosen on VALIDATION (twin fitted on 2012-2017, replay 2018-2020)
with a rule fixed before running: the fewest samples whose accuracy is at most 2 percentage points below
"all" (pooled over both stations). Only that c is then run on TEST (fitted on 2012-2020, replay 2021-2024).

Uncertainty of accuracy differences: paired moving-block bootstrap (blocks of ~2 months of samples).

Usage: python analysis/07_sampling_policy.py [config.yaml]
"""
import copy
import sys
import warnings
from collections import deque
from datetime import timedelta

import numpy as np
import pandas as pd

from rdt.config import load_config
from rdt.data import load_model_table, load_readings
from rdt.features import max_window
from rdt.quality.classify import QualityAssessor, organic_matter_pct
from rdt.sampling import UncertaintyPolicy
from rdt.softsensor import build_table, make_soft_sensor

warnings.filterwarnings("ignore")
cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
METALS, FEATS = tuple(cfg.softsensor.metals), tuple(cfg.softsensor.features)
DELAY = pd.Timedelta(days=cfg.softsensor.lab_delay_d)
MAX_GAP = timedelta(days=28)
CONFIDENCES = [0.6, 0.7, 0.8, 0.9, 0.95]
TOLERANCE_PTS = 2.0
BLOCK = {"eijsden": 8, "lobith": 4}
N_BOOT = 2000
VAL_START = pd.Timestamp("2018-01-01", tz="UTC")
TEST_START = cfg.periods.train_end
STATIONS = ["eijsden", "lobith"]

mt = load_model_table(cfg.data_dir)
mt = mt[mt.station.isin(STATIONS)]
readings = load_readings(cfg.data_dir, end=cfg.periods.replay_end)
assessor = QualityAssessor(n_draws=cfg.quality.n_draws, corg_to_om=cfg.quality.corg_to_om)
PROPS = mt[["station", "sample_time_utc", "lutum", "corg"]]


def tables(fit_mt, replay_mt, start):
    fit = build_table(fit_mt, readings[readings.time_utc < start], METALS, FEATS, training=True)
    rep = build_table(replay_mt, readings[readings.time_utc >= start - max_window(FEATS) - pd.Timedelta(days=1)],
                      METALS, FEATS, training=False)
    rep = rep.merge(PROPS, on=["station", "sample_time_utc"], how="left")
    fit = fit.merge(PROPS, on=["station", "sample_time_utc"], how="left")
    return fit, rep.dropna(subset=list(METALS)).sort_values("sample_time_utc").reset_index(drop=True)


def water_class(values, lutum, corg):
    om = organic_matter_pct(corg, assessor.corg_to_om)
    w, *_ = assessor.assess_draws(np.asarray(values, float)[None, :], METALS, lutum, om)
    return max(w, key=w.get)


def replay(fitted, fit_tab, rep_tab, decide):
    """decide(station, i, t, assessment) -> bool. Returns one row per replayed lab sample."""
    s = copy.deepcopy(fitted)
    rows = []
    for st, g in rep_tab.groupby("station"):
        past = fit_tab[fit_tab.station == st].sort_values("sample_time_utc")
        # lutum / organic carbon already reported before the replay (as the live twin preloads them)
        props = {p: deque([(t, v) for t, v in zip(past.sample_time_utc, past[p]) if pd.notna(v)][-5:], maxlen=5)
                 for p in ("lutum", "corg")}
        for i, r in enumerate(g.itertuples(index=False)):
            t = r.sample_time_utc
            f = {k: getattr(r, k) for k in FEATS}
            est = s.predict(st, t, f, as_of=t)
            known = {p: [v for (ta, v) in q if ta < t] for p, q in props.items()}
            lut = float(np.median(known["lutum"])) if known["lutum"] else None
            corg = float(np.median(known["corg"])) if known["corg"] else None
            a = assessor.assess(est, lut, corg)
            pred = a.most_likely("water")
            true_lut = r.lutum if pd.notna(r.lutum) else (lut if lut is not None else 25.0)
            true_corg = r.corg if pd.notna(r.corg) else (corg if corg is not None else 5.0)
            truth = water_class([getattr(r, m) for m in METALS], true_lut, true_corg)
            taken = decide(st, i, t, a)
            if taken:
                for m in METALS:
                    s.assimilate(st, t, m, getattr(r, m), False, features=f, available_utc=t + DELAY)
                for p in ("lutum", "corg"):
                    if pd.notna(getattr(r, p)):
                        props[p].append((t + DELAY, getattr(r, p)))
                # props deque keeps the last 5 *taken* results by sample order; availability filtered above
            ape = np.abs(np.exp(est.mean_log) - np.array([getattr(r, m) for m in METALS])) \
                / np.array([getattr(r, m) for m in METALS]) * 100
            rows.append(dict(station=st, t=t, taken=taken, truth=truth, pred=pred,
                             p_max=a.water_class[pred], correct=pred == truth, ape=float(np.median(ape)),
                             ape_cd=float(ape[METALS.index("cd")])))
    return pd.DataFrame(rows)


def rule(conf, fit_tab):
    pol = UncertaintyPolicy(confidence=conf, max_gap=MAX_GAP)
    for st in STATIONS:
        pol.set_last_sample(st, fit_tab[fit_tab.station == st].sample_time_utc.max())
    return lambda st, i, t, a: pol.should_sample(st, t, None, a)


def regular(fraction):
    """Evenly spread: take sample i when floor((i+1) f) > floor(i f); fraction per station."""
    return lambda st, i, t, a: int(np.floor((i + 1) * fraction[st])) > int(np.floor(i * fraction[st]))


def summary(res):
    out = []
    for name, d in res.items():
        for st, g in list(d.groupby("station")) + [("both", d)]:
            out.append(dict(policy=name, station=st, samples_used=int(g.taken.sum()), of=len(g),
                            share_used=100 * g.taken.mean(), class_right=100 * g.correct.mean(),
                            median_err_pct=g.ape.median(), cd_err_pct=g.ape_cd.median()))
    return pd.DataFrame(out)


def boot_diff(a, b, rng):
    """95% paired block-bootstrap interval of accuracy(a) - accuracy(b), pooled over stations, % points."""
    diffs = []
    per = {st: (a[a.station == st].correct.to_numpy(float) - b[b.station == st].correct.to_numpy(float))
           for st in STATIONS}
    for _ in range(N_BOOT):
        tot = []
        for st, d in per.items():
            L, n = BLOCK[st], len(d)
            starts = rng.integers(0, n - L + 1, size=int(np.ceil(n / L)))
            tot.append(np.concatenate([d[s:s + L] for s in starts])[:n])
        diffs.append(100 * np.concatenate(tot).mean())
    return np.percentile(diffs, [2.5, 97.5])


def run_phase(label, fit_mt, rep_mt, start, confidences):
    fit_tab, rep_tab = tables(fit_mt, rep_mt, start)
    s = make_soft_sensor(cfg.softsensor.kind, METALS, FEATS)
    s.fit(fit_tab.drop(columns=["lutum", "corg"]), start)
    print(f"\n##### {label}: fitted on {len(fit_tab)} samples before {start.date()}, replay {len(rep_tab)} samples")
    res = {"all": replay(s, fit_tab, rep_tab, lambda *a: True)}
    for c in confidences:
        res[f"rule {c:.0%}"] = replay(s, fit_tab, rep_tab, rule(c, fit_tab))
        frac = res[f"rule {c:.0%}"].groupby("station").taken.mean().to_dict()
        res[f"regular, same count as rule {c:.0%}"] = replay(s, fit_tab, rep_tab, regular(frac))
    return res


pd.set_option("display.width", 220)
rng = np.random.default_rng(0)

# ---------------------------------------------------------------- validation: choose the confidence
train_mt = mt[mt.period == "training"]
val = run_phase("VALIDATION (choose the setting)", train_mt[train_mt.sample_time_utc < VAL_START],
                train_mt[train_mt.sample_time_utc >= VAL_START], VAL_START, CONFIDENCES)
S = summary(val)
print(S.round(1).to_string(index=False))
both = S[S.station == "both"].set_index("policy")
ok = [c for c in CONFIDENCES
      if both.at[f"rule {c:.0%}", "class_right"] >= both.at["all", "class_right"] - TOLERANCE_PTS]
chosen = min(ok, key=lambda c: both.at[f"rule {c:.0%}", "samples_used"]) if ok else None
print(f"\nSelection rule: fewest samples with class accuracy >= all - {TOLERANCE_PTS:g} points -> "
      + (f"confidence {chosen:.0%}" if chosen else "none qualifies (keep all samples)"))

# ---------------------------------------------------------------- test: run the chosen setting once
if chosen is not None:
    test = run_phase("TEST (chosen setting only)", train_mt, mt[mt.period == "eval_primary"], TEST_START, [chosen])
    T = summary(test)
    print(T.round(1).to_string(index=False))
    r, a, reg = test[f"rule {chosen:.0%}"], test["all"], test[f"regular, same count as rule {chosen:.0%}"]
    lo, hi = boot_diff(r, a, rng)
    print(f"\nclass accuracy, rule - all:     {100 * (r.correct.mean() - a.correct.mean()):+.1f} points "
          f"(95% interval {lo:+.1f} .. {hi:+.1f})")
    lo, hi = boot_diff(r, reg, rng)
    print(f"class accuracy, rule - regular: {100 * (r.correct.mean() - reg.correct.mean()):+.1f} points "
          f"(95% interval {lo:+.1f} .. {hi:+.1f})")
    why = r[r.taken]
    print(f"\nwhy the rule sampled (test): forced by the {MAX_GAP.days}-day maximum gap "
          f"{100 * np.mean(why.p_max >= chosen):.0f}%, class unclear {100 * np.mean(why.p_max < chosen):.0f}%")
