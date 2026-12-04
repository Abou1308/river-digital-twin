# Data sources

Everything the twin uses, where it comes from, and what we added ourselves. Add a row whenever a new
source or a new derived input is introduced.

## 1. Original dataset

| What | Source | Files |
|---|---|---|
| Sensor readings 2012–2025 at Eijsden (Maas), Lobith (Rhine), Keizersveer, Kampen: turbidity (hourly), discharge (10 min), suspended sediment, lab analyses of metals, grain size, organic carbon (~1.68 million readings) | Rijkswaterstaat WaterWebservices (public), downloaded via its API: https://rijkswaterstaatdata.nl/waterdata/ | `data/raw/dataset/Full/readings.csv`, `sensors.csv` |
| One row per lab sample, with metals and sensor features | Built by us from the readings above | `model_table.csv` |

Processing before the twin (see `data/raw/dataset/DATASET.md`, `src/rdt/data/cleaning.py`): timestamps to
UTC, gap values and duplicates removed, values below the detection limit kept with `censored = True`;
negative turbidity / discharge dropped on arrival; Rijkswaterstaat flags 50 / 20 / 25 dropped from training only.

## 2. Additional external sources

| What | Source | Used for | Where |
|---|---|---|---|
| Metal limits for quality classes and use cases | Regeling bodemkwaliteit 2022 (annexes B, G) and Besluit activiteiten leefomgeving (section 4.120, annex IIa), official texts on wetten.overheid.nl | Class and use-case probabilities | `src/rdt/quality/rbk2022_metals.csv`, `regulatory_limits.csv`, `soil_correction.csv`; full references in `docs/DREDGING_THRESHOLDS.md` |
| Organic carbon → organic matter factor (1.97) | Van den Berg (1998), *H2O*, study for STOWA (measured on Dutch freshwater sediments); see `docs/DREDGING_THRESHOLDS.md` | Soil-type correction | `config/default.yaml` (`quality.corg_to_om`) |
| Station coordinates | Approximate, entered by hand (WGS84) | Map only | `config/default.yaml` (`stations`) |
| River courses on the map | Simplified lines through known places, entered by hand; country borders from Plotly's built-in Natural Earth map | Map only | `src/rdt/dashboard/overview.py` |

No other external data (weather, upstream stations abroad, river-bed data) is used.

## 3. Inputs we derive from the dataset

Calculated from the station's own sensors, at the moment of each estimate, using only readings already received.

| Input | Definition | Status |
|---|---|---|
| `q_mean_24h`, `q_mean_7d` | Mean discharge over the last 24 h / 7 days | **Used** by the soft sensor |
| `turb_mean_24h`, `turb_mean_7d` | Mean turbidity over the last 24 h / 7 days | **Used** |
| `spm_mean_7d` | Mean suspended sediment over the last 7 days | **Used** |
| `doy_sin`, `doy_cos` | Day of the year as a circle (season) | **Used** |
| `q_mean_30d`, `spm_mean_30d`, `q_max_30d`, `turb_max_7d`, `q_mean_3d`, `turb_mean_3d` | Longer windows, peaks, shorter windows | Tested in `analysis/05`: no gain, **not used** |
| `q_trend` | Mean discharge of the last 24 h ÷ mean of the 24 h before (water rising or falling) | Tested in `analysis/08`: slightly worse, **not used** |
| `q_rising` | Yes/no: discharge rising more than 5% per day | Tested in `analysis/08`: within noise, **not used** |
| `since_flood` | Days since discharge last exceeded the station's flood level (90th percentile before 2018: Eijsden 545 m³/s, Lobith 3355 m³/s) | Tested in `analysis/08`: within noise, **not used** |
| Upstream estimate for Kampen / Keizersveer | Lobith / Eijsden soft-sensor estimate L days earlier (L = 0–14, a range chosen by us around the rough travel times of 1.5 and 3–5 days), or averaged over the last 30 days, times a fixed downstream/upstream ratio per metal learned on 2015–2017 | Tested in `analysis/09`: Kampen slightly better than its long-term average, Keizersveer slightly worse, both within noise; **not used yet** |

## 4. Rejected values

| Rule | Where | Example |
|---|---|---|
| A lab metal result more than 10× above or below the station's normal value (median of its training results) is not used by the soft sensor | `src/rdt/softsensor/kalman.py` (`reject_factor`) | Cu 1470 mg/kg at Lobith, 2020-03-25 (normal ≈ 60; flagged 90 by Rijkswaterstaat) |

Model setting tested (no new data): capping the link between the lab errors of the five metals at 0.6
(`noise_corr_cap`, `analysis/10`) was within noise on the 2021-2024 test (`analysis/11`); **not used** (off by default).

Rijkswaterstaat quality flag 90 alone is **not** used to reject: of the 94 flagged lab values, half are within
7% of normal.
