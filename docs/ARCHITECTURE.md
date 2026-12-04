# Architecture

```
 readings.csv ──► Replayer ──► Broker ──► DigitalTwin ──► StateStore ──► Dashboard
 (2021–2024)     (SimClock)   (topics      │                (readings,     (Dash, polls
                               rws/...)    │                 estimates,     the store)
                                           │                 lab vs pred,
                                           │                 alerts)
                                           ├─ SoftSensor        predict / assimilate lab results
                                           ├─ FeatureBuilder    live window features
                                           ├─ DriftDetector     lab result vs prediction
                                           ├─ quality           class probabilities, reuse options
                                           └─ SamplingPolicy    "take a lab sample now?" advice
```

## Packages (`src/rdt/`)

| Package | Role | Status |
|---|---|---|
| `config.py` | Typed YAML config (`config/default.yaml`), validates the train/replay split | done |
| `data/` | CSV loaders; `SensorInfo` catalogue derived from `sensors.csv` | done |
| `messaging/` | `SensorMessage` (JSON), `Broker` protocol, in-memory broker with MQTT wildcards, `MqttBroker` (paho; status messages on `rdt/status/<name>`, back-pressure on unacknowledged messages) | done |
| `replay/` | `SimClock` (speed factor or as-fast-as-possible) and `Replayer` | done |
| `twin/network.py` | Representation model structure: stations, reaches | done; reaches are not propagated (tested in analysis/09: no gain), see `docs/report/representation_model.md` |
| `twin/twin.py` | Orchestrator: routes messages, compares lab vs prediction, assimilates, estimates | done |
| `state.py` | `StateStore` protocol + thread-safe in-memory store; the twin/dashboard boundary | done |
| `features/` | Sensor-window inputs (only those in `softsensor.features`), same code offline and live; verified against `model_table.csv` | done |
| `softsensor/` | `SoftSensor` contract, `MetalEstimate` (joint, log space; Student-t error shape for the Kalman); Kalman (main), ridge_log and persistence (references); `build_table` | done; evaluated in `analysis/04_soft_sensor_evaluation.py`, extra inputs tested in `analysis/05_model_tuning.py` (no gain), error shape checked in `analysis/06_interval_shape_check.py` |
| `quality/` | Rbk 2022 / Bal thresholds (`rbk2022_metals.csv`), soil-type correction, Monte-Carlo class and use-case probabilities | done, see `docs/DREDGING_THRESHOLDS.md` |
| `monitoring/` | Drift detection (CUSUM by default, or 3 misses in a row outside the 90% range; `monitoring.drift`), evaluation metrics, live class evaluation (`classes.py`: each lab sample's water-bed class vs the probabilities shown at its sample time, `StateStore.class_comparisons`), sensor health (`sensor_health.py`: alerts when discharge / turbidity / daily SPM goes silent, is stuck on one value or sends impossible values; `monitoring.sensor_health`) | done; class scores are printed by `rdt run --no-dashboard` |
| `sampling/` | When to take a lab sample: `UncertaintyPolicy` (sample when the twin is < 70% sure of the water-bed class, or after 28 days) shown as dashboard advice; evaluated in analysis/07 (2021-24: about half the samples at nearly the same class accuracy, but not clearly better than taking every other scheduled sample) | done |
| `dashboard/` | Dash app + pure plotly figure builders | map, metal series with reference line and class limits, scoreboard, sensors, dredging use-case panel, alerts |
| `runtime.py` | `build_twin` (fit and subscribe the twin) and `build_replayer`; `build_system(cfg)` combines both in one process | done |
| `processes.py` | Replay and twin as separate processes over MQTT: "ready" / "finished <n>" handshake | done |
| `cli.py` | `rdt info`, `rdt run` (one process), `rdt twin` and `rdt replay` (separate processes over MQTT) | done |

## Design rules

1. **One leakage boundary.** Only `runtime.py` (`build_twin` for training, `build_replayer` for the replay) decides what is training data (`< periods.train_end`) and what is replayed (`>= periods.replay_start`). `SoftSensor.fit` re-checks with `check_no_leakage`.
2. **Everything in log space, jointly.** Soft sensors return a `MetalEstimate` (mean and covariance of ln concentration for all metals). Intervals, class probabilities and drift scores all derive from it, so any model that fills this contract plugs into the whole twin.
3. **Predict before assimilate.** When a lab result arrives, the twin first records the prediction made without it (`LabComparison`, drift detector), then updates the model. That's what makes the live evaluation fair.
4. **Dashboard reads only the `StateStore`.** It never touches the twin. With MQTT the replay runs in its own process; the dashboard stays in the twin's process because the store is in memory (a separate dashboard process would need a persistent store).
5. **Topics come from `sensors.csv`.** The broker can be swapped for MQTT without changing publishers or subscribers.

## Where to start building

- **Soft sensor:** done (Kalman, see `softsensor/kalman.py` docstring). Lab results are streamed after an assumed turnaround (`softsensor.lab_delay_d`); the twin compares each result with its prediction for the sample time made with only the results known then.
- **Quality:** done (`quality/classify.py`, `docs/DREDGING_THRESHOLDS.md`). The twin assesses every estimate (`StateStore.quality`) and alerts on class changes. Next: other substances, batch averaging (mean of several samples).
- **Representation model:** what a `Reach` carries (fluxes, travel time); validate against Keizersveer and Kampen.
- **Dashboard:** reaches coloured by class (once the representation model propagates estimates).
