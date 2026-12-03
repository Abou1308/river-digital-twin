# River Digital Twin

Digital twin of heavy-metal transport via suspended sediment in the Rhine (Lobith) and Maas (Eijsden).

**Group 13:** Nicholas Miot, Jacob Shashoua, Sary Abou

## Purpose

Heavy metal content in river sediment is only measured by periodic lab analysis (weekly at Eijsden, fortnightly at Lobith). This project builds a digital twin that continuously estimates the metal content of suspended sediment between lab samples, translates it into the most likely quality class under the Dutch *Regeling bodemkwaliteit 2022*, and indicates which reuse applications are not ruled out by metal content.

## Planned functionality

- Replay of historical monitoring data as live per-sensor streams through a message broker
- Representation model of the river network: stations, reaches, hydrological state, sediment and metal fluxes
- Machine-learning soft sensor (trained only on data before the replayed period) estimating metal content with uncertainty, converted to quality-class probabilities
- Exploratory: reinforcement learning for adaptive lab sampling
- Live comparison of predictions against incoming lab results, with drift detection
- Dashboard: map of reaches coloured by predicted class, time series with uncertainty bands, alerts

## Data

Rijkswaterstaat WaterWebservices (public), 2012–2025: 40 sensors at four stations — turbidity, discharge, suspended sediment concentration, and lab analyses of metals, grain size and organic carbon. About 1.68 million readings.

- https://rijkswaterstaatdata.nl/waterdata/
- https://waterinfo.rws.nl/nav/bulkdownload

The dataset (~185 MB) is **not in git**: get the `dataset` folder from the group's shared drive and put it at `data/raw/dataset/`, so that `data/raw/dataset/Full/readings.csv` exists. `data/raw/dataset/DATASET.md` (tracked) describes the files. The code only reads `Full/`; `Divided/` is the same data split by year. The project proposal is `data/raw/Group13_Project_Dataset.docx`.

## Getting started

Requires Python 3.11+. Put the dataset in place (see Data above), then:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

rdt info                              # summarise the dataset
rdt run                               # replay 2021–2024 at 1 simulated day/s + dashboard on http://127.0.0.1:8050
rdt run --speed 604800                # 1 simulated week per second
rdt run --no-dashboard --speed 0      # headless, as fast as possible
pytest                                # tests
```

Settings (time split, replay speed, soft-sensor type, stations) are in `config/default.yaml`.

### Separate processes over MQTT

`rdt run` keeps the replay and the twin in one process with an in-memory broker. To run them as separate processes connected by an MQTT broker (one topic per sensor, `rws/<station>/<quantity>`), start a Mosquitto with `docker/mosquitto.conf`, then the twin, then the replay:

```bash
pip install -e ".[mqtt]"
docker run --rm -p 1883:1883 -v "$PWD/docker/mosquitto.conf:/mosquitto/config/mosquitto.conf:ro" eclipse-mosquitto:2.0.20

rdt twin                              # fits the soft sensor, reports ready, dashboard on http://127.0.0.1:8050
rdt replay                            # waits for the twin, then publishes at replay.speed (--speed 0: as fast as possible)
```

`rdt twin --no-dashboard` waits for the replay to finish and prints the same summary as `rdt run --no-dashboard`. The replay waits until the twin reports ready (MQTT does not keep messages for subscribers that are not connected yet) and ends with a "finished" status, so the twin knows when it has received everything. The broker host is `broker.mqtt.host` in the config, or `--mqtt-host`.

### Docker

```bash
docker compose up --build             # Mosquitto, twin with dashboard (http://localhost:8050) and replay
```

The dataset is mounted from `data/raw/dataset/Full`; set `RDT_DATA_DIR` to use another folder.

## Project layout

```
config/          YAML configuration
src/rdt/         the twin (see docs/ARCHITECTURE.md)
tests/           pytest suite (synthetic data; real-data checks skip if the dataset is absent)
analysis/        statistical analysis: 01 correlations, 02 trend test, 03 model comparison,
                 04 soft-sensor evaluation (2021–2024), 05 input tuning on a 2018–2020 validation split
                 (outputs in analysis/results/)
docs/            architecture notes
data/raw/        project proposal; dataset goes in data/raw/dataset/ (not in git)
```
