# River Digital Twin

Digital twin of heavy metals in the suspended sediment entering the Netherlands at Eijsden (Maas) and Lobith (Rhine). Group 13: Nicholas Miot, Jacob Shashoua, Sary Abou.

## What it does

Cadmium, copper, nickel, lead and zinc in suspended sediment are only known from lab analyses, taken weekly at Eijsden and fortnightly at Lobith. The twin estimates them continuously between lab samples, with uncertainty, and turns the estimates into the probability of each quality class of the *Regeling bodemkwaliteit 2022* and of each reuse application in the *Besluit activiteiten leefomgeving*.

A replay publishes the 2021–2024 readings of 20 sensors through an MQTT broker, one topic per sensor (`rws/<station>/<quantity>`), at a configurable speed. The twin subscribes and keeps the current state per station: a Kalman soft sensor, fitted only on 2012–2020 and updated online by every arriving lab result, gives a joint estimate of the five metals every six simulated hours, from which the class and use-case probabilities follow. Each lab result is first compared with the prediction made before it was known, which drives the accuracy scores and a CUSUM drift detector, and only then assimilated. Sensor-health checks warn when a sensor goes silent, gets stuck on one value or sends impossible readings. A dashboard shows the state: a map coloured by class, the metals against the class limits, time series with 90% ranges and the arriving lab results, use-case probabilities, alerts and advice on when another lab sample is worth taking.

## Quick start with Docker

Requires Docker with Compose. From the project folder:

```bash
docker compose up --build
```

This starts three containers: Mosquitto (the MQTT broker), the twin with its dashboard on http://localhost:8050, and the replay. The replay waits until the twin has fitted its model, then publishes at one simulated day per second, so 2021–2024 takes about 24 minutes. The dashboard's day viewer only goes as far as the data that has arrived; to follow the replay as it runs, drag the day slider to its right end and press Play with "1 day / sec". The image contains the code, the configuration and the dataset, so nothing else is needed. Stop everything with `docker compose down`.

The configuration is copied into the image, so after changing `config/default.yaml` (for example the replayed period) run `docker compose up --build` again.

To replay faster, start the broker and the twin first and run the replay with another speed (simulated seconds per wall-clock second; 604800 is one week per second, 0 is as fast as possible):

```bash
docker compose up -d mosquitto twin
docker compose run --rm replay rdt replay --mqtt-host mosquitto --speed 604800
```

## Running without Docker

Requires Python 3.11 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,mqtt]"
pytest
```

The replay and the twin can run as separate processes over MQTT, as in Docker. This needs a Mosquitto with the project's configuration, which raises the per-client message queue limit so a fast replay loses nothing:

```bash
docker run --rm -p 1883:1883 -v "$PWD/docker/mosquitto.conf:/mosquitto/config/mosquitto.conf:ro" eclipse-mosquitto:2.0.20
rdt twin                              # fits the soft sensor, reports ready, dashboard on http://127.0.0.1:8050
rdt replay                            # waits for the twin, then publishes at replay.speed (--speed 0: as fast as possible)
```

The replay waits until the twin reports ready, because MQTT does not keep messages for subscribers that are not connected yet, and ends with a "finished" status so the twin knows when it has received everything. `rdt twin --no-dashboard` waits for the replay to finish and prints a summary.

For development and validation, `rdt run` runs the replay and the twin in one process with an in-memory broker. With the dashboard it computes the whole replay as fast as possible and the day viewer plays it back; `rdt run --no-dashboard --speed 0` replays headless and prints the accuracy of every metal against the lab results, the latest class probabilities, the class scores and the number of alerts. This mode is not paced; the paced live replay is the Docker setup or `rdt twin` with `rdt replay`. Both process layouts give identical results. `rdt info` summarises the dataset.

## Configuration

All settings are in `config/default.yaml`: the time split (`periods`: the soft sensor is fitted before `train_end`, the replay runs from `replay_start` to `replay_end`), the replay speed and streamed sensors, the broker, the soft sensor and its inputs, the quality assessment, drift detection, the sampling advice and the dashboard. Another file can be passed with `rdt --config <file> <command>`.

## Data

Public Rijkswaterstaat data (https://rijkswaterstaatdata.nl/waterdata/), 2012–2025: 40 sensors at four stations and about 1.68 million timestamped readings. The twin streams the 20 core sensors at Eijsden and Lobith: discharge (every 10 minutes), turbidity (hourly) and suspended sediment (daily) are periodic; lab analyses of the five metals, lutum and organic carbon are event-based. `data/dataset/sensors.csv` lists every sensor with its type (periodic or event-based) and nominal interval, and `data/dataset/DATASET.md` describes the files. `readings.csv` is stored gzipped (9 MB instead of 96 MB).

## Project layout

```
config/          configuration (default.yaml)
src/rdt/         the twin; module overview in docs/ARCHITECTURE.md
tests/           pytest suite
data/dataset/    the dataset
docker/          Mosquitto configuration
analysis/        statistical analyses, outputs in analysis/results/:
                 01 metal-sensor correlations, 02 long-term trend test, 03 baseline model comparison,
                 04 soft-sensor evaluation on 2021–2024, 05 extra inputs on a 2018–2020 validation split,
                 06 interval calibration, 07 sampling policy, 08 river state as an input,
                 09 downstream transfer, 10 linking the metals' errors, 11 final test, 12 sensor health
docs/            ARCHITECTURE.md (modules and design rules), DREDGING_THRESHOLDS.md (regulatory limits),
                 DATA_SOURCES.md (where every input comes from), report/ (representation-model figure)
data/raw/        project proposal
```
