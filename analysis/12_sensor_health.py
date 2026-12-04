"""Sensor-health alerts on the real replay period: how many, and which.

Streams the 2021-2024 discharge / turbidity / daily-SPM readings (as delivered, no cleaning) through
SensorHealthMonitor in time order, with the clock advancing on every reading, exactly as in the twin.
Checks that the alerts are few enough to be read, and lists them.

Usage: python analysis/12_sensor_health.py [config.yaml] -> analysis/results/12_sensor_health.txt
"""
import sys
from collections import Counter

import pandas as pd

from rdt.config import load_config
from rdt.data import load_readings, load_sensors, sensor_catalog
from rdt.messaging.messages import SensorMessage
from rdt.monitoring.sensor_health import MONITORED_KINDS, SensorHealthMonitor

cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
catalog = sensor_catalog(load_sensors(cfg.data_dir))
ids = [s for s, i in catalog.items() if i.kind.value in MONITORED_KINDS]
r = load_readings(cfg.data_dir, cfg.periods.replay_start, cfg.periods.replay_end, ids)
r = r.sort_values("time_utc", kind="stable")
print(f"{len(r):,} readings from {len(ids)} sensors, {cfg.periods.replay_start.date()} to {cfg.periods.replay_end.date()}")

mon, alerts = SensorHealthMonitor(), []
for t, sid, v, c in zip(r.time_utc, r.sensor_id, r.value, r.censored):
    t = t.to_pydatetime()
    info = catalog[sid]
    alerts += mon.observe(info.station, info.kind.value, SensorMessage(sid, t, float(v), bool(c)))
    alerts += mon.check(t)

print(f"\n=== {len(alerts)} alerts in 4 years ({len(alerts) / 48:.1f} per month)")
cnt = Counter((a.station, a.kind) for a in alerts)
print(pd.Series(cnt).unstack(fill_value=0).to_string())
print("\n=== All warnings (the 'back to normal' messages are left out)")
for a in alerts:
    if a.severity == "warning":
        print(f"  {a.time_utc:%Y-%m-%d %H:%M}  {a.message}")
