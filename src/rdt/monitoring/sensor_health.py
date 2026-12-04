"""Sensor health: is each live sensor still sending sensible readings?

Three faults, checked on the continuous sensors the soft sensor uses (discharge, turbidity, daily SPM):

  silent      no reading for longer than `silent_after` (per kind). Checked whenever simulated time moves
              on, so a sensor that stops is noticed while the others keep running.
  stuck       exactly the same value for longer than `stuck_after` (per kind). Not checked for daily SPM:
              it often repeats its detection limit (5 mg/l) for weeks, which is a real low value, not a fault.
  impossible  a reading the arrival rules reject (not a number, or turbidity / discharge / SPM <= 0;
              rdt/data/cleaning.py). The feature builder already ignores such readings; this only reports
              them, at most once per `invalid_cooldown` per sensor.

Each fault raises one warning when it starts and one info message when the sensor is fine again, so a
105-day outage (Eijsden turbidity, 2021-2024) is two alerts, not thousands. Default thresholds, from the
2012-2024 data: discharge (every 10 min) never had a gap over 5 h; turbidity (hourly) and discharge
repeated a value for at most ~5 h in normal operation (99.9% of runs under 3 h before 2021); daily SPM
gaps of 1-2 days are common.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta

from rdt.data.cleaning import passes_arrival_rules
from rdt.messaging.messages import SensorMessage
from rdt.state import Alert

MONITORED_KINDS = ("discharge", "turbidity", "spm_daily")
DEFAULT_SILENT_AFTER_H = {"discharge": 6.0, "turbidity": 12.0, "spm_daily": 72.0}
DEFAULT_STUCK_AFTER_H = {"discharge": 12.0, "turbidity": 12.0}
LABEL = {"discharge": "discharge", "turbidity": "turbidity", "spm_daily": "daily suspended sediment"}


def _hours(d: timedelta) -> str:
    h = d.total_seconds() / 3600
    return f"{h:.0f} hours" if h < 72 else f"{h / 24:.0f} days"


@dataclass
class _Track:
    last_seen: datetime | None = None
    silent: bool = False
    run_value: float | None = None
    run_start: datetime | None = None
    stuck: bool = False
    last_invalid_alert: datetime | None = None
    invalid_since_alert: int = 0


@dataclass
class SensorHealthMonitor:
    silent_after_h: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SILENT_AFTER_H))
    stuck_after_h: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_STUCK_AFTER_H))
    invalid_cooldown_h: float = 24.0
    _tracks: dict[tuple[str, str, str], _Track] = field(default_factory=dict)

    def observe(self, station: str, kind: str, msg: SensorMessage) -> list[Alert]:
        """One reading of a sensor arrived (call for every reading, valid or not)."""
        if kind not in MONITORED_KINDS:
            return []
        tr = self._tracks.setdefault((station, kind, msg.sensor_id), _Track())
        t, alerts = msg.time_utc, []
        name = f"{station.capitalize()} {LABEL[kind]}"

        if tr.silent and tr.last_seen is not None:
            alerts.append(Alert(time_utc=t, station=station, kind="sensor_ok", severity="info",
                                message=f"{name} sensor is sending again after {_hours(t - tr.last_seen)} without data."))
        tr.silent = False
        tr.last_seen = t

        if not passes_arrival_rules(kind, msg.value):
            tr.invalid_since_alert += 1
            if tr.last_invalid_alert is None or t - tr.last_invalid_alert >= timedelta(hours=self.invalid_cooldown_h):
                extra = (f" ({tr.invalid_since_alert - 1} more since the last message)"
                         if tr.invalid_since_alert > 1 else "")
                alerts.append(Alert(time_utc=t, station=station, kind="sensor_invalid", severity="warning",
                                    message=f"{name} sensor gave an impossible value ({msg.value:g}); it is ignored{extra}."))
                tr.last_invalid_alert, tr.invalid_since_alert = t, 0
            return alerts

        limit = self.stuck_after_h.get(kind)
        if limit is None:
            return alerts
        if msg.value == tr.run_value:
            if not tr.stuck and t - tr.run_start >= timedelta(hours=limit):
                tr.stuck = True
                alerts.append(Alert(time_utc=t, station=station, kind="sensor_stuck", severity="warning",
                                    message=f"{name} sensor has shown exactly {msg.value:g} for {_hours(t - tr.run_start)}: "
                                            f"it may be stuck. The twin still uses it."))
        else:
            if tr.stuck:
                alerts.append(Alert(time_utc=t, station=station, kind="sensor_ok", severity="info",
                                    message=f"{name} sensor is changing again after {_hours(t - tr.run_start)} on one value."))
            tr.stuck, tr.run_value, tr.run_start = False, msg.value, t
        return alerts

    def check(self, now: datetime) -> list[Alert]:
        """Simulated time moved on to `now`: report sensors that have gone silent."""
        alerts = []
        for (station, kind, _), tr in self._tracks.items():
            if tr.silent or tr.last_seen is None:
                continue
            if now - tr.last_seen > timedelta(hours=self.silent_after_h[kind]):
                tr.silent = True
                alerts.append(Alert(time_utc=now, station=station, kind="sensor_silent", severity="warning",
                                    message=f"{station.capitalize()} {LABEL[kind]} sensor has sent nothing for "
                                            f"{_hours(now - tr.last_seen)} (last reading {tr.last_seen:%d %b %H:%M} UTC). "
                                            f"Estimates that use it may be less reliable until it is back."))
        return alerts
