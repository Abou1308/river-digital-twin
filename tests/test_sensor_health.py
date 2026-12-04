from datetime import datetime, timedelta, timezone

from rdt.messaging.messages import SensorMessage
from rdt.monitoring.sensor_health import SensorHealthMonitor

T0 = datetime(2022, 1, 1, tzinfo=timezone.utc)


def msg(hours: float, value: float, sid: str = "lobith_turbidity") -> SensorMessage:
    return SensorMessage(sensor_id=sid, time_utc=T0 + timedelta(hours=hours), value=value)


def feed(mon, readings, kind="turbidity", station="lobith"):
    out = []
    for m in readings:
        out += mon.observe(station, kind, m) + mon.check(m.time_utc)
    return out


def test_normal_sensor_raises_nothing():
    mon = SensorHealthMonitor()
    assert feed(mon, [msg(h, 10 + h % 5) for h in range(100)]) == []


def test_silent_sensor_raises_once_then_ok():
    mon = SensorHealthMonitor()
    alerts = feed(mon, [msg(0, 10.0), msg(1, 11.0)])
    # other sensors keep the clock running while turbidity is quiet
    for h in range(2, 40):
        alerts += mon.check(T0 + timedelta(hours=h))
    assert [a.kind for a in alerts] == ["sensor_silent"]
    alerts = feed(mon, [msg(40, 12.0)])
    assert [a.kind for a in alerts] == ["sensor_ok"]
    assert "39 hours" in alerts[0].message


def test_stuck_sensor_raises_once_then_ok():
    mon = SensorHealthMonitor()
    alerts = feed(mon, [msg(h, 7.5) for h in range(30)])
    assert [a.kind for a in alerts] == ["sensor_stuck"]
    assert alerts[0].time_utc == T0 + timedelta(hours=12)
    assert [a.kind for a in feed(mon, [msg(30, 8.0)])] == ["sensor_ok"]


def test_daily_spm_repeating_detection_limit_is_not_stuck():
    mon = SensorHealthMonitor()
    assert feed(mon, [msg(24 * d, 5.0, "lobith_spm_daily") for d in range(30)], kind="spm_daily") == []


def test_impossible_values_reported_at_most_daily():
    mon = SensorHealthMonitor()
    alerts = feed(mon, [msg(h, -0.1 if h % 2 else 10.0 + h) for h in range(48)])
    assert [a.kind for a in alerts] == ["sensor_invalid", "sensor_invalid"]
    assert "more since the last message" in alerts[1].message


def test_twin_reports_stuck_sensor_end_to_end(cfg, catalog, train_table):
    """Replay -> broker -> twin: two weeks of turbidity fixed at 20.0 give one 'stuck' alert."""
    from test_pipeline import START, _readings

    from rdt.data.schema import METALS
    from rdt.messaging import InMemoryBroker
    from rdt.replay import Replayer, SimClock
    from rdt.softsensor import PersistenceSoftSensor
    from rdt.state import InMemoryStateStore
    from rdt.twin import DigitalTwin, RiverNetwork

    sensor = PersistenceSoftSensor(METALS)
    sensor.fit(train_table, START)
    store, broker = InMemoryStateStore(), InMemoryBroker()
    DigitalTwin(RiverNetwork.from_config(cfg, catalog), catalog, sensor, store,
                sensor_health=SensorHealthMonitor()).attach(broker)
    Replayer(_readings(), catalog, broker, SimClock(START, speed=None)).run()
    health = [a for a in store.alerts() if a.kind.startswith("sensor_")]
    assert [(a.kind, a.station) for a in health] == [("sensor_stuck", "lobith")]
    assert health[0].time_utc == START.to_pydatetime() + timedelta(hours=12)
