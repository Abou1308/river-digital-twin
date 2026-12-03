"""MqttBroker against a fake paho client that loops messages back like a single-client broker."""

from dataclasses import dataclass
from datetime import datetime, timezone

import pytest

from rdt.messaging import STATUS_PREFIX, MqttBroker, SensorMessage, topic_matches


@dataclass
class _Reason:
    is_failure: bool = False

    def __str__(self) -> str:
        return "Not authorized" if self.is_failure else "Success"


@dataclass
class _Info:
    rc: int = 0


@dataclass
class _Msg:
    topic: str
    payload: bytes


class FakeClient:
    """Delivers each publish to this client's own matching subscriptions and acknowledges it at once."""

    def __init__(self, refuse: bool = False, reject: bool = False, ack: bool = True) -> None:
        self.refuse, self.reject, self.ack = refuse, reject, ack
        self.subscriptions: set[str] = set()
        self.retained: dict[str, bytes] = {}
        self.will = None
        self.disconnected = False
        self.on_connect = self.on_message = self.on_publish = None
        self._mid = 0

    def will_set(self, topic, payload=None, qos=0, retain=False):
        self.will = (topic, payload, retain)

    def connect(self, host, port):
        if self.refuse:
            raise ConnectionRefusedError("connection refused")
        self.on_connect(self, None, {}, _Reason(self.reject), None)

    def loop_start(self):
        pass

    def loop_stop(self):
        pass

    def disconnect(self):
        self.disconnected = True

    def subscribe(self, topic, qos=0):
        self.subscriptions.add(topic)

    def publish(self, topic, payload, qos=0, retain=False):
        data = payload.encode() if isinstance(payload, str) else payload
        if retain:
            self.retained[topic] = data
        if any(topic_matches(s, topic) for s in self.subscriptions):
            self.on_message(self, None, _Msg(topic, data))
        self._mid += 1
        if self.ack:
            self.on_publish(self, None, self._mid, _Reason(), None)
        return _Info()


MSG = SensorMessage("lobith_spm_cd", datetime(2021, 1, 1, tzinfo=timezone.utc), 1.23, censored=True,
                    available_utc=datetime(2021, 1, 15, tzinfo=timezone.utc))


def test_sensor_messages_reach_matching_handlers_decoded():
    broker = MqttBroker(client=FakeClient())
    got, other = [], []
    broker.subscribe("rws/#", lambda topic, m: got.append((topic, m)))
    broker.subscribe("rws/+/turbidity", lambda topic, m: other.append(topic))
    broker.publish("rws/lobith/spm/cd", MSG)
    assert got == [("rws/lobith/spm/cd", MSG)]
    assert other == []
    assert broker.received == 1


def test_status_messages_go_to_status_handlers_only():
    broker = MqttBroker(client=FakeClient())
    sensor, status = [], []
    broker.subscribe("#", lambda topic, m: sensor.append(topic))
    broker.on_status("replay", status.append)
    broker.publish_status("replay", "finished 42")
    assert status == ["finished 42"]
    assert sensor == [] and broker.received == 0


def test_owned_status_is_cleared_on_close_and_by_the_last_will():
    client = FakeClient()
    broker = MqttBroker(client=client, owns_status="twin")
    assert client.will == (STATUS_PREFIX + "twin", b"", True)
    broker.publish_status("twin", "ready", retain=True)
    assert client.retained[STATUS_PREFIX + "twin"] == b"ready"
    broker.close()
    assert client.retained[STATUS_PREFIX + "twin"] == b""
    assert client.disconnected


def test_handler_error_is_kept_and_raised():
    broker = MqttBroker(client=FakeClient())

    def fail(topic, m):
        raise ValueError("bad reading")

    broker.subscribe("rws/#", fail)
    with pytest.raises(ValueError):
        broker.publish("rws/lobith/spm/cd", MSG)
    with pytest.raises(RuntimeError, match="handler failed") as exc:
        broker.raise_if_failed()
    assert isinstance(exc.value.__cause__, ValueError)


def test_unreachable_or_refusing_broker_raises():
    with pytest.raises(ConnectionError, match="Cannot reach"):
        MqttBroker(client=FakeClient(refuse=True))
    with pytest.raises(ConnectionError, match="refused the connection"):
        MqttBroker(client=FakeClient(reject=True))


def test_close_waits_for_acknowledgements():
    broker = MqttBroker(client=FakeClient(ack=False))
    broker.publish("rws/lobith/spm/cd", MSG)
    with pytest.raises(TimeoutError, match="1 MQTT messages not acknowledged"):
        broker.close(timeout_s=0.05)
