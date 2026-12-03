"""Publish/subscribe broker abstraction.

Topics follow MQTT conventions (``rws/<station>/<quantity>``, taken from sensors.csv) so the
in-memory broker used for development and tests can be swapped for a real MQTT broker without
touching publishers or subscribers.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Protocol

from rdt.config import BrokerConfig
from rdt.messaging.messages import SensorMessage

Handler = Callable[[str, SensorMessage], None]


def topic_matches(pattern: str, topic: str) -> bool:
    """MQTT-style matching: ``+`` matches one level, ``#`` (last) matches any remaining levels."""
    p_parts, t_parts = pattern.split("/"), topic.split("/")
    for i, p in enumerate(p_parts):
        if p == "#":
            return i == len(p_parts) - 1
        if i >= len(t_parts) or (p != "+" and p != t_parts[i]):
            return False
    return len(p_parts) == len(t_parts)


class Broker(Protocol):
    def publish(self, topic: str, message: SensorMessage) -> None: ...
    def subscribe(self, pattern: str, handler: Handler) -> None: ...
    def close(self) -> None: ...


class InMemoryBroker:
    """Synchronous, thread-safe broker: handlers run in the publisher's thread, in subscription order."""

    def __init__(self) -> None:
        self._subs: list[tuple[str, Handler]] = []
        self._lock = threading.Lock()

    def publish(self, topic: str, message: SensorMessage) -> None:
        with self._lock:
            subs = list(self._subs)
        for pattern, handler in subs:
            if topic_matches(pattern, topic):
                handler(topic, message)

    def subscribe(self, pattern: str, handler: Handler) -> None:
        with self._lock:
            self._subs.append((pattern, handler))

    def close(self) -> None:
        with self._lock:
            self._subs.clear()


STATUS_PREFIX = "rdt/status/"
StatusHandler = Callable[[str], None]


class MqttBroker:
    """MQTT-backed broker (paho-mqtt, e.g. against a local Mosquitto), for running the replay and the twin as
    separate processes.

    Handlers run in paho's network thread, one message at a time in arrival order. An exception in a handler
    is kept in `error` and re-raised, which stops the network thread; the process waiting on this broker
    should call `raise_if_failed` so the error surfaces there.

    Besides sensor messages it carries short text status messages on ``rdt/status/<name>`` (twin ready,
    replay finished), which the in-memory broker does not need because publisher and twin share a process.
    `owns_status`: a retained status this client sets; it is cleared on `close` and, through the MQTT last
    will, also when the process dies, so a stale "ready" never outlives its twin.

    `publish` blocks while `max_pending` messages are unacknowledged: MQTT message ids are 16 bit, so paho
    refuses new messages once about 65,000 are outstanding, which a replay at full speed reaches.

    `client` replaces the paho client (tests).
    """

    def __init__(self, host: str = "localhost", port: int = 1883, client_id: str = "",
                 owns_status: str | None = None, connect_timeout_s: float = 10.0, max_pending: int = 10_000,
                 ack_timeout_s: float = 60.0, client=None) -> None:
        if client is None:
            import paho.mqtt.client as mqtt

            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
            # Allow many unacknowledged QoS 1 messages, so a fast replay is not limited by round trips.
            client.max_inflight_messages_set(1000)
        self.client = client
        self.received = 0                   # sensor messages delivered to this client
        self.error: BaseException | None = None
        self._subs: list[tuple[str, Handler]] = []
        self._status: dict[str, list[StatusHandler]] = {}
        self._owns_status = owns_status
        self._lock = threading.Lock()
        self._acked = threading.Condition(self._lock)
        self._pending = 0
        self._max_pending, self._ack_timeout_s = max_pending, ack_timeout_s
        self._connected = threading.Event()
        self._connect_failure: str | None = None

        client.on_connect = self._on_connect
        client.on_message = self._on_message
        client.on_publish = self._on_publish
        if owns_status:
            client.will_set(STATUS_PREFIX + owns_status, payload=b"", qos=1, retain=True)
        try:
            client.connect(host, port)
        except OSError as e:
            raise ConnectionError(f"Cannot reach the MQTT broker at {host}:{port}: {e}") from e
        client.loop_start()
        if not self._connected.wait(connect_timeout_s):
            client.loop_stop()
            raise ConnectionError(f"No answer from the MQTT broker at {host}:{port} within {connect_timeout_s:g} s")
        if self._connect_failure:
            client.loop_stop()
            raise ConnectionError(f"The MQTT broker at {host}:{port} refused the connection: {self._connect_failure}")

    def publish(self, topic: str, message: SensorMessage) -> None:
        self._publish(topic, message.to_json())

    def subscribe(self, pattern: str, handler: Handler) -> None:
        with self._lock:
            self._subs.append((pattern, handler))
        self.client.subscribe(pattern, qos=1)

    def publish_status(self, name: str, text: str, retain: bool = False) -> None:
        self._publish(STATUS_PREFIX + name, text, retain=retain)

    def on_status(self, name: str, handler: StatusHandler) -> None:
        with self._lock:
            self._status.setdefault(name, []).append(handler)
        self.client.subscribe(STATUS_PREFIX + name, qos=1)

    def raise_if_failed(self) -> None:
        if self.error is not None:
            raise RuntimeError("An MQTT message handler failed") from self.error

    def close(self, timeout_s: float = 60.0) -> None:
        """Wait until every published message is acknowledged by the broker, then disconnect."""
        if self._owns_status:
            self._publish(STATUS_PREFIX + self._owns_status, "", retain=True)
        with self._acked:
            if not self._acked.wait_for(lambda: self._pending == 0, timeout_s):
                raise TimeoutError(f"{self._pending} MQTT messages not acknowledged after {timeout_s:g} s")
        self.client.disconnect()
        self.client.loop_stop()

    def _publish(self, topic: str, payload: str, retain: bool = False) -> None:
        with self._acked:
            if not self._acked.wait_for(lambda: self._pending < self._max_pending, self._ack_timeout_s):
                raise TimeoutError(f"The MQTT broker acknowledged none of {self._pending} pending messages "
                                   f"within {self._ack_timeout_s:g} s")
            self._pending += 1
        info = self.client.publish(topic, payload, qos=1, retain=retain)
        if info.rc != 0:
            raise ConnectionError(f"MQTT publish to {topic} failed with code {info.rc}")

    def _on_connect(self, client, userdata, flags, reason_code, properties) -> None:
        if reason_code.is_failure:
            self._connect_failure = str(reason_code)
        else:
            # Subscriptions are repeated after a reconnect, since a clean session forgets them.
            with self._lock:
                topics = {p for p, _ in self._subs} | {STATUS_PREFIX + n for n in self._status}
            for t in topics:
                client.subscribe(t, qos=1)
        self._connected.set()

    def _on_publish(self, client, userdata, mid, reason_code, properties) -> None:
        with self._acked:
            self._pending -= 1
            self._acked.notify_all()

    def _on_message(self, client, userdata, msg) -> None:
        try:
            if msg.topic.startswith(STATUS_PREFIX):
                with self._lock:
                    handlers = list(self._status.get(msg.topic[len(STATUS_PREFIX):], ()))
                text = msg.payload.decode()
                for h in handlers:
                    h(text)
                return
            message = SensorMessage.from_json(msg.payload)
            self.received += 1
            with self._lock:
                subs = list(self._subs)
            for pattern, handler in subs:
                if topic_matches(pattern, msg.topic):
                    handler(msg.topic, message)
        except Exception as e:
            self.error = e
            raise


def make_broker(cfg: BrokerConfig) -> Broker:
    if cfg.kind == "memory":
        return InMemoryBroker()
    if cfg.kind == "mqtt":
        return MqttBroker(**cfg.mqtt)
    raise ValueError(f"Unknown broker kind: {cfg.kind}")
