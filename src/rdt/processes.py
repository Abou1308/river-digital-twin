"""The replay and the twin as separate processes connected by an MQTT broker (`rdt replay`, `rdt twin`).

Handshake: the twin process subscribes and then sets the retained status ``twin`` to "ready". The replay
process waits for it before publishing, because MQTT does not keep messages for clients that have not
subscribed yet. The replay ends with the status ``replay`` = "finished <n>", and the twin process has
finished once it has received all n sensor messages (the status and the last sensor messages travel on
different topics, so they may arrive in either order).
"""

from __future__ import annotations

import logging
import threading
import time

from rdt.config import Config
from rdt.data import load_sensors, sensor_catalog
from rdt.messaging import MqttBroker
from rdt.runtime import System, build_replayer, build_twin

log = logging.getLogger(__name__)

READY = "ready"
FINISHED = "finished"


def finished_count(text: str) -> int | None:
    """The number of published messages in a "finished <n>" replay status; None for any other status."""
    state, _, n = text.partition(" ")
    return int(n) if state == FINISHED else None


class ReplayProgress:
    """Whether the twin process has received every message of the replay."""

    def __init__(self, broker: MqttBroker) -> None:
        self.broker = broker
        self.expected: int | None = None
        broker.on_status("replay", self._on_status)

    def _on_status(self, text: str) -> None:
        n = finished_count(text)
        if n is not None:
            self.expected = n

    def finished(self) -> bool:
        self.broker.raise_if_failed()
        return self.expected is not None and self.broker.received >= self.expected

    def wait(self, poll_s: float = 0.2) -> None:
        while not self.finished():
            time.sleep(poll_s)


def connect(cfg: Config, host: str | None = None, owns_status: str | None = None) -> MqttBroker:
    """Connect to the broker in `cfg.broker.mqtt`; `host` overrides its host (e.g. the Compose service name)."""
    mq = cfg.broker.mqtt
    return MqttBroker(host or mq.get("host", "localhost"), int(mq.get("port", 1883)), owns_status=owns_status)


def start_twin(cfg: Config, broker: MqttBroker) -> tuple[System, ReplayProgress]:
    """Fit and subscribe the twin, then announce that it is ready for the replay."""
    system = build_twin(cfg, broker)
    progress = ReplayProgress(broker)
    broker.publish_status("twin", READY, retain=True)
    log.info("Twin ready; waiting for the replay (`rdt replay`)")
    return system, progress


def wait_for_twin(broker: MqttBroker, timeout_s: float) -> None:
    ready = threading.Event()
    broker.on_status("twin", lambda text: ready.set() if text == READY else None)
    if not ready.wait(timeout_s):
        raise TimeoutError(f"No twin reported ready on the MQTT broker within {timeout_s:g} s; "
                           "start `rdt twin` first")


def run_replay(cfg: Config, broker: MqttBroker, speed: float | None | str = "config",
               ready_timeout_s: float = 600.0) -> int:
    """Wait for the twin, publish the replay window and announce the end. Returns the number of messages."""
    wait_for_twin(broker, ready_timeout_s)
    # Built only now: the simulated clock starts when the replayer is created, so waiting for the twin
    # must not count as replayed time.
    replayer = build_replayer(cfg, sensor_catalog(load_sensors(cfg.data_dir)), broker, speed)
    n = replayer.run()
    broker.publish_status("replay", f"{FINISHED} {n}")
    log.info("Replay finished: %d messages", n)
    return n
