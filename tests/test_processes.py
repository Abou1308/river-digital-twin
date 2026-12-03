"""Handshake between the twin and replay processes (rdt/processes.py) over a fake MQTT network."""

from datetime import datetime, timezone

import pytest
from fake_mqtt import FakeClient, FakeNetwork

from rdt.messaging import MqttBroker, SensorMessage
from rdt.processes import READY, ReplayProgress, finished_count, wait_for_twin

MSG = SensorMessage("lobith_turbidity", datetime(2021, 1, 1, tzinfo=timezone.utc), 5.0)


def _pair(net=None):
    net = net or FakeNetwork()
    twin = MqttBroker(client=FakeClient(net), owns_status="twin")
    replay = MqttBroker(client=FakeClient(net))
    return twin, replay


def test_finished_count():
    assert finished_count("finished 42") == 42
    assert finished_count("ready") is None


@pytest.mark.parametrize("status_first", [True, False])
def test_progress_needs_the_status_and_every_message(status_first):
    twin, replay = _pair()
    twin.subscribe("rws/#", lambda topic, m: None)
    progress = ReplayProgress(twin)
    if status_first:
        replay.publish_status("replay", "finished 2")
    replay.publish("rws/lobith/turbidity", MSG)
    assert not progress.finished()
    replay.publish("rws/lobith/turbidity", MSG)
    if not status_first:
        assert not progress.finished()
        replay.publish_status("replay", "finished 2")
    assert progress.finished()


def test_replay_sees_a_twin_that_was_ready_before_it_connected():
    net = FakeNetwork()
    twin = MqttBroker(client=FakeClient(net), owns_status="twin")
    twin.publish_status("twin", READY, retain=True)
    wait_for_twin(MqttBroker(client=FakeClient(net)), timeout_s=0.1)


def test_replay_does_not_start_for_a_twin_that_has_gone():
    net = FakeNetwork()
    twin = MqttBroker(client=FakeClient(net), owns_status="twin")
    twin.publish_status("twin", READY, retain=True)
    twin.close()
    with pytest.raises(TimeoutError, match="start `rdt twin` first"):
        wait_for_twin(MqttBroker(client=FakeClient(net)), timeout_s=0.05)


def test_progress_surfaces_a_failed_handler():
    twin, replay = _pair()

    def fail(topic, m):
        raise ValueError("bad reading")

    twin.subscribe("rws/#", fail)
    progress = ReplayProgress(twin)
    with pytest.raises(ValueError):
        replay.publish("rws/lobith/turbidity", MSG)
    with pytest.raises(RuntimeError, match="handler failed"):
        progress.finished()
