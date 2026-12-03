"""A fake paho client for tests: clients on one `FakeNetwork` see each other's messages, synchronously."""

from dataclasses import dataclass, field

from rdt.messaging import topic_matches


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


@dataclass
class FakeNetwork:
    clients: list = field(default_factory=list)
    retained: dict[str, bytes] = field(default_factory=dict)


class FakeClient:
    """Like a client of a single broker: publishes go to every matching subscription on the network, retained
    messages are replayed on subscribe (an empty retained payload clears it), and publishes are acknowledged
    at once unless `ack` is False."""

    def __init__(self, network: FakeNetwork | None = None, refuse: bool = False, reject: bool = False,
                 ack: bool = True) -> None:
        self.network = network if network is not None else FakeNetwork()
        self.refuse, self.reject, self.ack = refuse, reject, ack
        self.subscriptions: set[str] = set()
        self.will = None
        self.disconnected = False
        self.on_connect = self.on_message = self.on_publish = None
        self._mid = 0

    @property
    def retained(self) -> dict[str, bytes]:
        return self.network.retained

    def will_set(self, topic, payload=None, qos=0, retain=False):
        self.will = (topic, payload, retain)

    def connect(self, host, port):
        if self.refuse:
            raise ConnectionRefusedError("connection refused")
        self.network.clients.append(self)
        self.on_connect(self, None, {}, _Reason(self.reject), None)

    def loop_start(self):
        pass

    def loop_stop(self):
        pass

    def disconnect(self):
        self.disconnected = True
        self.network.clients.remove(self)

    def subscribe(self, topic, qos=0):
        self.subscriptions.add(topic)
        for t, data in list(self.network.retained.items()):
            if data and topic_matches(topic, t):
                self.on_message(self, None, _Msg(t, data))

    def publish(self, topic, payload, qos=0, retain=False):
        data = payload.encode() if isinstance(payload, str) else payload
        if retain:
            self.network.retained[topic] = data
        for c in list(self.network.clients):
            if any(topic_matches(s, topic) for s in c.subscriptions):
                c.on_message(c, None, _Msg(topic, data))
        self._mid += 1
        if self.ack:
            self.on_publish(self, None, self._mid, _Reason(), None)
        return _Info()
