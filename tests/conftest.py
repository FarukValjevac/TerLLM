import os
import socket
import time

import pytest

os.environ["TZ"] = "UTC"
time.tzset()


def _no_network(*args, **kwargs):
    raise RuntimeError("tests must not use the network")


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    monkeypatch.setattr(socket, "getaddrinfo", _no_network)
