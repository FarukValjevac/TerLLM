import os
import socket
import time

import httpx2
import keyring
import pytest
from keyring.backend import KeyringBackend
from keyring.errors import PasswordDeleteError
from langchain_core.language_models import GenericFakeChatModel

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


@pytest.fixture(autouse=True)
def fake_models_take_tools(monkeypatch):
    """The agent always has tools, and `GenericFakeChatModel` cannot bind them: binding returns the model itself.

    Its replies are scripted, so the tools would not change them anyway.
    """
    monkeypatch.setattr(GenericFakeChatModel, "bind_tools", lambda self, tools, **kwargs: self, raising=False)


class InMemoryKeyring(KeyringBackend):
    priority = 0

    def __init__(self):
        super().__init__()
        self.passwords = {}

    def get_password(self, service, username):
        return self.passwords.get((service, username))

    def set_password(self, service, username, password):
        self.passwords[(service, username)] = password

    def delete_password(self, service, username):
        if self.passwords.pop((service, username), None) is None:
            raise PasswordDeleteError("not found")


@pytest.fixture(autouse=True)
def memory_keyring(monkeypatch):
    """Every test gets an empty in-memory keychain and no key environment variables."""
    for name in ("GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    backend = InMemoryKeyring()
    keyring.set_keyring(backend)
    return backend


class MockServer:
    """An `httpx2.Client` that records each request and answers from `replies` in turn, repeating the last one.

    A reply is an `httpx2.Response` or an exception to raise.
    """

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.client = httpx2.Client(transport=httpx2.MockTransport(self._handle))

    def _handle(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def serve():
    """Start a `MockServer`; HTTP clients are injected, so tests pass it `server.client`."""
    servers = []

    def start(*replies):
        servers.append(MockServer(*replies))
        return servers[-1]

    yield start
    for server in servers:
        server.client.close()
