import json
import os
import re
import socket
import time
from itertools import chain
from typing import Any, NamedTuple

import httpx2
import keyring
import platformdirs
import pytest
from keyring.backend import KeyringBackend
from keyring.errors import PasswordDeleteError
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessageChunk
from langchain_core.messages.tool import tool_call_chunk as create_tool_call_chunk
from langchain_core.outputs import ChatGenerationChunk
from pydantic import Field

os.environ["TZ"] = "UTC"
time.tzset()

_connect = socket.socket.connect
_create_connection = socket.create_connection
_getaddrinfo = socket.getaddrinfo


def _no_network(*args, **kwargs):
    raise RuntimeError("tests must not use the network")


@pytest.fixture(autouse=True)
def block_network(request, monkeypatch):
    if request.node.get_closest_marker("live"):
        return
    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    monkeypatch.setattr(socket, "getaddrinfo", _no_network)


@pytest.fixture(autouse=True)
def data_folder(monkeypatch, tmp_path):
    """Every test, a live one too, keeps TerLLM's data, the session's conversations, under `tmp_path`."""
    monkeypatch.setattr(platformdirs, "user_data_path", lambda *args, **kwargs: tmp_path / "data")


def _local(host, call):
    if host != "127.0.0.1":
        raise RuntimeError("tests must not use the network")
    return call()


@pytest.fixture
def loopback(monkeypatch):
    """Let the test reach 127.0.0.1, where `terllm serve` listens; every other address stays blocked."""
    monkeypatch.setattr(
        socket.socket, "connect", lambda self, address: _local(address[0], lambda: _connect(self, address))
    )
    monkeypatch.setattr(
        socket,
        "create_connection",
        lambda address, *args, **kwargs: _local(address[0], lambda: _create_connection(address, *args, **kwargs)),
    )
    monkeypatch.setattr(
        socket, "getaddrinfo", lambda host, *args, **kwargs: _local(host, lambda: _getaddrinfo(host, *args, **kwargs))
    )


class Cut(NamedTuple):
    """A reply that streams `text` and then fails with `error`; without streaming it only fails."""

    text: str
    error: BaseException


class FakeChatModel(GenericFakeChatModel):
    """The one fake chat model of the tests: it answers from `messages` in turn and raises the exceptions among them.

    It keeps the messages of every call in `calls`. Binding tools returns the model itself: its replies are scripted,
    so tools do not change them.
    """

    calls: list[Any] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append(messages)
        reply = next(self.messages)
        if isinstance(reply, Cut):
            reply = reply.error
        if isinstance(reply, BaseException):
            raise reply
        self.messages = chain([reply], self.messages)
        return super()._generate(messages, stop, run_manager, **kwargs)

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        """Stream the reply word by word as providers do, then its tool calls and metadata in a last chunk."""
        reply = next(self.messages)
        if isinstance(reply, Cut):
            self.calls.append(messages)
            for piece in re.split(r"(\s)", reply.text):
                if piece:
                    if run_manager:
                        run_manager.on_llm_new_token(piece)
                    yield ChatGenerationChunk(message=AIMessageChunk(piece))
            raise reply.error
        self.messages = chain([reply], self.messages)
        reply = self._generate(messages, stop, run_manager, **kwargs).generations[0].message
        calls = [
            create_tool_call_chunk(name=call["name"], args=json.dumps(call["args"]), id=call["id"], index=index)
            for index, call in enumerate(reply.tool_calls)
        ]
        pieces = [AIMessageChunk(piece, id=reply.id) for piece in re.split(r"(\s)", reply.text) if piece]
        last = AIMessageChunk(
            "",
            id=reply.id,
            tool_call_chunks=calls,
            response_metadata=reply.response_metadata,
            usage_metadata=reply.usage_metadata,
            chunk_position="last",
        )
        for piece in [*pieces, last]:
            chunk = ChatGenerationChunk(message=piece)
            if run_manager:
                run_manager.on_llm_new_token(piece.text, chunk=chunk)
            yield chunk

    def bind_tools(self, tools, **kwargs):
        return self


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
def memory_keyring(request, monkeypatch):
    """Every test but a live one gets an empty in-memory keychain and no key environment variables."""
    if request.node.get_closest_marker("live"):
        yield None
        return
    for name in ("GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    saved = keyring.get_keyring()
    backend = InMemoryKeyring()
    keyring.set_keyring(backend)
    yield backend
    keyring.set_keyring(saved)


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
