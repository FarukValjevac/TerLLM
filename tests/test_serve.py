import http.client
import json
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler

import httpx2
import openai
import pytest
from conftest import FakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from terllm import serve
from terllm.catalog import Catalog
from terllm.config import ModelId
from terllm.keys import KeysError
from terllm.state import State

NOW = datetime(2026, 12, 23, 9, tzinfo=UTC)
GEMINI = ModelId("gemini", "gemini-middle")
OPENROUTER = ModelId("openrouter", "vendor/model:free")


def rate_limited() -> openai.RateLimitError:
    request = httpx2.Request("POST", "https://example.invalid/chat/completions")
    response = httpx2.Response(429, headers={"retry-after": "120"}, json={"error": {}}, request=request)
    return openai.RateLimitError("rate limited", response=response, body=None)


@pytest.fixture
def start(tmp_path, loopback):
    """Start `terllm serve` on a free port in a thread over fake models; returns a client and the notices."""
    servers, clients = [], []

    def run(fakes: dict[ModelId, FakeChatModel | Exception], paid: tuple[ModelId, ...] = ()):
        def chat_model(model):
            fake = fakes[model]
            if isinstance(fake, Exception):
                raise fake
            return fake

        notices: list[str] = []
        server = serve.make_server(
            0, list(fakes), chat_model, State(tmp_path / "state.json"), Catalog({}), lambda: NOW, notices.append, paid
        )
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        servers.append(server)
        clients.append(httpx2.Client(base_url=f"http://127.0.0.1:{server.server_port}/v1"))
        return clients[-1], notices

    yield run
    for client in clients:
        client.close()
    for server in servers:
        server.shutdown()
        server.server_close()


def chat(client, **body):
    return client.post("/chat/completions", json={"model": "any", **body})


def test_a_paid_model_that_answers_is_announced(start):
    paid = ModelId("openrouter", "vendor/paid")
    client, notices = start(
        {
            GEMINI: FakeChatModel(messages=iter([rate_limited()])),
            paid: FakeChatModel(messages=iter([AIMessage("Hi.")])),
        },
        (paid,),
    )

    assert chat(client, messages=[{"role": "user", "content": "Hi"}]).json()["model"] == str(paid)
    assert "Answered by the paid model openrouter/vendor/paid." in notices


def test_a_limited_model_fails_over_and_the_answer_names_the_model_that_answered(start):
    first = FakeChatModel(messages=iter([rate_limited()]))
    second = FakeChatModel(messages=iter([AIMessage("Hello.")]))
    client, notices = start({GEMINI: first, OPENROUTER: second})

    response = chat(
        client,
        messages=[
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hi."},
            {"role": "user", "content": "Again"},
        ],
    )

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == str(OPENROUTER)
    assert body["created"] == int(NOW.timestamp())
    assert body["choices"] == [
        {"index": 0, "message": {"role": "assistant", "content": "Hello."}, "finish_reason": "stop"}
    ]
    assert [type(message) for message in second.calls[0]] == [SystemMessage, HumanMessage, AIMessage, HumanMessage]
    assert second.calls[0][0].content == "Be brief."
    assert any(str(GEMINI) in notice for notice in notices)


def test_the_answer_has_no_tools_and_no_instructions_of_terllm(start):
    model = FakeChatModel(messages=iter([AIMessage("Hello.")]))
    client, _ = start({GEMINI: model})

    chat(client, messages=[{"role": "user", "content": "Hi"}])

    assert [message.content for message in model.calls[0]] == ["Hi"]


def test_the_openai_client_gets_the_answer(start):
    client, _ = start({GEMINI: FakeChatModel(messages=iter([AIMessage("Hello.")]))})
    openai_client = openai.OpenAI(base_url=str(client.base_url), api_key="anything", http_client=httpx2.Client())

    completion = openai_client.chat.completions.create(model="any", messages=[{"role": "user", "content": "Hi"}])

    assert completion.choices[0].message.content == "Hello."
    assert completion.model == str(GEMINI)


def test_models_lists_the_configured_order(start):
    client, _ = start({GEMINI: FakeChatModel(messages=iter([])), OPENROUTER: FakeChatModel(messages=iter([]))})

    response = client.get("/models")

    assert response.status_code == 200
    assert [model["id"] for model in response.json()["data"]] == [str(GEMINI), str(OPENROUTER)]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (json.dumps({"messages": [{"role": "user", "content": "Hi"}], "stream": True}), "Streaming"),
        (json.dumps({"messages": [{"role": "user", "content": "Hi"}], "tools": [{"type": "function"}]}), "tools"),
        ("{not json", "not valid JSON"),
        ("[]", "JSON object"),
        (json.dumps({"messages": []}), "non-empty"),
        (json.dumps({"messages": [{"role": "tool", "content": "x"}]}), "role"),
        (json.dumps({"messages": [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]}), "string"),
    ],
)
def test_a_request_it_cannot_take_gets_a_400(start, content, message):
    model = FakeChatModel(messages=iter([AIMessage("Hello.")]))
    client, _ = start({GEMINI: model})

    response = client.post("/chat/completions", content=content, headers={"content-type": "application/json"})

    assert response.status_code == 400
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert message in response.json()["error"]["message"]
    assert model.calls == []


def test_no_available_model_gets_a_503_with_the_reason(start):
    client, _ = start({GEMINI: FakeChatModel(messages=iter([rate_limited()]))})

    response = chat(client, messages=[{"role": "user", "content": "Hi"}])

    assert response.status_code == 503
    assert "No model is available" in response.json()["error"]["message"]


def test_no_key_gets_a_503(start):
    client, _ = start({GEMINI: KeysError("No gemini key.")})

    response = chat(client, messages=[{"role": "user", "content": "Hi"}])

    assert response.status_code == 503
    assert response.json()["error"]["message"] == "No gemini key."


def test_an_unexpected_error_gets_a_500_without_the_key(start, memory_keyring):
    memory_keyring.set_password("terllm", "gemini", "key-not-real")
    client, _ = start({GEMINI: FakeChatModel(messages=iter([RuntimeError("failed with key-not-real")]))})

    response = chat(client, messages=[{"role": "user", "content": "Hi"}])

    assert response.status_code == 500
    assert response.json()["error"]["message"] == "RuntimeError: failed with [REDACTED]"


def test_a_failed_write_shows_its_traceback_without_the_key(start, memory_keyring, monkeypatch, capsys):
    memory_keyring.set_password("terllm", "gemini", "key-not-real")
    client, notices = start({GEMINI: FakeChatModel(messages=iter([RuntimeError("failed with key-not-real")]))})

    def gone(self, *args):
        raise BrokenPipeError("the client left")

    monkeypatch.setattr(BaseHTTPRequestHandler, "send_response", gone)
    with pytest.raises(httpx2.HTTPError):
        chat(client, messages=[{"role": "user", "content": "Hi"}])

    assert "BrokenPipeError: the client left" in notices
    assert "RuntimeError: failed with [REDACTED]" in notices
    assert "key-not-real" not in "".join(notices) + capsys.readouterr().err


@pytest.mark.parametrize("host", ["evil.example:8765", "evil.example", "127.0.0.1:1"])
def test_a_request_for_another_host_gets_a_403(start, host):
    model = FakeChatModel(messages=iter([AIMessage("Hello.")]))
    client, _ = start({GEMINI: model})

    for response in (
        client.get("/models", headers={"host": host}),
        client.post(
            "/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}]}, headers={"host": host}
        ),
    ):
        assert response.status_code == 403
        assert response.json()["error"]["type"] == "forbidden"
    assert model.calls == []


def test_localhost_as_the_host_is_answered(start):
    client, _ = start({GEMINI: FakeChatModel(messages=iter([]))})

    assert client.get("/models", headers={"host": f"localhost:{client.base_url.port}"}).status_code == 200


def test_a_post_that_is_not_json_gets_a_415(start):
    model = FakeChatModel(messages=iter([AIMessage("Hello.")]))
    client, _ = start({GEMINI: model})
    body = json.dumps({"messages": [{"role": "user", "content": "Hi"}]})

    response = client.post("/chat/completions", content=body, headers={"content-type": "text/plain"})

    assert response.status_code == 415
    assert model.calls == []


@pytest.mark.parametrize("length", ["abc", "-1"])
def test_a_bad_content_length_gets_a_400(start, length):
    client, _ = start({GEMINI: FakeChatModel(messages=iter([]))})
    port = client.base_url.port
    assert port
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    connection.putrequest("POST", "/v1/chat/completions", skip_accept_encoding=True)
    connection.putheader("content-type", "application/json")
    connection.putheader("content-length", length)
    connection.endheaders()

    response = connection.getresponse()

    assert response.status == 400
    assert "content-length" in json.loads(response.read())["error"]["message"]
    connection.close()


def test_an_unknown_path_gets_a_404(start):
    client, _ = start({GEMINI: FakeChatModel(messages=iter([]))})

    assert client.get("/v1/nothing").status_code == 404
    assert client.post("/completions", json={}).status_code == 404


def test_it_binds_to_localhost_only(tmp_path):
    with serve.make_server(
        0, [GEMINI], FakeChatModel, State(tmp_path / "state.json"), Catalog({}), lambda: NOW, print
    ) as server:
        assert server.server_address[0] == "127.0.0.1"
