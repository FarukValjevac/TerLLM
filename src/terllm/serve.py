"""`terllm serve`: an OpenAI-compatible chat completions endpoint on `127.0.0.1`, answered through the failover.

`POST /v1/chat/completions` runs the request's messages on an agent of its own (`agent.build_agent` without a folder:
no tools, no instructions of TerLLM's), so every request gets the same failover over the configured order as `ask`.
The response names the model that answered. `GET /v1/models` lists the order. No streaming and no client tools yet:
a request asking for either gets a 400. Every error body goes through `keys.redact`, and so does the traceback of a
request that failed past its handler, such as a client gone before its answer was sent.

Binding to 127.0.0.1 does not keep a web page in the user's browser out, so a request must name the server itself
as its `Host` (no DNS rebinding) and a POST must be `application/json`, which a page cannot send across origins
without a preflight, and the server answers none.
"""

import json
import traceback
import uuid
from collections.abc import Callable, Collection, Sequence
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from terllm import agent, keys
from terllm.catalog import Catalog
from terllm.config import ModelId
from terllm.middleware import NoModelAvailable
from terllm.state import State

HOST = "127.0.0.1"

_ROLES: dict[str, type[BaseMessage]] = {
    "system": SystemMessage,
    "developer": SystemMessage,
    "user": HumanMessage,
    "assistant": AIMessage,
}


class _BadRequest(Exception):
    pass


def make_server(
    port: int,
    models: Sequence[ModelId],
    chat_model: Callable[[ModelId], BaseChatModel],
    state: State,
    catalog: Catalog,
    clock: Callable[[], datetime],
    notify: Callable[[str], None],
    paid: Collection[ModelId] = (),
) -> ThreadingHTTPServer:
    """A server bound to `127.0.0.1:port` (0 picks a free port); the caller runs `serve_forever` and closes it. A
    model in `paid` costs money, and `notify` hears when one answers."""

    def complete(body: dict) -> dict:
        answered: list[ModelId] = []
        built = agent.build_agent(
            models, chat_model, state, catalog, clock, notify, None, answered=answered.append, paid=paid
        )
        text = agent.answer(built, _messages(body))
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(clock().timestamp()),
            "model": str(answered[-1]),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if not self._local():
                return self._error(403, "Only requests to this server's own address are answered.", "forbidden")
            if self.path != "/v1/models":
                return self._error(404, f"No route {self.path}.", "not_found")
            data = [{"id": str(model), "object": "model", "created": 0, "owned_by": model.provider} for model in models]
            self._send(200, {"object": "list", "data": data})

        def do_POST(self) -> None:
            if not self._local():
                return self._error(403, "Only requests to this server's own address are answered.", "forbidden")
            if self.path != "/v1/chat/completions":
                return self._error(404, f"No route {self.path}.", "not_found")
            if self.headers.get_content_type() != "application/json":
                return self._error(415, "The body must be `application/json`.", "invalid_request_error")
            try:
                length = self.headers.get("content-length") or "0"
                if not (length.isascii() and length.isdecimal()):
                    raise _BadRequest("`content-length` must be a number of bytes.")
                body = json.loads(self.rfile.read(int(length)))
                if not isinstance(body, dict):
                    raise _BadRequest("The body must be a JSON object.")
                if body.get("stream"):
                    raise _BadRequest("Streaming is not supported yet; send `stream: false`.")
                if body.get("tools"):
                    raise _BadRequest("Client tools are not supported yet.")
                self._send(200, complete(body))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._error(400, "The body is not valid JSON.", "invalid_request_error")
            except _BadRequest as error:
                self._error(400, str(error), "invalid_request_error")
            except (NoModelAvailable, keys.KeysError) as error:
                self._error(503, str(error), "service_unavailable")
            except Exception as error:  # the default handler would print its traceback unredacted and the client hang
                self._error(500, f"{type(error).__name__}: {error}", "server_error")

        def _local(self) -> bool:
            port = server.server_port
            return self.headers.get("host") in {f"{HOST}:{port}", f"localhost:{port}"}

        def _error(self, status: int, message: str, kind: str) -> None:
            self._send(status, {"error": {"message": keys.redact(message), "type": kind, "code": None}})

        def _send(self, status: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            pass  # the default writes every request to stderr, past `keys.shown`

    server = ThreadingHTTPServer((HOST, port), Handler)

    def handle_error(request: object, client_address: object) -> None:
        for line in keys.redact(traceback.format_exc()).splitlines():
            notify(line)

    server.handle_error = handle_error  # the default prints the traceback past `keys.redact`
    return server


def _messages(body: dict) -> list[BaseMessage]:
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise _BadRequest("`messages` must be a non-empty list.")
    result = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in _ROLES:
            raise _BadRequest(f"Each message needs a role of {', '.join(_ROLES)}.")
        if not isinstance(content := message.get("content"), str):
            raise _BadRequest("Each message's `content` must be a string.")
        result.append(_ROLES[message["role"]](content))
    return result
