"""Keep per-answer stream progress visible to the synchronous failover middleware."""

from contextvars import ContextVar
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk


class StreamProgress(BaseCallbackHandler):
    """Record text in the model callback before the graph consumer receives it.

    A provider may fail while the consumer is still processing queued chunks.
    Checking only the consumer would allow a retry to race those chunks.
    """

    run_inline = True

    def __init__(self) -> None:
        self.started = False
        self._model_runs: set[UUID] = set()

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if metadata and metadata.get("langgraph_node") == "model":
            self._model_runs.add(run_id)

    def on_llm_new_token(self, token, *, chunk=None, run_id: UUID, **kwargs: Any) -> None:
        if run_id in self._model_runs and isinstance(chunk, ChatGenerationChunk):
            message = chunk.message
            if isinstance(message, AIMessageChunk) and message.text:
                self.started = True


active_stream: ContextVar[StreamProgress | None] = ContextVar("active_stream", default=None)
