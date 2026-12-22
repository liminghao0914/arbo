"""The LLM backbone: an adapter for any OpenAI-compatible ``/v1/chat/completions`` endpoint.

The adapter sends one request per agent turn. It retries transient errors with backoff and
returns every outcome, a failed request included, as a :class:`Reply`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from arbo.config import LLMConfig

logger = logging.getLogger(__name__)

_RETRY_MAX_ATTEMPTS = 5
_RETRY_BASE_DELAY = 15  # seconds; doubles each attempt
_RETRYABLE_STATUS_CODES = {429, 502, 503, 529}
_RETRYABLE_ERROR_CLASSES = {
    "RateLimitError", "APIConnectionError", "APITimeoutError", "APIConnectionTimeoutError", "InternalServerError",
}
# Connection errors carry no status code, so transient errors are also matched by message.
_RETRYABLE_PHRASES = (
    "429", "rate limit", "overloaded", "529", "503",
    "connection error", "connection reset", "connection aborted", "timed out", "timeout",
)
_USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


@dataclass
class Reply:
    """The reply of one LLM turn."""

    content: str = ""
    # OpenAI-format tool calls: {"id": ..., "type": "function", "function": {"name": ..., "arguments": ...}}
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"  # "stop", "tool_calls", "length" or "error"
    error: Exception | None = None  # set when finish_reason is "error"
    usage: dict[str, Any] = field(default_factory=dict)  # the provider's token counts, when it reports them


def _record_usage(model: str, request: dict[str, Any], reply: Reply) -> None:
    """Append one JSON line per LLM turn to the file ``ARBO_LLM_USAGE_LOG`` names.

    A non-streaming reply carries the provider's ``usage`` object, which is logged as is. A
    streaming reply does not, so the characters sent and received are logged either way, with
    chars / 4 as a token estimate.
    """
    usage_log = os.environ.get("ARBO_LLM_USAGE_LOG") or ""
    if not usage_log:
        return
    try:
        prompt_chars = len(json.dumps(request.get("messages") or [], ensure_ascii=False))
        if request.get("tools"):
            prompt_chars += len(json.dumps(request["tools"], ensure_ascii=False))
        completion_chars = len(reply.content or "")
        for tool_call in reply.tool_calls:
            completion_chars += len(json.dumps(tool_call, ensure_ascii=False))
        record = {
            "t": time.time(), "model": model,
            "prompt_chars": prompt_chars, "completion_chars": completion_chars,
            "prompt_tokens_est": prompt_chars / 4,
            "completion_tokens_est": completion_chars / 4,
            "finish_reason": reply.finish_reason,
        }
        record.update({key: reply.usage[key] for key in _USAGE_KEYS if reply.usage.get(key) is not None})
        with open(usage_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except Exception:  # accounting must never break a run
        logger.debug("LLM usage accounting failed", exc_info=True)


def _is_retryable_error(exc: Exception) -> bool:
    """True for a transient error: a rate limit, an overloaded server, a dropped connection, a timeout."""
    if type(exc).__name__ in _RETRYABLE_ERROR_CLASSES:
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    if status and int(status) in _RETRYABLE_STATUS_CODES:
        return True
    message = str(exc).lower()
    return any(phrase in message for phrase in _RETRYABLE_PHRASES)


def _request_with_retry(create: Callable[[], Any]) -> tuple[Any, Exception | None]:
    """Run one provider request, retrying transient errors with backoff."""
    attempt = 0
    while True:
        try:
            return create(), None
        except Exception as exc:
            if not _is_retryable_error(exc) or attempt >= _RETRY_MAX_ATTEMPTS:
                return None, exc
            delay = _RETRY_BASE_DELAY * (2 ** attempt)
            logger.warning("OpenAICompatAdapter: transient error (attempt %d/%d), retrying in %ds … error=%s",
                           attempt + 1, _RETRY_MAX_ATTEMPTS, delay, exc)
            attempt += 1
            time.sleep(delay)


def _content_to_text(content: Any) -> str:
    """An OpenAI-style message content value (a string, or a list of parts) as plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
            else:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content)


def _tool_call_to_dict(tool_call: Any, index: int) -> dict[str, Any]:
    """A tool call of the SDK as a plain dict."""
    function = getattr(tool_call, "function", None)
    return {
        "id": getattr(tool_call, "id", None) or f"tool_call_{index}",
        "type": getattr(tool_call, "type", "function"),
        "function": {
            "name": getattr(function, "name", "") if function else "",
            "arguments": getattr(function, "arguments", "") if function else "",
        },
    }


def _replayed(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The conversation as it is sent back, in a form strict providers accept.

    An assistant message without content and without tool calls is left out. A backbone may
    repeat its structured tool calls as ``<tool_call>`` text, which some servers' chat
    templates fail to parse in a replayed message, so that text is removed.
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg["role"] == "assistant":
            if msg.get("tool_calls"):
                content = re.sub(r"\s*</?tool_call>\s*", "", msg["content"])
                content = re.sub(r'\{"name"\s*:.*?\}\s*$', "", content, flags=re.DOTALL).strip()
                msg = {**msg, "content": content or None}
            elif not msg["content"]:
                continue
        out.append(msg)
    return out


class OpenAICompatAdapter:
    """Sends the agent's turns to one model on an OpenAI-compatible endpoint.

    ``client`` is an ``openai.OpenAI`` client. ``streaming`` selects server-sent events over a
    single blocking request. ``temperature``, ``max_tokens`` and the optional
    ``frequency_penalty`` and ``extra_body`` go into every request.
    """

    def __init__(
        self,
        client: Any,
        model: str,
        *,
        streaming: bool,
        temperature: float,
        max_tokens: int,
        frequency_penalty: float | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._streaming = streaming
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._frequency_penalty = frequency_penalty
        self._extra_body = dict(extra_body) if extra_body else None

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None) -> Reply:
        """Run one turn: ``messages`` in the OpenAI chat format, ``tools`` as function schemas.

        Never raises. A failed request comes back with ``finish_reason="error"``.
        """
        request = self._request(messages, tools)
        response, error = _request_with_retry(lambda: self._client.chat.completions.create(**request))
        if error is None:
            try:
                reply = self._read_stream(response) if self._streaming else self._read_response(response)
            except Exception as exc:
                error = exc
        if error is not None:
            logger.error("OpenAICompatAdapter: request failed | error=%s", error)
            reply = Reply(finish_reason="error", error=error)
        _record_usage(self._model, request, reply)
        return reply

    def _request(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self._model,
            "messages": _replayed(messages),
            "temperature": self._temperature,
            "stream": self._streaming,
            "max_tokens": self._max_tokens,
        }
        if self._frequency_penalty is not None:
            request["frequency_penalty"] = self._frequency_penalty
        if self._streaming:
            # The openai SDK adds stream_options.include_usage by default, which several
            # OpenAI-compatible endpoints reject.
            request["stream_options"] = {"include_usage": False}
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        if self._extra_body:
            # Fields the OpenAI schema does not define reach the request body through the SDK's extra_body.
            request["extra_body"] = dict(self._extra_body)
        return request

    @staticmethod
    def _read_stream(stream: Any) -> Reply:
        content_parts: list[str] = []
        tool_calls: dict[int, dict[str, Any]] = {}
        finish_reason = "stop"
        try:
            for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                if delta.content:
                    content_parts.append(delta.content)
                for part in delta.tool_calls or []:
                    tool_call = tool_calls.setdefault(
                        part.index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if part.id:
                        tool_call["id"] = part.id
                    if part.function:
                        if part.function.name:
                            tool_call["function"]["name"] += part.function.name
                        if part.function.arguments:
                            tool_call["function"]["arguments"] += part.function.arguments
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
        finally:
            try:
                stream.close()
            except Exception:
                pass
        return Reply(
            content="".join(content_parts).strip(),
            tool_calls=[tool_calls[i] for i in sorted(tool_calls)],
            finish_reason=finish_reason,
        )

    @staticmethod
    def _read_response(response: Any) -> Reply:
        choices = getattr(response, "choices", None) or []
        if not choices:
            return Reply()
        choice = choices[0]
        message = getattr(choice, "message", None)
        content = _content_to_text(getattr(message, "content", None)).strip()
        tool_calls = [_tool_call_to_dict(tc, i) for i, tc in enumerate(getattr(message, "tool_calls", None) or [])]
        if tool_calls and content:
            # Structured tool calls repeated as <tool_call> text (see _replayed).
            content = re.sub(r"\s*</?tool_call>\s*", " ", content).strip()
            content = re.sub(r'\{"name"\s*:.*$', "", content, flags=re.DOTALL).strip()
        usage = getattr(response, "usage", None)
        return Reply(
            content=content,
            tool_calls=tool_calls,
            finish_reason=getattr(choice, "finish_reason", None) or ("tool_calls" if tool_calls else "stop"),
            usage={key: getattr(usage, key, None) for key in _USAGE_KEYS} if usage is not None else {},
        )


def create_adapter(llm: LLMConfig) -> OpenAICompatAdapter:
    """The adapter that sends every request of a run to the backbone ``llm``."""
    import openai

    # The SDK's own retry is off: the adapter retries transient errors itself, with a longer backoff.
    client = openai.OpenAI(api_key=llm.api_key, base_url=llm.base_url, max_retries=0, timeout=llm.timeout_s)
    return OpenAICompatAdapter(
        client=client,
        model=llm.model,
        streaming=llm.streaming,
        temperature=llm.temperature,
        max_tokens=llm.max_tokens,
        frequency_penalty=llm.frequency_penalty,
        extra_body=llm.extra_body,
    )
