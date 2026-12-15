"""HTTP client for the llama.cpp server that serves M3 (#7, #22).

The CPU-only API image never compiles llama-cpp-python: the quantised `m3.gguf` runs in the official
llama.cpp server container, and this module sends prompts and streams back tokens. It implements
the `summarize.m3.Generator` protocol (`generate(batch, max_new_tokens)`) so the deployed model plugs
into `M3Answerer` exactly like `HFGenerator`; `stream(...)` yields tokens for SSE endpoints.

    client = LlamaServerClient("http://llm:8080")   # default: $ORGMEMORY_LLM_URL or http://llm:8080
    answer = client.generate([messages], max_new_tokens=150)[0]
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from typing import Any

DEFAULT_BASE_URL = "http://llm:8080"


class LLMError(RuntimeError):
    """The llama.cpp server is unreachable or returned an error."""


def _urlopen(request: urllib.request.Request, timeout: float) -> Any:
    return urllib.request.urlopen(request, timeout=timeout)


class LlamaServerClient:
    """Greedy chat/raw completion client for the llama.cpp server's OpenAI and native endpoints."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float = 120.0,
        model: str = "m3",
        opener: Callable[[urllib.request.Request, float], Any] | None = None,
    ) -> None:
        url = base_url or os.environ.get("ORGMEMORY_LLM_URL") or DEFAULT_BASE_URL
        self.base_url = url.rstrip("/")
        self.timeout = float(timeout)
        self.model = model
        self._opener = opener or _urlopen

    def _open(self, path: str, payload: dict[str, Any], *, accept: str = "text/event-stream") -> Any:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json", "Accept": accept},
            method="POST",
        )
        try:
            return self._opener(request, self.timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:1000]
            raise LLMError(f"llama.cpp server returned HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise LLMError(f"llama.cpp server at {self.base_url} is unreachable: {exc.reason}") from exc
        except OSError as exc:
            raise LLMError(f"llama.cpp server at {self.base_url} is unreachable: {exc}") from exc

    @staticmethod
    def _sse_payloads(response: Any) -> Iterator[dict[str, Any]]:
        try:
            for raw in response:
                line = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
                line = line.strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    parsed = json.loads(data)
                except json.JSONDecodeError as exc:
                    raise LLMError(f"malformed SSE payload from llama.cpp server: {data[:200]}") from exc
                if not isinstance(parsed, dict):
                    continue
                if parsed.get("error"):
                    raise LLMError(f"llama.cpp server error: {parsed['error']}")
                yield parsed
        finally:
            close = getattr(response, "close", None)
            if close is not None:
                close()

    def stream(
        self,
        messages: Sequence[dict[str, str]],
        max_new_tokens: int,
        **options: Any,
    ) -> Iterator[str]:
        """Yield streamed tokens for one chat conversation (OpenAI-compatible endpoint)."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [dict(message) for message in messages],
            "max_tokens": int(max_new_tokens),
            "stream": True,
            "temperature": 0.0,
        }
        payload.update(options)
        response = self._open("/v1/chat/completions", payload)
        for chunk in self._sse_payloads(response):
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0] or {}
            delta = choice.get("delta") or {}
            text = delta.get("content")
            if text is None:
                text = choice.get("text")
            if text:
                yield str(text)

    def generate(self, batch: Sequence[list[dict[str, str]]], max_new_tokens: int) -> list[str]:
        """Greedy completions of chat prompts, one per prompt (`summarize.m3.Generator`)."""
        return [
            "".join(self.stream(messages, max_new_tokens)).strip()
            for messages in batch
        ]

    def stream_completion(
        self, prompt: str, max_new_tokens: int, **options: Any
    ) -> Iterator[str]:
        """Yield streamed tokens for one raw prompt (llama.cpp native `/completion` endpoint)."""
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": int(max_new_tokens),
            "stream": True,
            "temperature": 0.0,
        }
        payload.update(options)
        response = self._open("/completion", payload)
        for chunk in self._sse_payloads(response):
            text = chunk.get("content")
            if text is None:
                choices = chunk.get("choices") or []
                if choices:
                    text = (choices[0] or {}).get("text")
            if text:
                yield str(text)
            if chunk.get("stop"):
                break

    def complete(self, prompt: str, max_new_tokens: int, **options: Any) -> str:
        """Greedy completion of a raw prompt."""
        return "".join(self.stream_completion(prompt, max_new_tokens, **options)).strip()


LlamaCppClient = LlamaServerClient
LlamaServerGenerator = LlamaServerClient
