from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from collections.abc import AsyncIterator, Iterable
from typing import Any, Awaitable, Callable, Protocol


@dataclass
class InferenceRequest:
    messages: list[dict[str, Any]] = field(default_factory=list)
    prompt: str | None = None
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    images: list[Any] | None = None
    model: str | None = None
    seed: int | None = None
    n: int = 1
    tools: list[dict[str, Any]] | None = None
    response_format: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    request_id: str | None = None

    def __post_init__(self) -> None:
        if not self.messages and self.prompt is None:
            raise ValueError("Either messages or prompt is required")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if self.temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if self.n < 1:
            raise ValueError("n must be positive")
        if self.request_id is None:
            self.request_id = request_fingerprint(self)


@dataclass
class InferenceResult:
    text: str
    request_id: str | None = None
    choices: list[str] = field(default_factory=list)
    model: str | None = None
    engine: str | None = None
    usage: dict[str, int] = field(default_factory=dict)
    latency_s: float | None = None
    error: str | None = None
    raw: dict[str, Any] | None = None


GenerateRequest = InferenceRequest
GenerateResult = InferenceResult


@dataclass
class LogprobRequest:
    messages: list[dict[str, Any]]
    continuations: list[str]
    images: list[Any] | None = None
    request_id: str | None = None


@dataclass
class LogprobResult:
    logprobs: list[float] = field(default_factory=list)
    request_id: str | None = None


class InferenceBackend(Protocol):
    name: str

    def generate(self, requests: list[InferenceRequest]) -> list[InferenceResult]: ...

    def logprobs(self, requests: list[LogprobRequest]) -> list[LogprobResult]: ...

    def close(self) -> None: ...


class AsyncInferenceClient(Protocol):
    async def generate(
        self, requests: list[InferenceRequest]
    ) -> list[InferenceResult]: ...

    def generate_stream(
        self,
        requests: Iterable[InferenceRequest],
        *,
        ordered: bool = True,
        return_errors: bool = False,
    ) -> AsyncIterator[InferenceResult]: ...

    async def logprobs(self, requests: list[LogprobRequest]) -> list[LogprobResult]: ...

    async def close(self) -> None: ...


@dataclass
class EngineHandle:
    backend: str
    model: str
    base_url: str | None
    client: InferenceBackend
    capabilities: frozenset[str]
    metadata: dict[str, Any] = field(default_factory=dict)
    _stop: Callable[[], None] = lambda: None
    _stopped: bool = field(default=False, init=False, repr=False)

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        try:
            self.client.close()
        finally:
            self._stop()

    def async_client(
        self, *, max_concurrency: int | None = None
    ) -> AsyncInferenceClient:
        from liquid_finetune.inference.client import AsyncBackendClient

        if max_concurrency is None:
            max_concurrency = 1 if self.base_url is None else 16
        return AsyncBackendClient(
            self.client,
            max_concurrency=max_concurrency,
            capabilities=self.capabilities,
        )


def request_fingerprint(request: InferenceRequest) -> str:
    """Hash request semantics without decoding or hashing image pixels."""
    image_refs = []
    for index, image in enumerate(request.images or []):
        image_refs.append(
            getattr(image, "filename", None)
            or getattr(image, "name", None)
            or f"image:{index}"
        )
    payload = {
        "messages": _fingerprint_value(request.messages),
        "prompt": request.prompt,
        "max_new_tokens": request.max_new_tokens,
        "temperature": request.temperature,
        "top_p": request.top_p,
        "model": request.model,
        "seed": request.seed,
        "n": request.n,
        "tools": _fingerprint_value(request.tools),
        "response_format": _fingerprint_value(request.response_format),
        "images": image_refs,
        "metadata": _fingerprint_value(request.metadata),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()[:24]


def _fingerprint_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _fingerprint_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_fingerprint_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    identity = getattr(value, "filename", None) or getattr(value, "name", None)
    return {"object": type(value).__qualname__, "identity": identity}


AsyncRequestFn = Callable[[InferenceRequest], Awaitable[InferenceResult]]
