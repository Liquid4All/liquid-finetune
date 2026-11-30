from __future__ import annotations

import asyncio
import base64
import io
import time
from collections import deque
from collections.abc import AsyncIterator, Iterable
from typing import Any

from liquid_finetune.inference.types import (
    AsyncRequestFn,
    InferenceBackend,
    InferenceRequest,
    InferenceResult,
    LogprobRequest,
    LogprobResult,
)


class OpenAICompatibleBackend:
    name = "openai-compatible"

    def __init__(
        self,
        base_url: str,
        model_id: str = "default",
        *,
        api_key: str | None = None,
        timeout: float = 600.0,
        retries: int = 2,
        session=None,
    ):
        import requests

        self.base_url = base_url.rstrip("/")
        self.model_id = model_id
        self.timeout = timeout
        self.retries = retries
        self.session = session or requests.Session()
        if api_key:
            self.session.headers.update({"Authorization": f"Bearer {api_key}"})

    def generate(self, requests: list[InferenceRequest]) -> list[InferenceResult]:
        return [self._generate_one(request) for request in requests]

    def _generate_one(self, request: InferenceRequest) -> InferenceResult:
        messages = request.messages or [{"role": "user", "content": request.prompt}]
        if request.images:
            messages = _embed_images(messages, request.images)
        payload: dict[str, Any] = {
            "model": request.model or self.model_id,
            "messages": messages,
            "max_tokens": request.max_new_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "n": request.n,
        }
        for key in ("seed", "tools", "response_format"):
            value = getattr(request, key)
            if value is not None:
                payload[key] = value

        started = time.monotonic()
        response = None
        for attempt in range(self.retries + 1):
            try:
                response = self.session.post(
                    _chat_completions_url(self.base_url),
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                break
            except Exception:
                if attempt == self.retries:
                    raise
                time.sleep(min(2**attempt, 4))

        data = response.json()
        choices = [choice["message"].get("content") or "" for choice in data["choices"]]
        usage = {
            key: int(value)
            for key, value in (data.get("usage") or {}).items()
            if isinstance(value, (int, float))
        }
        return InferenceResult(
            text=choices[0] if choices else "",
            choices=choices,
            request_id=request.request_id,
            model=data.get("model") or payload["model"],
            engine=self.name,
            usage=usage,
            latency_s=time.monotonic() - started,
            raw=data,
        )

    def logprobs(self, requests: list[LogprobRequest]) -> list[LogprobResult]:
        raise NotImplementedError(
            "OpenAI-compatible continuation scoring is unavailable"
        )

    def close(self) -> None:
        self.session.close()


class VLLMServerBackend(OpenAICompatibleBackend):
    name = "vllm-server"

    def __init__(
        self,
        base_url: str,
        model_id: str = "default",
        timeout: float = 600.0,
    ):
        super().__init__(base_url, model_id, timeout=timeout)


class VLLMInProcessBackend:
    name = "vllm-in-process"

    def __init__(
        self,
        model_path: str,
        tensor_parallel_size: int = 1,
        dtype: str = "bfloat16",
        gpu_memory_utilization: float = 0.9,
        max_model_len: int | None = None,
        trust_remote_code: bool = True,
        **extra_llm_kwargs,
    ):
        from vllm import LLM

        self.model_path = model_path
        kwargs: dict = {
            "model": model_path,
            "tensor_parallel_size": tensor_parallel_size,
            "dtype": dtype,
            "gpu_memory_utilization": gpu_memory_utilization,
            "trust_remote_code": trust_remote_code,
            "seed": 1,
            "enforce_eager": False,
            "enable_chunked_prefill": True,
            "compilation_config": {"cudagraph_mode": "PIECEWISE"},
        }
        if max_model_len is not None:
            kwargs["max_model_len"] = max_model_len
        kwargs.update(extra_llm_kwargs)

        self.llm = LLM(**kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        try:
            from transformers import AutoProcessor

            self.processor = AutoProcessor.from_pretrained(
                model_path, trust_remote_code=trust_remote_code
            )
        except Exception:
            self.processor = None

    def _format_prompt(self, request: InferenceRequest):
        messages = request.messages or [{"role": "user", "content": request.prompt}]
        if not request.images:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        stripped = []
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                content = [
                    {"type": "image"}
                    if isinstance(item, dict) and item.get("type") == "image"
                    else item
                    for item in content
                ]
            stripped.append({**message, "content": content})
        formatter = (
            self.processor.apply_chat_template
            if self.processor is not None
            else self.tokenizer.apply_chat_template
        )
        output = {
            "prompt": formatter(
                stripped,
                tokenize=False,
                add_generation_prompt=True,
            ),
            "multi_modal_data": {"image": request.images},
        }
        if len(request.images) > 1:
            output["mm_processor_kwargs"] = {
                "do_image_splitting": False,
                "min_tiles": 1,
                "max_tiles": 1,
                "use_thumbnail": False,
            }
        return output

    def generate(self, requests: list[InferenceRequest]) -> list[InferenceResult]:
        from vllm import SamplingParams

        if not requests:
            return []
        groups = {}
        for index, request in enumerate(requests):
            key = (
                request.max_new_tokens,
                request.temperature,
                request.top_p,
                request.seed,
                request.n,
            )
            groups.setdefault(key, []).append((index, request))

        results = [None] * len(requests)
        for key, group in groups.items():
            max_tokens, temperature, top_p, seed, n = key
            parameters = SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed,
                n=n,
            )
            outputs = self.llm.generate(
                [self._format_prompt(request) for _, request in group],
                parameters,
                use_tqdm=False,
            )
            for (index, request), output in zip(group, outputs, strict=True):
                choices = [choice.text for choice in output.outputs]
                results[index] = InferenceResult(
                    text=choices[0] if choices else "",
                    choices=choices,
                    request_id=request.request_id,
                    model=request.model or self.model_path,
                    engine=self.name,
                )
        return results

    def logprobs(self, requests: list[LogprobRequest]) -> list[LogprobResult]:
        raise NotImplementedError(
            "VLLMInProcessBackend.logprobs is unavailable; use HFBackend"
        )

    def close(self) -> None:
        del self.llm


class AsyncBackendClient:
    def __init__(
        self,
        backend: InferenceBackend,
        *,
        max_concurrency: int = 16,
        capabilities: frozenset[str] | None = None,
    ):
        self.backend = backend
        self.max_concurrency = max_concurrency
        self.capabilities = capabilities

    async def generate(self, requests: list[InferenceRequest]) -> list[InferenceResult]:
        return [result async for result in self.generate_stream(requests)]

    async def generate_stream(
        self,
        requests: Iterable[InferenceRequest],
        *,
        ordered: bool = True,
        return_errors: bool = False,
    ) -> AsyncIterator[InferenceResult]:
        async def generate_one(request: InferenceRequest) -> InferenceResult:
            try:
                self._validate_request(request)
                results = await asyncio.to_thread(self.backend.generate, [request])
                return results[0]
            except Exception as exc:
                if not return_errors:
                    raise
                return InferenceResult(
                    text="",
                    request_id=request.request_id,
                    engine=getattr(self.backend, "name", None),
                    error=f"{type(exc).__name__}: {exc}",
                )

        async for result in map_requests(
            requests,
            generate_one,
            max_concurrency=self.max_concurrency,
            ordered=ordered,
        ):
            yield result

    async def close(self) -> None:
        await asyncio.to_thread(self.backend.close)

    async def logprobs(self, requests: list[LogprobRequest]) -> list[LogprobResult]:
        if self.capabilities is not None and "logprobs" not in self.capabilities:
            raise NotImplementedError(
                f"{self.backend.name} does not support continuation logprobs"
            )
        return await asyncio.to_thread(self.backend.logprobs, requests)

    def _validate_request(self, request: InferenceRequest) -> None:
        if self.capabilities is None:
            return
        requirements = (
            (bool(request.images), "vlm", "image inputs"),
            (
                request.temperature > 0 or request.top_p < 1,
                "sampling",
                "sampling",
            ),
            (bool(request.tools), "tools", "tool calls"),
            (request.response_format is not None, "structured", "structured output"),
            (request.n > 1, "multiple_choices", "multiple choices"),
        )
        for requested, capability, feature in requirements:
            if requested and capability not in self.capabilities:
                raise NotImplementedError(
                    f"{self.backend.name} does not support {feature}"
                )


class TRLGenerationBackend:
    """Client for TRL's weight-sync generation server protocol."""

    name = "trl-generation"

    def __init__(
        self, base_url: str, tokenizer, *, timeout: float = 120.0, session=None
    ):
        import requests

        self.base_url = base_url.rstrip("/")
        self.tokenizer = tokenizer
        self.timeout = timeout
        self.session = session or requests.Session()

    def generate(self, requests: list[InferenceRequest]) -> list[InferenceResult]:
        if not requests:
            return []
        groups = {}
        for index, request in enumerate(requests):
            prompt = request.prompt
            if prompt is None and request.messages:
                prompt = self.tokenizer.apply_chat_template(
                    request.messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            if prompt is None:
                raise ValueError("TRL generation requests require prompt or messages")
            if request.n != 1:
                raise NotImplementedError(
                    "TRL generation server does not support multiple choices"
                )
            if request.seed is not None:
                raise NotImplementedError(
                    "TRL generation server does not support per-request seeds"
                )
            key = (
                request.max_new_tokens,
                request.temperature,
                request.top_p,
            )
            groups.setdefault(key, []).append((index, request, prompt))

        results = [None] * len(requests)
        for key, group in groups.items():
            max_tokens, temperature, top_p = key
            response = self.session.post(
                f"{self.base_url}/generate/",
                json={
                    "prompts": [prompt for _, _, prompt in group],
                    "n": 1,
                    "temperature": temperature,
                    "top_p": top_p,
                    "max_tokens": max_tokens,
                    "logprobs": None,
                },
                timeout=self.timeout,
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"TRL generation failed: {response.status_code} {response.text}"
                )
            decoded = self.tokenizer.batch_decode(
                response.json()["completion_ids"], skip_special_tokens=True
            )
            for (index, request, _), text in zip(group, decoded, strict=True):
                results[index] = InferenceResult(
                    text=text,
                    request_id=request.request_id,
                    engine=self.name,
                )
        return results

    def logprobs(self, requests: list[LogprobRequest]) -> list[LogprobResult]:
        raise NotImplementedError("TRL generation server scoring is unavailable")

    def close(self) -> None:
        self.session.close()


async def map_requests(
    requests: Iterable[InferenceRequest],
    function: AsyncRequestFn,
    *,
    max_concurrency: int = 16,
    ordered: bool = True,
) -> AsyncIterator[InferenceResult]:
    if max_concurrency < 1:
        raise ValueError("max_concurrency must be at least 1")
    semaphore = asyncio.Semaphore(max_concurrency)

    async def run(request: InferenceRequest):
        async with semaphore:
            return await function(request)

    iterator = iter(requests)
    if ordered:
        queue = deque()
        active_task = None
        for _ in range(max_concurrency):
            try:
                request = next(iterator)
            except StopIteration:
                break
            queue.append(asyncio.create_task(run(request)))
        try:
            while queue:
                active_task = queue.popleft()
                result = await active_task
                active_task = None
                yield result
                try:
                    request = next(iterator)
                except StopIteration:
                    continue
                queue.append(asyncio.create_task(run(request)))
        finally:
            cancelled = []
            for task in ([active_task] if active_task is not None else []) + list(
                queue
            ):
                if not task.done():
                    task.cancel()
                    cancelled.append(task)
            if cancelled:
                await asyncio.gather(*cancelled, return_exceptions=True)
        return

    tasks = set()

    def fill() -> None:
        while len(tasks) < max_concurrency:
            try:
                request = next(iterator)
            except StopIteration:
                return
            tasks.add(asyncio.create_task(run(request)))

    fill()
    try:
        while tasks:
            done, tasks = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                yield task.result()
            fill()
    finally:
        cancelled = []
        for task in tasks:
            if not task.done():
                task.cancel()
                cancelled.append(task)
        if cancelled:
            await asyncio.gather(*cancelled, return_exceptions=True)


def _chat_completions_url(base_url: str) -> str:
    suffix = (
        "/chat/completions"
        if base_url.rstrip("/").endswith("/v1")
        else "/v1/chat/completions"
    )
    return f"{base_url.rstrip('/')}{suffix}"


def _embed_images(messages: list[dict], images: list[Any]) -> list[dict]:
    encoded = [_openai_image_part(image) for image in images]
    next_image = iter(encoded)
    out = []
    for message in messages:
        copied = dict(message)
        content = message.get("content")
        if isinstance(content, list):
            normalized = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "image":
                    try:
                        normalized.append(next(next_image))
                    except StopIteration as exc:
                        raise ValueError(
                            "VLM message has more image placeholders than images"
                        ) from exc
                else:
                    normalized.append(dict(item) if isinstance(item, dict) else item)
            copied["content"] = normalized
        out.append(copied)

    remaining = list(next_image)
    if not remaining:
        return out
    target = next(
        (
            index
            for index in range(len(out) - 1, -1, -1)
            if out[index].get("role") == "user"
        ),
        len(out) - 1,
    )
    content = out[target].get("content", "")
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    out[target]["content"] = [*remaining, *content]
    return out


def _openai_image_part(image: Any) -> dict[str, Any]:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{encoded}"},
    }
