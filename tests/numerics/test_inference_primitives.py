import asyncio
import os
import signal
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from liquid_finetune.inference import (
    AsyncBackendClient,
    EngineHandle,
    HFBackend,
    InferenceRequest,
    InferenceResult,
    OpenAICompatibleBackend,
    TRLGenerationBackend,
    VLLMInProcessBackend,
    build_sglang_command,
    build_trl_vllm_command,
    build_vllm_command,
    launch_engine,
    map_requests,
)
from liquid_finetune.inference.engine import (
    _assigned_visible_devices,
    _default_port,
    _engine_environment,
    _stop_process,
)


pytestmark = pytest.mark.evaluation


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"temperature": -0.1}, "temperature"),
        ({"top_p": 0}, "top_p"),
        ({"n": 0}, "n"),
    ],
)
def test_inference_request_rejects_invalid_sampling_values(kwargs, message):
    with pytest.raises(ValueError, match=message):
        InferenceRequest(prompt="test", **kwargs)


def test_inference_request_requires_prompt_or_messages():
    with pytest.raises(ValueError, match="Either messages or prompt is required"):
        InferenceRequest()


def test_request_ids_are_stable_without_reading_image_pixels():
    image = MagicMock(filename="/dataset/image-1.png")
    first = InferenceRequest(
        messages=[{"role": "user", "content": "describe"}],
        images=[image],
    )
    second = InferenceRequest(
        messages=[{"role": "user", "content": "describe"}],
        images=[image],
    )

    assert first.request_id == second.request_id
    image.save.assert_not_called()


def test_request_id_uses_stable_image_identity_from_metadata():
    first = InferenceRequest(
        prompt="describe", images=[object()], metadata={"image_id": "a"}
    )
    second = InferenceRequest(
        prompt="describe", images=[object()], metadata={"image_id": "b"}
    )

    assert first.request_id != second.request_id


def test_request_ids_normalize_images_embedded_in_messages():
    class Image:
        filename = "/dataset/image-1.png"

    first = InferenceRequest(
        messages=[
            {
                "role": "user",
                "content": [{"type": "image", "image": Image()}],
            }
        ]
    )
    second = InferenceRequest(
        messages=[
            {
                "role": "user",
                "content": [{"type": "image", "image": Image()}],
            }
        ]
    )

    assert first.request_id == second.request_id


def test_openai_compatible_client_normalizes_result_and_usage():
    response = MagicMock()
    response.json.return_value = {
        "model": "served-model",
        "choices": [
            {"message": {"content": "one"}},
            {"message": {"content": "two"}},
        ],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
    }
    session = MagicMock()
    session.post.return_value = response
    backend = OpenAICompatibleBackend(
        "http://engine:8000", "fallback-model", session=session
    )
    request = InferenceRequest(
        messages=[{"role": "user", "content": "hello"}],
        n=2,
    )

    result = backend.generate([request])[0]

    assert result.text == "one"
    assert result.choices == ["one", "two"]
    assert result.request_id == request.request_id
    assert result.model == "served-model"
    assert result.usage == {"prompt_tokens": 4, "completion_tokens": 2}
    response.raise_for_status.assert_called_once()


def test_openai_client_accepts_base_url_with_v1_suffix():
    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    session = MagicMock()
    session.post.return_value = response
    backend = OpenAICompatibleBackend("http://engine:8000/v1", session=session)

    backend.generate([InferenceRequest(prompt="hello")])

    assert session.post.call_args.args[0] == "http://engine:8000/v1/chat/completions"
    assert session.post.call_args.kwargs["json"]["messages"] == [
        {"role": "user", "content": "hello"}
    ]


def test_openai_client_replaces_internal_vlm_image_placeholders():
    class Image:
        def save(self, stream, *, format):
            assert format == "PNG"
            stream.write(b"image")

    response = MagicMock()
    response.json.return_value = {"choices": [{"message": {"content": "ok"}}]}
    session = MagicMock()
    session.post.return_value = response
    backend = OpenAICompatibleBackend("http://engine:8000", session=session)

    backend.generate(
        [
            InferenceRequest(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": Image()},
                            {"type": "text", "text": "describe"},
                        ],
                    }
                ],
                images=[Image()],
            )
        ]
    )

    content = session.post.call_args.kwargs["json"]["messages"][0]["content"]
    assert [item["type"] for item in content] == ["image_url", "text"]
    assert content[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_hf_backend_accepts_prompt_only_requests():
    processor = MagicMock()
    processor.tokenizer = processor
    processor.apply_chat_template.return_value = {"input_ids": torch.tensor([[1, 2]])}
    processor.decode.return_value = "answer"
    model = MagicMock()
    model.generate.return_value = torch.tensor([[1, 2, 3]])
    backend = HFBackend(model, processor, torch.device("cpu"))

    result = backend.generate([InferenceRequest(prompt="hello")])[0]

    assert result.text == "answer"
    assert processor.apply_chat_template.call_args.args[0] == [
        {"role": "user", "content": "hello"}
    ]
    assert result.choices == ["answer"]


def test_hf_backend_samples_for_top_p_and_honors_seed():
    processor = MagicMock()
    processor.tokenizer = processor
    processor.apply_chat_template.return_value = {"input_ids": torch.tensor([[1, 2]])}
    processor.decode.return_value = "answer"
    model = MagicMock()
    model.generate.return_value = torch.tensor([[1, 2, 3]])
    backend = HFBackend(model, processor, torch.device("cpu"))

    backend.generate([InferenceRequest(prompt="hello", top_p=0.9, seed=7)])

    kwargs = model.generate.call_args.kwargs
    assert kwargs["do_sample"] is True
    assert kwargs["generator"].initial_seed() == 7


def test_vllm_in_process_preserves_request_settings_and_identity(monkeypatch):
    class SamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    monkeypatch.setitem(
        sys.modules, "vllm", SimpleNamespace(SamplingParams=SamplingParams)
    )
    backend = VLLMInProcessBackend.__new__(VLLMInProcessBackend)
    backend.model_path = "served-model"
    backend.processor = None
    backend.tokenizer = MagicMock()
    backend.tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: (
        messages[0]["content"]
    )
    backend.llm = MagicMock()

    def generate(prompts, parameters, **kwargs):
        assert kwargs == {"use_tqdm": False}
        return [
            SimpleNamespace(
                outputs=[
                    SimpleNamespace(text=f"{prompt}:{choice}")
                    for choice in range(parameters.kwargs["n"])
                ]
            )
            for prompt in prompts
        ]

    backend.llm.generate.side_effect = generate
    requests = [
        InferenceRequest(prompt="first", request_id="a", seed=1, n=2),
        InferenceRequest(prompt="second", request_id="b", seed=2),
        InferenceRequest(prompt="third", request_id="c", seed=1, n=2),
    ]

    results = backend.generate(requests)

    assert [result.request_id for result in results] == ["a", "b", "c"]
    assert results[0].choices == ["first:0", "first:1"]
    assert results[1].choices == ["second:0"]
    assert results[2].model == "served-model"
    assert results[2].engine == "vllm-in-process"
    assert backend.llm.generate.call_count == 2


def test_trl_generation_groups_compatible_requests_and_preserves_order():
    responses = []
    for completion_ids in (([1], [2]), ([3],)):
        response = MagicMock(status_code=200)
        response.json.return_value = {"completion_ids": completion_ids}
        responses.append(response)
    session = MagicMock()
    session.post.side_effect = responses
    tokenizer = MagicMock()
    tokenizer.batch_decode.side_effect = [["first", "third"], ["second"]]
    backend = TRLGenerationBackend("http://engine:8000", tokenizer, session=session)
    requests = [
        InferenceRequest(prompt="one", request_id="a", max_new_tokens=8),
        InferenceRequest(prompt="two", request_id="b", max_new_tokens=16),
        InferenceRequest(prompt="three", request_id="c", max_new_tokens=8),
    ]

    results = backend.generate(requests)

    assert [result.text for result in results] == ["first", "second", "third"]
    assert [result.request_id for result in results] == ["a", "b", "c"]
    assert session.post.call_count == 2
    assert session.post.call_args_list[0].kwargs["json"]["prompts"] == [
        "one",
        "three",
    ]


def test_trl_generation_formats_chat_requests():
    response = MagicMock(status_code=200)
    response.json.return_value = {"completion_ids": [[1]]}
    session = MagicMock()
    session.post.return_value = response
    tokenizer = MagicMock()
    tokenizer.apply_chat_template.return_value = "formatted"
    tokenizer.batch_decode.return_value = ["answer"]
    backend = TRLGenerationBackend("http://engine:8000", tokenizer, session=session)

    backend.generate(
        [InferenceRequest(messages=[{"role": "user", "content": "hello"}])]
    )

    assert session.post.call_args.kwargs["json"]["prompts"] == ["formatted"]


def test_bounded_async_map_preserves_order():
    requests = [
        InferenceRequest(
            messages=[{"role": "user", "content": str(index)}],
            request_id=str(index),
        )
        for index in range(4)
    ]

    async def run_one(request):
        await asyncio.sleep((3 - int(request.request_id)) * 0.001)
        return InferenceResult(text=request.request_id)

    async def collect():
        return [
            result.text
            async for result in map_requests(
                requests, run_one, max_concurrency=2, ordered=True
            )
        ]

    assert asyncio.run(collect()) == ["0", "1", "2", "3"]


def test_bounded_async_map_does_not_materialize_input_stream():
    consumed = 0

    def requests():
        nonlocal consumed
        for index in range(100):
            consumed += 1
            yield InferenceRequest(prompt=str(index), request_id=str(index))

    async def run_one(request):
        return InferenceResult(text=request.request_id)

    async def collect_first():
        stream = map_requests(requests(), run_one, max_concurrency=2)
        first = await anext(stream)
        await stream.aclose()
        return first

    assert asyncio.run(collect_first()).text == "0"
    assert consumed == 2


def test_async_engine_stream_captures_partial_failures(monkeypatch):
    async def inline(function, *args):
        return function(*args)

    monkeypatch.setattr(asyncio, "to_thread", inline)

    class Backend:
        name = "test"

        def generate(self, requests):
            request = requests[0]
            if request.prompt == "bad":
                raise RuntimeError("failed request")
            return [InferenceResult(text=request.prompt, request_id=request.request_id)]

        def close(self):
            pass

    backend = Backend()
    client = AsyncBackendClient(backend, max_concurrency=2)
    requests = [InferenceRequest(prompt="ok"), InferenceRequest(prompt="bad")]

    async def collect():
        return [
            result
            async for result in client.generate_stream(requests, return_errors=True)
        ]

    results = asyncio.run(collect())

    assert results[0].text == "ok"
    assert results[1].request_id == requests[1].request_id
    assert results[1].error == "RuntimeError: failed request"


@pytest.mark.parametrize(
    ("inference_request", "capabilities", "feature"),
    [
        (
            InferenceRequest(prompt="test", images=[object()]),
            frozenset({"text"}),
            "image inputs",
        ),
        (
            InferenceRequest(prompt="test", temperature=0.5),
            frozenset({"text"}),
            "sampling",
        ),
        (
            InferenceRequest(prompt="test", tools=[{}]),
            frozenset({"text"}),
            "tool calls",
        ),
        (
            InferenceRequest(prompt="test", response_format={"type": "json_object"}),
            frozenset({"text"}),
            "structured output",
        ),
        (
            InferenceRequest(prompt="test", n=2),
            frozenset({"text"}),
            "multiple choices",
        ),
    ],
)
def test_async_engine_rejects_unsupported_request_features(
    inference_request, capabilities, feature
):
    backend = MagicMock(name="backend")
    backend.name = "test"
    client = AsyncBackendClient(backend, capabilities=capabilities)

    with pytest.raises(NotImplementedError, match=feature):
        asyncio.run(client.generate([inference_request]))

    backend.generate.assert_not_called()


def test_async_engine_rejects_unsupported_logprobs():
    backend = MagicMock(name="backend")
    backend.name = "test"
    client = AsyncBackendClient(backend, capabilities=frozenset({"text"}))

    with pytest.raises(NotImplementedError, match="continuation logprobs"):
        asyncio.run(client.logprobs([]))

    backend.logprobs.assert_not_called()


def test_async_map_rejects_invalid_concurrency():
    async def collect():
        return [
            result async for result in map_requests([], MagicMock(), max_concurrency=0)
        ]

    with pytest.raises(ValueError, match="max_concurrency"):
        asyncio.run(collect())


@pytest.mark.parametrize("builder", [build_vllm_command, build_sglang_command])
def test_engine_commands_are_shell_free(builder):
    command = builder(
        "/models/model with spaces",
        {
            "host": "0.0.0.0",
            "port": 9000,
            "tensor_parallel_size": 2,
            "revision": "model-sha",
        },
    )

    assert isinstance(command, list)
    assert "/models/model with spaces" in command
    assert "9000" in command
    assert "2" in command
    assert command[command.index("--revision") + 1] == "model-sha"


def test_trl_generation_command_is_shell_free(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda executable: f"/bin/{executable}")

    command = build_trl_vllm_command(
        "/models/model with spaces",
        {
            "host": "0.0.0.0",
            "port": 9000,
            "tensor_parallel_size": 2,
            "max_model_len": 4096,
        },
    )

    assert command[:2] == ["/bin/trl", "vllm-serve"]
    assert "/models/model with spaces" in command
    assert command[command.index("--tensor_parallel_size") + 1] == "2"
    assert command[command.index("--max_model_len") + 1] == "4096"
    assert "--trust_remote_code" not in command


def test_trl_generation_can_enable_remote_code(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda executable: f"/bin/{executable}")

    command = build_trl_vllm_command("org/remote-model", {"trust_remote_code": True})

    assert command[command.index("--trust_remote_code") + 1] == "true"


def test_trl_generation_requires_tokenizer_before_spawn(monkeypatch):
    popen = MagicMock()
    monkeypatch.setattr("subprocess.Popen", popen)

    with pytest.raises(ValueError, match="requires a tokenizer"):
        launch_engine("model", {"type": "trl"})

    popen.assert_not_called()


def test_external_engine_does_not_spawn(monkeypatch):
    session = MagicMock()
    monkeypatch.setattr("requests.Session", lambda: session)
    popen = MagicMock()
    monkeypatch.setattr("subprocess.Popen", popen)

    handle = launch_engine(
        "judge-model",
        {"type": "openai", "base_url": "http://inference:8000"},
        modality="vlm",
    )
    try:
        assert handle.base_url == "http://inference:8000"
        assert handle.backend == "openai"
        assert {
            "vlm",
            "tools",
            "structured",
            "multiple_choices",
        } <= handle.capabilities
        popen.assert_not_called()
    finally:
        handle.stop()
    session.close.assert_called_once()


def test_ray_engine_normalizes_accelerator_visibility_before_launch(monkeypatch):
    from liquid_finetune.distribution import ray_runtime
    from liquid_finetune.inference import engine

    calls = []
    expected = object()
    monkeypatch.setattr(
        ray_runtime, "normalize_visible_devices", lambda: calls.append("normalize")
    )
    monkeypatch.setattr(
        engine,
        "_launch_ray_engine",
        lambda *args, **kwargs: calls.append("launch") or expected,
    )

    result = launch_engine("model", {"type": "vllm"}, placement="ray")

    assert result is expected
    assert calls == ["normalize", "launch"]


def test_external_trl_engine_uses_weight_sync_protocol(monkeypatch):
    session = MagicMock()
    monkeypatch.setattr("requests.Session", lambda: session)
    popen = MagicMock()
    monkeypatch.setattr("subprocess.Popen", popen)

    handle = launch_engine(
        "rollout-model",
        {
            "type": "trl",
            "base_url": "http://rollout:8000",
            "tokenizer": MagicMock(),
        },
    )
    try:
        assert isinstance(handle.client, TRLGenerationBackend)
        assert "weight_sync" in handle.capabilities
        popen.assert_not_called()
    finally:
        handle.stop()


def test_engine_handle_stop_is_idempotent():
    client = MagicMock()
    stop = MagicMock()
    handle = EngineHandle(
        backend="test",
        model="model",
        base_url=None,
        client=client,
        capabilities=frozenset(),
        _stop=stop,
    )

    handle.stop()
    handle.stop()

    client.close.assert_called_once()
    stop.assert_called_once()


def test_engine_handle_builds_bounded_async_client():
    handle = EngineHandle(
        backend="test",
        model="model",
        base_url=None,
        client=MagicMock(),
        capabilities=frozenset(),
    )

    client = handle.async_client(max_concurrency=3)

    assert isinstance(client, AsyncBackendClient)
    assert client.max_concurrency == 3


def test_in_process_engine_defaults_to_serial_async_generation():
    handle = EngineHandle(
        backend="hf",
        model="model",
        base_url=None,
        client=MagicMock(),
        capabilities=frozenset({"text"}),
    )

    assert handle.async_client().max_concurrency == 1


def test_ray_engine_preserves_assigned_accelerators(monkeypatch):
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5")

    assert _assigned_visible_devices() == ["3", "5"]
    assert _default_port({"type": "vllm"}) == 8000
    assert _default_port({"type": "llama_cpp"}) == 8080


def test_managed_engine_inherits_scheduler_visibility(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "5")
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setattr("torch.version.hip", "7.2")

    env = _engine_environment()

    assert env["CUDA_VISIBLE_DEVICES"] == "3"
    assert env["HIP_VISIBLE_DEVICES"] == "3"
    assert "ROCR_VISIBLE_DEVICES" not in env
    assert "RANK" not in env


def test_managed_rocm_engine_normalizes_slurm_visibility(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "2")
    monkeypatch.setattr("torch.version.hip", "7.2")

    env = _engine_environment()

    assert env["CUDA_VISIBLE_DEVICES"] == "2"
    assert env["HIP_VISIBLE_DEVICES"] == "2"
    assert "ROCR_VISIBLE_DEVICES" not in env


def test_managed_engine_can_override_visibility(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.setattr("torch.version.hip", "6.3")

    env = _engine_environment([1, 4])

    assert env["CUDA_VISIBLE_DEVICES"] == "1,4"
    assert env["HIP_VISIBLE_DEVICES"] == "1,4"
    assert "ROCR_VISIBLE_DEVICES" not in env


def test_managed_engine_requires_its_optional_module(monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    popen = MagicMock()
    monkeypatch.setattr("subprocess.Popen", popen)

    with pytest.raises(ImportError, match="sglang"):
        launch_engine("model", {"type": "sglang"})

    popen.assert_not_called()


def test_stop_process_signals_the_whole_session(monkeypatch):
    process = MagicMock(pid=123)
    process.poll.side_effect = [None, 0]
    killpg = MagicMock()
    monkeypatch.setattr(os, "killpg", killpg)

    _stop_process(process)

    assert killpg.call_args_list == [
        ((123, signal.SIGTERM),),
        ((123, signal.SIGKILL),),
    ]
    process.wait.assert_called_once_with(timeout=10)


def test_stop_process_cleans_descendants_after_parent_exits(monkeypatch):
    process = MagicMock(pid=123)
    process.poll.return_value = 0
    killpg = MagicMock()
    monkeypatch.setattr(os, "killpg", killpg)

    _stop_process(process)

    assert killpg.call_args_list == [
        ((123, signal.SIGTERM),),
        ((123, signal.SIGKILL),),
    ]

    _stop_process(process)

    assert killpg.call_count == 2
