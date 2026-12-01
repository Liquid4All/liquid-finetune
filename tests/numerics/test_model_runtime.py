import sys
from types import ModuleType, SimpleNamespace

import pytest

from liquid_finetune.checkpointing import model_loading
from liquid_finetune.training import model_runtime
from liquid_finetune.training.utils import worker_setup


def test_vlm_attention_keeps_cuda_on_sdpa(monkeypatch):
    monkeypatch.setattr(model_loading.torch.version, "hip", None)

    assert model_loading._get_vlm_attn_implementation() == "sdpa"


def test_vlm_attention_uses_rocm_fa2_only_for_text(monkeypatch):
    monkeypatch.setattr(model_loading.torch.version, "hip", "7.2")
    monkeypatch.setattr(
        model_loading, "_get_attn_implementation", lambda: "flash_attention_2"
    )

    assert model_loading._get_vlm_attn_implementation() == {
        "": "flash_attention_2",
        "text_config": "flash_attention_2",
        "vision_config": "sdpa",
    }


def test_flash_attention_probe_accepts_working_rocm_wheel(monkeypatch):
    monkeypatch.setattr(model_loading.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(model_loading.torch.version, "cuda", None)
    monkeypatch.setattr(model_loading, "is_flash_attn_2_available", lambda: True)
    flash_attn = ModuleType("flash_attn")
    flash_attn.flash_attn_func = object()
    flash_attn.flash_attn_varlen_func = object()
    monkeypatch.setitem(sys.modules, "flash_attn", flash_attn)

    assert model_loading._flash_attn_2_status() == (True, "flash-attn 2 is usable")


def test_load_vlm_model_passes_component_attention(monkeypatch):
    calls = {}

    class FakeTokenizer:
        padding_side = None
        pad_token = None
        eos_token = "<eos>"

    class FakeProcessor:
        tokenizer = FakeTokenizer()

    model = SimpleNamespace(config=SimpleNamespace(use_cache=True))
    config = SimpleNamespace(model_type="dummy")
    monkeypatch.setattr(model_loading, "_get_vlm_attn_implementation", lambda: "sdpa")

    def load_config(*args, **kwargs):
        calls["config"] = kwargs
        return config

    def load_model(*args, **kwargs):
        calls["model"] = kwargs
        return model

    def load_processor(*args, **kwargs):
        calls["processor"] = kwargs
        return FakeProcessor()

    monkeypatch.setattr(
        model_loading.AutoConfig,
        "from_pretrained",
        staticmethod(load_config),
    )
    monkeypatch.setattr(
        model_loading.AutoModelForImageTextToText,
        "from_pretrained",
        staticmethod(load_model),
    )
    monkeypatch.setattr(
        model_loading.AutoProcessor,
        "from_pretrained",
        staticmethod(load_processor),
    )

    loaded_model, processor = model_loading.load_vlm_model(
        "dummy", revision="model-sha", enable_rocm_text_fa2=True
    )

    assert loaded_model is model
    assert isinstance(processor, FakeProcessor)
    assert calls["config"]["revision"] == "model-sha"
    assert calls["model"]["attn_implementation"] == "sdpa"
    assert calls["model"]["revision"] == "model-sha"
    assert calls["processor"]["revision"] == "model-sha"
    assert model.config.use_cache is False


def test_model_runtime_detects_capabilities_from_loaded_config(monkeypatch):
    model = SimpleNamespace(
        config=SimpleNamespace(
            model_type="wrapper", text_config=SimpleNamespace(num_experts=8)
        )
    )
    monkeypatch.setattr(
        model_runtime,
        "resolve_moe_parallel_mode",
        lambda config, uses_peft: ("moe-config", 2, True),
    )

    state = model_runtime.resolve_model_runtime(
        model,
        {"moe_training": {"expert_parallel_size": 2}},
        uses_peft=False,
    )

    assert state.is_moe is True
    assert state.expert_parallel_size == 2
    assert state.manual_sharded is True


def test_model_runtime_rejects_ep_for_dense_loaded_model():
    model = SimpleNamespace(config=SimpleNamespace(model_type="lfm2"))

    with pytest.raises(ValueError, match="requires an MoE model"):
        model_runtime.resolve_model_runtime(
            model,
            {"moe_training": {"expert_parallel_size": 2}},
            uses_peft=False,
        )


def test_training_model_loader_routes_vision_capability(monkeypatch):
    expected = object()

    def load_vlm(*args, **kwargs):
        return expected

    monkeypatch.setattr(worker_setup, "load_vlm_model", load_vlm)

    result = worker_setup.load_training_model(
        {"model_name": "vision-model"},
        {"max_image_tokens": 256},
        is_vlm=True,
        enable_rocm_text_fa2=True,
    )

    assert result is expected


def test_vlm_step_resolution_is_shared_but_keeps_objective_defaults():
    filtered = {
        "gradient_accumulation_steps": 2,
        "dataloader_prefetch_factor": 4,
    }

    worker_setup.set_vlm_max_steps(
        filtered,
        range(9),
        default_batch_size=4,
        default_epochs=3,
    )

    assert filtered["max_steps"] == 4
    assert "num_train_epochs" not in filtered
    assert "dataloader_prefetch_factor" not in filtered
