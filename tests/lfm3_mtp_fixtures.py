"""Shared tiny LFM3 fixtures for MTP numerical tests."""

import json
import shutil

import pytest
import torch
from safetensors.torch import save_file
from transformers.dynamic_module_utils import get_class_from_dynamic_module

LFM3_REPO = "LiquidAI/LFM3-1.7B"
LFM3_REVISION = "1da06bec6a819da10b54c67e5c90972b46d81871"
LFM3_FILES = (
    "config.json",
    "configuration_lfm3.py",
    "modeling_lfm3.py",
    "lfm3_conv.py",
)
LAYER_TYPES = ["conv", "full_attention", "conv", "sliding_attention"]

LFM3_VL_REPO = "LiquidAI/LFM3-VL-2B"
LFM3_VL_REVISION = "23387beda43c60310348e83e25f78f33c3140d3a"
LFM3_VL_FILES = (
    "config.json",
    "configuration_lfm3.py",
    "configuration_lfm3_vl.py",
    "modeling_lfm3.py",
    "modeling_lfm3_vl.py",
    "lfm3_conv.py",
)
VL_PATCH_SIZE, VL_TEMPORAL_PATCH, VL_MERGE = 16, 2, 2


def _copy_remote_code(repo, revision, files, root):
    hub = pytest.importorskip("huggingface_hub")
    try:
        for name in files:
            shutil.copy(hub.hf_hub_download(repo, name, revision=revision), root / name)
    except Exception as exc:  # offline or Hub unavailable
        pytest.skip(f"{repo} remote code unavailable: {exc}")


def _save_random_model(root, config_class, model_class):
    config_cls = get_class_from_dynamic_module(config_class, str(root))
    model_cls = get_class_from_dynamic_module(model_class, str(root))
    torch.manual_seed(0)
    model = model_cls(config_cls.from_pretrained(str(root)))
    state = {k: v for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(state, str(root / "model.safetensors"), metadata={"format": "pt"})


def make_tiny_lfm3(tmp_path_factory):
    """A 4-layer LFM3 built from pinned published remote code."""
    root = tmp_path_factory.mktemp("tiny_lfm3")
    _copy_remote_code(LFM3_REPO, LFM3_REVISION, LFM3_FILES, root)
    config = json.loads((root / "config.json").read_text())
    config.update(
        num_hidden_layers=len(LAYER_TYPES),
        layer_types=LAYER_TYPES,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    (root / "config.json").write_text(json.dumps(config))
    _save_random_model(
        root,
        "configuration_lfm3.Lfm3Config",
        "modeling_lfm3.Lfm3ForCausalLM",
    )
    return root


def load_mtp(model_dir):
    cls = get_class_from_dynamic_module(
        "modeling_lfm3_mtp.Lfm3ForCausalLMWithMTP", str(model_dir)
    )
    cls.register_for_auto_class("AutoModelForCausalLM")
    return cls.from_pretrained(str(model_dir), dtype=torch.float32)


def make_tiny_lfm3_vl(tmp_path_factory):
    """A tiny LFM3-VL built from pinned published remote code."""
    root = tmp_path_factory.mktemp("tiny_lfm3_vl")
    _copy_remote_code(LFM3_VL_REPO, LFM3_VL_REVISION, LFM3_VL_FILES, root)
    config = json.loads((root / "config.json").read_text())
    config["text_config"].update(
        num_hidden_layers=len(LAYER_TYPES),
        layer_types=LAYER_TYPES,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    config["vision_config"].update(
        num_hidden_layers=2,
        layer_types=["conv", "full_attention"],
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    config["projector_hidden_size"] = 64
    (root / "config.json").write_text(json.dumps(config))
    _save_random_model(
        root,
        "configuration_lfm3_vl.Lfm3VlConfig",
        "modeling_lfm3_vl.Lfm3VlForConditionalGeneration",
    )
    return root


def vl_batch(model_dir):
    """Two text/image rows with labels only on text tokens."""
    config = json.loads((model_dir / "config.json").read_text())
    image_token = config["image_token_id"]
    grid = torch.tensor([[1, 4, 4]])
    n_image_tokens = int(grid.prod()) // VL_MERGE**2
    patch_dim = 3 * VL_TEMPORAL_PATCH * VL_PATCH_SIZE**2
    rows = [
        torch.cat(
            [
                torch.randint(0, 1000, (3,)),
                torch.full((n_image_tokens,), image_token),
                torch.randint(0, 1000, (9,)),
            ]
        )
        for _ in range(2)
    ]
    input_ids = torch.stack(rows)
    labels = input_ids.clone()
    labels[input_ids == image_token] = -100
    return {
        "input_ids": input_ids,
        "labels": labels,
        "pixel_values": torch.randn(2 * int(grid.prod()), patch_dim),
        "image_grid_thw": grid.repeat(2, 1),
    }


def load_vl_mtp(model_dir):
    cls = get_class_from_dynamic_module(
        "modeling_lfm3_vl_mtp.Lfm3VlForConditionalGenerationWithMTP", str(model_dir)
    )
    cls.register_for_auto_class("AutoModelForImageTextToText")
    return cls.from_pretrained(str(model_dir), dtype=torch.float32)
