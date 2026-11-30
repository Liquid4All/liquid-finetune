"""Regression coverage for Hub models that ship custom code, including LFM3."""

from types import SimpleNamespace

import pytest
import torch

from liquid_finetune.checkpointing.hf_export import original_model_class_for_save
from liquid_finetune.training.utils.generation_config import (
    apply_model_generation_defaults,
)


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(2, 2)


def _fsdp2_style_subclass(cls):
    # ``fully_shard`` swaps ``type(module)`` for a generated subclass defined in
    # torch.distributed.fsdp; save_pretrained would record that class in auto_map.
    return type(
        f"FSDP{cls.__name__}",
        (cls,),
        {"__module__": "torch.distributed.fsdp._fully_shard._fully_shard"},
    )


def test_original_model_class_is_restored_for_save():
    model = _TinyModel()
    fsdp_cls = _fsdp2_style_subclass(_TinyModel)
    model.__class__ = fsdp_cls
    with original_model_class_for_save(model):
        assert type(model) is _TinyModel
    assert type(model) is fsdp_cls


def test_original_model_class_is_restored_after_an_error():
    model = _TinyModel()
    fsdp_cls = _fsdp2_style_subclass(_TinyModel)
    model.__class__ = fsdp_cls
    with pytest.raises(RuntimeError):
        with original_model_class_for_save(model):
            raise RuntimeError("save failed")
    assert type(model) is fsdp_cls


def test_unsharded_model_class_is_untouched():
    model = _TinyModel()
    with original_model_class_for_save(model):
        assert type(model) is _TinyModel
    assert type(model) is _TinyModel


def test_checkpoint_sampling_defaults_preserve_explicit_overrides():
    args = SimpleNamespace(
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        repetition_penalty=1.0,
    )
    model = SimpleNamespace(
        generation_config=SimpleNamespace(
            temperature=0.1,
            top_p=0.9,
            top_k=50,
            min_p=0.05,
            repetition_penalty=1.1,
        )
    )

    apply_model_generation_defaults(args, model, {"top_p"})

    assert args.temperature == 0.1
    assert args.top_p == 1.0
    assert args.top_k == 50
    assert args.min_p == 0.05
    assert args.repetition_penalty == 1.1
