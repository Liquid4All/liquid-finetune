"""Extensions of the base MTP tests: LFM3-VL, 1-5 draft modules, batching edge cases, preparation."""

import json
import sys

import pytest
import torch

from lfm3_mtp_fixtures import load_mtp as _load_mtp
from lfm3_mtp_fixtures import load_vl_mtp as _load_vl_mtp
from lfm3_mtp_fixtures import make_tiny_lfm3, make_tiny_lfm3_vl
from lfm3_mtp_fixtures import vl_batch as _vl_batch

from liquid_finetune.models.lfm3_mtp import prepare_lfm3_mtp_checkpoint


@pytest.fixture(scope="module")
def tiny_lfm3(tmp_path_factory):
    return make_tiny_lfm3(tmp_path_factory)


@pytest.fixture(scope="module")
def tiny_lfm3_vl(tmp_path_factory):
    return make_tiny_lfm3_vl(tmp_path_factory)


def test_vl_heads_mode_writes_vl_auto_map(tiny_lfm3_vl, tmp_path):
    summary = prepare_lfm3_mtp_checkpoint(str(tiny_lfm3_vl), str(tmp_path / "mtp"))
    config = json.loads((tmp_path / "mtp" / "config.json").read_text())
    assert summary["backbone"] == "lfm3_vl"
    assert config["auto_map"]["AutoModelForImageTextToText"] == (
        "modeling_lfm3_vl_mtp.Lfm3VlForConditionalGenerationWithMTP"
    )
    assert "AutoModelForCausalLM" not in config["auto_map"]
    assert config["mtp_init_from_layer"] == 1  # last full-attention text layer
    assert {"modeling_lfm3_mtp.py", "modeling_lfm3_vl_mtp.py"} <= {
        p.name for p in (tmp_path / "mtp").iterdir()
    }


def test_vl_frozen_backbone_trains_only_the_mtp_module(tiny_lfm3_vl, tmp_path):
    prepare_lfm3_mtp_checkpoint(str(tiny_lfm3_vl), str(tmp_path / "mtp"))
    model = _load_vl_mtp(tmp_path / "mtp")
    trainable = {
        n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad
    }
    assert trainable == {"mtp"}  # vision tower and projector stay frozen too

    torch.manual_seed(0)
    batch = _vl_batch(tmp_path / "mtp")
    loss = model(**batch).loss
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        (p.grad is not None) == n.startswith("mtp.")
        for n, p in model.named_parameters()
    )


def test_vl_draft_input_uses_the_image_features(tiny_lfm3_vl, tmp_path):
    prepare_lfm3_mtp_checkpoint(str(tiny_lfm3_vl), str(tmp_path / "mtp"))
    model = _load_vl_mtp(tmp_path / "mtp")
    batch = _vl_batch(tmp_path / "mtp")
    input_ids = batch["input_ids"]
    positions = torch.arange(input_ids.shape[1]).expand_as(input_ids)
    with torch.no_grad():
        h, embeds = model._mtp_backbone(
            input_ids,
            None,
            positions,
            {
                "pixel_values": batch["pixel_values"],
                "image_grid_thw": batch["image_grid_thw"],
            },
        )
        token_embeds = model.get_input_embeddings()(input_ids)
    image = input_ids == model.config.image_token_id
    assert h.shape == embeds.shape == token_embeds.shape
    torch.testing.assert_close(embeds[~image], token_embeds[~image])
    assert not torch.allclose(embeds[image], token_embeds[image])


def test_text_and_vl_mtp_modules_share_one_weight_layout(
    tiny_lfm3, tiny_lfm3_vl, tmp_path
):
    prepare_lfm3_mtp_checkpoint(str(tiny_lfm3), str(tmp_path / "text"))
    prepare_lfm3_mtp_checkpoint(str(tiny_lfm3_vl), str(tmp_path / "vl"))
    text = {
        k: v.shape
        for k, v in _load_mtp(tmp_path / "text").state_dict().items()
        if k.startswith("mtp")
    }
    vl = {
        k: v.shape
        for k, v in _load_vl_mtp(tmp_path / "vl").state_dict().items()
        if k.startswith("mtp")
    }
    assert text and text == vl


def test_vl_add_module_and_reload(tiny_lfm3_vl, tmp_path):
    prepare_lfm3_mtp_checkpoint(str(tiny_lfm3_vl), str(tmp_path / "heads"))
    prepare_lfm3_mtp_checkpoint(
        str(tmp_path / "heads"), str(tmp_path / "two"), mode="add-module"
    )
    model = _load_vl_mtp(tmp_path / "two")
    assert {
        n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad
    } == {"mtp2"}
    batch = _vl_batch(tmp_path / "two")
    model(**batch).loss.backward()
    model.save_pretrained(str(tmp_path / "saved"))
    config = json.loads((tmp_path / "saved" / "config.json").read_text())
    assert config["auto_map"]["AutoModelForImageTextToText"].startswith(
        "modeling_lfm3_vl_mtp."
    )
    reloaded = _load_vl_mtp(tmp_path / "saved")
    assert sum(k.startswith("mtp2.") for k in reloaded.state_dict()) > 0
    with torch.no_grad():  # inference (no labels) is the unchanged LFM3-VL forward
        batch.pop("labels")
        logits = reloaded(**batch).logits
    assert logits.shape[:2] == batch["input_ids"].shape


def test_num_draft_tokens_builds_that_many_sequential_modules(tiny_lfm3, tmp_path):
    summary = prepare_lfm3_mtp_checkpoint(
        str(tiny_lfm3), str(tmp_path / "five"), num_draft_tokens=5
    )
    assert summary["mtp_modules"] == 5
    model = _load_mtp(tmp_path / "five")
    assert model._present_modules() == [1, 2, 3, 4, 5]
    assert {
        n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad
    } == {"mtp", "mtp2", "mtp3", "mtp4", "mtp5"}
    input_ids = torch.randint(0, 1000, (2, 16))
    model(input_ids=input_ids, labels=input_ids).loss.backward()
    assert all(
        p.grad is not None for n, p in model.named_parameters() if p.requires_grad
    )
    positions = torch.arange(16)[None].expand(2, -1)
    with torch.no_grad():
        hidden = model.model(input_ids=input_ids).last_hidden_state
        states = model.mtp_draft_states(
            hidden, model.model.embed_tokens(input_ids), positions, 3
        )
    assert [s.shape[1] for s in states] == [15, 14, 13]


def test_more_draft_tokens_tops_up_and_trains_only_the_new_modules(tiny_lfm3, tmp_path):
    prepare_lfm3_mtp_checkpoint(
        str(tiny_lfm3), str(tmp_path / "two"), num_draft_tokens=2
    )
    prepare_lfm3_mtp_checkpoint(
        str(tmp_path / "two"), str(tmp_path / "four"), num_draft_tokens=4
    )
    config = json.loads((tmp_path / "four" / "config.json").read_text())
    assert config["mtp_num_modules"] == 4 and config["mtp_train_modules"] == [3, 4]
    model = _load_mtp(tmp_path / "four")
    assert {
        n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad
    } == {"mtp3", "mtp4"}


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"num_draft_tokens": 6}, "1-5"),
        ({"num_draft_tokens": 2, "mode": "joint"}, "joint"),
    ],
)
def test_rejects_unsupported_draft_counts(tiny_lfm3, tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        prepare_lfm3_mtp_checkpoint(str(tiny_lfm3), str(tmp_path / "out"), **kwargs)


def test_vl_mtp_checkpoint_generates_with_images(tiny_lfm3_vl, tmp_path):
    prepare_lfm3_mtp_checkpoint(str(tiny_lfm3_vl), str(tmp_path / "mtp"))
    model = _load_vl_mtp(tmp_path / "mtp").eval()
    batch = _vl_batch(tmp_path / "mtp")
    batch.pop("labels")
    out = model.generate(**batch, max_new_tokens=3, do_sample=False)
    assert out.shape == (2, batch["input_ids"].shape[1] + 3)


def _frozen_model(tiny_lfm3, tmp_path, num_draft_tokens=1, **kwargs):
    prepare_lfm3_mtp_checkpoint(
        str(tiny_lfm3),
        str(tmp_path / f"mtp{num_draft_tokens}"),
        num_draft_tokens=num_draft_tokens,
        **kwargs,
    )
    return _load_mtp(tmp_path / f"mtp{num_draft_tokens}")


@pytest.mark.parametrize("num_draft_tokens", [1, 3])
def test_a_batch_without_supervised_tokens_still_backpropagates(
    tiny_lfm3, tmp_path, num_draft_tokens
):
    model = _frozen_model(tiny_lfm3, tmp_path, num_draft_tokens)
    input_ids = torch.randint(0, 1000, (2, 12))
    labels = torch.full_like(input_ids, -100)
    loss = model(
        input_ids=input_ids, labels=labels, num_items_in_batch=torch.tensor(0)
    ).loss
    assert torch.isfinite(loss) and loss.item() == 0
    loss.backward()  # a detached zero would raise here and stall the other ranks
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("length", [2, 5, 6])
def test_batches_shorter_than_the_deepest_module_train(tiny_lfm3, tmp_path, length):
    model = _frozen_model(tiny_lfm3, tmp_path, num_draft_tokens=5)
    input_ids = torch.randint(0, 1000, (2, length))
    loss = model(input_ids=input_ids, labels=input_ids).loss
    assert torch.isfinite(loss)
    loss.backward()


@pytest.mark.parametrize("num_draft_tokens", [1, 2])
@pytest.mark.parametrize("objective", ["hard", "soft"])
def test_packed_documents_score_like_separate_documents(
    tiny_lfm3, tmp_path, num_draft_tokens, objective
):
    """No draft may mix the end of one document with the start of the next."""
    model = _frozen_model(
        tiny_lfm3,
        tmp_path / f"{num_draft_tokens}{objective}",
        num_draft_tokens,
        objective=objective,
    )
    model.eval()
    torch.manual_seed(1)
    doc_a, doc_b = torch.randint(0, 1000, (1, 9)), torch.randint(0, 1000, (1, 7))
    packed_ids = torch.cat([doc_a, doc_b], dim=1)
    packed_positions = torch.cat([torch.arange(9), torch.arange(7)])[None]
    total = torch.tensor(100)
    with torch.no_grad():
        packed = model(
            input_ids=packed_ids,
            position_ids=packed_positions,
            labels=packed_ids,
            num_items_in_batch=total,
        ).loss
        separate = sum(
            model(input_ids=doc, labels=doc, num_items_in_batch=total).loss
            for doc in (doc_a, doc_b)
        )
    torch.testing.assert_close(packed, separate, atol=1e-5, rtol=1e-5)


def test_checkpoint_without_its_mtp_weights_is_rejected(tiny_lfm3, tmp_path):
    prepare_lfm3_mtp_checkpoint(str(tiny_lfm3), str(tmp_path / "mtp"))
    config_path = tmp_path / "mtp" / "config.json"
    config = json.loads(config_path.read_text())
    config["mtp_num_modules"] = 2  # asks for mtp2.*, which the weights do not have
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="no weights for its configured MTP modules"):
        _load_mtp(tmp_path / "mtp")


def test_a_failed_preparation_leaves_no_start_point_behind(tiny_lfm3, tmp_path):
    out = tmp_path / "mtp"
    with pytest.raises(ValueError, match="init_from_layer"):
        prepare_lfm3_mtp_checkpoint(str(tiny_lfm3), str(out), init_from_layer=0)
    assert not out.exists()
    prepare_lfm3_mtp_checkpoint(str(tiny_lfm3), str(out))  # a retry starts clean
    assert (out / "mtp_manifest.json").is_file()


@pytest.mark.parametrize("count", [0, -1, 6])
def test_invalid_draft_counts_are_rejected(tiny_lfm3, tmp_path, count):
    from liquid_finetune.models.lfm3_mtp.prepare import main

    with pytest.raises(ValueError, match="1-5"):
        prepare_lfm3_mtp_checkpoint(
            str(tiny_lfm3), str(tmp_path / "out"), num_draft_tokens=count
        )
    with pytest.raises(SystemExit):  # argparse: must be between 1 and 5
        main([str(tiny_lfm3), str(tmp_path / "cli"), "--num-draft-tokens", str(count)])


@pytest.mark.parametrize("offset", [1, 2, 3, 4, 5])
def test_packed_draft_states_give_flash_attention_valid_document_boundaries(
    tiny_lfm3, tmp_path, offset
):
    """FlashAttention-2 reads document starts off ``position_ids``; boundaries that do not start at 0
    make its kernel read outside the packed row (a GPU memory fault, invisible to the CPU attention)."""
    try:
        from transformers.modeling_flash_attention_utils import (
            prepare_fa_kwargs_from_position_ids,
        )
    except ImportError:
        pytest.skip("Transformers has no FlashAttention-2 position-id helper")
    model = _frozen_model(tiny_lfm3, tmp_path)
    helper = sys.modules[type(model).__module__]._mtp_mask_and_positions
    lengths = (9, 7, 5)
    positions = torch.cat([torch.arange(n) for n in lengths])[None]
    _, document_positions = helper(None, positions, offset)
    (cu_seqlens, _), (longest, _) = prepare_fa_kwargs_from_position_ids(
        document_positions
    )
    states = positions.shape[1] - offset
    starts = [sum(lengths[:i]) for i in range(len(lengths))]
    assert cu_seqlens.tolist() == [s for s in starts if s < states] + [states]
    assert int(longest) <= states


def test_joint_warm_up_follows_the_loss_of_the_whole_data_parallel_group(
    tiny_lfm3, tmp_path, monkeypatch
):
    """Ranks see different batches; the gate must still open on the same step everywhere."""
    prepare_lfm3_mtp_checkpoint(str(tiny_lfm3), str(tmp_path / "joint"), mode="joint")
    model = _load_mtp(tmp_path / "joint").train()
    ids = torch.randint(0, 1000, (2, 16))
    local = []

    def all_reduce(stats, *args, **kwargs):  # a second rank: 6.0 summed over 2 tokens
        local.append(stats.clone())
        stats += torch.tensor([6.0, 2.0])

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    model(input_ids=ids, labels=ids)
    total, count = local[0].tolist()
    assert model._mtp_loss_ema == pytest.approx((total + 6.0) / (count + 2.0))


def test_atomic_writes_never_leave_a_partial_file(tmp_path, monkeypatch):
    import os

    from liquid_finetune.models.lfm3_mtp import prepare

    target = tmp_path / "mtp_manifest.json"
    prepare._write_text_atomic(target, "complete")
    assert target.read_text() == "complete"

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", interrupted)
    with pytest.raises(KeyboardInterrupt):
        prepare._write_text_atomic(target, "new content")
    assert target.read_text() == "complete"


def test_joint_warm_up_ignores_batches_without_mtp_targets(tiny_lfm3, tmp_path):
    prepare_lfm3_mtp_checkpoint(str(tiny_lfm3), str(tmp_path / "joint"), mode="joint")
    model = _load_mtp(tmp_path / "joint").train()
    ids = torch.randint(0, 1000, (2, 16))
    model(input_ids=ids, labels=torch.full_like(ids, -100))
    assert getattr(model, "_mtp_loss_ema", None) is None  # still warming up
    model(input_ids=ids, labels=ids)
    ema = model._mtp_loss_ema
    assert ema is not None and ema > 0
    model(input_ids=ids, labels=torch.full_like(ids, -100))
    assert model._mtp_loss_ema == ema  # an empty batch does not pull it toward 0
