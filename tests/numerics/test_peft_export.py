from types import SimpleNamespace

from liquid_finetune.checkpointing import manual_sharded
from liquid_finetune.training.peft import peft


def test_distributed_peft_export_merges_before_collective_save(monkeypatch, tmp_path):
    merged_model = object()
    model = SimpleNamespace(merge_and_unload=lambda: merged_model)
    trainer = SimpleNamespace(
        accelerator=object(),
        processing_class=object(),
        data_collator=object(),
        args=object(),
        ep_config={"ep_group": "ep-group"},
        checkpoint_staging_dir="staging",
        get_manual_sharded_export_metadata=lambda: {"model": "metadata"},
        is_world_process_zero=lambda: False,
    )
    saved = {}
    monkeypatch.setattr(peft, "find_qat_config", lambda _: None)
    monkeypatch.setattr(
        manual_sharded,
        "save_manual_sharded_model_export",
        lambda **kwargs: saved.update(kwargs),
    )

    peft.merge_and_save_distributed_peft_model(
        model,
        trainer,
        str(tmp_path),
        "test-lora_a-run-e1s2",
    )

    assert saved["model"] is merged_model
    assert saved["ep_group"] == "ep-group"
    assert saved["output_dir"] == str(tmp_path / "test-lora_m-run")
    assert saved["export_metadata"] == {"model": "metadata"}
