import sys
from types import SimpleNamespace

import yaml

from liquid_finetune.cli.main import _print_plan, main


def test_top_level_help(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["lft", "--help"])

    main()

    output = capsys.readouterr().out
    assert "usage: lft" in output
    assert "doctor" in output
    assert "serve" in output


def test_explicit_target_plan_does_not_validate_against_local_gpu(
    tmp_path, monkeypatch, capsys
):
    config_path = tmp_path / "job.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "model_name": "LiquidAI/LFM2-350M",
                "training_type": "sft",
                "dataset": {"path": "dataset", "type": "sft"},
            }
        )
    )
    seen = {}

    def resolve(config, runtime_info, *, target):
        seen.update(runtime_info=runtime_info, target=target)
        return SimpleNamespace(to_dict=lambda: {"target": target})

    monkeypatch.setattr(
        "liquid_finetune.distribution.plan.probe_runtime",
        lambda: {"accelerator_count": 1, "accelerator_family": "rocm"},
    )
    monkeypatch.setattr("liquid_finetune.distribution.plan.resolve_execution", resolve)

    assert _print_plan([str(config_path), "--target", "modal:h100", "--json"]) == 0
    assert seen == {"runtime_info": None, "target": "modal:h100"}
    assert '"target": "modal:h100"' in capsys.readouterr().out
