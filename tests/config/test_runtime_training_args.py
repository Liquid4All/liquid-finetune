from types import SimpleNamespace

from liquid_finetune.training.utils.config_filter import (
    apply_runtime_training_args,
    filter_runtime_config_kwargs,
)


class _Arguments:
    def __init__(self, output_dir=None):
        self.output_dir = output_dir


def test_lft_dataloader_options_are_preserved_outside_hf_arguments():
    filtered, dropped = filter_runtime_config_kwargs(
        {"output_dir": "run", "group_by_length": True},
        excluded_keys=set(),
        config_cls=_Arguments,
    )
    args = apply_runtime_training_args(
        SimpleNamespace(**filtered), {"group_by_length": True}
    )

    assert filtered == {"output_dir": "run"}
    assert dropped == []
    assert args.group_by_length is True


def test_runtime_training_args_do_not_override_missing_options():
    args = SimpleNamespace(group_by_length=True)

    assert apply_runtime_training_args(args, {}) is args
    assert args.group_by_length is True
