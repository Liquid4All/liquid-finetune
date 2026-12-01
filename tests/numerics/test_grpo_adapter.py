from __future__ import annotations

from unittest.mock import Mock

from liquid_finetune.training.peft import peft


def test_existing_adapter_takes_precedence_over_fresh_peft(monkeypatch) -> None:
    model = Mock()
    loaded_model = Mock()
    load_adapter = Mock(return_value=loaded_model)
    apply_fresh = Mock()
    monkeypatch.setattr(peft, "load_peft_adapter", load_adapter)
    monkeypatch.setattr(peft, "apply_peft_to_model", apply_fresh)

    result = peft.configure_peft_model(
        model,
        peft_config=Mock(),
        adapter_path="/models/best-adapter",
    )

    assert result is loaded_model
    load_adapter.assert_called_once_with(model, "/models/best-adapter")
    apply_fresh.assert_not_called()


def test_fresh_adapter_is_applied_without_adapter_path(monkeypatch) -> None:
    model = Mock()
    peft_config = Mock()
    wrapped_model = Mock()
    apply_fresh = Mock(return_value=wrapped_model)
    monkeypatch.setattr(peft, "apply_peft_to_model", apply_fresh)

    result = peft.configure_peft_model(
        model,
        peft_config=peft_config,
        adapter_path=None,
    )

    assert result is wrapped_model
    apply_fresh.assert_called_once_with(model, peft_config)


def test_model_is_unchanged_without_peft() -> None:
    model = Mock()

    result = peft.configure_peft_model(
        model,
        peft_config=None,
        adapter_path=None,
    )

    assert result is model
