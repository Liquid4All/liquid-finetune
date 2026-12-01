from types import SimpleNamespace

from liquid_finetune.data_loading import dataset_loader, local_data


def test_quick_validation_uses_dataset_revision(monkeypatch):
    calls = []
    monkeypatch.setattr(
        dataset_loader,
        "quick_validate_schema",
        lambda **kwargs: calls.append(kwargs),
    )
    loader = dataset_loader.DatasetLoader(
        "org/data",
        "sft",
        revision="dataset-sha",
        test_size=None,
    )

    loader.quick_validate()

    assert calls[0]["revision"] == "dataset-sha"


def test_local_hub_load_uses_dataset_revision(monkeypatch):
    calls = []
    monkeypatch.setattr(local_data, "get_source_type", lambda path: "huggingface")
    monkeypatch.setattr(
        local_data,
        "load_dataset",
        lambda *args, **kwargs: calls.append((args, kwargs)) or object(),
    )
    loader = SimpleNamespace(limit=None, revision="dataset-sha")

    local_data._load(loader, "org/data", None, "train")

    assert calls == [
        (("org/data", None), {"split": "train", "revision": "dataset-sha"})
    ]
