"""Local parquet directories whose shards are named by split."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from liquid_finetune.data_loading.local_data import _load
from liquid_finetune.data_loading.validate_dataset_format import (
    find_local_files,
    split_shards,
)

pytestmark = pytest.mark.configs


def _write(path, rows):
    pq.write_table(pa.table({"text": rows}), path)


@pytest.fixture
def split_dir(tmp_path):
    _write(tmp_path / "train-00000-of-00002.parquet", ["t0", "t1"])
    _write(tmp_path / "train-00001-of-00002.parquet", ["t2"])
    _write(tmp_path / "validation-00000-of-00001.parquet", ["v0"])
    return tmp_path


def _names(files):
    return [file.name for file in files]


def test_split_shards_selects_requested_split(split_dir):
    files = find_local_files(str(split_dir), "*.parquet")
    assert _names(split_shards(files, "train")) == [
        "train-00000-of-00002.parquet",
        "train-00001-of-00002.parquet",
    ]
    assert _names(split_shards(files, "validation")) == [
        "validation-00000-of-00001.parquet"
    ]
    assert _names(split_shards(files, "validation[:10]")) == [
        "validation-00000-of-00001.parquet"
    ]


def test_split_shards_leaves_plain_shard_directories_alone(tmp_path):
    _write(tmp_path / "part-0.parquet", ["a"])
    _write(tmp_path / "part-1.parquet", ["b"])
    files = find_local_files(str(tmp_path), "*.parquet")
    assert split_shards(files, "train") is None


def test_single_split_directory_is_read_whole(tmp_path):
    # A directory that holds one split under another name (only ``test-*`` shards,
    # as published by some dataset repos) is the dataset, whichever split is asked.
    _write(tmp_path / "test-00000-of-00002.parquet", ["a"])
    _write(tmp_path / "test-00001-of-00002.parquet", ["b"])
    files = find_local_files(str(tmp_path), "*.parquet")
    assert split_shards(files, "train") is None
    assert split_shards(files, "validation") is None


def test_multi_split_directory_missing_the_requested_split_raises(tmp_path):
    _write(tmp_path / "train-00000.parquet", ["t0"])
    _write(tmp_path / "test-00000.parquet", ["x0"])
    files = find_local_files(str(tmp_path), "*.parquet")
    with pytest.raises(ValueError, match="No shards are named for split 'validation'"):
        split_shards(files, "validation")
    with pytest.raises(ValueError, match="validation"):
        _load(_Loader(), str(tmp_path), None, "validation")


def test_exact_split_name_wins_over_aliases(tmp_path):
    _write(tmp_path / "validation-00000.parquet", ["v0"])
    _write(tmp_path / "dev-00000.parquet", ["d0"])
    files = find_local_files(str(tmp_path), "*.parquet")
    assert _names(split_shards(files, "validation")) == ["validation-00000.parquet"]


def test_several_aliases_of_the_split_are_ambiguous(tmp_path):
    _write(tmp_path / "valid-00000.parquet", ["v0"])
    _write(tmp_path / "dev-00000.parquet", ["d0"])
    _write(tmp_path / "train-00000.parquet", ["t0"])
    files = find_local_files(str(tmp_path), "*.parquet")
    with pytest.raises(ValueError, match="match several names"):
        split_shards(files, "validation")


def test_composite_splits_are_not_filtered(split_dir):
    files = find_local_files(str(split_dir), "*.parquet")
    assert split_shards(files, "train+validation") is None


class _Loader:
    limit = None


def test_local_loader_reads_only_the_requested_split(split_dir):
    train = _load(_Loader(), str(split_dir), None, "train")
    validation = _load(_Loader(), str(split_dir), None, "validation")
    assert sorted(train["text"]) == ["t0", "t1", "t2"]
    assert validation["text"] == ["v0"]


def test_local_loader_applies_a_slice_of_the_requested_split(split_dir):
    sliced = _load(_Loader(), str(split_dir), None, "train[:2]")
    assert len(sliced) == 2 and set(sliced["text"]) <= {"t0", "t1", "t2"}


def _recorded_read_parquet(monkeypatch):
    """Replace ray.data.read_parquet with a recorder, so the Ray path is tested without starting Ray."""
    from unittest.mock import MagicMock

    reads = []

    def read_parquet(paths, *args, **kwargs):
        reads.append(paths)
        return MagicMock()

    monkeypatch.setattr("ray.data.read_parquet", read_parquet)
    return reads


def test_ray_loader_reads_only_the_requested_splits_shards(split_dir, monkeypatch):
    from liquid_finetune.data_loading.dataset_loader import DatasetLoader

    reads = _recorded_read_parquet(monkeypatch)
    loader = DatasetLoader(str(split_dir), dataset_type="sft", test_size=None)
    loader.to_ray_dataset(split="train")
    loader.to_ray_dataset(split="validation")
    assert [[p.rsplit("/", 1)[-1] for p in paths] for paths in reads] == [
        ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"],
        ["validation-00000-of-00001.parquet"],
    ]


def test_ray_loader_still_reads_plain_shard_directories_whole(tmp_path, monkeypatch):
    from liquid_finetune.data_loading.dataset_loader import DatasetLoader

    _write(tmp_path / "part-0.parquet", ["a"])
    _write(tmp_path / "part-1.parquet", ["b"])
    reads = _recorded_read_parquet(monkeypatch)
    loader = DatasetLoader(str(tmp_path), dataset_type="sft", test_size=None)
    loader.to_ray_dataset(split="train")
    loader.to_ray_dataset(split="validation")
    assert [[p.rsplit("/", 1)[-1] for p in paths] for paths in reads] == [
        ["part-0.parquet", "part-1.parquet"]
    ] * 2


def test_quick_validation_samples_the_requested_splits_shard(split_dir):
    from liquid_finetune.data_loading.validate_dataset_format import (
        _load_sample_dataset,
    )

    validation = _load_sample_dataset(str(split_dir), None, "validation", 10)
    train = _load_sample_dataset(str(split_dir), None, "train", 10)
    assert validation["text"] == ["v0"]
    assert set(train["text"]) <= {"t0", "t1", "t2"}
