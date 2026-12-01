from liquid_finetune.distribution.data_sharding import (
    _pad_dataset_for_equal_shards,
)


class _Dataset:
    def __init__(self, rows):
        self.rows = list(rows)

    def count(self):
        return len(self.rows)

    def limit(self, count):
        return _Dataset(self.rows[:count])

    def union(self, *datasets):
        rows = list(self.rows)
        for dataset in datasets:
            rows.extend(dataset.rows)
        return _Dataset(rows)


def test_equal_shard_padding_repeats_only_the_required_prefix():
    padded = _pad_dataset_for_equal_shards(_Dataset([0, 1, 2]), 4)

    assert padded.rows == [0, 1, 2, 0]


def test_equal_shard_padding_handles_fewer_rows_than_shards():
    padded = _pad_dataset_for_equal_shards(_Dataset([0]), 4)

    assert padded.rows == [0, 0, 0, 0]


def test_equal_shard_padding_is_an_identity_when_already_balanced():
    dataset = _Dataset(range(8))

    assert _pad_dataset_for_equal_shards(dataset, 4) is dataset
