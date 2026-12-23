"""Solution normalization for text and vision-language GRPO datasets."""

import pytest

from liquid_finetune.data_loading.validate_dataset_format import normalize_columns

pytestmark = pytest.mark.configs


@pytest.mark.parametrize("dataset_type", ["grpo", "vlm_grpo"])
@pytest.mark.parametrize(
    ("solution_fields", "expected"),
    [
        pytest.param({"solution": 0}, 0, id="zero-int"),
        pytest.param({"solution": 0.0}, 0.0, id="zero-float"),
        pytest.param({"solution": False}, False, id="false"),
        pytest.param({"solution": ""}, "", id="empty-string"),
        pytest.param({"solution": "ground truth"}, "ground truth", id="string"),
        pytest.param({}, "last answer", id="missing"),
        pytest.param({"solution": None}, "last answer", id="none"),
    ],
)
def test_grpo_solution_normalization(dataset_type, solution_fields, expected):
    row = {
        "messages": [
            {"role": "user", "content": "What is the answer?"},
            {"role": "assistant", "content": "first answer"},
            {"role": "assistant", "content": "last answer"},
        ],
        **solution_fields,
    }

    solution = normalize_columns(dataset_type)(row)["solution"]

    assert solution == expected
    assert type(solution) is type(expected)
