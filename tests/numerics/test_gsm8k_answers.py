from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from liquid_finetune.evaluation.metrics import score_gsm8k


# === GSM8K answer extraction (eval metric + GRPO reward) ===
#
# Without a "#### N" marker both scorers fall back to the last number in the
# text. A lone full stop or comma after the number must not be taken as that
# number.

_RECIPE_PATH = (
    Path(__file__).resolve().parents[2] / "rewards" / "tasks" / "gsm8k" / "recipe.py"
)


def _load_gsm8k_reward():
    spec = importlib.util.spec_from_file_location(
        "_gsm8k_recipe_under_test", _RECIPE_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.gsm8k_reward


gsm8k_reward = _load_gsm8k_reward()


# (completion, gold "#### N", expected score)
CASES = [
    # Trailing punctuation separated from the answer by other text.
    ("She has 42 apples.", "#### 42", 1.0),
    ("The answer is \\boxed{42}.", "#### 42", 1.0),
    ("So the total is $42 per day.", "#### 42", 1.0),
    ("The answer is 42 apples, as shown above", "#### 42", 1.0),
    ("The total is 1,234 dollars.", "#### 1234", 1.0),
    # Last number is wrong.
    ("She has 41 apples.", "#### 42", 0.0),
    ("First 42, then she ate one and has 41 apples.", "#### 42", 0.0),
    # Behaviour that must not change.
    ("The answer is 42.", "#### 42", 1.0),
    ("Work: 40 + 2 = 42\n#### 42", "#### 42", 1.0),
    ("Maybe 7. #### 42", "#### 42", 1.0),
    ("The total is 1,234.", "#### 1234", 1.0),
    ("The change is -5", "#### -5", 1.0),
    ("The change is +5.", "#### 5", 1.0),
    ("It takes .5", "#### 0.5", 1.0),
    ("Pi is about 3.14.", "#### 3.14", 1.0),
    ("No numbers here.", "#### 42", 0.0),
    ("Nothing to see... , .", "#### 42", 0.0),
    ("", "#### 42", 0.0),
]


@pytest.mark.parametrize(("completion", "gold", "expected"), CASES)
def test_score_gsm8k(completion, gold, expected):
    assert score_gsm8k(completion, gold) == expected


@pytest.mark.parametrize(("completion", "gold", "expected"), CASES)
def test_gsm8k_reward(completion, gold, expected):
    assert gsm8k_reward([completion], solution=[gold]) == [expected]


@pytest.mark.parametrize(("completion", "gold", "expected"), CASES)
def test_gsm8k_reward_chat_completion(completion, gold, expected):
    completion = [{"role": "assistant", "content": completion}]
    assert gsm8k_reward([completion], solution=[gold]) == [expected]
