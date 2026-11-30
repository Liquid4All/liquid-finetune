import ast
import json
from copy import deepcopy

import numpy as np
from trl.trainer.dpo_trainer import DataCollatorForVisionPreference

from liquid_finetune.data_loading.image_loader import load_image


def _to_builtin(value):
    if isinstance(value, np.ndarray):
        return [_to_builtin(item) for item in value.tolist()]
    if isinstance(value, (list, tuple)):
        return [_to_builtin(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_builtin(item) for key, item in value.items()}
    return value


def _parse_container(value, expected_type):
    if not isinstance(value, str) or not value.lstrip().startswith(("[", "{")):
        return value
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(value)
        except (ValueError, SyntaxError, json.JSONDecodeError):
            continue
        if isinstance(parsed, expected_type):
            return _to_builtin(parsed)
    return value


def restore_vlm_container(key, value):
    value = _parse_container(_to_builtin(value), list)
    if key == "images" or not isinstance(value, list):
        return value

    messages = [_parse_container(message, dict) for message in value]
    for message in messages:
        if not isinstance(message, dict):
            continue
        parts = _parse_container(message.get("content"), list)
        if isinstance(parts, list):
            parts = [_parse_container(part, dict) for part in parts]
        if isinstance(parts, list) and all(isinstance(part, dict) for part in parts):
            message["content"] = parts
    return messages


class PathLoadingVisionPreferenceCollator(DataCollatorForVisionPreference):
    """Accept image paths in Arrow/Ray VLM preference datasets."""

    def torch_call(self, examples):
        examples = [deepcopy(example) for example in examples]
        opened_images = []
        try:
            for example in examples:
                for key in ("prompt", "chosen", "rejected", "images"):
                    if key in example:
                        example[key] = restore_vlm_container(key, example[key])
                if isinstance(example.get("image"), str):
                    image = load_image(example["image"])
                    opened_images.append(image)
                    example["image"] = image
                elif "images" in example:
                    loaded = []
                    for value in example["images"]:
                        if isinstance(value, str):
                            value = load_image(value)
                            opened_images.append(value)
                        loaded.append(value)
                    example["images"] = loaded
            return super().torch_call(examples)
        finally:
            for image in opened_images:
                if hasattr(image, "close"):
                    image.close()
