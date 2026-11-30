from typing import Any

from liquid_finetune.data_loading.image_loader import load_image
from liquid_finetune.data_loading.media_tokens import resolve_media_tokens


def _configure_media_generation_kwargs(args, processor) -> dict:
    media_tokens = resolve_media_tokens(processor)
    generation_kwargs = dict(args.generation_kwargs or {})
    if args.use_vllm:
        generation_kwargs["bad_words"] = sorted(
            set(generation_kwargs.get("bad_words") or [])
            | media_tokens["image"]["tokens"]
            | media_tokens["video"]["tokens"]
        )
    else:
        generation_kwargs["suppress_tokens"] = sorted(
            set(generation_kwargs.get("suppress_tokens") or [])
            | media_tokens["image"]["ids"]
            | media_tokens["video"]["ids"]
        )
    args.generation_kwargs = generation_kwargs
    return media_tokens


def _primary_media_token_id(processor, media_type: str, token_ids: set[int]):
    processor_id = getattr(processor, f"{media_type}_token_id", None)
    if processor_id in token_ids:
        return processor_id
    for token in (f"<|{media_type}_pad|>", f"<|{media_type}|>"):
        token_id = processor.tokenizer.convert_tokens_to_ids(token)
        if token_id in token_ids:
            return token_id
    return None


def collapse_media_token_runs(
    prompt_ids: list[list[int]], media_token_ids: set[int]
) -> list[list[int]]:
    collapsed_prompts = []
    for prompt in prompt_ids:
        collapsed = []
        for token_id in prompt:
            token_id = int(token_id)
            if token_id in media_token_ids and collapsed and collapsed[-1] == token_id:
                continue
            collapsed.append(token_id)
        collapsed_prompts.append(collapsed)
    return collapsed_prompts


def patch_lfm2_vllm_weight_sync(generation, model_type: str | None) -> None:
    if model_type != "lfm2_vl" or getattr(
        generation, "_liquid_lfm2_sync_compat", False
    ):
        return

    original_push = generation._push_param_to_vllm

    def push_param(name, param):
        prefix = "model.vision_tower."
        if name.startswith(prefix) and not name.startswith(f"{prefix}vision_model."):
            name = name.replace(prefix, f"{prefix}vision_model.", 1)
        return original_push(name, param)

    generation._push_param_to_vllm = push_param
    generation._liquid_lfm2_sync_compat = True


class VLMGRPOFeatureMixin:
    """VLM-only adaptations around TRL's native multimodal GRPO path."""

    def __init__(self, *args: Any, is_vlm: bool = False, **kwargs: Any):
        self._is_vlm = is_vlm
        media_tokens = None
        if is_vlm:
            media_tokens = _configure_media_generation_kwargs(
                kwargs.get("args"), kwargs.get("processing_class")
            )
        super().__init__(*args, is_vlm=is_vlm, **kwargs)
        self._vlm_grpo_loaded_images = []
        self._image_pad_token_id = None
        self._video_pad_token_id = None
        if not is_vlm:
            return
        if self.use_vllm:
            patch_lfm2_vllm_weight_sync(
                self.vllm_generation,
                getattr(self.model.config, "model_type", None),
            )
        processor = self.processing_class
        self._image_pad_token_id = _primary_media_token_id(
            processor, "image", media_tokens["image"]["ids"]
        )
        self._video_pad_token_id = _primary_media_token_id(
            processor, "video", media_tokens["video"]["ids"]
        )

    def _tokenize_prompts(self, prompts: list):
        if not self._is_vlm:
            return super()._tokenize_prompts(prompts)
        patched_prompts = []
        for prompt in prompts:
            new_prompt = []
            for message in prompt:
                content = message.get("content")
                if isinstance(content, list):
                    new_content = []
                    for part in content:
                        if (
                            isinstance(part, dict)
                            and part.get("type") == "image"
                            and isinstance(part.get("image"), str)
                        ):
                            image = load_image(part["image"])
                            self._vlm_grpo_loaded_images.append(image)
                            new_content.append({"type": "image", "image": image})
                        else:
                            new_content.append(part)
                    new_prompt.append({**message, "content": new_content})
                else:
                    new_prompt.append(message)
            patched_prompts.append(new_prompt)
        return super()._tokenize_prompts(patched_prompts)

    def _generate_and_score_completions(self, inputs):
        try:
            return super()._generate_and_score_completions(inputs)
        finally:
            for image in self._vlm_grpo_loaded_images:
                image.close()
            self._vlm_grpo_loaded_images.clear()

    def _generate_single_turn(self, prompt_ids, images, multimodal_fields):
        if (
            self._is_vlm
            and self.use_vllm
            and getattr(self.model.config, "model_type", None) == "lfm3_vl"
        ):
            media_token_ids = {
                token_id
                for token_id in (self._image_pad_token_id, self._video_pad_token_id)
                if token_id is not None
            }
            prompt_ids = collapse_media_token_runs(prompt_ids, media_token_ids)
        return super()._generate_single_turn(prompt_ids, images, multimodal_fields)
