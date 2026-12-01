from __future__ import annotations

from typing import Any

from liquid_finetune.inference.types import (
    InferenceRequest,
    InferenceResult,
    LogprobRequest,
    LogprobResult,
)


class HFBackend:
    name = "hf"

    def __init__(self, model, processor, device, modality: str = "text"):
        self.model = model
        self.processor = processor
        self.device = device
        self.modality = modality

    def _tokenizer(self):
        return getattr(self.processor, "tokenizer", self.processor)

    def generate(self, requests: list[InferenceRequest]) -> list[InferenceResult]:
        import torch

        results = []
        for request in requests:
            if request.n != 1:
                raise NotImplementedError("HF inference does not support n > 1")
            if request.tools or request.response_format is not None:
                raise NotImplementedError(
                    "HF inference does not support tools or structured output"
                )
            messages = request.messages or [{"role": "user", "content": request.prompt}]
            if self.modality == "vlm" and request.images:
                messages = _embed_images(messages, request.images)
            inputs = self.processor.apply_chat_template(
                [messages] if self.modality == "vlm" else messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
            )
            inputs = _to_device(inputs, self.device)
            do_sample = request.temperature > 0 or request.top_p < 1
            generation_kwargs = {
                "max_new_tokens": request.max_new_tokens,
                "do_sample": do_sample,
                "temperature": request.temperature if request.temperature > 0 else 1.0,
                "top_p": request.top_p,
            }
            if request.seed is not None:
                generation_kwargs["generator"] = torch.Generator(
                    device=self.device.type
                ).manual_seed(request.seed)
            with torch.inference_mode(), _autocast(torch, self.device):
                output_ids = self.model.generate(**inputs, **generation_kwargs)
            prompt_length = inputs["input_ids"].shape[1]
            text = self._tokenizer().decode(
                output_ids[0, prompt_length:], skip_special_tokens=True
            )
            results.append(
                InferenceResult(
                    text=text.strip(),
                    choices=[text.strip()],
                    request_id=request.request_id,
                    engine=self.name,
                )
            )
        return results

    def logprobs(self, requests: list[LogprobRequest]) -> list[LogprobResult]:
        import torch

        results = []
        for request in requests:
            prompt_inputs = self.processor.apply_chat_template(
                [request.messages] if self.modality == "vlm" else request.messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
            )
            prompt_inputs = _to_device(prompt_inputs, self.device)
            prompt_length = prompt_inputs["input_ids"].shape[1]
            scores = [
                self._score_continuation(
                    request.messages,
                    continuation,
                    prompt_length,
                    torch,
                )
                for continuation in request.continuations
            ]
            results.append(
                LogprobResult(logprobs=scores, request_id=request.request_id)
            )
        return results

    def _score_continuation(
        self,
        messages: list[dict[str, Any]],
        continuation: str,
        prompt_length: int,
        torch,
    ) -> float:
        content: Any = continuation.strip()
        if self.modality == "vlm":
            content = [{"type": "text", "text": content}]
        inputs = self.processor.apply_chat_template(
            [messages + [{"role": "assistant", "content": content}]]
            if self.modality == "vlm"
            else messages + [{"role": "assistant", "content": content}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = _to_device(inputs, self.device)
        with torch.inference_mode(), _autocast(torch, self.device):
            logits = self.model(**inputs).logits
        log_probs = logits[0].log_softmax(dim=-1)
        input_ids = inputs["input_ids"][0]
        count = len(input_ids) - prompt_length
        if count <= 0:
            return 0.0
        total = sum(
            log_probs[index - 1, input_ids[index].item()].item()
            for index in range(prompt_length, len(input_ids))
        )
        return total / count

    def close(self) -> None:
        pass


def create_hf_backend(
    model_ref: str,
    *,
    modality: str,
    model_config: dict[str, Any] | None = None,
    revision: str | None = None,
) -> tuple[HFBackend, Any]:
    import torch

    from liquid_finetune.checkpointing.model_loading import load_model, load_vlm_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if modality == "text":
        model, processor = load_model(
            model_ref,
            model_config=model_config,
            revision=revision,
            install_memory_efficient_loss=False,
        )
    elif modality == "vlm":
        model, processor = load_vlm_model(model_ref, revision=revision)
    else:
        raise ValueError(f"Unsupported inference modality: {modality!r}")
    model.to(device)
    model.eval()
    return HFBackend(model, processor, device, modality), processor


def _to_device(inputs, device):
    if isinstance(inputs, dict):
        return {
            key: value.to(device) for key, value in inputs.items() if value is not None
        }
    return inputs.to(device)


def _embed_images(messages: list[dict[str, Any]], images: list[Any]) -> list[dict]:
    remaining = iter(images)
    out = []
    for message in messages:
        copied = dict(message)
        content = message.get("content")
        if isinstance(content, list):
            normalized = []
            for item in content:
                copied_item = dict(item) if isinstance(item, dict) else item
                if isinstance(copied_item, dict) and copied_item.get("type") == "image":
                    try:
                        image = next(remaining)
                    except StopIteration as exc:
                        if copied_item.get("image") is None:
                            raise ValueError(
                                "VLM message has more image placeholders than images"
                            ) from exc
                    else:
                        copied_item["image"] = image
                normalized.append(copied_item)
            copied["content"] = normalized
        out.append(copied)

    extras = list(remaining)
    if not extras:
        return out
    target = next(
        (
            index
            for index in range(len(out) - 1, -1, -1)
            if out[index].get("role") == "user"
        ),
        len(out) - 1,
    )
    content = out[target].get("content", "")
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    out[target]["content"] = [
        *({"type": "image", "image": image} for image in extras),
        *content,
    ]
    return out


def _autocast(torch, device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return torch.amp.autocast("cpu", enabled=False)
