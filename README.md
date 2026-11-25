<div align="center">
  <img
    src="./banner.png"
    alt="liquid-finetune"
    style="width: 100%; max-width: 100%; height: auto; display: inline-block; margin-bottom: 0.5em; margin-top: 0.5em;"
  />
  <div style="display: flex; justify-content: center; gap: 0.5em;">
    <a href="https://playground.liquid.ai/"><strong>Try LFM</strong></a> -
    <a href="https://docs.liquid.ai/lfm"><strong>Documentation</strong></a>
  </div>
  <br/>
  <a href="https://discord.com/invite/liquid-ai"><img src="https://img.shields.io/discord/1385439864920739850?style=for-the-badge&logo=discord&logoColor=white&label=Discord&color=5865F2" alt="Join Discord"></a>
</div>

<p align="center">
<a href="#setup">Setup</a> -
<a href="#quickstart">Quickstart</a> -
<a href="#cli-and-python-usage">CLI</a> -
<a href="#execution-backends">Backends</a> -
<a href="#datasets">Datasets</a> -
<a href="#grpo">GRPO</a> -
<a href="#knowledge-distillation">Distillation</a> -
<a href="#evaluation">Evaluation</a> -
<a href="#quantization--gguf-export">GGUF</a> -
<a href="#contributing">Contributing</a>
</p>

Liquid Finetune is a minimal fine-tuning repo for Liquid Foundation Models. It handles dataset
formatting, validation, distributed orchestration, checkpointing, and export
for local GPU nodes, SLURM clusters, Modal, and Kubernetes/KubeRay.

LFM3 text and vision-language checkpoints require the locked Transformers 5.21
stack. LFM3-VL uses dynamic-resolution image processing: `max_image_tokens`
sets the image budget, while `max_length` is enforced after multimodal token
expansion without truncating image-placeholder spans. VLM SFT uses the
checkpoint chat template's native assistant mask and never trains on image,
video, or padding tokens.

Public vLLM releases do not yet include LFM3. LFM3 GRPO with vLLM therefore
requires a build containing Liquid4All/vllm PRs
[#123](https://github.com/Liquid4All/vllm/pull/123) and
[#128](https://github.com/Liquid4All/vllm/pull/128). Set `use_vllm: false` for
Transformers-local rollouts when that build is unavailable. Build that branch
against its matching PyTorch and `transformers_private/pp/lfm3` revisions;
overlaying its Python sources onto a public vLLM wheel is not ABI-compatible.

For feature requests or custom infrastructure support, reach out to
[support@liquid.ai](mailto:support@liquid.ai) with your setup.

## Setup

Install `uv`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Clone the repo:

```bash
git clone https://github.com/Liquid4All/liquid-finetune.git
cd liquid-finetune
```

### Backend Install Profiles

CUDA / NVIDIA clusters use the root project and default dependency groups:

```bash
uv sync
```

AMD / ROCm clusters use the ROCm project. Set `UV_PROJECT` once in your shell,
module, or direnv config:

```bash
export UV_PROJECT=envs/rocm
uv sync
```

After `UV_PROJECT` is set, normal commands stay the same: `uv sync`,
`uv run ...`, and the SLURM helpers all use the selected backend project.

```bash
source .venv/bin/activate
liquid-finetune job_configs/sft_example_with_slurm.yaml

# ROCm, after `export UV_PROJECT=envs/rocm`:
uv run liquid-finetune job_configs/sft_example_with_slurm.yaml
```

<details>
<summary>Backend install details</summary>

The environment variable is `UV_PROJECT`, not `UV_EXPORT`.

The default install paths both try pinned accelerator wheels:

- CUDA: `uv sync` installs the default CUDA lock, including `vllm==0.22.0` and
  the pinned CUDA FlashAttention 2 wheel for the Torch 2.11 / CUDA 13 stack.
- ROCm: `UV_PROJECT=envs/rocm uv sync` installs the ROCm lock from
  [`envs/rocm`](./envs/rocm/), including direct URLs for the validated
  `torch`, `torchvision`, `torchaudio`, `triton`, `flash-attn`, and `vllm==0.22.0+rocm722` wheel set.

Ray is pinned to `2.51.1` for both profiles. The pinned accelerator wheels are
Python 3.12 Linux x86_64 wheels, so use the repo's `.python-version` when
creating GPU environments.

The CUDA project is the repository root, so it does not require `UV_PROJECT`.
Select ROCm explicitly with `export UV_PROJECT=envs/rocm`.

No hardware-specific environment variables are required for installation. On
clusters where the default uv cache is slow, quota-limited, or backed by
node-local scratch, you can prefix either install command with
`UV_CACHE_DIR=.uv-cache` to keep uv's package cache in the repo.

</details>

### FlashAttention 2

The default CUDA and ROCm install paths try to install pinned FA2 wheels. If FA2
installs but does not import or cannot be selected at runtime, training emits an
explicit warning and falls back to SDPA:

```text
FlashAttention 2 not available (...); falling back to SDPA.
```

To inspect the active environment:

```bash
# CUDA, after `uv sync`
uv run liquid-finetune env fa2-status

# ROCm, after `export UV_PROJECT=envs/rocm && uv sync`
uv run liquid-finetune env fa2-status

# Fail if FA2 is not usable
uv run liquid-finetune env fa2-status --require
```

`fa2-status` reports the detected backend, Python tag, platform, Torch version,
CUDA/HIP version, accelerator visibility, installed `flash-attn` version,
selected attention implementation, and the reason FA2 is or is not usable.

<details>
<summary>Install without FA2 or repair FA2 separately</summary>

If a pinned FA2 wheel cannot be resolved or installed, `uv sync` fails at install
time. Install without the pinned FA2 group first, then repair FA2 separately:

```bash
# CUDA without pinned FA2
uv sync --no-group flash-attn
uv run liquid-finetune env install-fa2

# ROCm HF training without pinned FA2/vLLM
UV_PROJECT=envs/rocm uv sync --no-group rocm-fa2 --no-group rocm-vllm
UV_PROJECT=envs/rocm uv run liquid-finetune env install-fa2
```

`install-fa2` tries, in order:

1. A matching pinned wheel for the detected CUDA or ROCm runtime.
2. Binary-only public resolution for `flash-attn==2.8.3`.
3. Source build, only when explicitly requested.

Source builds are not part of the normal install path. Use them only as an
explicit escape hatch on a machine with the matching CUDA or ROCm toolchain and
enough build memory:

```bash
uv run liquid-finetune env install-fa2 --allow-source-build
```

ROCm GRPO/vLLM support requires the full `rocm-vllm` profile and therefore a
compatible ROCm FA2 stack. If that stack cannot resolve on a target cluster, use
the SDPA fallback for non-vLLM training until a matching vLLM/FA2 wheel set is
available.

</details>

## Quickstart

Create a YAML config file or copy one from [`job_configs/`](./job_configs/):

```yaml
project_name: "my_sft_project"
model_name: "LFM2-1.2B"
training_type: "sft"

dataset:
  path: "HuggingFaceTB/smoltalk"
  type: "sft"
  limit: 1000
  test_size: 0.2
  subset: "all"

training_config:
  extends: "DEFAULT_SFT"
  num_train_epochs: 3
  per_device_train_batch_size: 2
  learning_rate: 2e-5

peft_config:
  extends: "DEFAULT_LORA"
  use_peft: true
```

`training_config.extends` inherits from a base config such as `DEFAULT_SFT`,
`DEFAULT_DPO`, or `DEFAULT_VLM_SFT`; fields in your YAML override the base.
`peft_config.extends` works the same way for LoRA defaults such as
`DEFAULT_LORA` and `DEFAULT_VLM_LORA`.

Launch training:

```bash
uv run liquid-finetune job_configs/sft_example.yaml
```

Training uses Ray Train and Accelerate for distributed execution. SFT, DPO,
distillation, VLM SFT, and VLM DPO automatically use the native Hugging Face
Trainer when exactly one GPU is visible. Text and VLM GRPO and on-policy
distillation use the native Trainer only for one-GPU `vllm_mode: colocate`
runs. Set `LIQUID_LAUNCHER=ray` to force Ray. Unless `output_dir` is set, results are written to
`outputs/{project_name}/{run_name}/`. Each run gets a unique name based on the
model, dataset, learning rate, and timestamp.

Local Ray sessions size the object store from available memory and the selected
temporary filesystem, with a conservative upper bound, and spill objects under
the Ray temporary directory. Set `LIQUID_RAY_OBJECT_STORE_MEMORY` to an explicit
byte value only when a job needs a different bound; values below Ray's minimum
are rejected. Slurm-managed Ray clusters configure a per-node spill directory.

Useful starter configs:

| Mode                    | Config                                                                                         |
| ----------------------- | ---------------------------------------------------------------------------------------------- |
| SFT                     | [`job_configs/sft_example.yaml`](./job_configs/sft_example.yaml)                               |
| SFT + LoRA              | [`job_configs/sft_with_lora_example.yaml`](./job_configs/sft_with_lora_example.yaml)           |
| DPO                     | [`job_configs/dpo_example.yaml`](./job_configs/dpo_example.yaml)                               |
| Knowledge distillation  | [`job_configs/distill_example.yaml`](./job_configs/distill_example.yaml)                       |
| On-policy distillation  | [`job_configs/opd_example.yaml`](./job_configs/opd_example.yaml)                               |
| Dense embedding         | [`job_configs/embedding_example.yaml`](./job_configs/embedding_example.yaml)                   |
| ColBERT                 | [`job_configs/colbert_example.yaml`](./job_configs/colbert_example.yaml)                       |
| VLM SFT                 | [`job_configs/vlm_sft_example.yaml`](./job_configs/vlm_sft_example.yaml)                       |
| VLM DPO                 | [`job_configs/vlm_dpo_example.yaml`](./job_configs/vlm_dpo_example.yaml)                       |
| GRPO                    | [`job_configs/grpo_example.yaml`](./job_configs/grpo_example.yaml)                             |
| VLM GRPO                | [`job_configs/vlm_grpo_grounding_example.yaml`](./job_configs/vlm_grpo_grounding_example.yaml) |
| MoE SFT                 | [`job_configs/moe_sft_example.yaml`](./job_configs/moe_sft_example.yaml)                       |
| MoE DPO                 | [`job_configs/moe_dpo_example.yaml`](./job_configs/moe_dpo_example.yaml)                       |
| Expert-parallel MoE SFT | [`job_configs/moe_ep_sft_example.yaml`](./job_configs/moe_ep_sft_example.yaml)                 |
| Standalone eval         | [`job_configs/eval_standalone_example.yaml`](./job_configs/eval_standalone_example.yaml)       |

## CLI and Python Usage

During development, prefer the repo environment so you get the lockfile-managed
CUDA/vLLM stack:

```bash
uv run liquid-finetune job_configs/sft_example.yaml
uv run liquid-finetune run job_configs/sft_example.yaml
uv run liquid-finetune job_configs/eval_standalone_example.yaml
uv run liquid-finetune eval job_configs/eval_standalone_example.yaml --output results.json
```

Install the command as a reusable tool from a checkout:

```bash
uv tool install --editable . --force
liquid-finetune /absolute/path/to/config.yaml
liquid-finetune slurm /absolute/path/to/config.yaml --output-dir /absolute/path/to/slurms
liquid-finetune /absolute/path/to/eval_config.yaml
liquid-finetune eval /absolute/path/to/eval_config.yaml --output /absolute/path/to/results.json
```

`uv tool install` creates an isolated tool environment. Use explicit config
paths when invoking the command outside the repo; bare names like
`sft_example.yaml` resolve from the current directory's `job_configs/` first,
then from the installed package's `LIQUID_FINETUNE_DIR`.

For one-off execution without installing the command:

```bash
uvx --from . liquid-finetune /absolute/path/to/config.yaml
```

You can also start a run from Python. This uses the same backend dispatch as
the CLI: configs with `slurm`, `modal`, or `kuberay` submit remotely; other
configs run local training and require visible CUDA devices. SFT, DPO,
distillation, VLM SFT, and VLM DPO use the native Trainer on one GPU; GRPO and
on-policy distillation use it only for one-GPU colocated vLLM; other modes use
Ray.

```python
from liquid_finetune import run_config

run_config("/absolute/path/to/config.yaml")
```

Standalone evals use the same entry point:

```python
from liquid_finetune import run_config

metrics = run_config("/absolute/path/to/eval_config.yaml")
```

Run that file inside an environment where `liquid-finetune` is installed:

```bash
uv run --with-editable . python launch_training.py
```

## Execution Backends

Configs without a remote backend section run in the current environment through
Ray Train. Add one of the backend blocks below to submit the same config to a
remote runtime.

### Modal

Modal lets you run training jobs on serverless GPUs from a laptop or Mac. No
local GPU is required.

One-time setup:

```bash
huggingface-cli login
modal setup
```

Add a `modal:` section:

```yaml
modal:
  gpu: "H100:4"
  timeout: 86400
  output_volume: "liquid-finetune"
  output_dir: "/outputs"
  detach: false
```

Run:

```bash
uv run liquid-finetune job_configs/sft_example_modal.yaml
```

In attached mode (`detach: false`), the CLI builds the container image,
auto-creates a `huggingface-secret` from your local HF token, streams logs, and
saves checkpoints to a Modal Volume.

Retrieve checkpoints:

```bash
modal volume ls liquid-finetune
modal volume get liquid-finetune <checkpoint-name> ./local-outputs
```

Set `detach: true` to submit and disconnect. The CLI prints the Modal app ID
plus commands to monitor or stop it:

```bash
modal app logs ap-...
modal app stop ap-...
```

Use the printed `ap-...` app ID for detached logs. See
[`job_configs/sft_example_modal.yaml`](./job_configs/sft_example_modal.yaml).

### SLURM

If your config includes a `slurm:` section, `liquid-finetune` auto-generates and
submits a SLURM script:

```bash
uv run liquid-finetune job_configs/sft_example_with_slurm.yaml
```

Generate a SLURM script without submitting it:

```bash
uv run liquid-finetune slurm <path_to_config.yaml>
```

Monitor your SLURM jobs in a TUI:

```bash
uv run turm --me
```

### Kubernetes / KubeRay

If your config includes a `kuberay:` section, `liquid-finetune` submits a KubeRay
`RayJob` instead of launching local training. You need a configured Kubernetes
context, KubeRay CRDs installed, and a container image that already contains
this repo plus its Python environment.

```yaml
kuberay:
  image: "registry.example.com/liquid-finetune:latest"
  namespace: "training"
  worker_replicas: 2
  gpus_per_worker: 4
  output_dir: "/outputs"
  output_pvc: "liquid-finetune-outputs"
  env:
    HF_HOME: "/outputs/hf-cache"
```

Run the same command as local training:

```bash
uv run liquid-finetune path/to/config.yaml
```

The CLI creates a ConfigMap for the training config, submits a RayJob, and
prints `kubectl` commands for status and logs. The product of
`worker_replicas` and `gpus_per_worker` becomes `ray.num_workers` unless you
set it explicitly.

### Experiment Tracking

Add `tracker` to `training_config`:

```yaml
training_config:
  tracker: "trackio" # or "wandb"
```

[Trackio](https://huggingface.co/blog/trackio) logs to a HuggingFace Space.
`trackio_space_id` is auto-created if needed, and Modal injects the HF token
automatically:

```yaml
training_config:
  tracker: "trackio"
  trackio_space_id: "username/my-dashboard"
```

[Weights & Biases](https://wandb.ai) uses `WANDB_API_KEY`:

```yaml
training_config:
  tracker: "wandb"
```

Set the key locally or add it as a Modal secret:

```bash
export WANDB_API_KEY=your_key
```

```bash
modal secret create wandb-secret WANDB_API_KEY=your_key
```

```yaml
modal:
  secrets:
    - "wandb-secret"
```

## Datasets

### Loading Data

The `dataset.path` field accepts local files, HuggingFace Hub IDs, and cloud
storage URIs:

| Source          | Example `path`                                 |
| --------------- | ---------------------------------------------- |
| Local file      | `/path/to/data.jsonl`, `/path/to/data.parquet` |
| HuggingFace Hub | `HuggingFaceTB/smoltalk`                       |
| S3              | `s3://bucket/path/to/data.parquet`             |
| GCS             | `gs://bucket/path/to/data.parquet`             |
| Azure           | `az://container/path/to/data.parquet`          |

Cloud storage requires appropriate AWS, GCP, or Azure credentials. Use `subset`
for HuggingFace datasets with multiple configs, `split` for HF split
expressions such as `train+validation`, and `limit` to cap samples for quick
testing.

### SFT

```json
{
  "messages": [
    { "role": "user", "content": "What is the capital of France?" },
    { "role": "assistant", "content": "The capital of France is Paris." }
  ]
}
```

### DPO

DPO uses preference columns instead of a top-level `messages` field. For
single-turn data, `prompt`, `chosen`, and `rejected` can be plain strings:

```json
{
  "prompt": "What is the capital of France?",
  "chosen": "The capital of France is Paris.",
  "rejected": "The capital of France is London."
}
```

For multi-turn DPO, make `prompt` the shared conversation history and make
`chosen` / `rejected` the preferred and rejected assistant completions:

```json
{
  "prompt": [
    { "role": "system", "content": "You are a helpful assistant." },
    { "role": "user", "content": "I am planning a trip to France." },
    { "role": "assistant", "content": "What would you like to know?" },
    { "role": "user", "content": "What is the capital?" }
  ],
  "chosen": [
    { "role": "assistant", "content": "The capital of France is Paris." }
  ],
  "rejected": [
    { "role": "assistant", "content": "The capital of France is London." }
  ]
}
```

Rows without `prompt` are also accepted if `chosen` and `rejected` are full
conversations with the same shared prefix; the tokenizer extracts that prefix
as the prompt. Prefer the explicit `prompt` shape above when writing new data.

### KTO

KTO ([Ethayarajh et al., 2024](https://huggingface.co/papers/2402.01306))
learns from _unpaired_ binary feedback: each row is a single completion marked
desirable or undesirable, so no same-prompt preference pairs are needed. Use
`training_type: "kto"` with `prompt`, `completion`, and boolean `label`
columns (`true` = desirable). Like DPO, `prompt` and `completion` can be plain
strings or message lists:

```json
{
  "prompt": [{ "role": "user", "content": "What is the capital of France?" }],
  "completion": [
    { "role": "assistant", "content": "The capital of France is London." }
  ],
  "label": false
}
```

KTO rows are tokenized by TRL's `KTOTrainer` on each worker rather than by
Liquid's pretokenization pipeline. `per_device_train_batch_size` must be greater
than 1 because KTO estimates its KL term from mismatched completions within a
batch. Liquid preserves that batch order, uses the train batch size for evaluation,
and drops incomplete final batches. For imbalanced labels, tune
`desirable_weight` and `undesirable_weight`; TRL logs a warning when the
weights do not compensate for the label balance.

### Distillation

Distillation (`training_type: "distill"`) reuses the SFT `messages` format and
tokenization pipeline with `dataset.type: "sft"`. The loss covers the
dataset's assistant turns. On-policy distillation (`training_type: "opd"`)
only needs prompts: use the GRPO prompt contract (`dataset.type: "grpo"`) or
SFT conversations, whose final assistant turn the student regenerates. See
[Knowledge Distillation](#knowledge-distillation).

### Retrieval and Embedding models

Use `training_type: "embedding"` for LFM Embedding models and
`training_type: "colbert"` for LFM ColBERT models. Both accept the same
dataset shape:

```json
{
  "query": "search text",
  "positive": "relevant document",
  "negative": "irrelevant document"
}
```

`negative` is optional for training and required for triplet-accuracy metrics.
Dense training automatically applies `query: ` and `document: ` prompts.
ColBERT uses Sentence Transformers' multi-vector query/document tokenization
and MaxSim loss. On multiple
GPUs, both losses gather in-batch negatives across workers; each retrieval
worker aligns its shard to complete batches so collective tensor shapes stay
equal.
Gradient accumulation is intentionally rejected—select a cached loss and set
`mini_batch_size` when a larger effective batch is needed.

```bash
uv run liquid-finetune job_configs/embedding_example.yaml
uv run liquid-finetune job_configs/colbert_example.yaml
```

### VLM SFT

```json
{
  "messages": [
    {
      "role": "system",
      "content": [
        {
          "type": "text",
          "text": "You are an image-based assistant. Answer questions based on the provided image."
        }
      ]
    },
    {
      "role": "user",
      "content": [
        { "type": "image", "image": "/path/to/image.jpg" },
        { "type": "text", "text": "What do you see in this image?" }
      ]
    },
    {
      "role": "assistant",
      "content": [{ "type": "text", "text": "I see a car in the image." }]
    }
  ]
}
```

VLM datasets often store image paths in a separate column. Merge those image
references into each row's `messages` content before training.

### VLM DPO

Use `training_type: "vlm_dpo"` for multimodal preference data. Each row should
provide `prompt`, `chosen`, and `rejected` message lists plus either an `image`
or `images` column:

```json
{
  "image": "images/chart.png",
  "prompt": [
    {
      "role": "user",
      "content": [{ "type": "text", "text": "Which trend is most important?" }]
    }
  ],
  "chosen": [
    {
      "role": "assistant",
      "content": "Revenue grows fastest in Q4."
    }
  ],
  "rejected": [
    {
      "role": "assistant",
      "content": "The chart is inconclusive."
    }
  ]
}
```

Use `images` instead of `image` for multi-image rows. Relative image paths are
resolved against `dataset.image_root` when set. See
[`job_configs/vlm_dpo_example.yaml`](./job_configs/vlm_dpo_example.yaml) for a
complete LoRA config. `freeze_vision_encoder` and
`optimizer_type: "adamw_8bit"` are optional knobs, not defaults.

### GRPO and VLM GRPO

GRPO can reuse the SFT/VLM SFT `messages` format. The loader turns each row
into `prompt` and `solution` for online reward computation, and any extra
columns are forwarded to reward functions. See [GRPO](#grpo) for the full
dataset, reward, and vLLM rollout contract.

## Tool Calling Datasets

Tool calls use LFM bracket notation in the assistant `content` field. Tool
definitions go in the system prompt, and tool responses use `role: "tool"`.

```json
{
  "messages": [
    {
      "role": "system",
      "content": "List of tools: [{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather for a city\",\"parameters\":{\"type\":\"object\",\"properties\":{\"location\":{\"type\":\"string\"}},\"required\":[\"location\"]}}}]"
    },
    { "role": "user", "content": "What's the weather in Boston?" },
    {
      "role": "assistant",
      "content": "<|tool_call_start|>[get_weather(location=\"Boston\")]<|tool_call_end|>"
    },
    {
      "role": "tool",
      "content": "{\"temperature\": 72, \"condition\": \"sunny\"}"
    },
    { "role": "assistant", "content": "It's 72 F and sunny in Boston." }
  ]
}
```

- Tool calls must be pre-baked in `content` using
  `<|tool_call_start|>[func(args)]<|tool_call_end|>` bracket notation.
- Structured `tool_calls` fields in OpenAI format are auto-converted when
  present.
- Foreign formats such as `<tool_call>` XML are rejected with an actionable
  error.
- Do not include `<|tool_response_start|>` or `<|tool_response_end|>` markers
  in `role: "tool"` messages. The LFM2 chat template adds them during
  tokenization.
- LFM2 models expect `<|tool_list_start|>` and `<|tool_list_end|>` around tool
  definitions in the system prompt. Include them for LFM2 and omit them for
  LFM2.5. The pipeline warns on mismatches and auto-strips
  `<|tool_list_start|>` when training LFM2.5.

## Resuming Training

Resume interrupted runs from the last checkpoint with optimizer state, LR
schedule, training step, RNG state, and tracker continuity intact:

```yaml
training_config:
  resume_from_checkpoint: "latest"
```

`latest` finds the most recent run directory under `outputs/{project_name}/`
and resumes from its latest checkpoint. To resume from a specific checkpoint:

```yaml
training_config:
  resume_from_checkpoint: "/path/to/outputs/my_project/run_name/checkpoint-step-8000"
```

To resume a run, `save_only_model` must be `False`. The wandb run ID is saved
to `<run_dir>/.wandb_run_id`; resumed runs reuse the same wandb run, and fresh
runs create a new one.

## GRPO

GRPO runs online RL with TRL v1's `GRPOTrainer`. Use `training_type: "grpo"`
for text models and `training_type: "vlm_grpo"` for vision-language models.
Both modes use the same YAML entrypoint as SFT/DPO, the same Ray Train
launcher, and vLLM rollouts by default.

### Dataset Contract

Text GRPO can reuse the SFT `messages` format: the loader builds `prompt` from
non-assistant turns and `solution` from the last assistant message. Native
`prompt` / `solution` columns also work. VLM GRPO uses the same multimodal
`messages` shape as VLM SFT. Extra dataset columns are forwarded to reward
functions as keyword arguments.

### Rewards

The `rewards:` block resolves plain Python callables and task recipes from
[`rewards/`](./rewards/README.md). Shipped primitive functions can be
referenced by function name:

```yaml
rewards:
  funcs:
    - "accuracy_reward"
    - "length_reward"
  weights: [1.0, 0.1]
```

Task recipes bundle multiple reward functions and their default weights:

```yaml
rewards:
  recipe: "tasks/vlm_grounding/recipe.py::VLMGroundingIoURecipe"
```

If you combine `recipe:` and `funcs:`, recipe rewards are ordered first. A
`weights:` override must match the expanded reward list. Absolute paths and
`./rewards/file.py::function_name` specs work for custom rewards.

### Judge LLM Reward

Add `rewards.judge` when the reward signal should come from an LLM grader.
Without `base_url`, the driver starts a local `trl vllm-serve` judge server
before Ray initializes and exports the endpoint to workers:

```yaml
rewards:
  judge:
    model: "LFM2-1.2B"
    weight: 1.0
    prompt_template: |
      Prompt:
      {prompt}

      Assistant response:
      {completion}

      Reference answer or rubric:
      {solution}

      Return only JSON: {"score": 0.0}

grpo_rollout:
  judge_gpus: 1
```

For an external judge, set `rewards.judge.base_url` and omit `judge_gpus`.
Judge scores are parsed from JSON or the first number in the response and
normalized from `min_score`/`max_score` to `[0, 1]`.

### vLLM Rollouts

`DEFAULT_GRPO` and `DEFAULT_VLM_GRPO` set `use_vllm: true` and
`vllm_mode: "colocate"`. Colocate mode runs vLLM inside each training worker.
Server mode starts `trl vllm-serve` on driver GPUs before Ray initializes.
Configure GPU counts, not device ids:

```yaml
grpo_rollout:
  server_gpus: 1 # reserve 1 local GPU for vLLM; training gets the rest
  judge_gpus: 1 # optional: reserve 1 local GPU for rewards.judge
  # training_gpus: 3    # or set only this and vLLM gets the remaining GPUs
  tensor_parallel_size: 1
  dtype: "bfloat16"
  gpu_memory_utilization: 0.9

training_config:
  extends: "DEFAULT_GRPO"
  vllm_mode: "server"
  vllm_server_host: "auto"
  vllm_server_port: 8000
```

Local server partitioning is single-node only. For multi-node GRPO, use
colocate mode or point `vllm_server_base_url` at an externally managed vLLM
server without setting `server_gpus` or `training_gpus`.

Example configs:

- [`job_configs/grpo_example.yaml`](./job_configs/grpo_example.yaml): text GRPO
  quickstart with the GSM8K recipe.
- [`job_configs/grpo_server_mode_example.yaml`](./job_configs/grpo_server_mode_example.yaml):
  text GRPO with a local `trl vllm-serve` rollout server.
- [`job_configs/vlm_grpo_grounding_example.yaml`](./job_configs/vlm_grpo_grounding_example.yaml):
  VLM GRPO with the visual-grounding recipe.

Launch the same way as SFT/DPO:

```bash
uv run liquid-finetune job_configs/grpo_example.yaml
```

### Agentic Environments

For tasks where the environment state evolves from agent actions, such as
browsing, tool use, game simulators, or stateful multi-turn tasks,
`liquid-finetune` supports [OpenEnv](https://github.com/meta-pytorch/OpenEnv)
via an optional `rl_env:` block:

```bash
uv sync --extra rl-env
```

See
[`src/liquid_finetune/rl/environments/README.md`](./src/liquid_finetune/rl/environments/README.md).
For anything scorable by a pure Python function, prefer the `rewards:` path; it
is simpler and faster.

## Knowledge Distillation

`training_type: "distill"` trains a student (`model_name`) to match the
next-token distribution of a frozen teacher. It builds on TRL's
`GKDTrainer` (generalized knowledge distillation,
[Agarwal et al., 2024](https://huggingface.co/papers/2306.13649)) and reuses
the SFT dataset, tokenization, Ray sharding, checkpointing, LoRA, and eval
paths.

```yaml
model_name: "LFM2-1.2B" # student
training_type: "distill"

dataset:
  path: "HuggingFaceTB/smoltalk"
  type: "sft"
  subset: "all"

training_config:
  extends: "DEFAULT_DISTILL"
  teacher_model_name_or_path: "LFM2-2.6B"
  chat_template_path: "chat_templates/lfm2_chat_template.jinja"
  beta: 0.0 # forward KL
  lmbda: 0.0 # off-policy: dataset completions only
```

See [`job_configs/distill_example.yaml`](./job_configs/distill_example.yaml)
for commented reverse-KL, JSD, on-policy, and top-k variants.

### Teacher

The teacher is loaded like the student: short names resolve to Hub ids,
remote code is trusted, weights are bf16, and the
FlashAttention 2 / SDPA selection is the same. `teacher_model_revision` pins a
Hub branch, tag, or commit, and `teacher_model_config` applies config
overrides the way the top-level `model_config` does for the student. The
teacher stays in eval mode with gradients disabled and is placed like DPO's
reference model: a ZeRO stage-0 replica under DeepSpeed (sharded under
ZeRO-3), wrapped with FSDP when the student uses FSDP, and moved to each
worker's device otherwise.

Teacher and student must share a tokenizer. The job fails before training if
any token maps to a different id. Embedding sizes may differ by padding; the
loss then uses the logit range both models share.

### Dataset

Rows use the SFT `messages` format. `DEFAULT_DISTILL` sets
`assistant_only_loss: true`, so every assistant turn is distilled; use
`completion_only_loss: true` to distill only the final turn. Both need a chat
template with `{% generation %}` markers, which the bundled templates in
[`job_configs/chat_templates/`](./job_configs/chat_templates/) provide.
Packing and padding-free batches are not supported.

### Objective

The loss is TRL's generalized Jensen-Shannon divergence, computed per target
token over the full vocabulary and averaged over target tokens. `beta` selects
the divergence:

| `beta`   | Divergence                    | Behavior                                                                                                                  |
| -------- | ----------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| `0.0`    | Forward KL(teacher ‖ student) | Mass-covering: the student spreads probability over every token the teacher finds plausible. The usual off-policy choice. |
| `1.0`    | Reverse KL(student ‖ teacher) | Mode-seeking: the student concentrates on the teacher's dominant modes. The standard objective on student-generated text. |
| `(0, 1)` | Generalized JSD               | `beta * KL(teacher ‖ M) + (1 - beta) * KL(student ‖ M)` with `M = beta * teacher + (1 - beta) * student`; bounded.        |

`lmbda` is the fraction of training steps that use student generations instead
of dataset completions. `lmbda: 0.0` (the default) is pure off-policy KD;
values between 0 and 1 mix in on-policy steps as in GKD. On-policy steps
regenerate the final assistant turn of each row with `model.generate`, using
`max_new_tokens` and the sampling `temperature`. `seq_kd: true` trains on
teacher generations on the remaining steps. The loss itself is not
temperature-scaled. On mixed runs the gradient-accumulation token count comes
from the dataset completions, as in TRL. For fully on-policy training with
vLLM rollouts, use [`opd`](#on-policy-distillation).

### Top-k loss

Full-vocabulary divergences keep several `(batch, sequence, vocab)` tensors
alive, which dominates memory for 128K+ vocabularies and long sequences. Set
`loss_top_k: k` to restrict the divergence at each target position to the
teacher's top-k tokens (forward KL), the student's top-k (reverse KL), or the
union of both (JSD):

```yaml
training_config:
  loss_top_k: 64
  loss_add_tail: true # default
```

With `loss_add_tail: true`, one extra bucket holds the probability mass
outside the support, so both distributions stay normalized and the student is
still penalized for mass it places elsewhere. With `loss_add_tail: false`,
both distributions are renormalized over the support; for forward or reverse
KL with `k = 1` that loss is identically zero. The top-k path only visits
target positions, reduces the log-partition in float32 chunks, and recomputes
the softmax in the backward pass, so beyond the logits and their gradient it
needs `O(targets × k)` memory. `loss_top_k: null` (the default) keeps TRL's exact loss, and a `k` at
or above the vocabulary size falls back to it. `use_liger_kernel: true` is an
exact alternative that fuses the output projection with a chunked JSD; it
cannot be combined with `loss_top_k`.

### Memory and Hyperparameters

- Both models stay resident. A bf16 teacher costs 2 bytes per parameter on
  every GPU (about 5 GB for a 2.6B teacher) unless the student uses ZeRO-3 or
  FSDP.
- Each logits tensor is `batch × sequence × vocab`. With a 65,536-token
  vocabulary, 4 × 2,048 tokens is about 1 GB in bf16 per model, and the
  full-vocabulary loss holds several such tensors. Grow the effective batch
  with `gradient_accumulation_steps`, and turn on `loss_top_k` (64 to 128 is a
  reasonable start), `use_liger_kernel`, or `gradient_checkpointing` before
  shrinking `max_length`.
- Starting points for a student that has already been SFT'd on similar data:
  learning rate 1e-5 to 3e-5 for full fine-tuning (LoRA usually needs about
  10x more), 1 to 2 epochs, cosine schedule with a short warmup.
  `DEFAULT_DISTILL` uses 2e-5, one epoch, and 5% warmup.
- Track `eval_loss`, the mean per-token divergence to the teacher on held-out
  conversations, alongside task benchmarks.

### On-Policy Distillation

`training_type: "opd"` always trains on the student's own samples: for every
prompt the student generates `num_generations` completions (up to
`max_completion_length` tokens), and the loss compares student and teacher on
those completion tokens. It builds on TRL's `DistillationTrainer` and defaults
to reverse KL (`beta: 1.0`), the standard on-policy distillation objective.
`DEFAULT_OPD` samples at `temperature: 1.0`, `top_p: 1.0`, and `top_k: 0` so
completions follow the student's own distribution; the loss uses the same
temperature. `loss_top_k` and `loss_add_tail` work as in `distill` (on the
student's top-k tokens for reverse KL), and teacher loading and the shared
tokenizer check are the same.

```yaml
model_name: "LFM2-1.2B" # student
training_type: "opd"

dataset:
  path: "HuggingFaceTB/smoltalk"
  type: "sft" # or "grpo" for prompt-only rows
  subset: "all"

training_config:
  extends: "DEFAULT_OPD"
  teacher_model_name_or_path: "LFM2-2.6B"
  beta: 1.0
  max_completion_length: 512
```

Prompts reach the workers untokenized. With `dataset.type: "grpo"`, rows
follow the [GRPO dataset contract](#dataset-contract): a `prompt` column
(string or messages), or `messages` whose non-assistant turns become the
prompt. With `dataset.type: "sft"`, everything before the final assistant turn
is the prompt and the dataset completion is ignored. Prompts longer than
`max_length - max_completion_length` tokens are truncated from the left.

Student rollouts use the same vLLM integration as GRPO. `DEFAULT_OPD` runs
vLLM colocated in each training worker; for a dedicated rollout GPU, set
`vllm_mode: "server"` and reserve GPUs with the `grpo_rollout` block exactly as
in [vLLM Rollouts](#vllm-rollouts). The driver then starts `trl vllm-serve`
for the student, and training syncs the updated weights to it. Set
`use_vllm: false` to generate with `model.generate` instead.

Every optimizer step costs a generation pass, so start from a student that has
already been SFT'd or distilled off-policy. `DEFAULT_OPD` uses a learning rate
of 1e-6, like GRPO; values up to about 1e-5 are common for full fine-tuning.
Prompt-only data has no completions to score, so `eval_strategy` defaults to
`"no"`; track progress with `evals:` benchmarks.

### Offline On-Policy Rounds

When vLLM cannot run next to training, alternate sampling and off-policy
distillation instead. Each round samples completions from the current student
into an SFT dataset, then runs `distill` on them with reverse KL:

```bash
uv run liquid-sample-completions \
  --model /path/to/current/student \
  --dataset prompts.jsonl \
  --chat-template-path job_configs/chat_templates/lfm2_chat_template.jinja \
  --max-tokens 512 \
  --output data/round_1.jsonl
```

```yaml
model_name: "/path/to/current/student"
training_type: "distill"

dataset:
  path: "data/round_1.jsonl"
  type: "sft"

training_config:
  extends: "DEFAULT_DISTILL"
  teacher_model_name_or_path: "LFM2-2.6B"
  chat_template_path: "chat_templates/lfm2_chat_template.jinja"
  beta: 1.0
  lmbda: 0.0
  assistant_only_loss: false
  completion_only_loss: true
```

`liquid-sample-completions` reads a local `.jsonl`, `.json`, `.parquet`, or
`.csv` file or a Hub dataset, renders each prompt (a `prompt` column, or
`messages` without the final assistant turn) with the model's chat template,
samples `--num-samples` completions per prompt with vLLM (temperature 1.0 by
default), and writes one `messages` row per completion. Completions that hit
`--max-tokens` are dropped unless `--keep-truncated` is set.
`completion_only_loss: true` restricts the loss to the sampled final turn when
prompts contain earlier assistant turns. Repeat with each newly trained
student. Samples go stale as soon as the student changes, so keep rounds
short (one epoch over a fresh sample) and match `--max-tokens` and the chat
template to the training config.

## Evaluation

Run benchmarks during training at every `eval_steps` by adding an `evals:`
section. The legacy `benchmarks:` alias still parses.

```yaml
evals:
  max_new_tokens: 128
  benchmarks:
    - name: "mmmu_val"
      path: "/data/mmmu_val.jsonl"
      metric: "short_answer"

    - name: "imagenette"
      path: "/data/imagenette_eval.jsonl"
      metric: "logprob_zero_shot"
```

Benchmark data uses the same HF messages schema as training data. Available
metrics include `short_answer`, `grounding_iou`, `mcq_gen`, and
`logprob_zero_shot`. Results are logged to wandb at
`benchmark/{name}/score`.

See the [Evaluation Guide](./src/liquid_finetune/evaluation/README.md) for data
format examples, YAML reference, and custom metrics.

Run the same eval suite without training:

```bash
uv run liquid-finetune job_configs/eval_standalone_example.yaml
```

Standalone eval configs use `model_name` or `checkpoint`, `evals:`, and an
optional `backend:` block. They do not include `dataset`, `training_type`,
`training_config`, or `async_eval`. Text evals default to `modality: text`;
set `modality: vlm` only for standalone VLM evals.

Use the explicit `eval` subcommand when you want CLI-only eval options such as
writing metrics to JSON:

```bash
uv run liquid-finetune eval job_configs/eval_standalone_example.yaml --output results.json
```

The same path is available from Python:

```python
from liquid_finetune import run_config

metrics = run_config("job_configs/eval_standalone_example.yaml")
```

### Async Eval (vLLM)

By default, every `eval_steps` blocks training until benchmarks finish. For
large generation suites this dominates wall-clock time. Add an `async_eval`
block to run benchmarks **without blocking training**, using vLLM for the
actual generation. Results are logged to wandb with `benchmark/step` and
`train/global_step` fields so dashboards can align benchmark metrics to the
training step that triggered them.

Three modes (default is `sync` = today's behavior):

| Mode       | Engine          | Pauses training? | GPUs reserved                    | Latency                   | Multi-node training  | Best for                                              |
| ---------- | --------------- | ---------------- | -------------------------------- | ------------------------- | -------------------- | ----------------------------------------------------- |
| `sync`     | HF transformers | Yes              | None                             | Immediate                 | ✓                    | Small/fast eval suites; default                       |
| `sidecar`  | vLLM            | **No**           | None (slurm-scheduled per cycle) | Slurm queue + eval time   | ✓                    | Tight clusters; eval should be free of training cost  |
| `reserved` | vLLM            | **No**           | N throughout the run             | ~30–60s respawn per cycle | **Single-node only** | Spare GPUs on one node, want predictable eval latency |

`reserved` mode carves its GPUs off the same SLURM allocation as
training via the driver's `CUDA_VISIBLE_DEVICES`, which only affects
the head node. Multi-node training will raise `NotImplementedError`
at startup — use `sidecar` instead, which scales to any node count.

Async sidecar mode serves generation through vLLM and falls back to an HF model
inside the sidecar for benchmark types vLLM cannot serve, such as logprob
scoring. Reserved mode keeps a persistent vLLM server and should be used for
generation benchmarks; use `sync` or `sidecar` for logprob suites.

```yaml
# Opt in by adding this block. See job_configs/sft_with_async_eval_example.yaml
async_eval:
  mode: sidecar # sync (default) | sidecar | reserved
  vllm_gpus: 1
  tensor_parallel_size: 1
  gpu_memory_utilization: 0.9

  # mode=sidecar: short sbatch job per eval_steps
  sbatch:
    time: "00:30:00"
    # partition / account default to inheriting from the parent job

  # mode=reserved: long-running vllm-serve on dedicated GPUs (single-node only for v1)
  reserved:
    weight_reload: respawn
    server_port: 8100
```

Failures are isolated: if eval crashes or sbatch is rejected, training continues. After `failure.max_consecutive` consecutive failures the callback disables itself for the rest of the run. See [`job_configs/sft_with_async_eval_example.yaml`](./job_configs/sft_with_async_eval_example.yaml) for a full example.

### Post-Training Evaluation with lmms-eval

For standard VLM benchmarks such as MMMU, OCRBench, RefCOCO, and POPE, use an
environment that includes the private Liquid4All `lmms-eval` fork with LFM2
model support.

Evaluate a fine-tuned checkpoint:

```bash
python -m lmms_eval \
  --model lfm2_vl \
  --model_args pretrained=/path/to/checkpoint \
  --tasks mmmu_val,ocrbench,pope \
  --batch_size 1
```

Multi-GPU:

```bash
torchrun --nproc-per-node=4 -m lmms_eval \
  --model lfm2_vl \
  --model_args pretrained=/path/to/checkpoint \
  --tasks mmmu_val,ocrbench,pope \
  --batch_size 1
```

For faster evaluation with the vLLM backend:

```bash
python -m lmms_eval \
  --model lfm2_vl_vllm \
  --model_args pretrained=/path/to/checkpoint,tensor_parallel_size=1,gpu_memory_utilization=0.85 \
  --tasks mmmu_val,ocrbench,pope \
  --batch_size 64
```

The `lmms-eval` and vLLM packages are sourced from private Liquid4All forks
with LFM2 model support, so SSH access to those repos is required.

## Quantization / GGUF Export

Export a HuggingFace checkpoint or PEFT adapter to GGUF with
`liquid-export-gguf`. All exports use the conversion scripts from a llama.cpp
checkout and its isolated Python environment:

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
uv venv --seed .venv
.venv/bin/python -m pip install -r requirements.txt

export LLAMA_CPP_DIR=/path/to/llama.cpp
uv run liquid-export-gguf /path/to/checkpoint --quant F16 --output-dir ./outputs/gguf
```

By default, conversion uses `$LLAMA_CPP_DIR/.venv/bin/python`. Override it
with `LLAMA_CPP_PYTHON` or `--llama-cpp-python`.

Repeat `--quant` to produce multiple outputs:

```bash
uv run liquid-export-gguf /path/to/checkpoint \
  --quant F16 \
  --quant Q4_K_M \
  --output-dir ./outputs/gguf \
  --llama-cpp-dir /path/to/llama.cpp
```

`F16`, `BF16`, `F32`, and `Q8_0` are produced directly by
`convert_hf_to_gguf.py`. K-quants such as `Q4_K_M`, `Q5_K_M`, and `Q6_K`
additionally require the checkout to be built (`build/bin/llama-quantize`).

Multimodal checkpoints (e.g. LFM2-VL) also emit a companion vision projector
file, `mmproj-<name>-F16.gguf`, alongside the text GGUF(s); load both in
llama.cpp to run the model.

PEFT adapter directories can be exported with `F16`, `BF16`, `F32`, or `Q8_0`:

```bash
uv run liquid-export-gguf /path/to/adapter \
  --base-model-path /path/to/base-model \
  --quant F16 \
  --output-dir ./outputs/gguf
```

For adapter K-quants, merge the adapter into the base model first, then export
the merged checkpoint.

### Quantization-aware training

QAT is a shared model-preparation layer used by the existing runners; there are
no QAT-specific entrypoints. Dense and vision models support SFT, DPO, and
GRPO; MoE supports SFT and DPO.

```yaml
training_config:
  qat:
    type: gguf_q4_0
```

Profiles are `gguf_q4_0`, `gguf_q8_0`, `mlx_q4`, `mlx_q8`, `vllm_fp8`,
`vllm_mxfp4`, `vllm_mxfp8`, `vllm_nvfp4`, `noise_q4`, and `noise_q8`. QAT starts on the first forward and keeps checkpoints as standard Hugging Face
models with a `qat_config.json` sidecar. DPO quantizes its reference by default. QAT GRPO
requires `use_vllm: false` so rollout generation and optimization share the
same fake-quantized policy.
Full fine-tuning automatically keeps QAT-targeted trainable weights in FP32 so
small updates are not rounded away by BF16 parameter storage; forward compute
still uses the configured autocast precision. Full-weight references match the
policy, while shared frozen PEFT bases remain in their original dtype.

For vLLM FP8, `target: cuda` or `target: rocm_mi300` selects deployment math
independently of the training host; `auto` resolves once and is saved in the
checkpoint metadata. Architecture targeting, profile math, exclusions, resume
behavior, and hardware limitations are documented in the
[QAT implementation notes](./src/liquid_finetune/quantization/qat/README.md).

Use [`job_configs/eval_gguf_example.yaml`](./job_configs/eval_gguf_example.yaml)
for llama.cpp evaluation. Reproducible training, conversion, and ROCm execution
recipes live under [`manifests/`](./manifests/); all large paths must point to
persistent shared storage.

## Advanced Configuration

Default base configs live in
[`src/liquid_finetune/training/default_configs/`](./src/liquid_finetune/training/default_configs/)
and are auto-discovered. New configs added to those files are immediately
available via `extends` in YAML.

[Liger Kernel](https://github.com/linkedin/Liger-Kernel) is installed by the
default CUDA group. Enable it with `use_liger_kernel: true` in
`training_config`.

LoRA is configured through `peft_config`. Continued LoRA training can load an
existing adapter with `adapter_path`; VLM configs can optionally freeze the
vision encoder with `freeze_vision_encoder` and use bitsandbytes 8-bit AdamW
with `optimizer_type: "adamw_8bit"`.

Pinned chat templates live in
[`job_configs/chat_templates/`](./job_configs/chat_templates/). Non-local
LiquidAI LFM2.5 and LFM2-24B models select the pinned LFM2.5 template by
default.

For conversational SFT, set `assistant_only_loss: true` to supervise only
assistant turns, or `completion_only_loss: true` to supervise only the final
assistant completion. These options require a chat template with
`{% generation %}` and `{% endgeneration %}` markers around assistant output;
the bundled LFM templates include them. They are not used for plain-text SFT
rows.

### LFM3 multi-token prediction (MTP) draft heads

MTP draft heads let an LFM3 or LFM3-VL model draft several tokens ahead for
speculative decoding. The model itself stays the verifier, so its outputs do
not change. Add an `mtp:` section to a job and `liquid-finetune` builds the
start point on the training node, then trains it:

```yaml
# For LFM3-VL-2B, use training_type: vlm_sft.
model_name: "LiquidAI/LFM3-1.7B"
training_type: "sft"
mtp:
  # One to five sequential draft modules.
  num_draft_tokens: 3
  # "hard" uses labels; "soft" uses Soft-MTP.
  objective: "soft"
  # The backbone is frozen by default.
  train_backbone: false
```

See [`job_configs/lfm3_mtp_heads_example.yaml`](./job_configs/lfm3_mtp_heads_example.yaml).

- **Draft modules.** Module `d` drafts the token `d` positions after the
  verifier's next token, from module `d-1`'s state and the embedding of the
  previous draft token. Weights are top-level `mtp.*`, `mtp2.*`, ..., `mtp5.*`,
  each using Qwen3.5-style component names (`pre_fc_norm_embedding`,
  `pre_fc_norm_hidden`, `fc`, one decoder layer, `norm`; logits through the
  shared LM head). The first module is initialised from the last full-attention
  layer, later ones from the previous module.
- **Frozen backbone** (default) trains only the draft modules. With
  `train_backbone: true` the backbone trains too (main loss + `loss_weight` x
  MTP loss); joint training supports a single draft token.
- **`objective: soft`** uses Soft-MTP gradient routing
  ([JaydenTeoh/Soft-MTP](https://github.com/JaydenTeoh/Soft-MTP)): each module
  learns the main model's own next-token distribution instead of the one-hot
  label.
- **Existing draft modules.** A checkpoint that already has fewer modules than
  `num_draft_tokens` is topped up, and only the new modules train.
- **Text and vision-language.** Both backbones use the same module layout. A
  VLM draft module sees the merged input embeddings, so image features are part
  of its input. Training is full-parameter (no PEFT) with `sft` or `vlm_sft`.

The same start point can be prepared by hand:

```bash
liquid-prepare-mtp LiquidAI/LFM3-1.7B ./checkpoints/lfm3-mtp --mode heads --num-draft-tokens 3
```

`--mode heads | joint | add-module` and `--objective hard | soft` match the
YAML options; `add-module` appends one module to an existing MTP checkpoint.

Measure how many drafts the verifier accepts:

```bash
liquid-eval-mtp ./checkpoints/lfm3-mtp-trained HuggingFaceTB/smoltalk --subset all --split test
```

It generates greedily with the model, runs the draft modules as they would run
at inference, and reports tokens per verifier step and the acceptance rate at
each depth for 1 to N drafts. This is a simulation of greedy verification in
Transformers, not a measurement in an inference engine.

Draft modules learn to predict text like their training data. LFM3 writes a
reasoning trace before it answers, so modules trained only on answers accept
few drafts; train on text that looks like the model's own generations and check
with `liquid-eval-mtp`.

Exports keep the `mtp*` tensors and the modeling files. Inference without
labels is the unchanged LFM3 forward.

These checkpoints are not yet usable for speculative decoding in vLLM. The
engine needs an LFM3-specific MTP implementation; Qwen3.5-style parameter names
alone are not sufficient. This repository currently covers MTP training and
Transformers checkpoint loading/generation.

## Contributing

### Testing

The test suite is intentionally scoped to config validation, mathematical
correctness, and full-service e2e coverage. See [`tests/README.md`](./tests/README.md) for the current layout.
E2E fixtures and SLURM launchers live under [`tests/e2e/`](./tests/e2e/).

Run the normal tests:

```bash
uv run pytest tests/config tests/numerics -q
```

GPU E2E tests are submitted through SLURM. The supplied launcher submits a
four-GPU Ray job and a one-GPU native-local job; individual E2E tests may be run
directly for debugging. See [`tests/README.md`](./tests/README.md).

### Pull Requests

Install pre-commit hooks:

```bash
uv run pre-commit install
```

Run hooks manually:

```bash
uv run pre-commit run --all-files
```

Open a PR with a clear description of the behavior changed, tests run, and any
known limitations.
