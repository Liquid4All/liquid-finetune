import os
import pathlib
import sys

import modal


ROOT = pathlib.Path("/app")
if not (ROOT / "pyproject.toml").is_file():
    ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "e2e"))

from liquid_finetune.distribution.backends.modal import _build_image  # noqa: E402
from inference_smoke import run_managed_inference_smoke  # noqa: E402


app = modal.App("lft-inference-e2e")
image = _build_image({}).add_local_file(
    str(ROOT / "tests" / "e2e" / "inference_smoke.py"),
    remote_path="/app/tests/e2e/inference_smoke.py",
    copy=True,
)
cache = modal.Volume.from_name("liger-lfm2-hf-cache")
secret = modal.Secret.from_name("huggingface-secret")


@app.function(
    image=image,
    gpu="H100",
    timeout=30 * 60,
    volumes={"/cache": cache},
    secrets=[secret],
)
def smoke(placement: str = "local") -> None:
    os.environ["HF_HOME"] = "/cache/huggingface"
    os.environ["TRITON_CACHE_DIR"] = "/cache/triton/inference-h100"
    os.environ["LFT_INFERENCE_PLACEMENT"] = placement
    run_managed_inference_smoke()


@app.local_entrypoint()
def submit(placement: str = "local") -> None:
    smoke.remote(placement)
