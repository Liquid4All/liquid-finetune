import os
from pathlib import Path

from liquid_finetune.cli.main import main, run_config

HOME = Path.home()

_current_file = Path(__file__).resolve()
_package_dir = _current_file.parent
_source_root = _current_file.parents[2]
_default_root = (
    _source_root if (_source_root / "pyproject.toml").is_file() else Path.cwd()
)
LIQUID_FINETUNE_DIR = Path(os.getenv("LIQUID_FINETUNE_DIR", _default_root))

_source_package = LIQUID_FINETUNE_DIR / "src" / "liquid_finetune"
RUNTIME_DIR = _source_package if _source_package.is_dir() else _package_dir

BASE_OUTPUT_PATH = LIQUID_FINETUNE_DIR / "outputs"
SFT_OUTPUT_PATH = BASE_OUTPUT_PATH / "sft"
DPO_OUTPUT_PATH = BASE_OUTPUT_PATH / "dpo"
KTO_OUTPUT_PATH = BASE_OUTPUT_PATH / "kto"
GRPO_OUTPUT_PATH = BASE_OUTPUT_PATH / "grpo"

TOKENIZATION_CACHE_DIR = LIQUID_FINETUNE_DIR / ".cache" / "tokenized"


__all__ = [
    "BASE_OUTPUT_PATH",
    "DPO_OUTPUT_PATH",
    "GRPO_OUTPUT_PATH",
    "HOME",
    "KTO_OUTPUT_PATH",
    "LIQUID_FINETUNE_DIR",
    "RUNTIME_DIR",
    "SFT_OUTPUT_PATH",
    "TOKENIZATION_CACHE_DIR",
    "main",
    "run_config",
]
