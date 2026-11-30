from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from liquid_finetune.checkpointing.callback import LiquidCheckpointCallback

__all__ = ["LiquidCheckpointCallback"]


def __getattr__(name: str):
    if name == "LiquidCheckpointCallback":
        from liquid_finetune.checkpointing.callback import LiquidCheckpointCallback

        return LiquidCheckpointCallback
    raise AttributeError(name)
