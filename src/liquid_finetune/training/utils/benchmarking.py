from liquid_finetune.evaluation import (
    BenchmarkEvalCallback,
    create_llm_benchmarks_from_config,
    create_vlm_benchmarks_from_config,
    make_eval_callback,
)
from liquid_finetune.training.utils.logging import get_wandb_run_id


def add_benchmark_callback(
    trainer,
    training_config: dict,
    processor,
    *,
    is_vlm: bool,
    output_dir: str,
    direct: bool = False,
) -> None:
    config = training_config.get("benchmark_configs")
    if not config or not config.get("benchmarks"):
        return
    factory = (
        create_vlm_benchmarks_from_config
        if is_vlm
        else create_llm_benchmarks_from_config
    )
    benchmarks = factory(config, processor)
    if not benchmarks:
        return
    if direct:
        trainer.add_callback(
            BenchmarkEvalCallback(
                benchmarks,
                best_metric_config=config.get("best_checkpoint_metrics"),
            )
        )
        return
    trainer.add_callback(
        make_eval_callback(
            benchmarks=benchmarks,
            async_eval_cfg=training_config.get("async_eval"),
            benchmark_configs=config,
            server_url=training_config.get("async_eval_server_url"),
            eval_gpu_ids=training_config.get("async_eval_gpu_ids", ""),
            output_dir=output_dir,
            wandb_run_id=get_wandb_run_id(),
            config_dir=training_config.get("config_dir"),
        )
    )
