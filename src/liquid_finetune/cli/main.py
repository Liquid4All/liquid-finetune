import argparse
import json
import pathlib
import sys
import time

import yaml


def _print_help() -> None:
    print(
        """usage: lft <config.yaml> | lft COMMAND [OPTIONS]

Hardware-agnostic training, evaluation, and inference for Liquid models.

commands:
  run CONFIG       Run a training config
  plan CONFIG      Resolve the launcher, devices, and parallelism
  doctor           Inspect accelerator and dependency compatibility
  eval CONFIG      Run standalone evaluation
  serve CONFIG     Launch an inference engine
  slurm CONFIG     Generate a Slurm submission script
  env              Inspect or manage accelerator environments
"""
    )


def _load_config_dict(config_path: pathlib.Path) -> dict:
    with open(config_path) as f:
        config_dict = yaml.safe_load(f) or {}
    if not isinstance(config_dict, dict):
        raise ValueError(f"Config must be a YAML mapping: {config_path}")
    return config_dict


def _parse_cli_args():
    command = None
    config_path_arg = None
    output_dir_arg = None

    if len(sys.argv) > 1:
        if sys.argv[1] == "slurm":
            command = "slurm"
            parser = argparse.ArgumentParser(description="Generate SLURM script")
            parser.add_argument("command", choices=["slurm"])
            parser.add_argument("config_path", help="Path to YAML job config file")
            parser.add_argument(
                "--output-dir",
                "-o",
                help="Directory to save SLURM script",
                default=None,
            )
            args = parser.parse_args()
            config_path_arg = args.config_path
            output_dir_arg = args.output_dir
        elif sys.argv[1] == "eval":
            command = "eval"
            parser = argparse.ArgumentParser(description="Run standalone evals")
            parser.add_argument("command", choices=["eval"])
            parser.add_argument("config_path", help="Path to YAML eval config file")
            parser.add_argument(
                "--output",
                "-o",
                help="Optional JSON metrics output path",
                default=None,
            )
            args = parser.parse_args()
            config_path_arg = args.config_path
            output_dir_arg = args.output
        elif sys.argv[1] == "run":
            command = "run"
            parser = argparse.ArgumentParser(description="Run training job")
            parser.add_argument("command", choices=["run"])
            parser.add_argument(
                "config_path", help="Path to YAML job config file", nargs="?"
            )
            args = parser.parse_args()
            config_path_arg = args.config_path
        else:
            config_path_arg = sys.argv[1]

    return command, config_path_arg, output_dir_arg


def _generate_slurm_script(config_path_arg: str | None, output_dir_arg: str | None):
    from liquid_finetune.distribution.backends.slurm import generate_slurm_script
    from liquid_finetune.config.parser import resolve_config_path

    if not config_path_arg:
        print("No config file provided.")
        print("Usage: liquid-finetune slurm <path_to_config.yaml>")
        sys.exit(1)

    config_path = resolve_config_path(config_path_arg)
    config_dict = _load_config_dict(config_path)

    if output_dir_arg:
        output_dir = pathlib.Path(output_dir_arg)
    else:
        output_dir = config_path.parent / "slurms"

    generate_slurm_script(config_path, config_dict, output_dir, auto_submit=False)


def _run_standalone_eval(config_path_arg: str | None, output_path_arg: str | None):
    if not config_path_arg:
        print("No eval config file provided.")
        print("Usage: liquid-finetune eval <path_to_eval_config.yaml>")
        sys.exit(1)

    from liquid_finetune.evaluation.runner import run_eval_config

    results = run_eval_config(config_path_arg, output_path=output_path_arg)
    print(yaml.safe_dump(results, sort_keys=True))


def _doctor(args: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Inspect the current LFT runtime")
    parser.add_argument("--target", choices=None)
    parser.add_argument("--json", action="store_true")
    parsed = parser.parse_args(args)

    from liquid_finetune.distribution.plan import (
        TARGET_PROFILES,
        probe_runtime,
        validate_runtime_profile,
    )

    if parsed.target and parsed.target not in TARGET_PROFILES:
        parser.error(
            f"unknown target {parsed.target!r}; available: {sorted(TARGET_PROFILES)}"
        )
    facts = probe_runtime()
    errors = validate_runtime_profile(facts, parsed.target) if parsed.target else []
    result = {"runtime": facts, "compatible": not errors, "errors": errors}
    print(json.dumps(result, indent=2) if parsed.json else yaml.safe_dump(result))
    return 1 if errors else 0


def _print_plan(args: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Resolve an LFT execution plan")
    parser.add_argument("config_path", help="Path to YAML job config file")
    parser.add_argument("--target")
    parser.add_argument("--json", action="store_true")
    parsed = parser.parse_args(args)

    from liquid_finetune.config.parser import parse_job_config
    from liquid_finetune.distribution.plan import probe_runtime, resolve_execution

    config = parse_job_config(parsed.config_path)
    facts = probe_runtime()
    runtime_info = (
        None if parsed.target else facts if facts["accelerator_count"] else None
    )
    try:
        plan = resolve_execution(config, runtime_info, target=parsed.target)
    except ValueError as exc:
        parser.error(str(exc))
    result = plan.to_dict()
    if runtime_info is not None:
        result["runtime"] = facts
    print(json.dumps(result, indent=2) if parsed.json else yaml.safe_dump(result))
    return 0


def _serve(args: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Launch an inference engine")
    parser.add_argument("config_path", help="Path to YAML eval/engine config")
    parser.add_argument("--placement", choices=["local", "ray"], default="local")
    parsed = parser.parse_args(args)

    from liquid_finetune.config.parser import parse_eval_config
    from liquid_finetune.inference import launch_engine

    config = parse_eval_config(parsed.config_path)
    if config.backend.type == "hf":
        parser.error("serve requires a server backend; use vllm, sglang, or llama_cpp")
    handle = launch_engine(
        config.model_ref,
        config.backend,
        placement=parsed.placement,
        modality=config.modality,
    )
    print(f"{handle.backend} serving {handle.model} at {handle.base_url}")
    if config.backend.base_url:
        handle.stop()
        return 0
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        return 0
    finally:
        handle.stop()


def _assert_local_cuda_available() -> None:
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("GPU accelerator not available")
    except (ImportError, RuntimeError):
        print("Local training requires a supported GPU accelerator.")
        print(
            "For remote execution, add a 'modal:' or 'slurm:' section to your config."
        )
        sys.exit(1)


def check_and_handle_slurm(
    config_path_arg: str | None = None,
    *,
    config_dict: dict | None = None,
) -> bool:
    from liquid_finetune.distribution.backends.slurm import (
        check_and_handle_slurm as _impl,
    )

    return _impl(config_path_arg, config_dict=config_dict)


def run_config(config_path, *, output_path: str | pathlib.Path | None = None):
    """Launch a training job or standalone eval from a config path/model.

    This is the programmatic equivalent of `liquid-finetune <config>`. Training
    configs keep the same backend dispatch behavior: configs with `slurm`,
    `kuberay`, or `modal` sections submit remotely; other training configs run
    directly on one GPU or through Ray when the resolved plan requires it.
    Eval-only configs run benchmarks without starting training.
    """
    from liquid_finetune.config import EvalRunConfig, JobConfig
    from liquid_finetune.config.parser import (
        materialize_job_config,
        normalized_job_config_dict,
        parse_eval_config,
        parse_job_config,
        print_job_config_summary,
    )

    parsed_job = None
    config_dict = None
    config_path_arg = None
    if isinstance(config_path, EvalRunConfig):
        from liquid_finetune.evaluation.runner import (
            run_eval_config as _run_eval_config,
        )

        return _run_eval_config(config_path, output_path=output_path)
    if isinstance(config_path, JobConfig):
        parsed_job = config_path
        config_dict = normalized_job_config_dict(parsed_job)
    else:
        config_path_arg = str(config_path)

    # === Remote backend dispatch ===
    # Keep this path light: Slurm/Modal submission should not import torch, Ray,
    # PEFT, or datasets unless we are actually launching local training.
    if check_and_handle_slurm(config_path_arg, config_dict=config_dict):
        return

    from liquid_finetune.distribution.backends.kuberay import check_and_handle_kuberay

    if check_and_handle_kuberay(config_path_arg, config_dict=config_dict):
        return

    from liquid_finetune.distribution.backends.modal import check_and_handle_modal

    if check_and_handle_modal(config_path_arg, config_dict=config_dict):
        return

    if parsed_job is None:
        try:
            eval_config = parse_eval_config(config_path_arg)
        except Exception:
            eval_config = None
        else:
            from liquid_finetune.evaluation.runner import (
                run_eval_config as _run_eval_config,
            )

            return _run_eval_config(eval_config, output_path=output_path)

    # Heavy imports deferred to here to keep remote-submit codepaths fast.
    from liquid_finetune.data_loading.dataset_loader import DatasetLoader
    from liquid_finetune.distribution.local_trainer import local_trainer
    from liquid_finetune.distribution.plan import (
        probe_runtime,
        resolve_execution,
        write_run_manifest,
    )
    from liquid_finetune.distribution.ray_runtime import get_requested_ray_address
    from liquid_finetune.training.utils.logging import setup_training_environment

    setup_training_environment()

    print("Launching liquid-finetune")

    try:
        if parsed_job is None:
            parsed_job = parse_job_config(config_path_arg)
        job_config = materialize_job_config(parsed_job)
        print_job_config_summary(job_config)

        if isinstance(job_config.dataset, DatasetLoader):
            job_config.dataset.quick_validate()

        job_config_dict = job_config.to_dict()
    except FileNotFoundError:
        raise FileNotFoundError(f"Config file not found at: {config_path_arg}")
    except Exception as e:
        raise ValueError(f"Issue parsing configuration: {e}") from e

    ray_address = get_requested_ray_address(job_config_dict.get("ray_config"))
    runtime_info = None if ray_address else probe_runtime()
    if runtime_info is not None and runtime_info["accelerator_count"] < 1:
        _assert_local_cuda_available()
    plan = resolve_execution(job_config_dict, runtime_info)
    write_run_manifest(
        job_config_dict["training_config"]["output_dir"],
        plan=plan,
        runtime_info=runtime_info,
        original_config=parsed_job,
    )
    job_config_dict["_execution_plan"] = plan.to_dict()
    if plan.launcher == "local":
        return local_trainer(job_config_dict)

    from liquid_finetune.distribution.ray_trainer import ray_trainer

    return ray_trainer(job_config_dict)


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in {"-h", "--help"}:
        _print_help()
        return

    if len(sys.argv) > 1 and sys.argv[1] == "env":
        from liquid_finetune.cli.env import main as env_main

        sys.exit(env_main(sys.argv[2:]))

    if len(sys.argv) > 1 and sys.argv[1] == "doctor":
        sys.exit(_doctor(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "plan":
        sys.exit(_print_plan(sys.argv[2:]))
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        sys.exit(_serve(sys.argv[2:]))
    command, config_path_arg, output_dir_arg = _parse_cli_args()

    if command == "slurm":
        _generate_slurm_script(config_path_arg, output_dir_arg)
        return
    if command == "eval":
        _run_standalone_eval(config_path_arg, output_dir_arg)
        return

    if not config_path_arg:
        print("No config file provided. Please provide a path to a YAML config file.")
        print("Usage: liquid-finetune <path_to_config.yaml>")
        print("   or: liquid-finetune slurm <path_to_config.yaml>")
        print("   or: liquid-finetune eval <path_to_eval_config.yaml>")
        print("   or: liquid-finetune plan <path_to_config.yaml>")
        print("   or: liquid-finetune doctor")
        print("   or: liquid-finetune serve <path_to_eval_config.yaml>")
        print("   or: liquid-finetune env fa2-status")
        sys.exit(1)

    run_config(config_path_arg)
