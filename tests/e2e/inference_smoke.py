import asyncio
import os


def run_managed_inference_smoke() -> None:
    from liquid_finetune.inference import InferenceRequest, launch_engine

    placement = os.environ.get("LFT_INFERENCE_PLACEMENT", "local")
    handle = launch_engine(
        "LiquidAI/LFM2-350M",
        {
            "type": "vllm",
            "max_model_len": 512,
            "gpu_memory_utilization": 0.5,
            "startup_timeout": 600,
            "log_path": os.environ.get("LFT_INFERENCE_LOG", "/tmp/lft-vllm.log"),
        },
        placement=placement,
    )
    try:
        requests = [
            InferenceRequest(
                messages=[{"role": "user", "content": "Reply with OK."}],
                max_new_tokens=8,
            ),
            InferenceRequest(
                messages=[{"role": "user", "content": "Reply with READY."}],
                max_new_tokens=8,
            ),
        ]

        async def generate():
            return [
                result
                async for result in handle.async_client(
                    max_concurrency=2
                ).generate_stream(requests)
            ]

        generated = asyncio.run(generate())
        assert all(item.text and item.request_id for item in generated)
        assert [item.request_id for item in generated] == [
            item.request_id for item in requests
        ]
        print(
            {
                "backend": handle.backend,
                "base_url": handle.base_url,
                "text": generated[0].text,
                "usage": generated[0].usage,
            }
        )
    finally:
        handle.stop()
        if placement == "ray":
            import ray

            ray.shutdown()


if __name__ == "__main__":
    run_managed_inference_smoke()
