"""GPU memory helpers — release one model before loading the next on 6 GB cards."""


def release_gpu():
    """Drop cached CUDA allocations between heavy model stages."""
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass
