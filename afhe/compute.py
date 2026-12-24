"""Compute environment: pick the device and apply thread / memory settings. torch is imported lazily (stages 1-2 do not need it)."""


def pick_device(cfg, log=None):
    try:
        import torch
    except ImportError:
        return "cpu"
    want, ok = cfg.compute.device, torch.cuda.is_available()
    if want == "cuda" and not ok and log:
        log.warn("compute.device=cuda but CUDA is not available (CPU-only PyTorch?) -> using cpu")
    dev = "cuda" if want in ("cuda", "auto") and ok else "cpu"
    if cfg.compute.threads:
        torch.set_num_threads(cfg.compute.threads)
    if dev == "cuda":
        # Ampere tensor cores (RTX 3090) accelerate FP32-heavy workloads via TF32.
        if getattr(cfg.compute, "tf32", True):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        if cfg.compute.gpu_mem_fraction:
            torch.cuda.set_per_process_memory_fraction(cfg.compute.gpu_mem_fraction)
    return dev
