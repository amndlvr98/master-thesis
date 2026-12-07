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
    if dev == "cuda" and cfg.compute.gpu_mem_fraction:
        torch.cuda.set_per_process_memory_fraction(cfg.compute.gpu_mem_fraction)
    return dev
