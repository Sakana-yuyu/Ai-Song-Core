"""
GPU/Device detection and selection for the AI Song Creator backend.

Priority order:
  1. CUDA (NVIDIA)
  2. DirectML (AMD/Intel on Windows, via torch-directml)
  3. XPU (Intel Arc via IPEX)
  4. CPU (universal fallback)

This module probes available backends at import time and exposes the result.
It does NOT install missing packages — it only detects what's already present.
"""

import logging

logger = logging.getLogger(__name__)

# Detection result
_detected: dict | None = None


def detect_gpu() -> dict:
    """
    Detect the best available compute device.

    Returns a dict with:
      - backend: "cuda" | "directml" | "xpu" | "cpu"
      - device_name: human-readable GPU name or "CPU"
      - is_half: whether fp16 inference is safe
      - torch_device: the string to pass as torch device (e.g. "cuda:0", "cpu")
      - dml_flag: whether RVC's --dml flag should be injected
    """
    global _detected
    if _detected is not None:
        return _detected

    import torch

    # --- 1. CUDA (NVIDIA) ---
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        idx = 0
        name = torch.cuda.get_device_name(idx)
        # GPUs that can't do fp16 reliably: older Pascal consumer cards,
        # Turing GTX (non-RTX), and some datacenter/workstation cards.
        fp32_gpus = [
            "P40", "P10", "P4",           # Tesla Pascal
            "1060", "1070", "1080",        # GTX 10xx consumer
            "1650", "1660",                # GTX 16xx (Turing, no tensor cores)
            "K80", "K40", "K20", "K10",    # Tesla Kepler
            "M60", "M40", "M10",           # Tesla Maxwell
            "Quadro K", "Quadro M",        # Quadro Kepler/Maxwell
            "Quadro P",                    # Quadro Pascal
        ]
        is_half = not any(g in name for g in fp32_gpus)
        _detected = {
            "backend": "cuda",
            "device_name": name,
            "is_half": is_half,
            "torch_device": f"cuda:{idx}",
            "dml_flag": False,
        }
        logger.info(f"GPU detected: CUDA — {name} (fp16={is_half})")
        return _detected

    # --- 2. DirectML (AMD/Intel on Windows) ---
    try:
        import torch_directml  # noqa: F401
        dml_device = torch_directml.device(torch_directml.default_device())
        dml_name = torch_directml.device_name(torch_directml.default_device())
        _detected = {
            "backend": "directml",
            "device_name": dml_name,
            "is_half": False,  # DML doesn't reliably support fp16 inference
            "torch_device": str(dml_device),
            "dml_flag": True,
        }
        logger.info(f"GPU detected: DirectML — {dml_name}")
        return _detected
    except (ImportError, Exception) as e:
        logger.debug(f"DirectML not available: {e}")

    # --- 3. XPU (Intel Arc via IPEX) ---
    try:
        import intel_extension_for_pytorch as ipex  # noqa: F401
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            name = torch.xpu.get_device_name(0)
            _detected = {
                "backend": "xpu",
                "device_name": name,
                "is_half": False,
                "torch_device": "xpu:0",
                "dml_flag": False,
            }
            logger.info(f"GPU detected: Intel XPU — {name}")
            return _detected
    except (ImportError, Exception) as e:
        logger.debug(f"IPEX/XPU not available: {e}")

    # --- 4. CPU fallback ---
    _detected = {
        "backend": "cpu",
        "device_name": _get_cpu_name(),
        "is_half": False,
        "torch_device": "cpu",
        "dml_flag": False,
    }
    logger.info(f"No GPU detected, using CPU: {_detected['device_name']}")
    return _detected


def _get_cpu_name() -> str:
    """Best-effort CPU model name."""
    try:
        import platform
        return platform.processor() or "CPU"
    except Exception:
        return "CPU"


def get_device_summary() -> str:
    """One-line summary for logging."""
    info = detect_gpu()
    return f"{info['backend'].upper()} — {info['device_name']}"
