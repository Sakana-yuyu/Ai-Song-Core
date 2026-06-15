"""
Unified device detection and selection for MSST inference.

Provides a single entry point (select_device) that returns the best available
compute device. The detection cascade is:

    1. CUDA (NVIDIA)
    2. DirectML (AMD/Intel on Windows, via torch-directml)  [conditional]
    3. XPU (Intel Arc via IPEX)                             [conditional]
    4. MPS (Apple Silicon)
    5. CPU (universal fallback)

Non-CUDA backends are imported conditionally — if the package is missing the
backend is silently skipped. This module never raises on import and never
breaks the existing CUDA/MPS/CPU paths.
"""

import logging
from typing import Optional

import torch

logger = logging.getLogger(__name__)

# ── Conditional backend imports ─────────────────────────────────────────────
# These are guarded so that missing packages don't crash the process.

_has_directml = False
_torch_directml = None
try:
    import torch_directml as _torch_directml  # noqa: F401
    _has_directml = True
except ImportError:
    pass

_has_ipex = False
try:
    import intel_extension_for_pytorch as _ipex  # noqa: F401
    _has_ipex = hasattr(torch, "xpu") and torch.xpu.is_available()
except ImportError:
    pass


# ── Public API ──────────────────────────────────────────────────────────────

VALID_BACKENDS = ("cuda", "directml", "xpu", "mps", "cpu")


def select_device(
    requested: str = "auto",
    device_id: int = 0,
    force_cpu: bool = False,
) -> torch.device:
    """Pick the best available device.

    Args:
        requested: One of "auto", "cuda", "directml", "xpu", "mps", "cpu".
                   "auto" probes in priority order.
        device_id: GPU index for CUDA (ignored for other backends).
        force_cpu: If True, always return CPU regardless of other args.

    Returns:
        A torch.device ready for .to(device).
    """
    if force_cpu:
        logger.info("CPU mode forced by caller")
        return torch.device("cpu")

    if requested == "auto":
        return _auto_detect(device_id)

    # Explicit backend requested — validate and return.
    req = requested.lower()
    if req == "cuda":
        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return torch.device(f"cuda:{device_id}")
        logger.warning("CUDA requested but not available, falling back to CPU")
        return torch.device("cpu")
    if req == "directml":
        if _has_directml:
            return _torch_directml.device(_torch_directml.default_device())
        logger.warning("DirectML requested but torch-directml not installed, falling back to CPU")
        return torch.device("cpu")
    if req == "xpu":
        if _has_ipex:
            return torch.device("xpu:0")
        logger.warning("XPU requested but IPEX not available, falling back to CPU")
        return torch.device("cpu")
    if req == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        logger.warning("MPS requested but not available, falling back to CPU")
        return torch.device("cpu")
    if req == "cpu":
        return torch.device("cpu")

    logger.warning(f"Unknown device '{requested}', falling back to auto-detect")
    return _auto_detect(device_id)


def detect_available_devices() -> dict[str, str]:
    """Return a dict of {device_key: display_name} for all usable devices.
    Used by the WebUI to populate the device selector dropdown."""
    devices: dict[str, str] = {}

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            devices[f"cuda:{i}"] = f"CUDA {i}: {torch.cuda.get_device_name(i)}"

    if _has_directml:
        try:
            name = _torch_directml.device_name(_torch_directml.default_device())
            devices["directml"] = f"DirectML: {name}"
        except Exception:
            devices["directml"] = "DirectML"

    if _has_ipex:
        try:
            name = torch.xpu.get_device_name(0)
            devices["xpu:0"] = f"XPU: {name}"
        except Exception:
            devices["xpu:0"] = "Intel XPU"

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devices["mps"] = "Apple MPS"

    if not devices:
        devices["cpu"] = "CPU"

    return devices


def get_device_type(device: torch.device) -> str:
    """Extract the backend type string from a torch.device.
    Returns one of: 'cuda', 'privateuseone' (DirectML), 'xpu', 'mps', 'cpu'."""
    return device.type


def supports_half(device: torch.device) -> bool:
    """Whether the device reliably supports fp16 inference."""
    dtype = device.type
    if dtype == "cuda":
        name = torch.cuda.get_device_name(device)
        fp32_only = ["P40", "P10", "1060", "1070", "1080", "1650", "1660"]
        return not any(g in name for g in fp32_only)
    # DirectML, XPU, MPS: fp16 is unreliable for inference
    return False


# ── Internal ────────────────────────────────────────────────────────────────

def _auto_detect(device_id: int = 0) -> torch.device:
    """Probe backends in priority order and return the first available."""
    # 1. CUDA
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        name = torch.cuda.get_device_name(device_id)
        logger.info(f"Device selected: CUDA:{device_id} ({name})")
        return torch.device(f"cuda:{device_id}")

    # 2. DirectML (Windows AMD/Intel)
    if _has_directml:
        try:
            dev = _torch_directml.device(_torch_directml.default_device())
            name = _torch_directml.device_name(_torch_directml.default_device())
            logger.info(f"Device selected: DirectML ({name})")
            return dev
        except Exception as e:
            logger.debug(f"DirectML probe failed: {e}")

    # 3. XPU (Intel Arc via IPEX)
    if _has_ipex:
        try:
            name = torch.xpu.get_device_name(0)
            logger.info(f"Device selected: XPU ({name})")
            return torch.device("xpu:0")
        except Exception as e:
            logger.debug(f"XPU probe failed: {e}")

    # 4. MPS (Apple Silicon)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        logger.info("Device selected: MPS (Apple Silicon)")
        return torch.device("mps")

    # 5. CPU fallback
    logger.info("No GPU acceleration available, using CPU")
    return torch.device("cpu")
