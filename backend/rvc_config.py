"""
RVC (Retrieval-based Voice Conversion) configuration for the MSST WebUI backend.
Handles environment setup, path resolution, and RVC module initialization.
"""

import os
import sys
import asyncio
import shutil
from contextlib import contextmanager, asynccontextmanager

from gpu_detect import detect_gpu
from services.runtime_compat import patch_numpy_legacy_aliases, patch_torch_load_legacy_weights

RVC_ROOT = os.environ.get(
    "RVC_ROOT",
    os.path.join(os.path.dirname(__file__), "..", "RVC")
)

RVC_WEIGHT_ROOT = os.path.join(RVC_ROOT, "assets", "weights")
RVC_WEIGHT_UVR5_ROOT = os.path.join(RVC_ROOT, "assets", "uvr5_weights")
RVC_INDEX_ROOT = os.path.join(RVC_ROOT, "logs")
RVC_OUTSIDE_INDEX_ROOT = os.path.join(RVC_ROOT, "assets", "indices")
RVC_RMVPE_ROOT = os.path.join(RVC_ROOT, "assets", "rmvpe")
RVC_PRETRAINED_ROOT = os.path.join(RVC_ROOT, "assets", "pretrained_v2")

# Unified .venv (project-wide MSST/RVC/backend env). Falls back to RVC bundled runtime.
_PROJECT_VENV_PYTHON = os.path.join(os.path.dirname(__file__), "..", ".venv", "Scripts", "python.exe")
_RVC_BUNDLED_PYTHON = os.path.join(RVC_ROOT, "runtime", "python.exe")
RVC_RUNTIME_PYTHON = _PROJECT_VENV_PYTHON if os.path.isfile(_PROJECT_VENV_PYTHON) else _RVC_BUNDLED_PYTHON

_rvc_initialized = False
_rvc_config = None
_rvc_vc = None

# Process-wide guard. RVC's old codebase relies on os.chdir(RVC_ROOT) for relative
# imports/paths; chdir is process-global so concurrent requests would clobber each
# other. All RVC entry points must acquire this lock.
_rvc_cwd_lock = asyncio.Lock()


def resolve_ffmpeg_binary() -> str | None:
    """Resolve the bundled ffmpeg first, then fall back to PATH."""
    candidates = [
        os.path.join(RVC_ROOT, "ffmpeg.exe"),
        os.path.join(os.path.dirname(__file__), "..", ".venv", "Scripts", "ffmpeg.exe"),
        os.path.join(os.path.dirname(__file__), "..", "MSST", "ffmpeg", "bin", "ffmpeg.exe"),
        shutil.which("ffmpeg"),
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return None


def configure_pydub_ffmpeg() -> str | None:
    """Bind pydub to the same ffmpeg binary used by subprocess calls."""
    ffmpeg = resolve_ffmpeg_binary()
    if not ffmpeg:
        return None
    try:
        from pydub import AudioSegment

        AudioSegment.converter = ffmpeg
        AudioSegment.ffmpeg = ffmpeg
        ffprobe = os.path.join(os.path.dirname(ffmpeg), "ffprobe.exe")
        if os.path.isfile(ffprobe):
            AudioSegment.ffprobe = ffprobe
    except Exception:
        pass
    return ffmpeg


@contextmanager
def rvc_workdir_sync():
    """Sync chdir to RVC_ROOT. Caller must already hold _rvc_cwd_lock when used
    from async code, or call _rvc_cwd_lock_blocking via run_in_executor."""
    init_rvc_env()
    original = os.getcwd()
    os.chdir(RVC_ROOT)
    try:
        yield RVC_ROOT
    finally:
        os.chdir(original)


@asynccontextmanager
async def rvc_workdir():
    """Async context manager: hold the global RVC cwd lock, init env, chdir to
    RVC_ROOT, restore cwd on exit. Use this around every block of code that
    imports or calls into the RVC sources."""
    init_rvc_env()
    async with _rvc_cwd_lock:
        original = os.getcwd()
        os.chdir(RVC_ROOT)
        try:
            yield RVC_ROOT
        finally:
            os.chdir(original)


def init_rvc_env():
    """Initialize RVC environment: set env vars, patch sys.argv, add to sys.path."""
    global _rvc_initialized
    if _rvc_initialized:
        return

    patch_numpy_legacy_aliases()
    patch_torch_load_legacy_weights()

    os.environ.setdefault("weight_root", RVC_WEIGHT_ROOT)
    os.environ.setdefault("weight_uvr5_root", RVC_WEIGHT_UVR5_ROOT)
    os.environ.setdefault("index_root", RVC_INDEX_ROOT)
    os.environ.setdefault("outside_index_root", RVC_OUTSIDE_INDEX_ROOT)
    os.environ.setdefault("rmvpe_root", RVC_RMVPE_ROOT)

    # Add RVC root to PATH so ffmpeg.exe can be found by subprocess calls
    rvc_abs = os.path.abspath(RVC_ROOT)
    current_path = os.environ.get("PATH", "")
    if rvc_abs not in current_path:
        os.environ["PATH"] = rvc_abs + os.pathsep + current_path
    configure_pydub_ffmpeg()

    if RVC_ROOT not in sys.path:
        sys.path.insert(0, RVC_ROOT)

    original_argv = sys.argv[:]
    sys.argv = [sys.argv[0], "--noautoopen", "--noparallel"]

    original_cwd = os.getcwd()
    os.chdir(RVC_ROOT)

    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.join(RVC_ROOT, ".env"))
    except ImportError:
        pass

    os.chdir(original_cwd)
    sys.argv = original_argv
    _rvc_initialized = True


def get_rvc_config():
    """Get or create the RVC Config singleton (lazy-loaded).
    Automatically injects --dml flag if DirectML is the detected backend,
    and patches device settings for non-CUDA environments."""
    global _rvc_config
    if _rvc_config is not None:
        return _rvc_config

    init_rvc_env()

    gpu_info = detect_gpu()

    original_cwd = os.getcwd()
    original_argv = sys.argv[:]
    os.chdir(RVC_ROOT)

    argv_flags = [sys.argv[0], "--noautoopen", "--noparallel"]
    if gpu_info["dml_flag"]:
        argv_flags.append("--dml")
    sys.argv = argv_flags

    try:
        # If no CUDA devices visible, temporarily hide CUDA from torch so RVC's
        # Config.device_config() falls through to the CPU/MPS branch cleanly.
        import torch
        _needs_cuda_mask = (
            gpu_info["backend"] != "cuda"
            and torch.cuda.is_available()
        )
        if _needs_cuda_mask:
            _orig_is_available = torch.cuda.is_available
            torch.cuda.is_available = lambda: False

        from configs.config import Config
        _rvc_config = Config()

        if _needs_cuda_mask:
            torch.cuda.is_available = _orig_is_available

        # For XPU backend, override device after Config init
        if gpu_info["backend"] == "xpu":
            _rvc_config.device = "xpu:0"
            _rvc_config.is_half = False
    finally:
        os.chdir(original_cwd)
        sys.argv = original_argv

    return _rvc_config


def get_rvc_vc():
    """Get or create the RVC VC instance (lazy-loaded to save GPU memory)."""
    global _rvc_vc
    if _rvc_vc is not None:
        return _rvc_vc

    config = get_rvc_config()

    original_cwd = os.getcwd()
    os.chdir(RVC_ROOT)
    try:
        from infer.modules.vc.modules import VC
        _rvc_vc = VC(config)
    finally:
        os.chdir(original_cwd)

    return _rvc_vc


def list_rvc_models() -> list[str]:
    """List available RVC voice models (.pth files in weight_root)."""
    if not os.path.isdir(RVC_WEIGHT_ROOT):
        return []
    return sorted([f for f in os.listdir(RVC_WEIGHT_ROOT) if f.endswith(".pth")])


def list_rvc_indices() -> list[str]:
    """List available FAISS index files."""
    indices = []
    for root_dir in [RVC_INDEX_ROOT, RVC_OUTSIDE_INDEX_ROOT]:
        if not os.path.isdir(root_dir):
            continue
        for root, _, files in os.walk(root_dir):
            for name in files:
                if name.endswith(".index") and "trained" not in name:
                    indices.append(os.path.join(root, name))
    return sorted(indices)


def list_uvr5_models() -> list[str]:
    """List available UVR5 models from MSST's VR_Models directory."""
    from config import MODEL_FOLDER
    vr_dir = os.path.join(MODEL_FOLDER, "VR_Models")
    if not os.path.isdir(vr_dir):
        return []
    return sorted([
        f.replace(".pth", "")
        for f in os.listdir(vr_dir)
        if f.endswith(".pth")
    ])
