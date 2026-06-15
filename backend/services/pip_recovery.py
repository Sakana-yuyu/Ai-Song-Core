"""
Runtime pip-package recovery helpers.

Any place in the backend that catches an error (boot lifespan, cover pipeline,
inference routers ...) can call :func:`extract_missing_module` on the error
text to find out whether it is a ``ModuleNotFoundError`` / ``ImportError`` and,
if so, which PyPI package should be (re)installed to fix it.

The result is consumed by:
  * the desktop frontend, which shows a one-click "install this package"
    dialog (Tauri command ``asc_install_pip_packages``), and
  * ``POST /api/system/diagnose-missing-module``, so non-desktop / web callers
    can also surface a "missing dependency" diagnosis.

The design is intentionally dependency-free (only stdlib ``re``) so it can be
imported from any code path, including the very first lines of ``main.py``
where heavy third-party deps may themselves be the thing that's missing.
"""

from __future__ import annotations

import re
from typing import Optional

# ── module-name → PyPI distribution name mapping ────────────────────────────
# Only the cases where the importable top-level module name differs from the
# pip distribution name need to be listed here. Everything else falls through
# to the default rule (module name with '_'→'-' is the pip name).
#
# Keep entries lower-case; keys are top-level import names.
_MODULE_TO_PACKAGE: dict[str, str] = {
    # imaging / cv
    "cv2": "opencv-python",
    "PIL": "Pillow",
    "pil": "Pillow",
    "skimage": "scikit-image",
    # classic ML / science
    "sklearn": "scikit-learn",
    "scipy": "scipy",
    "pandas": "pandas",
    "numpy": "numpy",
    "matplotlib": "matplotlib",
    # audio
    "librosa": "librosa",
    "soundfile": "soundfile",
    "pydub": "pydub",
    "audioread": "audioread",
    "pyworld": "pyworld",
    "parselmouth": "praat-parselmouth",
    "torchcrepe": "torchcrepe",
    "pedalboard": "pedalboard",
    # web / api
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "pydantic": "pydantic",
    "requests": "requests",
    # torch family (use bare name so flavor isn't overridden — the launcher's
    # bootstrap owns torch flavoring; we just trigger re-install of whatever
    # the configured index provides)
    "torch": "torch",
    "torchaudio": "torchaudio",
    "torchvision": "torchvision",
    # misc seen in MSST/RVC stack
    "faiss": "faiss-cpu",
    "av": "av",
    "yaml": "PyYAML",
    "tqdm": "tqdm",
    "rich": "rich",
    "aiohttp": "aiohttp",
    "onnxruntime": "onnxruntime",
    "onnx": "onnx",
    "numba": "numba",
    "cython": "Cython",
    "tensorboardX": "tensorboardX",
    "fairseq": "fairseq",
    "pesq": "pesq",
    "diffq": "diffq",
    "gradio": "gradio",
    "transformers": "transformers",
    "accelerate": "accelerate",
    "safetensors": "safetensors",
    "einops": "einops",
    "unidecode": "Unidecode",
    "cn2an": "cn2an",
    "jieba": "jieba",
    "pypinyin": "pypinyin",
    "ffmpeg": "ffmpeg-python",
    "imageio_ffmpeg": "imageio-ffmpeg",
    "imageio": "imageio",
}


def _normalize_module_name(raw: str) -> str:
    """Return the top-level package name (strip sub-modules)."""
    return raw.strip().split(".")[0].strip("'\" ")


def module_to_install_spec(module: str) -> str:
    """Map an importable module name to a pip install spec.

    Unknown modules fall back to ``module.replace('_','-')`` (the PyPI
    normalization rule), which is correct for the overwhelming majority of
    packages and always a safe thing to *attempt* installing.
    """
    top = _normalize_module_name(module)
    if not top:
        return ""
    # exact key match (case-insensitive)
    for key, pkg in _MODULE_TO_PACKAGE.items():
        if key.lower() == top.lower():
            return pkg
    # default: normalize underscores → dashes (PyPI canonical form)
    return top.replace("_", "-")


# ── error-text parsing ──────────────────────────────────────────────────────

# Matches:  ModuleNotFoundError: No module named 'foo'   / "foo.bar"   / foo
# NOTE: Python's `str(ModuleNotFoundError(...))` (used by f"...失败：{e}") yields
# just "No module named 'foo'" WITHOUT the "ModuleNotFoundError:" prefix, so the
# bare form below is required to catch the common pipeline path where the
# exception is interpolated into a user-facing message.
_MODULE_NOT_FOUND_RE = re.compile(
    r"ModuleNotFoundError:\s*(?:No module named|No module named)\s*"
    r"['\"](?P<name>[A-Za-z_][A-Za-z0-9_\.]*)['\"]",
    re.IGNORECASE,
)

# Bare form: "No module named 'foo'" — must require quotes around the name so
# we don't false-positive on prose like "there is no module named X here".
_MODULE_NOT_FOUND_BARE_RE = re.compile(
    r"(?<![\w])No module named\s*['\"](?P<name>[A-Za-z_][A-Za-z0-9_\.]*)['\"]",
    re.IGNORECASE,
)

# Matches the legacy form too:  ImportError: No module named foo
_IMPORT_NO_MODULE_RE = re.compile(
    r"ImportError:\s*No module named\s*['\"]?(?P<name>[A-Za-z_][A-Za-z0-9_\.]*)['\"]?",
    re.IGNORECASE,
)

# "cannot import name 'X' from 'pkg'" — usually means pkg itself is the problem
_CANNOT_IMPORT_RE = re.compile(
    r"ImportError:\s*cannot import name\s*['\"]?[^'\"\s]+['\"]?\s*from\s*['\"]"
    r"(?P<name>[A-Za-z_][A-Za-z0-9_\.]*)['\"]",
    re.IGNORECASE,
)

# DLL load failed while importing 'X' — X is installed but broken; reinstall it
_DLL_LOAD_RE = re.compile(
    r"DLL load failed while importing\s*['\"]?(?P<name>[A-Za-z_][A-Za-z0-9_\.]*)['\"]?",
    re.IGNORECASE,
)


def extract_missing_module(text: str) -> Optional[dict]:
    """Inspect an error string and decide if it represents a missing/broken
    Python package.

    Returns ``None`` when the text does not look like an import failure, or a
    dict::

        {
          "missing": True,
          "module": "cv2",            # top-level import name
          "install_spec": "opencv-python",  # pip distribution name
          "kind": "module_not_found", # module_not_found | import_error |
                                      # cannot_import | dll_load
          "raw": "ModuleNotFoundError: ..."  # matched line (truncated)
        }
    """
    if not text:
        return None

    for kind, pattern in (
        ("module_not_found", _MODULE_NOT_FOUND_RE),
        ("module_not_found", _MODULE_NOT_FOUND_BARE_RE),
        ("import_error", _IMPORT_NO_MODULE_RE),
        ("cannot_import", _CANNOT_IMPORT_RE),
        ("dll_load", _DLL_LOAD_RE),
    ):
        m = pattern.search(text)
        if not m:
            continue
        module = _normalize_module_name(m.group("name"))
        if not module:
            continue
        spec = module_to_install_spec(module)
        if not spec:
            continue
        # raw matched line, capped so we don't ship megabytes to the UI
        raw_line = m.group(0)
        if len(raw_line) > 200:
            raw_line = raw_line[:200] + "…"
        return {
            "missing": True,
            "module": module,
            "install_spec": spec,
            "kind": kind,
            "raw": raw_line,
        }

    return None


def diagnose(error_text: str) -> dict:
    """Public API used by the HTTP endpoint. Always returns a dict (never
    raises) so callers can safely forward it to the UI."""
    try:
        hit = extract_missing_module(error_text)
    except Exception as exc:  # never let diagnostics crash the caller
        return {"missing": False, "error": f"diagnose failed: {exc}"}
    if hit:
        return {
            "missing": True,
            "module": hit["module"],
            "install_spec": hit["install_spec"],
            "kind": hit["kind"],
            "raw": hit["raw"],
        }
    return {"missing": False}


# ── SSE helper for routers ────────────────────────────────────────────────────
# Every inference/training router streams Server-Sent-Events via a local
# `_sse(data) -> str` that just JSON-serializes. Instead of copy-pasting the
# missing-module auto-diagnosis into each of them, they all delegate to this
# shared helper. It accepts BOTH the "failed" status (used by cover_pipeline)
# and the "error" status (used by the RVC inference / training / UVR5 routers)
# so a single helper covers every failure convention in the codebase.
import json as _json

_FAILURE_STATUSES = {"failed", "error"}


def sse(data: dict) -> str:
    """Serialize ``data`` as an SSE ``data:`` frame, auto-injecting
    ``missing_module`` / ``install_spec`` / ``missing_kind`` when the event
    represents a failure whose message is a missing/broken Python package.

    Fully backward compatible: events that are not import failures pass through
    unchanged (the frontend ignores unknown fields).
    """
    if isinstance(data, dict) and data.get("status") in _FAILURE_STATUSES:
        msg = data.get("message") or ""
        try:
            hit = extract_missing_module(msg)
            if hit:
                data.setdefault("missing_module", hit["module"])
                data.setdefault("install_spec", hit["install_spec"])
                data.setdefault("missing_kind", hit["kind"])
        except Exception:
            pass
    return f"data: {_json.dumps(data, ensure_ascii=False)}\n\n"

