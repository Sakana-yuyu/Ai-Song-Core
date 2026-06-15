# coding: utf-8
"""TQDM wrapper that is safe in packaged Windows GUI processes."""

import os
import sys

from tqdm.std import tqdm as _tqdm


def _console_stream_available() -> bool:
    stream = getattr(sys, "stderr", None)
    if stream is None or getattr(stream, "closed", False):
        return False
    try:
        stream.flush()
        return True
    except OSError:
        return False


def tqdm(*args, **kwargs):
    if os.environ.get("ASC_DISABLE_TQDM", "").lower() in {"1", "true", "yes"}:
        kwargs["disable"] = True
    elif "disable" not in kwargs and not _console_stream_available():
        kwargs["disable"] = True
    try:
        return _tqdm(*args, **kwargs)
    except OSError:
        kwargs["disable"] = True
        return _tqdm(*args, **kwargs)
