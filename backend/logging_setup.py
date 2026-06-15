"""
Centralized logging configuration for the FastAPI backend.

Used by both `python main.py` and `python -m uvicorn ...` entry points. Reads
two environment variables:

  MSST_LOG_LEVEL   default INFO; bumped to DEBUG when the Tauri shell starts in
                   debug mode.
  MSST_LOG_DIR     default <project>/logs; the Tauri shell points this at the
                   per-user app_data_dir/logs directory.

Side effects:
  * Configures the root logger and the uvicorn loggers consistently.
  * Adds a rotating file handler (backend.log, 10MB x 7 files).
  * Adds a redacting filter so user-home paths are anonymised before they hit
    disk.

The redaction filter is conservative: it only rewrites the user's home path
into ``~`` and masks anything that looks like an Authorization header. It is
explicitly NOT a security control; it is here so that diagnostic-package
exports stay readable when shared between users.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import re
from pathlib import Path
from typing import Optional


_HOME_RE = re.compile(re.escape(str(Path.home())), re.IGNORECASE) if str(Path.home()) else None
_AUTH_RE = re.compile(r"(authorization\s*[:=]\s*)([^\s,;]+)", re.IGNORECASE)


class _RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:  # type: ignore[override]
        try:
            msg = record.getMessage()
        except Exception:
            return True
        if _HOME_RE is not None:
            msg = _HOME_RE.sub("~", msg)
        msg = _AUTH_RE.sub(r"\1***", msg)
        record.msg = msg
        record.args = ()
        return True


class _SafeRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """Windows can lock log files across dev/test backend processes."""

    def doRollover(self) -> None:  # type: ignore[override]
        try:
            super().doRollover()
        except PermissionError:
            # Keep logging to the current file instead of printing noisy
            # "Logging error" tracebacks when another backend owns the handle.
            if self.stream is None:
                self.stream = self._open()


def _resolve_log_dir() -> Path:
    raw = os.environ.get("MSST_LOG_DIR")
    if raw:
        return Path(raw)
    here = Path(__file__).resolve().parent
    return here.parent / "logs"


def configure(extra_loggers: Optional[list[str]] = None) -> Path:
    """Configure root + uvicorn loggers. Returns the directory log files land in."""
    level_name = os.environ.get("MSST_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    log_dir = _resolve_log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "backend.log"
    # 每次启动用一个全新的 boot 日志，专供 splash 页 tail 显示
    boot_log_file = log_dir / "backend-boot.log"

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    file_handler = _SafeRotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,
        backupCount=7,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(fmt)
    file_handler.addFilter(_RedactingFilter())

    # boot_log:每次启动 truncate；前端 splash 用文件 tail 实时读取。
    # 即便后端崩了，前端仍能从已写入的内容里看到最后状态。
    boot_handler = logging.FileHandler(boot_log_file, mode="w", encoding="utf-8")
    boot_handler.setLevel(level)
    boot_handler.setFormatter(fmt)
    boot_handler.addFilter(_RedactingFilter())

    stderr_handler = logging.StreamHandler()
    stderr_handler.setLevel(level)
    stderr_handler.setFormatter(fmt)
    stderr_handler.addFilter(_RedactingFilter())

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)
    root.addHandler(file_handler)
    root.addHandler(boot_handler)
    root.addHandler(stderr_handler)

    # Also align uvicorn's loggers — they are configured with a separate config
    # by uvicorn itself if you don't override.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access", "fastapi"):
        lg = logging.getLogger(name)
        lg.handlers.clear()
        lg.setLevel(level)
        lg.propagate = True

    for name in extra_loggers or []:
        logging.getLogger(name).setLevel(level)

    logging.getLogger(__name__).info(
        "logging configured: level=%s file=%s boot=%s",
        level_name, log_file, boot_log_file,
    )
    return log_dir


def boot_log_path() -> Path:
    """供 API 路由读取 boot 日志路径。"""
    return _resolve_log_dir() / "backend-boot.log"
