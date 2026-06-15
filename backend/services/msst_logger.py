"""MSST upstream logger compatibility helpers."""

from __future__ import annotations

import logging


def get_msst_compatible_logger(name: str = "msst_api") -> logging.Logger:
    """Return a logger compatible with MSST's `set_log_level` helper.

    Upstream MSST calls `logger.console_handler.setLevel(...)`. Standard Python
    loggers do not expose that attribute, so API integrations must provide it.
    """
    logger = logging.getLogger(name)
    if not hasattr(logger, "console_handler"):
        handler = logging.StreamHandler()
        handler.setLevel(logging.INFO)
        logger.addHandler(handler)
        logger.console_handler = handler  # type: ignore[attr-defined]
    logger.setLevel(logging.INFO)
    return logger
