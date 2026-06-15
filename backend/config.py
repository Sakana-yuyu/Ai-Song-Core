"""
Configuration for the MSST WebUI backend.
Points to the original MSST project directory for model/config/data access.
"""

import os
import json
import asyncio
import threading
import logging
from contextlib import contextmanager, asynccontextmanager

log = logging.getLogger("msst.config")

# Path to the MSST project root (where inference/, modules/, utils/ live)
MSST_ROOT = os.environ.get(
    "MSST_ROOT",
    os.path.join(os.path.dirname(__file__), "..", "MSST")
)

WEBUI_CONFIG_PATH = os.path.join(MSST_ROOT, "data", "webui_config.json")
MSST_MODEL_MAP_PATH = os.path.join(MSST_ROOT, "data", "msst_model_map.json")
VR_MODEL_MAP_PATH = os.path.join(MSST_ROOT, "data", "vr_model_map.json")
MODELS_INFO_PATH = os.path.join(MSST_ROOT, "data", "models_info.json")
MODEL_FOLDER = os.path.join(MSST_ROOT, "pretrain")
VR_MODELPARAMS_FOLDER = os.path.join(MSST_ROOT, "configs_backup", "vr_modelparams")

# Process-wide guard. Like RVC, MSST inference code uses relative imports/paths
# that require os.chdir(MSST_ROOT). chdir is process-global, so concurrent
# MSST/VR runs (cover pipeline preset steps, or cover + inference/vr together)
# would otherwise clobber each other's cwd. All MSST entry points must hold
# this lock around their chdir block.
#
# Two locks: the asyncio Lock prevents concurrent async coroutines from racing
# to schedule conflicting chdir blocks; the threading Lock guards the actual
# chdir call inside the executor thread (run_in_executor releases the asyncio
# lock as soon as the coroutine resumes, but the thread keeps running).
_msst_cwd_lock = asyncio.Lock()
_msst_cwd_thread_lock = threading.Lock()


@contextmanager
def msst_workdir_sync():
    """Sync chdir to MSST_ROOT. Holds the threading lock so concurrent worker
    threads serialise their chdir + import block."""
    with _msst_cwd_thread_lock:
        original = os.getcwd()
        os.chdir(MSST_ROOT)
        try:
            yield MSST_ROOT
        finally:
            os.chdir(original)


@asynccontextmanager
async def msst_workdir():
    """Async context manager: hold both async + threading locks, chdir to
    MSST_ROOT, restore cwd on exit."""
    async with _msst_cwd_lock:
        with _msst_cwd_thread_lock:
            original = os.getcwd()
            os.chdir(MSST_ROOT)
            try:
                yield MSST_ROOT
            finally:
                os.chdir(original)


def get_config() -> dict:
    """Load the webui_config.json from the MSST project."""
    if not os.path.exists(WEBUI_CONFIG_PATH):
        return {}
    try:
        with open(WEBUI_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        log.warning("failed to read webui config %s: %s", WEBUI_CONFIG_PATH, e)
        return {}


def save_config(config: dict):
    """Save the webui_config.json to the MSST project."""
    os.makedirs(os.path.dirname(WEBUI_CONFIG_PATH), exist_ok=True)
    with open(WEBUI_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4, ensure_ascii=False)
