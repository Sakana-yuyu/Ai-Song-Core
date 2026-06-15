"""
Settings API routes.
WebUI configuration management.
"""

import copy
import json
import os

from fastapi import APIRouter, HTTPException
from config import MSST_ROOT, WEBUI_CONFIG_PATH, get_config, save_config

router = APIRouter()

WEBUI_CONFIG_BACKUP_PATH = os.path.join(MSST_ROOT, "data_backup", "webui_config.json")

DEFAULT_SETTINGS = {
    "uvr_model_dir": "pretrain/VR_Models",
    "port": 0,
    "language": "Auto",
    "download_link": "Auto",
    "local_link": False,
    "share_link": False,
    "auto_clean_cache": True,
    "debug": False,
    "theme": "theme_blue.json",
    "wav_bit_depth": "FLOAT",
    "flac_bit_depth": "PCM_24",
    "mp3_bit_rate": "320k",
}


def _load_backup_config() -> dict:
    if os.path.isfile(WEBUI_CONFIG_BACKUP_PATH):
        try:
            with open(WEBUI_CONFIG_BACKUP_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "version": "1.7.0",
        "inference": {},
        "tools": {},
        "training": {},
        "settings": copy.deepcopy(DEFAULT_SETTINGS),
    }


def _ensure_config_shape(config: dict) -> dict:
    config.setdefault("settings", {})
    config.setdefault("inference", {})
    config.setdefault("tools", {})
    config.setdefault("training", {})
    return config


@router.get("")
async def get_settings():
    """Get current WebUI settings."""
    config = get_config()
    return config.get("settings", {})


@router.put("")
async def update_settings(settings: dict):
    """Update WebUI settings."""
    config = get_config()
    config["settings"] = {**config.get("settings", {}), **settings}
    save_config(config)
    return {"status": "ok", "message": "Settings saved"}


@router.post("/reset")
async def reset_settings():
    """Reset WebUI settings to defaults."""
    try:
        config = _ensure_config_shape(get_config())
        backup = _load_backup_config()
        config["settings"] = {
            **copy.deepcopy(DEFAULT_SETTINGS),
            **copy.deepcopy(backup.get("settings", {})),
        }
        save_config(config)
        return {
            "status": "ok",
            "message": "设置已重置为默认值，请重启或刷新 WebUI 后生效",
            "settings": config["settings"],
            "path": WEBUI_CONFIG_PATH,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"重置设置失败: {e}") from e


@router.post("/reset-config")
async def reset_config():
    """Reset all WebUI path records."""
    try:
        config = _ensure_config_shape(get_config())
        backup = _load_backup_config()
        for section in ("training", "inference", "tools"):
            config[section] = copy.deepcopy(backup.get(section, {}))
        save_config(config)
        return {
            "status": "ok",
            "message": "路径记录与推理/训练历史配置已重置，请重启或刷新 WebUI 后生效",
            "path": WEBUI_CONFIG_PATH,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"重置路径记录失败: {e}") from e
