"""
RVC Model Metadata API Router.
Provides endpoints for model avatar images and metadata (displayName, gender, bio).
Stores data as files on the server filesystem so they persist across browsers.
"""

import os
import json
import base64
import hashlib
import logging

from fastapi import APIRouter, Form
from fastapi.responses import JSONResponse, FileResponse

log = logging.getLogger("msst.rvc_model_meta")

router = APIRouter()

# Storage directory: <project_root>/model_avatars/
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROJECT_ROOT = os.path.dirname(_BACKEND_DIR)
AVATARS_DIR = os.path.join(_PROJECT_ROOT, "model_avatars")
META_FILE = os.path.join(_PROJECT_ROOT, "model_avatars", "metadata.json")


def _ensure_dirs():
    os.makedirs(AVATARS_DIR, exist_ok=True)


def _safe_filename(model_file: str) -> str:
    """Convert model filename to a safe filesystem name for avatar storage."""
    return hashlib.md5(model_file.encode("utf-8")).hexdigest()


def _load_meta() -> dict:
    """Load metadata JSON from disk."""
    _ensure_dirs()
    if not os.path.exists(META_FILE):
        return {}
    try:
        with open(META_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        log.warning("Failed to load model metadata: %s", e)
        return {}


def _save_meta(data: dict):
    """Save metadata JSON to disk."""
    _ensure_dirs()
    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


@router.get("/all")
async def get_all_metadata():
    """Get all model metadata (displayNames, genders, bios, image URLs)."""
    meta = _load_meta()
    # Build image URL mapping
    images = {}
    for model_file, info in meta.items():
        if info.get("has_image"):
            safe = _safe_filename(model_file)
            ext = info.get("image_ext", "jpg")
            images[model_file] = f"/api/rvc/model-meta/avatar/{safe}.{ext}"
    return {
        "status": "ok",
        "data": {
            "displayNames": {k: v.get("displayName", "") for k, v in meta.items() if v.get("displayName")},
            "genders": {k: v.get("gender", "") for k, v in meta.items() if v.get("gender")},
            "bios": {k: v.get("bio", "") for k, v in meta.items() if v.get("bio")},
            "images": images,
        }
    }


@router.get("/avatar/{filename}")
async def get_avatar(filename: str):
    """Serve an avatar image file."""
    filepath = os.path.join(AVATARS_DIR, filename)
    if not os.path.exists(filepath):
        return JSONResponse(status_code=404, content={"detail": "Avatar not found"})
    return FileResponse(filepath)


@router.post("/avatar")
async def save_avatar(model_file: str = Form(...), image_data: str = Form(...)):
    """Save avatar image from base64 data URL.
    image_data should be a data URL like 'data:image/jpeg;base64,...'
    """
    _ensure_dirs()
    try:
        # Parse data URL
        if image_data.startswith("data:"):
            header, b64 = image_data.split(",", 1)
            # Extract extension from mime type
            mime = header.split(";")[0].split(":")[1] if ":" in header else "image/jpeg"
        else:
            b64 = image_data
            mime = "image/jpeg"

        ext_map = {
            "image/jpeg": "jpg",
            "image/png": "png",
            "image/gif": "gif",
            "image/webp": "webp",
        }
        ext = ext_map.get(mime, "jpg")

        # Decode and save
        img_bytes = base64.b64decode(b64)
        safe = _safe_filename(model_file)
        img_filename = f"{safe}.{ext}"
        img_path = os.path.join(AVATARS_DIR, img_filename)
        with open(img_path, "wb") as f:
            f.write(img_bytes)

        # Update metadata
        meta = _load_meta()
        if model_file not in meta:
            meta[model_file] = {}
        meta[model_file]["has_image"] = True
        meta[model_file]["image_ext"] = ext
        _save_meta(meta)

        return {
            "status": "ok",
            "url": f"/api/rvc/model-meta/avatar/{img_filename}"
        }
    except Exception as e:
        log.exception("Failed to save avatar for %s", model_file)
        return JSONResponse(status_code=500, content={"detail": str(e)})


@router.delete("/avatar")
async def delete_avatar(model_file: str):
    """Delete avatar image for a model."""
    _ensure_dirs()
    meta = _load_meta()
    info = meta.get(model_file, {})
    if info.get("has_image"):
        safe = _safe_filename(model_file)
        ext = info.get("image_ext", "jpg")
        img_path = os.path.join(AVATARS_DIR, f"{safe}.{ext}")
        if os.path.exists(img_path):
            os.remove(img_path)
        info["has_image"] = False
        info.pop("image_ext", None)
        meta[model_file] = info
        _save_meta(meta)
    return {"status": "ok"}


@router.post("/update")
async def update_metadata(payload: dict):
    """Update model metadata fields (displayName, gender, bio).
    payload: { "model_file": str, "field": str, "value": str }
    """
    model_file = payload.get("model_file", "")
    field = payload.get("field", "")
    value = payload.get("value", "")

    if not model_file or field not in ("displayName", "gender", "bio"):
        return JSONResponse(status_code=400, content={"detail": "Invalid parameters"})

    meta = _load_meta()
    if model_file not in meta:
        meta[model_file] = {}
    meta[model_file][field] = value
    _save_meta(meta)
    return {"status": "ok"}


@router.post("/batch-update")
async def batch_update_metadata(payload: dict):
    """Batch update model metadata.
    payload: { "models": { "<model_file>": { "displayName"?: str, "gender"?: str, "bio"?: str } } }
    """
    models = payload.get("models", {})
    if not models:
        return JSONResponse(status_code=400, content={"detail": "No data provided"})

    meta = _load_meta()
    for model_file, fields in models.items():
        if model_file not in meta:
            meta[model_file] = {}
        for field in ("displayName", "gender", "bio"):
            if field in fields:
                meta[model_file][field] = fields[field]
    _save_meta(meta)
    return {"status": "ok"}
