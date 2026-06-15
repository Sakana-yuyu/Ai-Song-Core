"""Models API: list available / installed separation models with stem metadata."""
import os
import json
import hashlib
import webbrowser
import time
import logging
import requests
import urllib3
import shutil

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional

from config import (
    MSST_ROOT, MSST_MODEL_MAP_PATH, VR_MODEL_MAP_PATH,
    MODELS_INFO_PATH, MODEL_FOLDER, VR_MODELPARAMS_FOLDER, get_config
)

STEMS_INFO_PATH = os.path.join(MSST_ROOT, "data", "stems_info.json")
UNOFFICIAL_DIR = os.path.join(MSST_ROOT, "config_unofficial")
UNOFFICIAL_MSST_MAP_PATH = os.path.join(UNOFFICIAL_DIR, "unofficial_msst_model.json")
UNOFFICIAL_VR_MAP_PATH = os.path.join(UNOFFICIAL_DIR, "unofficial_vr_model.json")

router = APIRouter()
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
log = logging.getLogger("msst.models")

# Persistent file tracking incomplete downloads for resume support.
DOWNLOAD_TASKS_PATH = os.path.join(MSST_ROOT, "data", "download_tasks.json")


def _load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        log.warning("failed to read %s: %s", path, e)
        return {}


def _save_json(path: str, data: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def _merge_unofficial_msst(msst_map: dict) -> dict:
    merged = {k: list(v or []) for k, v in msst_map.items()}
    unofficial = _load_json(UNOFFICIAL_MSST_MAP_PATH)
    for cat in ["vocal_models", "multi_stem_models", "single_stem_models"]:
        existing = {m.get("name") for m in merged.get(cat, [])}
        for item in unofficial.get(cat, []):
            if item.get("name") not in existing:
                merged.setdefault(cat, []).append(item)
                existing.add(item.get("name"))
    return merged


def _merge_unofficial_vr(vr_map: dict) -> dict:
    merged = dict(vr_map or {})
    unofficial = _load_json(UNOFFICIAL_VR_MAP_PATH)
    merged.update(unofficial)
    return merged


def _safe_upload_name(name: str) -> str:
    base = os.path.basename(name or "").strip()
    for ch in '\\/:*?"<>|':
        base = base.replace(ch, "_")
    return base.strip(".") or "model.bin"


def _copy_upload(upload: UploadFile, target_dir: str, allowed_ext: tuple[str, ...]) -> str:
    filename = _safe_upload_name(upload.filename or "")
    if not filename.lower().endswith(allowed_ext):
        raise ValueError(f"文件格式不正确：{filename}，仅支持 {', '.join(allowed_ext)}")
    os.makedirs(target_dir, exist_ok=True)
    target = os.path.join(target_dir, filename)
    with open(target, "wb") as f:
        shutil.copyfileobj(upload.file, f)
    return target


# ─── Download Task Persistence (for resume) ──────────────────────────────────

def _load_download_tasks() -> dict:
    """Load incomplete download tasks. Structure: {task_id: {...}}"""
    return _load_json(DOWNLOAD_TASKS_PATH)


def _save_download_tasks(tasks: dict):
    _save_json(DOWNLOAD_TASKS_PATH, tasks)


def _task_id(model_type: str, model_name: str) -> str:
    return f"{model_type}::{model_name}"


def _register_download_task(model_type: str, model_name: str, dest: str, total: int, url: str):
    """Register or update an incomplete download task."""
    tasks = _load_download_tasks()
    tid = _task_id(model_type, model_name)
    downloaded = 0
    if os.path.isfile(dest + ".part"):
        downloaded = os.path.getsize(dest + ".part")
    tasks[tid] = {
        "model_type": model_type,
        "model_name": model_name,
        "dest": dest,
        "total": total,
        "downloaded": downloaded,
        "url": url,
        "updated_at": time.time(),
    }
    _save_download_tasks(tasks)


def _update_download_progress(model_type: str, model_name: str, downloaded: int):
    """Update the downloaded bytes for a task."""
    tasks = _load_download_tasks()
    tid = _task_id(model_type, model_name)
    if tid in tasks:
        tasks[tid]["downloaded"] = downloaded
        tasks[tid]["updated_at"] = time.time()
        _save_download_tasks(tasks)


def _complete_download_task(model_type: str, model_name: str):
    """Remove a task from the incomplete list (download finished)."""
    tasks = _load_download_tasks()
    tid = _task_id(model_type, model_name)
    tasks.pop(tid, None)
    _save_download_tasks(tasks)


def _remove_download_task(model_type: str, model_name: str):
    """Remove task and delete partial file."""
    tasks = _load_download_tasks()
    tid = _task_id(model_type, model_name)
    task = tasks.pop(tid, None)
    _save_download_tasks(tasks)
    if task:
        part_file = task["dest"] + ".part"
        if os.path.isfile(part_file):
            try:
                os.remove(part_file)
            except OSError as e:
                log.warning("failed to remove partial file %s: %s", part_file, e)


def _get_download_link(raw_link: str) -> str:
    """Return the first preferred download URL based on mirror strategy."""
    candidates = _build_candidate_urls(raw_link)
    return candidates[0][1] if candidates else raw_link


# Mirror sources to try in order when downloading.
# Each entry: (display_name, url_transform)
# url_transform takes the raw huggingface.co URL and returns the mirror URL.
# Priority: ModelScope (China CDN) → hf-mirror → HuggingFace
DOWNLOAD_MIRRORS = [
    ("modelscope.cn", lambda url: _to_modelscope_url(url)),
    ("hf-mirror.com",  lambda url: url.replace("huggingface.co", "hf-mirror.com")),
    ("huggingface.co", lambda url: url),
]


def _to_modelscope_url(hf_url: str) -> str:
    """Convert a HuggingFace resolve URL to ModelScope resolve URL.

    HF:  https://huggingface.co/Sucial/MSST-WebUI/resolve/main/All_Models/...
    MS:  https://modelscope.cn/models/virtual-singer/MSST-WebUI/resolve/master/All_Models/...

    For models uploaded to moyun520/MSST-WebUI (HP2/HP3/HP5/VR-DeEcho*):
    MS:  https://modelscope.cn/models/moyun520/MSST-WebUI/resolve/master/All_Models/...
    """
    import re
    m = re.search(r"huggingface\.co/[^/]+/MSST-WebUI/resolve/main/(.+)", hf_url)
    if m:
        file_path = m.group(1)
        _MOYUN520_MODELS = {
            "HP2_all_vocals.pth", "HP3_all_vocals.pth", "HP5_only_main_vocal.pth",
            "VR-DeEchoAggressive.pth", "VR-DeEchoDeReverb.pth", "VR-DeEchoNormal.pth",
        }
        filename = file_path.rsplit("/", 1)[-1]
        if filename in _MOYUN520_MODELS:
            return f"https://modelscope.cn/models/moyun520/MSST-WebUI/resolve/master/{file_path}"
        return f"https://modelscope.cn/models/virtual-singer/MSST-WebUI/resolve/master/{file_path}"
    return hf_url


def _build_candidate_urls(raw_url: str) -> list[tuple[str, str]]:
    """Build an ordered list of (display_name, url) candidates.

    If the user has a preferred mirror set, try that first.
    """
    if not raw_url:
        return []

    cfg = get_config()
    preferred = cfg.get("settings", {}).get("download_link", "Auto")

    ordered = list(DOWNLOAD_MIRRORS)
    # move preferred mirror to front
    if preferred and preferred != "Auto":
        for i, (name, _) in enumerate(ordered):
            if name == preferred:
                ordered.insert(0, ordered.pop(i))
                break

    candidates: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, fn in ordered:
        url = fn(raw_url)
        if not url or url in seen:
            continue
        seen.add(url)
        candidates.append((name, url))
    return candidates


def _is_msst_installed(model_name: str, model_type: str) -> bool:
    path = os.path.join(MODEL_FOLDER, model_type, model_name)
    return os.path.isfile(path)


def _is_vr_installed(model_name: str) -> bool:
    cfg = get_config()
    vr_dir = cfg.get("settings", {}).get("uvr_model_dir", os.path.join(MODEL_FOLDER, "VR_Models"))
    return os.path.isfile(os.path.join(MSST_ROOT, vr_dir, model_name))


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ─── List (all downloadable models from model maps) ─────────────────────────

@router.get("/list")
async def list_models(model_type: Optional[str] = None):
    """Return downloadable models with full metadata (name, model_path, config_path, link).

    model_type values:
      vr                              → VR downloadable models
      msst                            → all three MSST categories
      vocal_models / multi_stem_models / single_stem_models → one MSST category
    """
    mt = (model_type or "").lower()

    if mt == "vr":
        vr_map = _merge_unofficial_vr(_load_json(VR_MODEL_MAP_PATH))
        cfg = get_config()
        vr_dir = cfg.get("settings", {}).get("uvr_model_dir", os.path.join(MODEL_FOLDER, "VR_Models"))
        models = []
        for name, info in vr_map.items():
            models.append({
                "name": name,
                "model_path": os.path.join(vr_dir, name),
                "link": _get_download_link(info.get("download_link", "")),
                "primary_stem": info.get("primary_stem", ""),
                "secondary_stem": info.get("secondary_stem", ""),
                "is_installed": _is_vr_installed(name),
            })
        return {"vr": models}

    msst_map = _merge_unofficial_msst(_load_json(MSST_MODEL_MAP_PATH))
    msst_categories = ["vocal_models", "multi_stem_models", "single_stem_models"]

    def _build_msst_list(cat: str):
        result = []
        for m in msst_map.get(cat, []):
            result.append({
                "name": m["name"],
                "model_path": os.path.join(MODEL_FOLDER, cat, m["name"]),
                "config_path": m.get("config_path", ""),
                "model_type": m.get("model_type", ""),
                "link": _get_download_link(m.get("link", "")),
                "is_installed": _is_msst_installed(m["name"], cat),
            })
        return result

    if mt == "msst":
        return {cat: _build_msst_list(cat) for cat in msst_categories}

    if mt in msst_categories:
        return {mt: _build_msst_list(mt)}

    return {cat: _build_msst_list(cat) for cat in msst_categories}


# ─── Installed (only models present in pretrain/) ───────────────────────────

@router.get("/installed")
async def list_installed_models(model_type: Optional[str] = None):
    """Return only models whose files actually exist in pretrain/ on disk.

    Used by the MSST/VR separation pages to populate model dropdowns.
    """
    mt = (model_type or "").lower()
    msst_categories = ["vocal_models", "multi_stem_models", "single_stem_models"]
    msst_map = _merge_unofficial_msst(_load_json(MSST_MODEL_MAP_PATH))
    vr_map = _merge_unofficial_vr(_load_json(VR_MODEL_MAP_PATH))

    def _scan_msst(cat: str):
        cat_dir = os.path.join(MODEL_FOLDER, cat)
        if not os.path.isdir(cat_dir):
            return []
        stems_info = _load_json(STEMS_INFO_PATH)
        cat_stems = stems_info.get(cat, {})
        installed = []
        for f in sorted(os.listdir(cat_dir)):
            if f.startswith('.') or not f.endswith(('.ckpt', '.th', '.chpt')):
                continue
            # look up metadata from model map
            meta = {}
            for m in msst_map.get(cat, []):
                if m["name"] == f:
                    meta = m
                    break
            # look up stem info (from stems_info.json)
            stem_data = cat_stems.get(f, {})
            entry = {
                "name": f,
                "model_path": os.path.join(cat_dir, f),
                "config_path": meta.get("config_path", ""),
                "model_type": meta.get("model_type", ""),
            }
            if stem_data:
                entry["stems"] = stem_data.get("stems", [])
                entry["has_vocals"] = stem_data.get("has_vocals", False)
                entry["vocals_stem"] = stem_data.get("vocals_stem")
                entry["instrumental_stem"] = stem_data.get("instrumental_stem")
                if stem_data.get("_note"):
                    entry["note"] = stem_data["_note"]
            else:
                entry["stems"] = []
                entry["has_vocals"] = False
                entry["vocals_stem"] = None
                entry["instrumental_stem"] = None
            installed.append(entry)
        return installed

    def _scan_vr():
        cfg = get_config()
        vr_dir = os.path.join(MSST_ROOT, cfg.get("settings", {}).get(
            "uvr_model_dir", os.path.join(MODEL_FOLDER, "VR_Models")))
        if not os.path.isdir(vr_dir):
            return []
        # 与 cover_pipeline.VOCAL_ALIASES 保持同步，避免标识/选轨脱节
        vocal_aliases = {"vocals", "vocal", "voice", "speech", "lead_vocals", "main vocals"}
        installed = []
        for f in sorted(os.listdir(vr_dir)):
            if f.startswith('.') or not f.endswith('.pth'):
                continue
            meta = vr_map.get(f, {})
            primary = meta.get("primary_stem", "")
            secondary = meta.get("secondary_stem", "")
            stems = [s for s in [primary, secondary] if s]
            vocals_stem = next(
                (s for s in stems if s and s.lower() in vocal_aliases),
                None,
            )
            instrumental_stem = next(
                (s for s in stems if s and s != vocals_stem),
                None,
            )
            entry = {
                "name": f,
                "model_path": os.path.join(vr_dir, f),
                "primary_stem": primary,
                "secondary_stem": secondary,
                "stems": stems,
                "has_vocals": vocals_stem is not None,
                "vocals_stem": vocals_stem,
                "instrumental_stem": instrumental_stem,
            }
            installed.append(entry)
        return installed

    if mt == "vr":
        return {"vr": _scan_vr()}

    if mt in msst_categories:
        return {mt: _scan_msst(mt)}

    # fallback: all MSST categories
    return {cat: _scan_msst(cat) for cat in msst_categories}


class MsstInferenceConfigRequest(BaseModel):
    model_type: str
    model_name: str
    batch_size: int
    num_overlap: int
    chunk_size: int
    normalize: bool = False


def _find_msst_model_entry(model_type: str, model_name: str) -> tuple[str, dict]:
    msst_map = _merge_unofficial_msst(_load_json(MSST_MODEL_MAP_PATH))
    categories = [model_type] if model_type in ["vocal_models", "multi_stem_models", "single_stem_models"] else list(msst_map.keys())
    for cat in categories:
        for entry in msst_map.get(cat, []):
            if entry.get("name") == model_name:
                return cat, entry
    raise HTTPException(status_code=404, detail=f"未找到 MSST 模型配置映射：{model_name}")


def _resolve_msst_config_path(model_type: str, model_name: str) -> str:
    _, entry = _find_msst_model_entry(model_type, model_name)
    config_path = entry.get("config_path") or ""
    if not config_path:
        raise HTTPException(status_code=404, detail=f"模型缺少配置文件路径：{model_name}")
    path = config_path if os.path.isabs(config_path) else os.path.join(MSST_ROOT, config_path)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"模型配置文件不存在：{path}")
    return path


def _backup_config_path(config_path: str) -> str:
    rel = os.path.relpath(config_path, MSST_ROOT)
    if rel.startswith("configs_unofficial") or rel.startswith("config_unofficial"):
        return ""
    return os.path.join(MSST_ROOT, rel.replace("configs", "configs_backup", 1))


def _load_yaml_config(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        try:
            data = yaml.safe_load(f) or {}
        except yaml.constructor.ConstructorError:
            f.seek(0)
            # Some upstream MSST configs contain tags such as !!python/tuple.
            # They are local project configs, so FullLoader is used only as a
            # compatibility fallback while writes still use safe_dump.
            data = yaml.load(f, Loader=yaml.FullLoader) or {}
    return data if isinstance(data, dict) else {}


def _save_yaml_config(path: str, data: dict):
    import yaml
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def _read_msst_inference_config(path: str) -> dict:
    data = _load_yaml_config(path)
    inference = data.get("inference") or {}
    audio = data.get("audio") or {}
    training = data.get("training") or {}
    return {
        "batchSize": int(inference.get("batch_size") or 1),
        "numOverlap": int(inference.get("num_overlap") or 4),
        "chunkSize": int(audio.get("chunk_size") or 352800),
        "normalize": bool(inference.get("normalize", False)),
        "stems": list(training.get("instruments") or []),
        "configPath": path,
    }


# ─── Info ─────────────────────────────────────────────────────────────────────

@router.get("/info")
async def model_info(model_type: str, model_name: str):
    models_info = _load_json(MODELS_INFO_PATH)
    entry = models_info.get(model_name, {})

    info_lines = [
        f"模型名字: {model_name}",
        f"模型类型: {model_type}",
    ]

    if model_type == "vr":
        vr_map = _merge_unofficial_vr(_load_json(VR_MODEL_MAP_PATH))
        vr = vr_map.get(model_name, {})
        info_lines += [
            f"主要提取音轨: {vr.get('primary_stem', 'Unknown')}",
            f"次要提取音轨: {vr.get('secondary_stem', 'Unknown')}",
            f"下载链接: {_get_download_link(vr.get('download_link', ''))}",
        ]
        cfg = get_config()
        vr_dir = cfg.get("settings", {}).get("uvr_model_dir", os.path.join(MODEL_FOLDER, "VR_Models"))
        model_path = os.path.join(MSST_ROOT, vr_dir, model_name)
    else:
        msst_map = _merge_unofficial_msst(_load_json(MSST_MODEL_MAP_PATH))
        found = None
        for cat in ["vocal_models", "multi_stem_models", "single_stem_models"]:
            for m in msst_map.get(cat, []):
                if m["name"] == model_name:
                    found = (cat, m)
                    break
        if found:
            cat, m = found
            info_lines += [
                f"模型类别: {m.get('model_type', 'Unknown')}",
                f"config_path: {m.get('config_path', '')}",
                f"下载链接: {_get_download_link(m.get('link', ''))}",
            ]
            model_path = os.path.join(MODEL_FOLDER, cat, model_name)
        else:
            model_path = ""

    if entry:
        size_mb = round(entry.get("model_size", 0) / 1024 / 1024, 2)
        info_lines += [
            f"模型大小: {size_mb} MB",
            f"sha256: {entry.get('sha256', 'Unknown')}",
        ]

    if model_path and os.path.isfile(os.path.join(MSST_ROOT, model_path) if not os.path.isabs(model_path) else model_path):
        info_lines.append("状态: 已安装")
    else:
        info_lines.append("状态: 未安装")

    return {"info": "\n".join(info_lines)}


@router.get("/msst-inference-config")
async def get_msst_inference_config(model_type: str, model_name: str):
    """Read editable inference parameters from an installed MSST model config."""
    path = _resolve_msst_config_path(model_type, model_name)
    return _read_msst_inference_config(path)


@router.put("/msst-inference-config")
async def update_msst_inference_config(req: MsstInferenceConfigRequest):
    """Update editable inference parameters in an MSST model YAML config."""
    path = _resolve_msst_config_path(req.model_type, req.model_name)
    data = _load_yaml_config(path)
    data.setdefault("inference", {})
    data.setdefault("audio", {})
    data["inference"]["batch_size"] = max(1, int(req.batch_size))
    data["inference"]["num_overlap"] = max(1, int(req.num_overlap))
    data["inference"]["normalize"] = bool(req.normalize)
    data["audio"]["chunk_size"] = max(1, int(req.chunk_size))
    _save_yaml_config(path, data)
    return {
        "status": "ok",
        "message": "MSST 推理参数已保存",
        **_read_msst_inference_config(path),
    }


@router.post("/msst-inference-config/reset")
async def reset_msst_inference_config(model_type: str, model_name: str):
    """Restore an official MSST model config from configs_backup."""
    path = _resolve_msst_config_path(model_type, model_name)
    backup = _backup_config_path(path)
    if not backup:
        raise HTTPException(status_code=400, detail="非官方模型不支持重置配置")
    if not os.path.isfile(backup):
        raise HTTPException(status_code=404, detail=f"备份配置不存在：{backup}")
    shutil.copy2(backup, path)
    return {
        "status": "ok",
        "message": "MSST 推理参数已重置",
        **_read_msst_inference_config(path),
    }


# ─── Download ─────────────────────────────────────────────────────────────────

class DownloadRequest(BaseModel):
    model_type: str
    model_name: str


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


def _resolve_download_paths(model_type: str, model_name: str):
    """Resolve (raw_url, dest_dir, dest, error_msg). Returns raw huggingface URL."""
    if model_type == "vr":
        vr_map = _merge_unofficial_vr(_load_json(VR_MODEL_MAP_PATH))
        if model_name not in vr_map:
            return None, None, None, f"模型 {model_name} 不存在于 VR 模型列表"
        cfg = get_config()
        vr_dir = cfg.get("settings", {}).get("uvr_model_dir", os.path.join(MODEL_FOLDER, "VR_Models"))
        dest_dir = os.path.join(MSST_ROOT, vr_dir)
        dest = os.path.join(dest_dir, model_name)
        raw_url = vr_map[model_name].get("download_link", "")
    else:
        msst_map = _merge_unofficial_msst(_load_json(MSST_MODEL_MAP_PATH))
        found_cat = None
        found_entry = None
        for cat in ["vocal_models", "multi_stem_models", "single_stem_models"]:
            for m in msst_map.get(cat, []):
                if m["name"] == model_name:
                    found_cat = cat
                    found_entry = m
                    break
        if not found_entry:
            return None, None, None, f"模型 {model_name} 不存在于 MSST 模型列表"
        dest_dir = os.path.join(MODEL_FOLDER, found_cat)
        dest = os.path.join(dest_dir, model_name)
        raw_url = found_entry.get("link", "")
    return raw_url, dest_dir, dest, None


def _proxy_is_alive() -> bool:
    """Check whether HTTP(S)_PROXY env var points to a reachable proxy.

    Returns False if no proxy env var is set OR the proxy refuses connection.
    Cached briefly to avoid probing on every download attempt within a session.
    """
    proxy_url = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") \
        or os.environ.get("https_proxy") or os.environ.get("http_proxy")
    if not proxy_url:
        return False
    try:
        # Parse host:port from the proxy URL (e.g. http://127.0.0.1:2677).
        from urllib.parse import urlparse
        import socket
        u = urlparse(proxy_url)
        host = u.hostname
        port = u.port
        if not host or not port:
            return False
        with socket.create_connection((host, port), timeout=1.5):
            return True
    except Exception:
        return False


def _download_generator(model_type: str, model_name: str, resume: bool = False):
    """Yield SSE events with download progress. Tries multiple mirror sources.

    If resume=True, attempts to continue from existing .part file using HTTP Range.
    """
    raw_url, dest_dir, dest, err = _resolve_download_paths(model_type, model_name)
    if err:
        yield _sse({"status": "error", "message": err, "progress": 0})
        return

    if os.path.isfile(dest):
        _complete_download_task(model_type, model_name)
        yield _sse({"status": "done", "message": f"模型 {model_name} 已安装", "progress": 100})
        return

    os.makedirs(dest_dir, exist_ok=True)
    part_file = dest + ".part"

    candidates = _build_candidate_urls(raw_url)
    if not candidates:
        yield _sse({
            "status": "error",
            "message": f"模型 {model_name} 没有可用下载链接，请检查模型配置或改用手动安装",
            "progress": 0,
        })
        return
    last_error = None

    proxy_alive = _proxy_is_alive()
    _no_proxy = {"http": None, "https": None}
    proxy_modes_default = [None, _no_proxy] if proxy_alive else [_no_proxy]

    # Determine resume offset from existing .part file
    resume_offset = 0
    if resume and os.path.isfile(part_file):
        resume_offset = os.path.getsize(part_file)
        # If .part file is already complete, just finalize it
        tasks = _load_download_tasks()
        task_key = f"{model_type}::{model_name}"
        known_total = tasks.get(task_key, {}).get("total", 0)
        if known_total > 0 and resume_offset >= known_total:
            if os.path.isfile(dest):
                os.remove(dest)
            os.rename(part_file, dest)
            _complete_download_task(model_type, model_name)
            yield _sse({"status": "done", "message": f"下载完成，已保存到 {dest_dir}", "progress": 100, "total": known_total, "downloaded": known_total})
            return

    def _attempt(url: str, proxies, range_start: int = 0):
        headers = {}
        if range_start > 0:
            headers["Range"] = f"bytes={range_start}-"
        session = requests.Session()
        if proxies is None:
            pass  # use environment proxy
        else:
            # Bypass all proxies including env vars
            session.trust_env = False
        return session.get(url, stream=True, timeout=120, verify=False, headers=headers)

    for source_idx, (source_name, url) in enumerate(candidates):
        label = f"源 {source_idx + 1}/{len(candidates)} ({source_name})"

        if source_idx > 0:
            # On source switch, keep .part file and try to resume from current offset
            if os.path.isfile(part_file):
                resume_offset = os.path.getsize(part_file)
            else:
                resume_offset = 0
            yield _sse({
                "status": "retrying",
                "message": f"切换到 {label}..." + (f"（尝试从 {resume_offset / 1024 / 1024:.1f} MB 处续传）" if resume_offset > 0 else ""),
                "progress": 0,
                "source": source_name,
                "attempt": source_idx + 1,
                "total_attempts": len(candidates),
            })
        else:
            hint = "（系统代理不可用，使用直连）" if not proxy_alive and (
                os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
            ) else ""
            resume_hint = f"（从 {resume_offset / 1024 / 1024:.1f} MB 处续传）" if resume_offset > 0 else ""
            yield _sse({"status": "connecting", "message": f"正在连接 {label}...{hint}{resume_hint}", "progress": 0})

        proxy_modes = list(proxy_modes_default)
        response_opened = False

        for mode_idx, proxies in enumerate(proxy_modes):
            try:
                if mode_idx > 0:
                    yield _sse({
                        "status": "retrying",
                        "message": f"系统代理失败，{source_name} 改为直连重试...",
                        "progress": 0,
                        "source": source_name,
                        "attempt": source_idx + 1,
                        "total_attempts": len(candidates),
                    })

                with _attempt(url, proxies, resume_offset) as r:
                    # 416 = file already fully downloaded
                    if resume_offset > 0 and r.status_code == 416:
                        if os.path.isfile(dest):
                            os.remove(dest)
                        os.rename(part_file, dest)
                        _complete_download_task(model_type, model_name)
                        yield _sse({"status": "done", "message": f"下载完成，已保存到 {dest_dir}", "progress": 100, "total": resume_offset, "downloaded": resume_offset})
                        return

                    # Check if server supports Range (206) or not (200)
                    if resume_offset > 0 and r.status_code == 200:
                        # Server doesn't support Range, restart from beginning
                        resume_offset = 0
                        if os.path.isfile(part_file):
                            os.remove(part_file)
                        yield _sse({
                            "status": "downloading",
                            "message": "服务器不支持断点续传，从头开始下载...",
                            "progress": 0,
                            "source": source_name,
                        })
                    elif resume_offset > 0 and r.status_code != 206:
                        r.raise_for_status()

                    if r.status_code not in (200, 206):
                        r.raise_for_status()

                    response_opened = True
                    # For 206, content-length is remaining bytes; for 200, it's total
                    content_length = int(r.headers.get("content-length", 0))
                    if r.status_code == 206:
                        total = resume_offset + content_length
                    else:
                        total = content_length
                    total_mb = total / 1024 / 1024 if total else 0

                    # Register the task for persistence
                    _register_download_task(model_type, model_name, dest, total, url)

                    yield _sse({
                        "status": "downloading",
                        "message": f"从 {source_name} 下载中... {resume_offset / 1024 / 1024:.1f}/{total_mb:.1f} MB ({resume_offset * 100 // total if total else 0}%)",
                        "progress": resume_offset * 100 // total if total else 0,
                        "total": total,
                        "downloaded": resume_offset,
                        "source": source_name,
                    })

                    written = resume_offset
                    last_time = time.time()
                    last_written = written
                    last_pct = 0
                    last_persist = time.time()
                    open_mode = "ab" if resume_offset > 0 else "wb"
                    with open(part_file, open_mode) as f:
                        for chunk in r.iter_content(1024 * 64):
                            f.write(chunk)
                            written += len(chunk)
                            pct = written * 100 // total if total else 0
                            now = time.time()
                            if now - last_time >= 0.5 or pct - last_pct >= 5:
                                written_mb = written / 1024 / 1024
                                elapsed = now - last_time
                                speed = (written - last_written) / elapsed / 1024 / 1024 if elapsed > 0 else 0
                                yield _sse({
                                    "status": "downloading",
                                    "message": f"从 {source_name} 下载中... {written_mb:.1f}/{total_mb:.1f} MB ({pct}%)",
                                    "progress": pct,
                                    "total": total,
                                    "downloaded": written,
                                    "speed": f"{speed:.1f} MB/s",
                                    "source": source_name,
                                })
                                last_time = now
                                last_written = written
                                last_pct = pct
                            # Persist progress every 5 seconds
                            if now - last_persist >= 5:
                                _update_download_progress(model_type, model_name, written)
                                last_persist = now

                    # Download complete — rename .part to final dest
                    if os.path.isfile(dest):
                        os.remove(dest)
                    os.rename(part_file, dest)

                    # sha256 check
                    models_info = _load_json(MODELS_INFO_PATH)
                    target_sha = models_info.get(model_name, {}).get("sha256", "Unknown")
                    sha_msg = ""
                    if target_sha != "Unknown":
                        yield _sse({"status": "verifying", "message": "校验 sha256...", "progress": 99})
                        actual = _sha256(dest)
                        if actual != target_sha:
                            os.remove(dest)
                            _remove_download_task(model_type, model_name)
                            yield _sse({"status": "error", "message": "sha256 校验失败，请重新下载", "progress": 0})
                            return
                        sha_msg = "，sha256 校验通过"

                    _complete_download_task(model_type, model_name)
                    yield _sse({
                        "status": "done",
                        "message": f"下载完成{sha_msg}（来源: {source_name}），已保存到 {dest_dir}",
                        "progress": 100,
                        "total": total,
                        "downloaded": written,
                        "source": source_name,
                    })
                    yield "\n"
                    return  # success

            except (requests.exceptions.ProxyError,
                    requests.exceptions.ConnectionError) as e:
                if mode_idx == 0 and len(proxy_modes) > 1 and not response_opened:
                    last_error = e
                    continue
                last_error = e
                break
            except Exception as e:
                last_error = e
                break

        remaining = len(candidates) - source_idx - 1
        if remaining > 0:
            resume_hint = ""
            if os.path.isfile(part_file):
                partial_mb = os.path.getsize(part_file) / 1024 / 1024
                resume_hint = f"，已保留 {partial_mb:.1f} MB 断点数据"
            yield _sse({
                "status": "retrying",
                "message": f"{source_name} 失败 ({last_error}){resume_hint}，正在切换到下一个源...",
                "progress": 0,
                "source": source_name,
                "attempt": source_idx + 1,
                "total_attempts": len(candidates),
            })
            continue
        break

    # all sources exhausted — persist current state for future resume
    if os.path.isfile(part_file):
        downloaded = os.path.getsize(part_file)
        _register_download_task(model_type, model_name, dest, 0, raw_url)
        _update_download_progress(model_type, model_name, downloaded)

    yield _sse({
        "status": "error",
        "message": f"所有 {len(candidates)} 个下载源均失败: {last_error or '未能建立下载连接'}",
        "progress": 0,
    })


@router.post("/download")
async def download_model(req: DownloadRequest):
    """Stream download progress via SSE."""
    return StreamingResponse(
        _download_generator(req.model_type, req.model_name, resume=False),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/download/resume")
async def resume_download(req: DownloadRequest):
    """Resume an incomplete download from where it left off."""
    return StreamingResponse(
        _download_generator(req.model_type, req.model_name, resume=True),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/download/tasks")
async def get_download_tasks():
    """Return all incomplete download tasks for the resume dialog."""
    tasks = _load_download_tasks()
    result = []
    for _tid, task in tasks.items():
        part_file = task["dest"] + ".part"
        actual_downloaded = os.path.getsize(part_file) if os.path.isfile(part_file) else 0
        result.append({
            "model_type": task["model_type"],
            "model_name": task["model_name"],
            "total": task.get("total", 0),
            "downloaded": actual_downloaded,
            "updated_at": task.get("updated_at", 0),
        })
    return {"tasks": result}


@router.post("/download/tasks/delete")
async def delete_download_task(req: DownloadRequest):
    """Delete an incomplete download task and its partial file."""
    _remove_download_task(req.model_type, req.model_name)
    return {"status": "ok", "message": f"已删除 {req.model_name} 的下载任务"}


@router.post("/download/manual")
async def manual_download(req: DownloadRequest):
    """Open the model download link in the system browser."""
    mt = req.model_type.lower()
    if mt == "vr":
        vr_map = _merge_unofficial_vr(_load_json(VR_MODEL_MAP_PATH))
        entry = vr_map.get(req.model_name, {})
        url = _get_download_link(entry.get("download_link", ""))
    else:
        msst_map = _merge_unofficial_msst(_load_json(MSST_MODEL_MAP_PATH))
        url = ""
        for cat in ["vocal_models", "multi_stem_models", "single_stem_models"]:
            for m in msst_map.get(cat, []):
                if m["name"] == req.model_name:
                    url = _get_download_link(m.get("link", ""))
                    break
    if not url:
        return JSONResponse(status_code=404, content={"detail": f"找不到模型 {req.model_name} 的下载链接"})
    webbrowser.open(url)
    return {"status": "ok", "url": url, "message": f"已打开 {req.model_name} 的下载链接"}


# ─── Params ───────────────────────────────────────────────────────────────────

@router.get("/params")
async def get_model_params():
    """Return available VR model params (json filenames without extension)."""
    params = []
    if os.path.isdir(VR_MODELPARAMS_FOLDER):
        params = [f[:-5] for f in os.listdir(VR_MODELPARAMS_FOLDER) if f.endswith(".json")]
    return {"params": sorted(params)}


# ─── Install unofficial models ───────────────────────────────────────────────

@router.post("/install/msst")
async def install_unofficial_msst(
    model: UploadFile = File(...),
    config: UploadFile = File(...),
    model_class: str = Form(...),
    model_type: str = Form(...),
    link: str = Form(""),
):
    """Install an unofficial MSST model and register it in config_unofficial."""
    if model_class not in ["vocal_models", "multi_stem_models", "single_stem_models"]:
        return JSONResponse(status_code=400, content={"detail": "请选择正确的 MSST 模型分类"})
    if not model_type.strip():
        return JSONResponse(status_code=400, content={"detail": "请填写模型类别，例如 bs_roformer"})
    try:
        model_dir = os.path.join(MODEL_FOLDER, model_class)
        cfg_dir = os.path.join(UNOFFICIAL_DIR, "msst_config")
        model_path = _copy_upload(model, model_dir, (".ckpt", ".chpt", ".th"))
        cfg_path = _copy_upload(config, cfg_dir, (".yaml", ".yml"))
        model_name = os.path.basename(model_path)

        model_map = _load_json(UNOFFICIAL_MSST_MAP_PATH) or {
            "multi_stem_models": [],
            "single_stem_models": [],
            "vocal_models": [],
        }
        rows = [m for m in model_map.get(model_class, []) if m.get("name") != model_name]
        rows.append({
            "name": model_name,
            "config_path": os.path.relpath(cfg_path, MSST_ROOT).replace("\\", "/"),
            "model_type": model_type.strip(),
            "link": link.strip(),
        })
        model_map[model_class] = rows
        _save_json(UNOFFICIAL_MSST_MAP_PATH, model_map)
        return {"status": "ok", "message": f"非官方 MSST 模型 {model_name} 安装成功", "model": model_name}
    except ValueError as e:
        return JSONResponse(status_code=400, content={"detail": str(e)})
    except Exception as e:
        log.exception("failed to install unofficial MSST model")
        return JSONResponse(status_code=500, content={"detail": f"安装失败: {e}"})


@router.post("/install/vr")
async def install_unofficial_vr(
    model: UploadFile = File(...),
    primary_stem: str = Form(...),
    secondary_stem: str = Form(...),
    model_param: str = Form(...),
    link: str = Form(""),
    is_karaoke_model: bool = Form(False),
    is_bv_model: bool = Form(False),
    is_vr51_model: bool = Form(False),
    balance_value: float = Form(0.0),
    out_channels: int = Form(32),
    out_channels_lstm: int = Form(128),
    param_file: Optional[UploadFile] = File(None),
):
    """Install an unofficial UVR/VR model and register its stems/params."""
    primary = primary_stem.strip()
    secondary = secondary_stem.strip()
    if not primary or not secondary or primary == secondary:
        return JSONResponse(status_code=400, content={"detail": "请填写正确且不重复的主要/次要音轨名称"})
    if not model_param.strip():
        return JSONResponse(status_code=400, content={"detail": "请选择模型参数"})
    try:
        cfg = get_config()
        vr_dir = cfg.get("settings", {}).get("uvr_model_dir", os.path.join(MODEL_FOLDER, "VR_Models"))
        model_path = _copy_upload(model, os.path.join(MSST_ROOT, vr_dir), (".pth",))
        model_name = os.path.basename(model_path)

        param_name = model_param.strip()
        if param_file and (param_file.filename or ""):
            param_path = _copy_upload(param_file, os.path.join(UNOFFICIAL_DIR, "vr_modelparams"), (".json",))
            param_name = os.path.splitext(os.path.basename(param_path))[0]

        model_map = _load_json(UNOFFICIAL_VR_MAP_PATH)
        model_map[model_name] = {
            "primary_stem": primary,
            "secondary_stem": secondary,
            "download_link": link.strip(),
            "vr_model_param": param_name,
        }
        if is_karaoke_model:
            model_map[model_name]["is_karaoke"] = True
        if is_bv_model:
            model_map[model_name]["is_bv_model"] = True
            model_map[model_name]["is_bv_model_rebalanced"] = balance_value
        if is_vr51_model:
            model_map[model_name]["nout"] = out_channels
            model_map[model_name]["nout_lstm"] = out_channels_lstm
        _save_json(UNOFFICIAL_VR_MAP_PATH, model_map)
        return {"status": "ok", "message": f"非官方 VR 模型 {model_name} 安装成功", "model": model_name}
    except ValueError as e:
        return JSONResponse(status_code=400, content={"detail": str(e)})
    except Exception as e:
        log.exception("failed to install unofficial VR model")
        return JSONResponse(status_code=500, content={"detail": f"安装失败: {e}"})


# ─── Rename ───────────────────────────────────────────────────────────────────

class RenameRequest(BaseModel):
    model_type: str
    old_name: str
    new_name: str


@router.post("/rename")
async def rename_model(req: RenameRequest):
    mt = req.model_type.lower()
    if mt == "vr":
        cfg = get_config()
        vr_dir = cfg.get("settings", {}).get("uvr_model_dir", os.path.join(MODEL_FOLDER, "VR_Models"))
        src = os.path.join(MSST_ROOT, vr_dir, req.old_name)
        dst = os.path.join(MSST_ROOT, vr_dir, req.new_name)
    else:
        src = os.path.join(MODEL_FOLDER, req.model_type, req.old_name)
        dst = os.path.join(MODEL_FOLDER, req.model_type, req.new_name)
    if not os.path.isfile(src):
        return JSONResponse(status_code=404, content={"detail": f"文件不存在: {req.old_name}"})
    if os.path.abspath(src) == os.path.abspath(dst):
        return {"status": "ok", "message": "新旧文件名相同，无需重命名"}
    if os.path.exists(dst):
        return JSONResponse(status_code=409, content={"detail": f"目标文件已存在: {req.new_name}"})
    try:
        os.rename(src, dst)
    except OSError as e:
        return JSONResponse(status_code=500, content={"detail": f"重命名失败: {e}"})
    return {"status": "ok", "message": f"已将 {req.old_name} 重命名为 {req.new_name}"}


# ─── Open folder ──────────────────────────────────────────────────────────────

@router.post("/open_dir")
async def open_model_dir(model_type: Optional[str] = None):
    mt = (model_type or "").lower()
    if mt == "vr":
        cfg = get_config()
        vr_dir = cfg.get("settings", {}).get("uvr_model_dir", os.path.join(MODEL_FOLDER, "VR_Models"))
        path = os.path.join(MSST_ROOT, vr_dir)
    elif mt in ("vocal_models", "multi_stem_models", "single_stem_models"):
        path = os.path.join(MODEL_FOLDER, mt)
    else:
        path = MODEL_FOLDER
    os.makedirs(path, exist_ok=True)
    norm = os.path.normpath(path)
    try:
        if hasattr(os, "startfile"):
            os.startfile(norm)
        else:
            import subprocess
            import sys as _sys
            cmd = ["open", norm] if _sys.platform == "darwin" else ["xdg-open", norm]
            subprocess.Popen(cmd)
    except Exception as e:
        return JSONResponse(status_code=500, content={"detail": f"打开目录失败: {e}"})
    return {"status": "ok", "path": path}
