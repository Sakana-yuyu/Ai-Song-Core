"""
Preset API routes — v1 流程专用。

对齐原项目（D:/MSST WebUI/webui/preset.py + webui/ui/preset.py）的预设管理能力：

  - GET  /list                列已安装预设
  - GET  /backups             列备份预设
  - GET  /detail              拿单个预设的 flow 详情（不做任何迁移）
  - POST /save                保存（创建/覆盖）预设
  - POST /delete              删除预设；删除前自动备份到 presets_backup/
  - POST /restore             从备份恢复预设；备份文件名前缀 backup_ 会被剥掉
  - POST /import              从 zip 导入预设（多个 .json 一起进）

注意：configui（节点图）有独立的存储目录与路由（见 backend/api/configui.py），
本文件只负责 v1 线性预设，不再涉及任何 v2 迁移逻辑。
"""

import os
import json
import shutil
import zipfile
import tempfile
from typing import List

from fastapi import APIRouter, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import MSST_ROOT
from services.preset_schema import SUPPORTED_PRESET_VERSIONS

router = APIRouter()

PRESETS_DIR = os.path.join(MSST_ROOT, "presets")
PRESETS_BACKUP_DIR = os.path.join(MSST_ROOT, "presets_backup")
PRESET_VERSION = "1.7"


def _ensure_dirs():
    os.makedirs(PRESETS_DIR, exist_ok=True)
    os.makedirs(PRESETS_BACKUP_DIR, exist_ok=True)


def _list_dir_json(path: str) -> List[str]:
    if not os.path.isdir(path):
        return []
    return sorted(f for f in os.listdir(path) if f.endswith(".json"))


def _normalized_name(name: str) -> str:
    """统一处理：去除路径分隔符，强制 .json 后缀。"""
    base = os.path.basename(name or "").strip()
    if not base:
        return ""
    if not base.lower().endswith(".json"):
        base += ".json"
    return base


# ──────────────────────────── Schemas ────────────────────────────

class PresetStep(BaseModel):
    model_type: str
    model_name: str
    input_to_next: str
    output_to_storage: List[str] = []


class SavePresetReq(BaseModel):
    name: str
    overwrite: bool = True
    flow: List[PresetStep]


class DeleteReq(BaseModel):
    name: str


class RestoreReq(BaseModel):
    backup_name: str


# ──────────────────────────── Endpoints ────────────────────────────

@router.get("/list")
async def list_presets():
    _ensure_dirs()
    return {"presets": _list_dir_json(PRESETS_DIR)}


@router.get("/backups")
async def list_backups():
    _ensure_dirs()
    return {"backups": _list_dir_json(PRESETS_BACKUP_DIR)}


@router.get("/detail")
async def get_preset_detail(name: str):
    """读 v1 预设原文，不做任何迁移。configui 通过自己的接口读 v2 节点图。"""
    fname = _normalized_name(name)
    path = os.path.join(PRESETS_DIR, fname)
    if not os.path.isfile(path):
        return JSONResponse(status_code=404, content={"detail": f"预设 {fname} 不存在"})
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        return JSONResponse(status_code=500, content={"detail": f"预设 {fname} 解析失败: {e}"})
    version = data.get("version") if isinstance(data, dict) else None
    is_supported = (version is None) or (str(version) in SUPPORTED_PRESET_VERSIONS)
    return {
        "name": fname,
        "data": data,
        "version": version,
        "is_supported": is_supported,
        "supported_versions": list(SUPPORTED_PRESET_VERSIONS),
    }


@router.post("/save")
async def save_preset(req: SavePresetReq):
    _ensure_dirs()
    fname = _normalized_name(req.name)
    if not fname:
        return JSONResponse(status_code=400, content={"detail": "请填写预设名称"})
    target = os.path.join(PRESETS_DIR, fname)
    if os.path.exists(target) and not req.overwrite:
        return JSONResponse(status_code=409, content={"detail": f"预设 {fname} 已存在"})

    payload = {
        "version": PRESET_VERSION,
        "name": os.path.splitext(fname)[0],
        "flow": [step.model_dump() for step in req.flow],
    }
    with open(target, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return {"status": "ok", "message": f"预设 {fname} 保存成功", "name": fname}


@router.post("/delete")
async def delete_preset(req: DeleteReq):
    """删除预设；先自动备份到 presets_backup/backup_<原名>.json。"""
    _ensure_dirs()
    fname = _normalized_name(req.name)
    src = os.path.join(PRESETS_DIR, fname)
    if not os.path.isfile(src):
        return JSONResponse(status_code=404, content={"detail": f"预设 {fname} 不存在"})

    backup_name = f"backup_{fname}"
    backup_target = os.path.join(PRESETS_BACKUP_DIR, backup_name)
    if os.path.exists(backup_target):
        base, ext = os.path.splitext(backup_name)
        i = 1
        while os.path.exists(os.path.join(PRESETS_BACKUP_DIR, f"{base}_{i}{ext}")):
            i += 1
        backup_name = f"{base}_{i}{ext}"
        backup_target = os.path.join(PRESETS_BACKUP_DIR, backup_name)
    shutil.copy2(src, backup_target)
    os.remove(src)
    return {
        "status": "ok",
        "message": f"预设 {fname} 已删除（已备份为 {backup_name}）",
        "backup": backup_name,
    }


@router.post("/restore")
async def restore_preset(req: RestoreReq):
    _ensure_dirs()
    backup_name = _normalized_name(req.backup_name)
    src = os.path.join(PRESETS_BACKUP_DIR, backup_name)
    if not os.path.isfile(src):
        return JSONResponse(status_code=404, content={"detail": f"备份 {backup_name} 不存在"})

    target_basename = backup_name
    if target_basename.startswith("backup_"):
        target_basename = target_basename[len("backup_"):]
    target = os.path.join(PRESETS_DIR, target_basename)
    shutil.copy2(src, target)
    return {"status": "ok", "message": f"已成功恢复备份 {backup_name}", "name": target_basename}


@router.post("/import")
async def import_preset(file: UploadFile = File(...)):
    """从 zip 导入；zip 中所有 .json（含 flow 字段）都会被提取到 presets 目录。"""
    if not file.filename or not file.filename.lower().endswith(".zip"):
        return JSONResponse(status_code=400, content={"detail": "请上传 .zip 文件"})

    _ensure_dirs()

    tmp_dir = tempfile.mkdtemp()
    zip_path = os.path.join(tmp_dir, file.filename)
    try:
        with open(zip_path, "wb") as f:
            content = await file.read()
            f.write(content)

        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                # 防 zip slip：拒绝带绝对路径或 .. 的条目
                safe_root = os.path.abspath(tmp_dir)
                for member in zf.infolist():
                    member_path = os.path.abspath(os.path.join(tmp_dir, member.filename))
                    if not member_path.startswith(safe_root + os.sep) and member_path != safe_root:
                        return JSONResponse(
                            status_code=400,
                            content={"detail": f"zip 包含非法路径: {member.filename}"},
                        )
                zf.extractall(tmp_dir)
        except zipfile.BadZipFile:
            return JSONResponse(status_code=400, content={"detail": "无效的 zip 文件"})

        imported: list[str] = []
        for root, _, files in os.walk(tmp_dir):
            for fname in files:
                if not fname.lower().endswith(".json") or fname == file.filename:
                    continue
                src = os.path.join(root, fname)
                try:
                    with open(src, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    if "flow" not in data or not isinstance(data["flow"], list):
                        continue
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue

                dest = os.path.join(PRESETS_DIR, fname)
                if os.path.exists(dest):
                    base, ext = os.path.splitext(fname)
                    counter = 1
                    while os.path.exists(os.path.join(PRESETS_DIR, f"{base}_{counter}{ext}")):
                        counter += 1
                    dest = os.path.join(PRESETS_DIR, f"{base}_{counter}{ext}")

                shutil.copy2(src, dest)
                imported.append(os.path.basename(dest))

        if not imported:
            return JSONResponse(status_code=400, content={"detail": "zip 文件中未找到有效的预设文件"})

        return {"status": "ok", "message": f"成功导入 {len(imported)} 个预设", "imported": imported}
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
