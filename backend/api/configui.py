"""ConfigUI Preset API — 节点图（v2 schema）专用路由。

与老预设 `/api/presets/*` 完全解耦：

  - 独立存储目录：MSST_ROOT/configui_presets/
  - 端点：
      GET  /list                         列已有 configui 预设
      GET  /detail?name=...              读取节点图原文（含 normalize 修整）
      POST /save                         保存节点图
      POST /delete                       删除节点图（备份到 configui_presets_backup/）
      POST /import-from-preset           从老预设(presets/<name>.json) 自动迁移生成 configui 副本
                                         （老预设原文不动，新副本写入 configui_presets/）

为什么要独立：
  - 老预设是 v1 线性 flow，由 preset.py + cover_pipeline 的 v1 分支处理；
  - configui 是 v2 节点图，由本路由 + cover_pipeline 的 configui 分支处理；
  - 两边的存储、读取、保存、迁移逻辑各走各的，不互相覆盖。
"""

import os
import json
import shutil
from typing import Optional

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import MSST_ROOT
from services.preset_schema import (
    PRESET_VERSION_V2,
    is_v2,
    normalize_v2,
    migrate_v1_to_v2,
    auto_connect_v2,
)

router = APIRouter()

CONFIGUI_DIR = os.path.join(MSST_ROOT, "configui_presets")
CONFIGUI_BACKUP_DIR = os.path.join(MSST_ROOT, "configui_presets_backup")
LEGACY_PRESETS_DIR = os.path.join(MSST_ROOT, "presets")


def _ensure_dirs():
    os.makedirs(CONFIGUI_DIR, exist_ok=True)
    os.makedirs(CONFIGUI_BACKUP_DIR, exist_ok=True)


def _list_dir_json(path: str) -> list[str]:
    if not os.path.isdir(path):
        return []
    return sorted(f for f in os.listdir(path) if f.endswith(".json"))


def _normalized_name(name: str) -> str:
    base = os.path.basename(name or "").strip()
    if not base:
        return ""
    if not base.lower().endswith(".json"):
        base += ".json"
    return base


def _stems_lookup(model_type: str, model_name: str) -> list[str]:
    """按 (model_type, model_name) 查 stems_info.json 拿到模型实际输出 stems。
    用于自动迁移时给节点补 outputs 列表 + 自动连线。"""
    stems_info_path = os.path.join(MSST_ROOT, "data", "stems_info.json")
    try:
        with open(stems_info_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    # MSST: stems_info[cat][model_name].stems
    for cat in ("vocal_models", "multi_stem_models", "single_stem_models"):
        if model_type == cat:
            return list((data.get(cat, {}).get(model_name, {}) or {}).get("stems") or [])
    # VR: stems_info["vr"][model_name].stems
    if model_type == "vr":
        return list((data.get("vr", {}).get(model_name, {}) or {}).get("stems") or [])
    # 找不到 → 在所有分类里再查一遍（兼容旧 model_type 命名）
    for cat in ("vocal_models", "multi_stem_models", "single_stem_models", "vr"):
        st = (data.get(cat, {}).get(model_name, {}) or {}).get("stems")
        if st:
            return list(st)
    return []


# ──────────────────────────── Schemas ────────────────────────────

class SaveConfigUiReq(BaseModel):
    name: str
    overwrite: bool = True
    nodes: list[dict]
    edges: list[dict]


class DeleteReq(BaseModel):
    name: str


class ImportFromPresetReq(BaseModel):
    """从老预设导入：source_name 是 presets/ 下的文件名；target_name 缺省时自动起名。"""
    source_name: str
    target_name: Optional[str] = None
    overwrite: bool = False


# ──────────────────────────── Endpoints ────────────────────────────

@router.get("/list")
async def list_configui():
    _ensure_dirs()
    return {"configs": _list_dir_json(CONFIGUI_DIR)}


@router.get("/detail")
async def get_detail(name: str):
    """读 configui 预设原文。读取时跑一次 normalize_v2（补 position / 校验 edges /
    统一 model_type），保证前端拿到的画布数据可以直接渲染。"""
    fname = _normalized_name(name)
    path = os.path.join(CONFIGUI_DIR, fname)
    if not os.path.isfile(path):
        return JSONResponse(status_code=404, content={"detail": f"ConfigUI 预设 {fname} 不存在"})
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        return JSONResponse(status_code=500, content={"detail": f"ConfigUI 预设 {fname} 解析失败: {e}"})
    if not is_v2(data):
        return JSONResponse(status_code=400, content={
            "detail": f"{fname} 不是 v2 节点图（请走 /api/presets 接口）",
        })
    data = normalize_v2(data)
    return {
        "name": fname,
        "data": data,
        "schema": "v2",
        "version": data.get("version", PRESET_VERSION_V2),
    }


@router.post("/save")
async def save_configui(req: SaveConfigUiReq):
    _ensure_dirs()
    fname = _normalized_name(req.name)
    if not fname:
        return JSONResponse(status_code=400, content={"detail": "请填写 ConfigUI 名称"})
    target = os.path.join(CONFIGUI_DIR, fname)
    if os.path.exists(target) and not req.overwrite:
        return JSONResponse(status_code=409, content={"detail": f"ConfigUI {fname} 已存在"})

    payload = {
        "version": PRESET_VERSION_V2,
        "name": os.path.splitext(fname)[0],
        "nodes": req.nodes or [],
        "edges": req.edges or [],
    }
    payload = normalize_v2(payload)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return {"status": "ok", "message": f"ConfigUI {fname} 保存成功", "name": fname}


@router.post("/delete")
async def delete_configui(req: DeleteReq):
    _ensure_dirs()
    fname = _normalized_name(req.name)
    src = os.path.join(CONFIGUI_DIR, fname)
    if not os.path.isfile(src):
        return JSONResponse(status_code=404, content={"detail": f"ConfigUI {fname} 不存在"})

    backup_name = f"backup_{fname}"
    backup_target = os.path.join(CONFIGUI_BACKUP_DIR, backup_name)
    if os.path.exists(backup_target):
        base, ext = os.path.splitext(backup_name)
        i = 1
        while os.path.exists(os.path.join(CONFIGUI_BACKUP_DIR, f"{base}_{i}{ext}")):
            i += 1
        backup_name = f"{base}_{i}{ext}"
        backup_target = os.path.join(CONFIGUI_BACKUP_DIR, backup_name)
    shutil.copy2(src, backup_target)
    os.remove(src)
    return {"status": "ok", "message": f"ConfigUI {fname} 已删除", "backup": backup_name}


@router.post("/import-from-preset")
async def import_from_preset(req: ImportFromPresetReq):
    """复制一份老预设到 configui 目录，并自动建图。

    步骤：
      1. 读取 presets/<source_name>.json（老预设原文不动）
      2. v1 → v2 节点骨架
      3. 调 stems_info 给每个节点补全 outputs（标 keep + 默认 terminal_label）
      4. 按链路顺序自动补连线（上一节点 main_vocals stem → 下一节点）
      5. 自动布局 position（按层级横排）
      6. 写入 configui_presets/<target_name>.json
    """
    _ensure_dirs()
    src_fname = _normalized_name(req.source_name)
    src_path = os.path.join(LEGACY_PRESETS_DIR, src_fname)
    if not os.path.isfile(src_path):
        return JSONResponse(status_code=404, content={"detail": f"老预设 {src_fname} 不存在"})

    try:
        with open(src_path, "r", encoding="utf-8") as f:
            v1 = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        return JSONResponse(status_code=500, content={"detail": f"老预设 {src_fname} 解析失败: {e}"})
    if not isinstance(v1, dict) or not isinstance(v1.get("flow"), list):
        return JSONResponse(status_code=400, content={"detail": "源文件不是 v1 老预设"})

    # 1) v1 → v2 骨架
    v2 = migrate_v1_to_v2(v1)

    # 2) 给每个节点补全 outputs：以 stems_info 为准全量列出 stems
    for n in v2.get("nodes", []):
        existing = {o.get("stem"): o for o in (n.get("outputs") or []) if isinstance(o, dict)}
        stems = _stems_lookup(n.get("model_type", ""), n.get("model_name", ""))
        # 老预设里 output_to_storage 标 keep=True 的项已经在 existing 里，
        # 把 stems_info 里其它 stem 也补上（默认 keep=False，让用户在编辑器里自己决定）。
        merged: list[dict] = []
        seen: set[str] = set()
        for s in stems:
            if s in existing:
                merged.append(existing[s])
            else:
                merged.append({"stem": s, "keep": False, "terminal_label": None, "zh_label": None})
            seen.add(s)
        # stems_info 没覆盖到但老预设里有的项，也保留下来
        for s, o in existing.items():
            if s not in seen:
                merged.append(o)
        n["outputs"] = merged

    # 3) 自动连线（按 v1 顺序补 prev → next；优先选 main_vocals 语义的 stem）
    v2 = auto_connect_v2(v2, _stems_lookup)

    # 4) 自动布局 + 规范化
    v2 = normalize_v2(v2)

    # 5) 写盘
    target_basename = req.target_name or os.path.splitext(src_fname)[0]
    target_fname = _normalized_name(target_basename)
    target_path = os.path.join(CONFIGUI_DIR, target_fname)
    if os.path.exists(target_path) and not req.overwrite:
        # 自动加序号避免覆盖
        base, ext = os.path.splitext(target_fname)
        i = 1
        while os.path.exists(os.path.join(CONFIGUI_DIR, f"{base}_{i}{ext}")):
            i += 1
        target_fname = f"{base}_{i}{ext}"
        target_path = os.path.join(CONFIGUI_DIR, target_fname)

    v2["name"] = os.path.splitext(target_fname)[0]
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(v2, f, ensure_ascii=False, indent=2)

    return {
        "status": "ok",
        "message": f"已从老预设 {src_fname} 迁移生成 ConfigUI {target_fname}",
        "name": target_fname,
        "source": src_fname,
    }
