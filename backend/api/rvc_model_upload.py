from __future__ import annotations

import os
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import JSONResponse

from rvc_config import RVC_INDEX_ROOT, RVC_WEIGHT_ROOT

router = APIRouter()

_SAFE_NAME_RE = re.compile(r"[^\w.\-\u4e00-\u9fff ]+")
_ALLOWED_EXTENSIONS = {".pth", ".index", ".zip"}


def _safe_filename(filename: str) -> str:
    name = os.path.basename(filename or "").strip()
    name = _SAFE_NAME_RE.sub("_", name)
    name = name.strip(". ")
    return name or "uploaded_model"


def _unique_path(directory: str, filename: str) -> str:
    os.makedirs(directory, exist_ok=True)
    stem, ext = os.path.splitext(filename)
    candidate = os.path.join(directory, filename)
    index = 2
    while os.path.exists(candidate):
        candidate = os.path.join(directory, f"{stem}_{index}{ext}")
        index += 1
    return candidate


def _save_model_file(source: str, original_name: str, models_added: list[str], indices_added: list[str]) -> None:
    filename = _safe_filename(original_name)
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pth":
        target = _unique_path(RVC_WEIGHT_ROOT, filename)
        shutil.copy2(source, target)
        models_added.append(os.path.basename(target))
        return
    if ext == ".index":
        target = _unique_path(RVC_INDEX_ROOT, filename)
        shutil.copy2(source, target)
        indices_added.append(os.path.basename(target))
        return
    raise ValueError(f"不支持的模型文件类型: {original_name}")


def _iter_zip_members(root: str) -> Iterable[Path]:
    base = Path(root).resolve()
    for path in base.rglob("*"):
        if not path.is_file():
            continue
        if base not in path.resolve().parents:
            continue
        if path.suffix.lower() in {".pth", ".index"}:
            yield path


def _extract_zip_safely(zip_path: str, extract_dir: str) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            member_name = info.filename.replace("\\", "/")
            if not member_name or member_name.endswith("/"):
                continue
            target = Path(extract_dir, member_name).resolve()
            base = Path(extract_dir).resolve()
            if base != target and base not in target.parents:
                raise ValueError(f"压缩包包含非法路径: {info.filename}")
        zf.extractall(extract_dir)


@router.post("/upload-model")
async def upload_rvc_singer_models(files: list[UploadFile] = File(...)):
    models_added: list[str] = []
    indices_added: list[str] = []

    if not files:
        return JSONResponse(status_code=400, content={"detail": "请选择要上传的 RVC 模型文件"})

    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            for file in files:
                filename = _safe_filename(file.filename or "")
                ext = os.path.splitext(filename)[1].lower()
                if ext not in _ALLOWED_EXTENSIONS:
                    return JSONResponse(
                        status_code=400,
                        content={"detail": f"不支持的文件类型: {filename}，仅支持 .pth / .index / .zip"},
                    )

                temp_path = os.path.join(tmpdir, filename)
                with open(temp_path, "wb") as f:
                    shutil.copyfileobj(file.file, f)

                if ext == ".zip":
                    extract_dir = os.path.join(tmpdir, f"extract_{Path(filename).stem}")
                    os.makedirs(extract_dir, exist_ok=True)
                    _extract_zip_safely(temp_path, extract_dir)
                    for member in _iter_zip_members(extract_dir):
                        _save_model_file(str(member), member.name, models_added, indices_added)
                else:
                    _save_model_file(temp_path, filename, models_added, indices_added)

        return {
            "ok": True,
            "models_added": models_added,
            "indices_added": indices_added,
        }
    except zipfile.BadZipFile:
        return JSONResponse(status_code=400, content={"detail": "ZIP 文件损坏或格式不正确"})
    except ValueError as e:
        return JSONResponse(status_code=400, content={"detail": str(e)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"detail": f"RVC 模型上传失败: {e}"})
