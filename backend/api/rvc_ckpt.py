"""
RVC Checkpoint Management API Router.
Provides endpoints for model merge, info view/modify, extract, and ONNX export.
"""

import os
from fastapi import APIRouter
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from rvc_config import RVC_ROOT, init_rvc_env, _rvc_cwd_lock

router = APIRouter()


def _is_error_message(value: object) -> bool:
    text = str(value or "")
    markers = ("Traceback", "Error:", "Exception", "No such file", "FileNotFoundError")
    return any(marker in text for marker in markers)


def _ensure_file(path: str, label: str) -> JSONResponse | None:
    if not path:
        return JSONResponse(status_code=400, content={"detail": f"请填写{label}"})
    if not os.path.isfile(path):
        return JSONResponse(status_code=404, content={"detail": f"{label}不存在：{path}"})
    return None


def _weights_path(name: str) -> str:
    return os.path.join(RVC_ROOT, "assets", "weights", name)


def _pth_weights_path(name: str) -> str:
    safe_name = name if name.endswith(".pth") else f"{name}.pth"
    return _weights_path(safe_name)


class CkptInfoRequest(BaseModel):
    path: str


class CkptChangeInfoRequest(BaseModel):
    path: str
    info: str
    name: str = ""


class CkptMergeRequest(BaseModel):
    path_a: str
    path_b: str
    alpha: float = 0.5
    sr: str = "40k"
    if_f0: bool = True
    info: str = ""
    name: str = ""
    version: str = "v2"


class CkptExtractSmallRequest(BaseModel):
    path: str
    name: str
    sr: str = "40k"
    if_f0: bool = True
    info: str = ""
    version: str = "v2"


class CkptExportOnnxRequest(BaseModel):
    model_path: str
    export_path: str


async def _run_in_rvc(fn):
    """Acquire the RVC cwd lock, chdir to RVC_ROOT, run fn(), restore cwd."""
    init_rvc_env()
    async with _rvc_cwd_lock:
        original_cwd = os.getcwd()
        os.chdir(RVC_ROOT)
        try:
            return fn()
        finally:
            os.chdir(original_cwd)


@router.post("/info")
async def show_ckpt_info(req: CkptInfoRequest):
    file_error = _ensure_file(req.path, "模型文件")
    if file_error:
        return file_error
    try:
        def _do():
            from infer.lib.train.process_ckpt import show_info
            return show_info(req.path)
        result = await _run_in_rvc(_do)
        if _is_error_message(result):
            return JSONResponse(status_code=400, content={"detail": str(result)})
        return {"status": "ok", "info": result}
    except Exception as e:
        return JSONResponse(status_code=500, content={"detail": str(e)})


@router.post("/change-info")
async def change_ckpt_info(req: CkptChangeInfoRequest):
    file_error = _ensure_file(req.path, "模型文件")
    if file_error:
        return file_error
    try:
        output_name = req.name or os.path.basename(req.path)
        def _do():
            from infer.lib.train.process_ckpt import change_info
            return change_info(req.path, req.info, req.name)
        result = await _run_in_rvc(_do)
        if _is_error_message(result):
            return JSONResponse(status_code=400, content={"detail": str(result)})
        return {"status": "ok", "message": result, "output_path": _weights_path(output_name)}
    except Exception as e:
        return JSONResponse(status_code=500, content={"detail": str(e)})


@router.post("/merge")
async def merge_models(req: CkptMergeRequest):
    file_error = _ensure_file(req.path_a, "模型 A 文件") or _ensure_file(req.path_b, "模型 B 文件")
    if file_error:
        return file_error
    if not req.name.strip():
        return JSONResponse(status_code=400, content={"detail": "请填写合并后的模型名称"})
    try:
        def _do():
            from infer.lib.train.process_ckpt import merge
            from i18n.i18n import I18nAuto
            i18n = I18nAuto()
            if_f0_str = i18n("是") if req.if_f0 else i18n("否")
            return merge(req.path_a, req.path_b, req.alpha, req.sr, if_f0_str, req.info, req.name, req.version)
        result = await _run_in_rvc(_do)
        if _is_error_message(result):
            return JSONResponse(status_code=400, content={"detail": str(result)})
        return {"status": "ok", "message": result, "output_path": _pth_weights_path(req.name)}
    except Exception as e:
        return JSONResponse(status_code=500, content={"detail": str(e)})


@router.post("/extract-small")
async def extract_small_model(req: CkptExtractSmallRequest):
    file_error = _ensure_file(req.path, "模型文件")
    if file_error:
        return file_error
    if not req.name.strip():
        return JSONResponse(status_code=400, content={"detail": "请填写导出的小模型名称"})
    try:
        def _do():
            from infer.lib.train.process_ckpt import extract_small_model as extract
            if_f0_str = "1" if req.if_f0 else "0"
            return extract(req.path, req.name, req.sr, if_f0_str, req.info, req.version)
        result = await _run_in_rvc(_do)
        if _is_error_message(result):
            return JSONResponse(status_code=400, content={"detail": str(result)})
        return {"status": "ok", "message": result, "output_path": _pth_weights_path(req.name)}
    except Exception as e:
        return JSONResponse(status_code=500, content={"detail": str(e)})


@router.post("/export-onnx")
async def export_onnx(req: CkptExportOnnxRequest):
    file_error = _ensure_file(req.model_path, "模型文件")
    if file_error:
        return file_error
    if not req.export_path.strip():
        return JSONResponse(status_code=400, content={"detail": "请填写 ONNX 导出路径"})
    try:
        def _do():
            from infer.modules.onnx.export import export_onnx as eo
            eo(req.model_path, req.export_path)
            return None
        await _run_in_rvc(_do)
        return {"status": "ok", "message": f"ONNX 已导出：{req.export_path}", "output_path": req.export_path}
    except Exception as e:
        return JSONResponse(status_code=500, content={"detail": str(e)})
