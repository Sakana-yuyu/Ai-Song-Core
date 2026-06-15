"""
RVC Voice Inference API Router.
Provides endpoints for single/batch voice conversion using RVC models.
"""

import os
import json
import asyncio
import importlib.util
import traceback
from fastapi import APIRouter
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional

from rvc_config import (
    RVC_ROOT, RVC_WEIGHT_ROOT,
    get_rvc_vc, list_rvc_models, list_rvc_indices, init_rvc_env,
    _rvc_cwd_lock,
)

router = APIRouter()

_inference_lock = asyncio.Lock()
_current_task_running = False
_AUDIO_OUTPUT_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac"}
_RVC_REQUIRED_MODULES = {
    "av": "PyAV 音频解码",
    "fairseq": "fairseq 声学模型依赖",
    "faiss": "faiss 特征检索",
    "pyworld": "pyworld 音高处理",
    "parselmouth": "praat-parselmouth 音高处理",
}


def _sse(data: dict) -> str:
    # Shared helper: on status=="error" events, auto-injects missing_module /
    # install_spec when the message is a ModuleNotFoundError, so the desktop
    # client can pop the one-click pip install recovery dialog.
    from services.pip_recovery import sse as _sse_with_diag
    return _sse_with_diag(data)


def _resolve_output_dir(output_dir: str) -> str:
    target = (output_dir or "opt").strip() or "opt"
    return target if os.path.isabs(target) else os.path.join(RVC_ROOT, target)


def _snapshot_audio_files(directory: str) -> dict[str, float]:
    if not os.path.isdir(directory):
        return {}
    snapshot: dict[str, float] = {}
    for root, _dirs, files in os.walk(directory):
        for name in files:
            if os.path.splitext(name)[1].lower() not in _AUDIO_OUTPUT_EXTS:
                continue
            path = os.path.join(root, name)
            try:
                snapshot[path] = os.path.getmtime(path)
            except OSError:
                pass
    return snapshot


def _new_audio_files(directory: str, before: dict[str, float]) -> list[dict]:
    after = _snapshot_audio_files(directory)
    files = []
    for path, mtime in after.items():
        if path not in before or mtime > before[path]:
            files.append({"path": path, "filename": os.path.basename(path)})
    return sorted(files, key=lambda item: item["filename"])


def _resolve_model_path(model_name: str) -> str:
    model_path = model_name
    if not os.path.isabs(model_path):
        model_path = os.path.join(RVC_WEIGHT_ROOT, model_path)
    return model_path


def _validate_model(model_name: str) -> JSONResponse | None:
    model_path = _resolve_model_path(model_name)
    if not os.path.isfile(model_path):
        return JSONResponse(status_code=404, content={"detail": f"RVC 模型文件不存在：{model_name}"})
    return None


def _validate_input_files(input_files: list[str] | None) -> JSONResponse | None:
    missing = [path for path in input_files or [] if not os.path.isfile(path)]
    if missing:
        preview = "、".join(missing[:3])
        suffix = "..." if len(missing) > 3 else ""
        return JSONResponse(status_code=400, content={"detail": f"输入音频文件不存在：{preview}{suffix}"})
    return None


def _rvc_dependency_status() -> dict:
    missing = []
    modules = {}
    for module, label in _RVC_REQUIRED_MODULES.items():
        available = importlib.util.find_spec(module) is not None
        modules[module] = {"label": label, "available": available}
        if not available:
            missing.append(module)
    return {
        "ready": len(missing) == 0,
        "missing": missing,
        "modules": modules,
        "hint": "缺少 RVC 运行依赖，请重新执行环境安装或修复 requirements.lock 安装结果" if missing else "",
    }


class RvcSingleInferRequest(BaseModel):
    model_name: str
    input_audio: str
    f0_up_key: int = 0
    f0_method: str = "rmvpe"
    index_path: str = ""
    index_rate: float = 0.75
    filter_radius: int = 3
    resample_sr: int = 0
    rms_mix_rate: float = 0.25
    protect: float = 0.33
    output_dir: Optional[str] = None  # if None, sibling of input_audio
    output_format: str = "wav"


class RvcBatchInferRequest(BaseModel):
    model_name: str
    input_dir: Optional[str] = None
    input_files: Optional[list[str]] = None
    output_dir: str = "opt"
    f0_up_key: int = 0
    f0_method: str = "rmvpe"
    index_path: str = ""
    index_rate: float = 0.75
    filter_radius: int = 3
    resample_sr: int = 0
    rms_mix_rate: float = 0.25
    protect: float = 0.33
    output_format: str = "wav"


@router.get("/models")
async def get_models():
    """List available RVC models and index files."""
    return {
        "models": list_rvc_models(),
        "indices": list_rvc_indices(),
    }


@router.post("/models/refresh")
async def refresh_models():
    return {
        "models": list_rvc_models(),
        "indices": list_rvc_indices(),
    }


@router.post("/single")
async def infer_single(req: RvcSingleInferRequest):
    """Run single-file RVC voice conversion. Returns SSE stream with progress."""
    deps = _rvc_dependency_status()
    if not deps["ready"]:
        return JSONResponse(
            status_code=500,
            content={"detail": f"RVC 运行依赖缺失：{', '.join(deps['missing'])}。{deps['hint']}", "dependencies": deps},
        )
    if not os.path.isfile(req.input_audio):
        return JSONResponse(status_code=400, content={"detail": f"输入音频文件不存在：{req.input_audio}"})

    model_error = _validate_model(req.model_name)
    if model_error:
        return model_error

    return StreamingResponse(
        _single_infer_generator(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _single_infer_generator(req: RvcSingleInferRequest):
    global _current_task_running
    try:
        async with _inference_lock:
            _current_task_running = True
            yield _sse({"status": "processing", "message": "Loading model...", "progress": 10})

            init_rvc_env()
            async with _rvc_cwd_lock:
                original_cwd = os.getcwd()
                os.chdir(RVC_ROOT)
                try:
                    loop = asyncio.get_running_loop()

                    def _run():
                        vc = get_rvc_vc()
                        vc.get_vc(req.model_name)
                        try:
                            return vc.vc_single(
                                0,
                                req.input_audio,
                                req.f0_up_key,
                                None,
                                req.f0_method,
                                "",
                                req.index_path,
                                req.index_rate,
                                req.filter_radius,
                                req.resample_sr,
                                req.rms_mix_rate,
                                req.protect,
                            )
                        except RuntimeError as e:
                            # CUDA OOM / half-precision kernel crash: fall back to
                            # CPU + fp32 and retry once. Keeps RTX 10-50 cards
                            # usable on long tracks that exceed VRAM budget.
                            msg = str(e).lower()
                            cuda_like = ("cuda" in msg or "out of memory" in msg
                                         or "memory allocation" in msg
                                         or "half" in msg or "half precision" in msg)
                            if not cuda_like:
                                raise
                            try:
                                import torch
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                            except Exception:
                                pass
                            vc.config.device = "cpu"
                            vc.config.is_half = False
                            vc.get_vc(req.model_name)
                            return vc.vc_single(
                                0,
                                req.input_audio,
                                req.f0_up_key,
                                None,
                                req.f0_method,
                                "",
                                req.index_path,
                                req.index_rate,
                                req.filter_radius,
                                req.resample_sr,
                                req.rms_mix_rate,
                                req.protect,
                            )

                    info, audio_opt = await loop.run_in_executor(None, _run)
                    yield _sse({"status": "processing", "message": "Inference complete, writing output...", "progress": 90})

                    if audio_opt is not None and isinstance(audio_opt, tuple) and len(audio_opt) == 2:
                        sr, audio_data = audio_opt
                        if audio_data is not None and sr is not None:
                            input_dir, input_file = os.path.split(req.input_audio)
                            stem = input_file.rsplit(".", 1)[0]
                            ext = (req.output_format or "wav").lower().lstrip(".")
                            target_dir = req.output_dir.strip() if req.output_dir else ""
                            if target_dir:
                                os.makedirs(target_dir, exist_ok=True)
                                output_path = os.path.join(target_dir, f"{stem}_rvc.{ext}")
                            else:
                                output_path = os.path.join(input_dir, f"{stem}_rvc.{ext}")
                            import soundfile as sf
                            sf.write(output_path, audio_data, sr)
                            yield _sse({
                                "status": "done",
                                "message": info,
                                "progress": 100,
                                "audio_path": output_path,
                            })
                        else:
                            yield _sse({"status": "error", "message": info, "progress": 0})
                    else:
                        yield _sse({"status": "error", "message": info, "progress": 0})
                finally:
                    os.chdir(original_cwd)

    except Exception as e:
        yield _sse({"status": "error", "message": f"{e}\n{traceback.format_exc()}", "progress": 0})
    finally:
        _current_task_running = False


@router.post("/batch")
async def infer_batch(req: RvcBatchInferRequest):
    """Run batch RVC voice conversion. Returns SSE stream with progress."""
    deps = _rvc_dependency_status()
    if not deps["ready"]:
        return JSONResponse(
            status_code=500,
            content={"detail": f"RVC 运行依赖缺失：{', '.join(deps['missing'])}。{deps['hint']}", "dependencies": deps},
        )
    if not req.input_dir and not req.input_files:
        return JSONResponse(status_code=400, content={"detail": "请填写输入文件夹或选择至少一个输入音频"})
    if req.input_dir and not os.path.isdir(req.input_dir):
        return JSONResponse(status_code=400, content={"detail": f"输入目录不存在：{req.input_dir}"})
    model_error = _validate_model(req.model_name)
    if model_error:
        return model_error
    files_error = _validate_input_files(req.input_files)
    if files_error:
        return files_error

    return StreamingResponse(
        _batch_infer_generator(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _batch_infer_generator(req: RvcBatchInferRequest):
    global _current_task_running
    try:
        async with _inference_lock:
            _current_task_running = True
            yield _sse({"status": "processing", "message": "Loading model...", "progress": 5})

            init_rvc_env()
            output_dir = _resolve_output_dir(req.output_dir)
            os.makedirs(output_dir, exist_ok=True)
            before_files = _snapshot_audio_files(output_dir)
            async with _rvc_cwd_lock:
                original_cwd = os.getcwd()
                os.chdir(RVC_ROOT)
                try:
                    loop = asyncio.get_running_loop()

                    def _run():
                        vc = get_rvc_vc()
                        vc.get_vc(req.model_name)
                        try:
                            return list(vc.vc_multi(
                                0,
                                req.input_dir or "",
                                output_dir,
                                req.input_files,
                                req.f0_up_key,
                                req.f0_method,
                                "",
                                req.index_path,
                                req.index_rate,
                                req.filter_radius,
                                req.resample_sr,
                                req.rms_mix_rate,
                                req.protect,
                                req.output_format,
                            ))
                        except RuntimeError as e:
                            # CUDA OOM / half-precision crash: retry on CPU + fp32.
                            msg = str(e).lower()
                            cuda_like = ("cuda" in msg or "out of memory" in msg
                                         or "memory allocation" in msg
                                         or "half" in msg or "half precision" in msg)
                            if not cuda_like:
                                raise
                            try:
                                import torch
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                            except Exception:
                                pass
                            vc.config.device = "cpu"
                            vc.config.is_half = False
                            vc.get_vc(req.model_name)
                            return list(vc.vc_multi(
                                0,
                                req.input_dir or "",
                                output_dir,
                                req.input_files,
                                req.f0_up_key,
                                req.f0_method,
                                "",
                                req.index_path,
                                req.index_rate,
                                req.filter_radius,
                                req.resample_sr,
                                req.rms_mix_rate,
                                req.protect,
                                req.output_format,
                            ))

                    messages = await loop.run_in_executor(None, _run)
                    for progress_msg in messages:
                        yield _sse({"status": "processing", "message": progress_msg, "progress": 50})

                    yield _sse({
                        "status": "done",
                        "message": "批量转换完成",
                        "progress": 100,
                        "generatedFiles": _new_audio_files(output_dir, before_files),
                    })
                finally:
                    os.chdir(original_cwd)

    except Exception as e:
        yield _sse({"status": "error", "message": f"{e}\n{traceback.format_exc()}", "progress": 0})
    finally:
        _current_task_running = False


@router.post("/stop")
async def stop_inference():
    global _current_task_running
    _current_task_running = False
    return {"status": "stopped"}


@router.get("/status")
async def get_status():
    return {"running": _current_task_running, "dependencies": _rvc_dependency_status()}
