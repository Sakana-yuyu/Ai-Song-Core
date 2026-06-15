"""
RVC UVR5 Vocal Separation API Router.
Now delegates to MSST's VR Separator for all VR-architecture models.
The MDX-Net ONNX dereverb model is not supported (different architecture).
"""

import os
import sys
import json
import asyncio
import gc
import traceback
from fastapi import APIRouter
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional

from config import MSST_ROOT, MODEL_FOLDER, msst_workdir_sync
from api.inference import _patch_tqdm_in, _scale_pct

router = APIRouter()

_VR_MODELS_DIR = os.path.join(MODEL_FOLDER, "VR_Models")
_AUDIO_OUTPUT_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac"}


def _sse(data: dict) -> str:
    # Shared helper: on status=="error" events, auto-injects missing_module /
    # install_spec when the message is a ModuleNotFoundError, so the desktop
    # client can pop the one-click pip install recovery dialog.
    from services.pip_recovery import sse as _sse_with_diag
    return _sse_with_diag(data)


def _resolve_output_dir(path: str) -> str:
    target = (path or "opt").strip() or "opt"
    return target if os.path.isabs(target) else os.path.join(MSST_ROOT, target)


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
    return files


def _list_uvr5_models() -> list[str]:
    """List available UVR5/VR models from MSST's VR_Models directory."""
    if not os.path.isdir(_VR_MODELS_DIR):
        return []
    return sorted([
        f.replace(".pth", "")
        for f in os.listdir(_VR_MODELS_DIR)
        if f.endswith(".pth")
    ])


def _validate_input_files(input_files: list[str] | None) -> JSONResponse | None:
    missing = [path for path in input_files or [] if not os.path.isfile(path)]
    if missing:
        preview = "、".join(missing[:3])
        suffix = "..." if len(missing) > 3 else ""
        return JSONResponse(status_code=400, content={"detail": f"输入音频文件不存在：{preview}{suffix}"})
    return None


class Uvr5SeparateRequest(BaseModel):
    model_name: str
    input_dir: Optional[str] = None
    input_files: Optional[list[str]] = None
    vocal_output_dir: str = "opt"
    instrumental_output_dir: str = "opt"
    agg: int = 10
    output_format: str = "flac"


@router.get("/models")
async def get_uvr5_models():
    """List available UVR5 models (from MSST VR_Models directory)."""
    return {"models": _list_uvr5_models()}


@router.post("/separate")
async def uvr5_separate(req: Uvr5SeparateRequest):
    """Run UVR5 vocal/instrumental separation via MSST's VR Separator."""
    if not req.input_dir and not req.input_files:
        return JSONResponse(status_code=400, content={"detail": "请填写输入文件夹或选择至少一个输入音频"})
    if req.input_dir and not os.path.isdir(req.input_dir):
        return JSONResponse(status_code=400, content={"detail": f"输入目录不存在：{req.input_dir}"})
    files_error = _validate_input_files(req.input_files)
    if files_error:
        return files_error

    if req.model_name == "onnx_dereverb_By_FoxJoy":
        return JSONResponse(
            status_code=400,
            content={"detail": "MDX-Net ONNX 去混响模型暂不支持，请使用 VR-DeEchoDeReverb 模型替代"},
        )

    model_file = req.model_name + ".pth"
    model_path = os.path.join(_VR_MODELS_DIR, model_file)
    if not os.path.isfile(model_path):
        return JSONResponse(
            status_code=404,
            content={"detail": f"模型文件不存在: {model_file}，请先下载"},
        )

    return StreamingResponse(
        _uvr5_generator(req, model_path),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _run_separation(model_path, req, input_files, emit=None):
    """Run VR separation synchronously using MSST's Separator."""
    if MSST_ROOT not in sys.path:
        sys.path.insert(0, MSST_ROOT)

    state = {"phase": "load", "last_pct": 10}

    def _emit(raw_pct: int, desc: str, n: int, total: int):
        if desc and "batch" in str(desc).lower():
            state["phase"] = "batch"
        if state["phase"] == "batch":
            scaled = _scale_pct(raw_pct, 18, 92)
            msg = f"UVR 推理批次 {n}/{total} ({raw_pct}%)" if total > 0 else (desc or "UVR 推理中")
        else:
            scaled = _scale_pct(raw_pct, 10, 18)
            msg = f"UVR 频带加载 {n}/{total}" if total > 0 else (desc or "UVR 加载中")
        if scaled < state["last_pct"]:
            scaled = state["last_pct"]
        else:
            state["last_pct"] = scaled
        if emit:
            emit(scaled, msg)

    with msst_workdir_sync():
        import logging
        from modules.vocal_remover.separator import Separator

        # Create a logger compatible with MSST's set_log_level()
        logger = logging.getLogger("msst_vr_sep")
        if not hasattr(logger, 'console_handler'):
            handler = logging.StreamHandler()
            handler.setLevel(logging.INFO)
            logger.addHandler(handler)
            logger.console_handler = handler
            logger.setLevel(logging.DEBUG)

        vr_params = {
            "batch_size": 2,
            "window_size": 512,
            "aggression": req.agg,
            "enable_tta": False,
            "enable_post_process": False,
            "post_process_threshold": 0.2,
            "high_end_process": False,
        }

        vocal_dir = _resolve_output_dir(req.vocal_output_dir)
        ins_dir = _resolve_output_dir(req.instrumental_output_dir)
        os.makedirs(vocal_dir, exist_ok=True)
        os.makedirs(ins_dir, exist_ok=True)

        separator = Separator(
            logger=logger,
            model_file=model_path,
            output_dir=vocal_dir,
            output_format=req.output_format,
            use_cpu=False,
            vr_params=vr_params,
        )

        restore = lambda: None
        try:
            restore = _patch_tqdm_in(
                ["modules.vocal_remover.vr_separator", "modules.vocal_remover.separator"],
                _emit,
            )
            results = []
            for f in input_files:
                try:
                    stems = separator.separate(f)
                    base_name = os.path.splitext(os.path.basename(f))[0]
                    for stem_name, audio in stems.items():
                        if "vocal" in stem_name.lower() or stem_name == separator.model_instance.secondary_stem_name:
                            separator.save_audio(audio, 44100, f"{base_name}_{stem_name}", vocal_dir)
                        else:
                            separator.save_audio(audio, 44100, f"{base_name}_{stem_name}", ins_dir)
                    results.append(f"{os.path.basename(f)} -> Success")
                    del stems
                    gc.collect()
                except Exception as e:
                    results.append(f"{os.path.basename(f)} -> Error: {e}")
            return results
        finally:
            restore()
            separator.del_cache()


async def _uvr5_generator(req, model_path):
    """Async generator for UVR5 separation SSE stream."""
    try:
        yield _sse({"status": "processing", "message": f"加载模型 {req.model_name}...", "progress": 5})

        input_files = []
        if req.input_dir and os.path.isdir(req.input_dir):
            input_files = [
                os.path.join(req.input_dir, f)
                for f in os.listdir(req.input_dir)
                if os.path.isfile(os.path.join(req.input_dir, f))
            ]
        elif req.input_files:
            input_files = req.input_files

        if not input_files:
            yield _sse({"status": "error", "message": "没有找到输入文件", "progress": 0})
            return

        vocal_dir = _resolve_output_dir(req.vocal_output_dir)
        ins_dir = _resolve_output_dir(req.instrumental_output_dir)
        before_vocal = _snapshot_audio_files(vocal_dir)
        before_ins = _snapshot_audio_files(ins_dir)

        yield _sse({"status": "processing", "message": f"开始分离 {len(input_files)} 个文件...", "progress": 10})

        loop = asyncio.get_running_loop()
        progress_q: asyncio.Queue = asyncio.Queue()

        def emit_progress(pct: int, msg: str):
            loop.call_soon_threadsafe(progress_q.put_nowait, (pct, msg))

        fut = loop.run_in_executor(None, _run_separation, model_path, req, input_files, emit_progress)
        last = (-1, "")
        while not fut.done():
            try:
                pct, msg = await asyncio.wait_for(progress_q.get(), timeout=0.2)
            except asyncio.TimeoutError:
                continue
            if (pct, msg) == last:
                continue
            last = (pct, msg)
            yield _sse({"status": "processing", "message": msg, "progress": pct})
        while not progress_q.empty():
            pct, msg = progress_q.get_nowait()
            if (pct, msg) != last:
                yield _sse({"status": "processing", "message": msg, "progress": pct})
                last = (pct, msg)
        results = fut.result()

        for msg in results:
            yield _sse({"status": "processing", "message": msg, "progress": 50})

        generated = _new_audio_files(vocal_dir, before_vocal) + _new_audio_files(ins_dir, before_ins)
        generated = sorted(generated, key=lambda item: item["filename"])
        yield _sse({
            "status": "done",
            "message": "分离完成",
            "progress": 100,
            "generatedFiles": generated,
        })
        yield "\n"
    except Exception as e:
        yield _sse({"status": "error", "message": f"{e}\n{traceback.format_exc()}", "progress": 0})
