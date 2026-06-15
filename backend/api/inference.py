"""
Inference API routes.
Handles MSST/VR/Preset/Ensemble separation requests.
"""

import os
import sys
import json
import asyncio
import threading
import traceback
import importlib
from fastapi import APIRouter, BackgroundTasks
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional, Callable

from config import MSST_ROOT, MODEL_FOLDER, MSST_MODEL_MAP_PATH, get_config, msst_workdir_sync
from rvc_config import init_rvc_env
from services.runtime_compat import patch_numpy_legacy_aliases

router = APIRouter()

# 后端根目录，用于将相对 store_dir 解析到静态文件服务可访问的位置
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_UNOFFICIAL_MSST_MODEL_MAP_PATH = os.path.join(MSST_ROOT, "config_unofficial", "unofficial_msst_model.json")
_PRESETS_DIR = os.path.join(MSST_ROOT, "presets")

_inference_lock = threading.Lock()
_stop_event = threading.Event()
_AUDIO_OUTPUT_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac"}


class MsstInferRequest(BaseModel):
    model: str
    files: Optional[list[str]] = None
    input_dir: Optional[str] = None
    store_dir: str = "results/"
    instrumentals: list[str] = []
    gpu_ids: list[str] = ["0"]
    output_format: str = "wav"
    force_cpu: bool = False
    use_tta: bool = False


class VrInferRequest(BaseModel):
    model: str
    files: Optional[list[str]] = None
    input_dir: Optional[str] = None
    store_dir: str = "results/"
    window_size: int = 512
    aggression: int = 5
    output_format: str = "wav"
    use_cpu: bool = False
    primary_stem_only: bool = False
    secondary_stem_only: bool = False
    batch_size: int = 2
    post_process_threshold: float = 0.2
    invert_spect: bool = False
    enable_tta: bool = False
    high_end_process: bool = False
    enable_post_process: bool = False


class PresetInferRequest(BaseModel):
    preset_name: str
    files: Optional[list[str]] = None
    input_dir: Optional[str] = None
    store_dir: str = "results/"
    output_format: str = "wav"
    force_cpu: bool = False
    use_tta: bool = False
    extra_output_dir: bool = False


class EnsembleRunRequest(BaseModel):
    mode: str = "fromResults"
    files: Optional[list[str]] = None
    input_dir: Optional[str] = None
    flow: list[dict] = []
    weights: str = "1 1"
    ensemble_type: str = "avg_wave"
    output_dir: str = "results/"
    output_format: str = "wav"
    force_cpu: bool = False
    use_tta: bool = False
    extract_inst: bool = False


class EnsemblePresetRequest(BaseModel):
    flow: list[dict] = []


def _sse(data: dict) -> str:
    # Shared helper: on status=="error" events, auto-injects missing_module /
    # install_spec when the message is a ModuleNotFoundError, so the desktop
    # client can pop the one-click pip install recovery dialog.
    from services.pip_recovery import sse as _sse_with_diag
    return _sse_with_diag(data)


def _ensure_msst_path():
    """Ensure MSST_ROOT is in sys.path for imports."""
    if MSST_ROOT not in sys.path:
        sys.path.insert(0, MSST_ROOT)


class _ProgressTqdm:
    """tqdm-compatible progress bridge used by MSST/VR internals."""

    _cb: Optional[Callable[[int, str, int, int], None]] = None

    def __init__(self, iterable=None, total=None, desc="", leave=True, **kwargs):
        self.iterable = iterable
        self.desc = desc or ""
        if total is not None:
            try:
                self.total = int(total)
            except Exception:
                self.total = 0
        elif iterable is not None and hasattr(iterable, "__len__"):
            try:
                self.total = len(iterable)
            except Exception:
                self.total = 0
        else:
            self.total = 0
        self.n = 0

    @classmethod
    def set_callback(cls, cb):
        cls._cb = cb

    def _emit(self):
        if not _ProgressTqdm._cb:
            return
        pct = int(min(100, max(0, self.n * 100 / self.total))) if self.total > 0 else 0
        try:
            _ProgressTqdm._cb(pct, self.desc, int(self.n), int(self.total))
        except Exception:
            pass

    def __iter__(self):
        if self.iterable is None:
            return
        for item in self.iterable:
            yield item
            self.n += 1
            self._emit()

    def update(self, n=1):
        try:
            self.n += int(n)
        except Exception:
            self.n += 1
        self._emit()

    def set_postfix(self, postfix=None, refresh=True, **kwargs):
        if isinstance(postfix, dict):
            self.desc = " ".join(f"{k}={v}" for k, v in postfix.items())
        elif kwargs:
            self.desc = " ".join(f"{k}={v}" for k, v in kwargs.items())
        self._emit()

    def set_description(self, desc, refresh=True):
        self.desc = desc or ""
        self._emit()

    def refresh(self):
        self._emit()

    def reset(self, total=None):
        self.n = 0
        if total is not None:
            try:
                self.total = int(total)
            except Exception:
                pass
        self._emit()

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def _patch_tqdm_in(module_names: list[str], callback) -> Callable[[], None]:
    saved = []
    for name in module_names:
        try:
            mod = importlib.import_module(name)
        except Exception:
            continue
        if hasattr(mod, "tqdm"):
            saved.append((mod, mod.tqdm))
            mod.tqdm = _ProgressTqdm
    _ProgressTqdm.set_callback(callback)

    def restore():
        for mod, original in saved:
            try:
                mod.tqdm = original
            except Exception:
                pass
        _ProgressTqdm.set_callback(None)

    return restore


def _scale_pct(raw_pct: int, lo: int, hi: int) -> int:
    raw = max(0, min(100, int(raw_pct)))
    return int(lo + (hi - lo) * raw / 100)


def _resolve_output_dir(store_dir: str) -> str:
    if os.path.isabs(store_dir):
        target = store_dir
    else:
        target = os.path.join(_BACKEND_DIR, store_dir)
    os.makedirs(target, exist_ok=True)
    return target


def _resolve_input_dir(input_dir: str) -> str:
    if os.path.isabs(input_dir):
        return input_dir
    return os.path.join(MSST_ROOT, input_dir)


def _snapshot_audio_files(directory: str) -> dict[str, float]:
    """Capture audio files in an output directory so a task can return new artifacts."""
    if not os.path.isdir(directory):
        return {}
    snapshot: dict[str, float] = {}
    for name in os.listdir(directory):
        path = os.path.join(directory, name)
        if os.path.isfile(path) and os.path.splitext(name)[1].lower() in _AUDIO_OUTPUT_EXTS:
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


def _missing_files(files: list[str] | None) -> list[str]:
    return [path for path in files or [] if not os.path.isfile(path)]


def _format_missing_files(files: list[str]) -> str:
    preview = "、".join(files[:3])
    suffix = "..." if len(files) > 3 else ""
    return f"{preview}{suffix}"


def _validate_input_source(files: list[str] | None, input_dir: str | None) -> JSONResponse | None:
    if not input_dir and not files:
        return JSONResponse(status_code=400, content={"detail": "请上传音频或填写输入文件夹"})
    if input_dir and not os.path.isdir(_resolve_input_dir(input_dir)):
        return JSONResponse(status_code=400, content={"detail": f"输入目录不存在：{input_dir}"})
    missing = _missing_files(files)
    if missing:
        return JSONResponse(status_code=400, content={"detail": f"输入音频文件不存在：{_format_missing_files(missing)}"})
    return None


def _message_looks_failed(message: str) -> bool:
    text = (message or "").strip()
    return any(token in text for token in [
        "处理失败",
        "不存在",
        "不支持的预设版本",
        "请上传",
        "请至少",
        "不匹配",
        "用户强制终止",
    ])


def _result_rows_have_success(rows: list[str]) -> bool:
    """Upstream MSST/UVR returns per-file strings; failed rows contain `-> Error:`."""
    return any("-> Error:" not in str(row) for row in rows or [])


def _find_msst_entry(model_name: str, preferred_category: str | None = None):
    with open(MSST_MODEL_MAP_PATH, "r", encoding="utf-8") as f:
        model_map = json.load(f)
    if os.path.isfile(_UNOFFICIAL_MSST_MODEL_MAP_PATH):
        try:
            with open(_UNOFFICIAL_MSST_MODEL_MAP_PATH, "r", encoding="utf-8") as f:
                unofficial = json.load(f)
            for category, entries in unofficial.items():
                existing = {entry.get("name") for entry in model_map.get(category, [])}
                for entry in entries or []:
                    if entry.get("name") not in existing:
                        model_map.setdefault(category, []).append(entry)
        except Exception:
            pass
    categories = [preferred_category] if preferred_category else list(model_map.keys())
    for category in categories:
        if not category or category not in model_map:
            continue
        for entry in model_map.get(category, []):
            if entry.get("name") == model_name:
                return category, entry
    for category, entries in model_map.items():
        for entry in entries:
            if entry.get("name") == model_name:
                return category, entry
    raise FileNotFoundError(f"MSST 模型映射不存在: {model_name}")


def _validate_msst_model(model_name: str) -> JSONResponse | None:
    try:
        category, entry = _find_msst_entry(model_name)
    except FileNotFoundError as exc:
        return JSONResponse(status_code=404, content={"detail": str(exc)})
    model_path = os.path.join(MODEL_FOLDER, category, model_name)
    if not os.path.isfile(model_path):
        return JSONResponse(status_code=404, content={"detail": f"MSST 模型文件不存在: {model_path}"})
    config_path = os.path.join(MSST_ROOT, entry["config_path"])
    if not os.path.isfile(config_path):
        return JSONResponse(status_code=404, content={"detail": f"MSST 配置文件不存在: {config_path}"})
    return None


def _resolve_vr_model_path(model_name: str) -> str:
    direct = os.path.join(MODEL_FOLDER, "VR_Models", model_name)
    if os.path.isfile(direct):
        return direct
    if not model_name.lower().endswith(".pth"):
        with_ext = os.path.join(MODEL_FOLDER, "VR_Models", f"{model_name}.pth")
        if os.path.isfile(with_ext):
            return with_ext
    return direct


def _resolve_preset_path(preset_name: str) -> str:
    safe_name = os.path.basename((preset_name or "").strip())
    if not safe_name.lower().endswith(".json"):
        safe_name = f"{safe_name}.json"
    return os.path.join(_PRESETS_DIR, safe_name)


def _read_msst_instruments(config_path: str, model_type: str) -> list[str]:
    with msst_workdir_sync():
        import yaml
        from ml_collections import ConfigDict
        from omegaconf import OmegaConf

        if model_type == "htdemucs":
            config = OmegaConf.load(config_path)
        else:
            with open(config_path, "r", encoding="utf-8") as f:
                config = ConfigDict(yaml.load(f, Loader=yaml.FullLoader))
        try:
            instruments = list(config.training.get("instruments") or [])
        except Exception:
            instruments = []
        return instruments


@router.post("/msst")
async def msst_separate(req: MsstInferRequest, background_tasks: BackgroundTasks):
    """Start MSST model inference. Runs in background, progress via WebSocket."""
    _ = background_tasks
    input_error = _validate_input_source(req.files, req.input_dir)
    if input_error:
        return input_error
    model_error = _validate_msst_model(req.model)
    if model_error:
        return model_error
    return StreamingResponse(
        _msst_generator(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _msst_run_sync(
    req: MsstInferRequest,
    store_dir: str,
    input_files: list[str],
    emit: Optional[Callable[[int, str], None]] = None,
):
    _ensure_msst_path()
    patch_numpy_legacy_aliases()
    init_rvc_env()
    category, entry = _find_msst_entry(req.model)
    model_path = os.path.join(MODEL_FOLDER, category, req.model)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"MSST 模型文件不存在: {model_path}")

    config_path = os.path.join(MSST_ROOT, entry["config_path"])
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"MSST 配置文件不存在: {config_path}")

    model_type = entry["model_type"]
    selected_stems = list(req.instrumentals or [])
    all_stems = _read_msst_instruments(config_path, model_type)
    if not selected_stems:
        selected_stems = all_stems
    selected_stems = [stem for stem in selected_stems if stem in all_stems] or all_stems
    store_dirs = {stem: store_dir for stem in selected_stems}

    settings = get_config().get("settings", {})
    audio_params = {
        "wav_bit_depth": settings.get("wav_bit_depth", "FLOAT"),
        "flac_bit_depth": settings.get("flac_bit_depth", "PCM_24"),
        "mp3_bit_rate": settings.get("mp3_bit_rate", "320k"),
    }
    gpu_ids: list[int] = []
    for value in req.gpu_ids or ["0"]:
        try:
            gpu_ids.append(int(str(value).split(":")[0]))
        except Exception:
            pass
    if not gpu_ids:
        gpu_ids = [0]

    state = {"last_pct": 15}

    def _emit(raw_pct: int, desc: str, n: int, total: int):
        scaled = _scale_pct(raw_pct, 15, 92)
        if scaled < state["last_pct"]:
            scaled = state["last_pct"]
        else:
            state["last_pct"] = scaled
        msg = f"MSST 分离音频块 {n}/{total} ({raw_pct}%)" if total > 0 else (desc or "MSST 分离中")
        if emit:
            emit(scaled, msg)

    with msst_workdir_sync():
        from inference.msst_infer import MSSeparator
        from services.msst_logger import get_msst_compatible_logger

        def _execute(device: str):
            """Build a separator with the given device and run all inputs.
            Returns success_files. Re-raised RuntimeError (CUDA OOM etc.) is
            caught by the caller which retries with device='cpu'."""
            sep = MSSeparator(
                model_type=model_type,
                config_path=config_path,
                model_path=model_path,
                device=device,
                device_ids=gpu_ids,
                output_format=req.output_format,
                use_tta=req.use_tta,
                store_dirs=store_dirs,
                audio_params=audio_params,
                logger=get_msst_compatible_logger("msst_infer"),
                debug=bool(settings.get("debug", False)),
            )
            try:
                if req.input_dir:
                    return sep.process_folder(_resolve_input_dir(req.input_dir))
                if not input_files:
                    raise ValueError("没有找到输入文件")
                done = []
                for input_file in input_files:
                    import librosa
                    mix, _sr = librosa.load(input_file, sr=None, mono=False)
                    results = sep.separate(mix)
                    base_name = os.path.splitext(os.path.basename(input_file))[0]
                    for stem, audio in results.items():
                        if stem in selected_stems:
                            sep.save_audio(audio, _sr, f"{base_name}_{stem}", store_dir)
                    done.append(os.path.basename(input_file))
                return done
            finally:
                try:
                    sep.del_cache()
                except Exception:
                    pass

        restore = lambda: None
        try:
            restore = _patch_tqdm_in(["utils.utils", "inference.msst_infer"], _emit)
            chosen_device = "cpu" if req.force_cpu else "auto"
            try:
                success_files = _execute(chosen_device)
            except RuntimeError as e:
                # CUDA OOM / kernel crash: retry on CPU (only when not already
                # forced CPU, and the error looks CUDA-related). Keeps RTX
                # 10-50 cards usable when a track exceeds VRAM budget.
                msg = str(e).lower()
                cuda_like = not req.force_cpu and (
                    "cuda" in msg or "out of memory" in msg
                    or "memory allocation" in msg or "half" in msg
                )
                if not cuda_like:
                    raise
                if emit:
                    emit(15, "CUDA/显存不足，自动切换 CPU 重试 MSST 分离...")
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                success_files = _execute("cpu")
            return success_files
        finally:
            try:
                restore()
            except Exception:
                pass
            # separator.del_cache() is handled inside _execute()'s own finally,
            # so there's no `separator` variable in this scope anymore.


async def _msst_generator(req: MsstInferRequest):
    if not _inference_lock.acquire(blocking=False):
        yield _sse({"status": "error", "message": "另一个推理任务正在运行", "progress": 0})
        return
    _stop_event.clear()
    try:
        yield _sse({"status": "processing", "message": f"加载 MSST 模型 {req.model}...", "progress": 5})
        store_dir = _resolve_output_dir(req.store_dir)
        before_files = _snapshot_audio_files(store_dir)
        input_files = req.files or []
        yield _sse({"status": "processing", "message": "开始 MSST 分离...", "progress": 15})
        loop = asyncio.get_running_loop()
        progress_q: asyncio.Queue = asyncio.Queue()

        def emit_progress(pct: int, msg: str):
            loop.call_soon_threadsafe(progress_q.put_nowait, (pct, msg))

        fut = loop.run_in_executor(None, _msst_run_sync, req, store_dir, input_files, emit_progress)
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
        yield _sse({
            "status": "done",
            "message": f"MSST 分离完成，共处理 {len(results)} 个文件，结果保存至 {store_dir}",
            "progress": 100,
            "files": results,
            "generatedFiles": _new_audio_files(store_dir, before_files),
        })
        yield "\n"
    except Exception as e:
        yield _sse({"status": "error", "message": f"{e}\n{traceback.format_exc()}", "progress": 0})
    finally:
        _inference_lock.release()


@router.post("/vr")
async def vr_separate(req: VrInferRequest):
    """Start VR model inference. Returns SSE stream with progress."""
    input_error = _validate_input_source(req.files, req.input_dir)
    if input_error:
        return input_error
    model_path = _resolve_vr_model_path(req.model)
    if not os.path.isfile(model_path):
        return JSONResponse(status_code=404, content={"detail": f"模型文件不存在: {req.model}"})

    store_dir = _resolve_output_dir(req.store_dir)

    return StreamingResponse(
        _vr_generator(req, model_path, store_dir),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _vr_run_sync(model_path, store_dir, req, input_files, emit: Optional[Callable[[int, str], None]] = None):
    """Run VR separation synchronously (called in thread executor)."""
    _ensure_msst_path()
    patch_numpy_legacy_aliases()
    init_rvc_env()
    state = {"phase": "load", "last_pct": 10}

    def _emit(raw_pct: int, desc: str, n: int, total: int):
        is_batch_loop = bool(desc and "batch" in str(desc).lower())
        if is_batch_loop:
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
        from modules.vocal_remover.separator import Separator
        from services.msst_logger import get_msst_compatible_logger

        vr_params = {
            "batch_size": req.batch_size,
            "window_size": req.window_size,
            "aggression": req.aggression,
            "enable_tta": req.enable_tta,
            "enable_post_process": req.enable_post_process,
            "post_process_threshold": req.post_process_threshold,
            "high_end_process": req.high_end_process,
        }

        def _execute(use_cpu: bool):
            """Build a VR separator with the given cpu flag and run all inputs.
            Re-raised RuntimeError (CUDA OOM etc.) is caught by the caller which
            retries with use_cpu=True."""
            sep = Separator(
                logger=get_msst_compatible_logger("msst_vr"),
                model_file=model_path,
                output_dir=store_dir,
                output_format=req.output_format,
                invert_using_spec=req.invert_spect,
                use_cpu=use_cpu,
                vr_params=vr_params,
            )
            try:
                done = []
                if req.input_dir:
                    input_dir = req.input_dir
                    if not os.path.isabs(input_dir):
                        input_dir = os.path.join(MSST_ROOT, input_dir)
                    done = sep.process_folder(input_dir)
                elif input_files:
                    import gc
                    for f in input_files:
                        try:
                            results = sep.separate(f)
                            base_name = os.path.splitext(os.path.basename(f))[0]
                            for stem, audio in results.items():
                                os.makedirs(store_dir, exist_ok=True)
                                sep.save_audio(audio, 44100, f"{base_name}_{stem}", store_dir)
                            done.append(os.path.basename(f))
                            del results
                            gc.collect()
                        except Exception as e:
                            done.append(f"{os.path.basename(f)} -> Error: {e}")
                return done
            finally:
                try:
                    sep.del_cache()
                except Exception:
                    pass

        restore = lambda: None
        try:
            restore = _patch_tqdm_in(
                ["modules.vocal_remover.vr_separator", "modules.vocal_remover.separator"],
                _emit,
            )
            try:
                success_files = _execute(req.use_cpu)
            except RuntimeError as e:
                # CUDA OOM / kernel crash: retry on CPU (only when not already
                # forced CPU and the error looks CUDA-related).
                msg = str(e).lower()
                cuda_like = not req.use_cpu and (
                    "cuda" in msg or "out of memory" in msg
                    or "memory allocation" in msg or "half" in msg
                )
                if not cuda_like:
                    raise
                if emit:
                    emit(15, "CUDA/显存不足，自动切换 CPU 重试 UVR 分离...")
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                success_files = _execute(True)
            return success_files
        finally:
            try:
                restore()
            except Exception:
                pass
            # separator.del_cache() handled inside _execute()'s own finally.


async def _vr_generator(req, model_path, store_dir):
    """Async generator for VR separation SSE stream."""
    if not _inference_lock.acquire(blocking=False):
        yield _sse({"status": "error", "message": "另一个推理任务正在运行", "progress": 0})
        return

    _stop_event.clear()
    try:
        yield _sse({"status": "processing", "message": f"加载模型 {req.model}...", "progress": 5})

        input_files = req.files or []
        before_files = _snapshot_audio_files(store_dir)
        loop = asyncio.get_running_loop()
        progress_q: asyncio.Queue = asyncio.Queue()

        def emit_progress(pct: int, msg: str):
            loop.call_soon_threadsafe(progress_q.put_nowait, (pct, msg))

        fut = loop.run_in_executor(
            None, _vr_run_sync, model_path, store_dir, req, input_files, emit_progress
        )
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
        generated_files = _new_audio_files(store_dir, before_files)
        if not generated_files and not _result_rows_have_success(results):
            message = "分离失败：" + "；".join(str(row) for row in results or ["未生成音频文件"])
            yield _sse({"status": "error", "message": message, "progress": 0, "files": results})
            return

        yield _sse({
            "status": "done",
            "message": f"分离完成，共处理 {len(results)} 个文件",
            "progress": 100,
            "files": results,
            "generatedFiles": generated_files,
        })
        yield "\n"
    except Exception as e:
        yield _sse({"status": "error", "message": str(e), "progress": 0})
    finally:
        _inference_lock.release()


def _preset_run_sync(req: PresetInferRequest) -> str:
    _ensure_msst_path()
    patch_numpy_legacy_aliases()
    init_rvc_env()
    store_dir = _resolve_output_dir(req.store_dir)
    with msst_workdir_sync():
        from services.msst_logger import get_msst_compatible_logger
        import webui.preset as preset_module

        preset_module.logger = get_msst_compatible_logger("msst_preset")
        preset_inference = preset_module.preset_inference
        preset_inference_audio = preset_module.preset_inference_audio

        if req.files:
            return preset_inference_audio(
                req.files,
                store_dir,
                req.preset_name,
                req.force_cpu,
                req.output_format,
                req.use_tta,
                req.extra_output_dir,
            )
        if not req.input_dir:
            raise ValueError("请上传音频或填写输入文件夹")
        return preset_inference(
            _resolve_input_dir(req.input_dir),
            store_dir,
            req.preset_name,
            req.force_cpu,
            req.output_format,
            req.use_tta,
            req.extra_output_dir,
        )


def _normalise_ensemble_flow(flow: list[dict]) -> list[dict]:
    result: list[dict] = []
    for item in flow:
        model_type = str(item.get("model_type") or item.get("modelType") or "").strip()
        model_name = str(item.get("model_name") or item.get("modelName") or "").strip()
        stem = str(item.get("stem") or "").strip()
        weight = item.get("weight", 1)
        if not model_type or not model_name or not stem:
            continue
        if model_type.lower() == "vr":
            model_type = "UVR_VR_Models"
        result.append({
            "model_type": model_type,
            "model_name": model_name,
            "stem": stem,
            "weight": str(weight),
        })
    return result


def _load_msst_webui_config():
    _ensure_msst_path()
    with msst_workdir_sync():
        from webui.utils import load_configs
        from utils.constant import WEBUI_CONFIG

        return load_configs(WEBUI_CONFIG)


def _save_ensemble_flow(flow: list[dict]):
    _ensure_msst_path()
    with msst_workdir_sync():
        from webui.utils import load_configs, save_configs
        from utils.constant import WEBUI_CONFIG

        config = load_configs(WEBUI_CONFIG)
        config.setdefault("inference", {})
        config["inference"]["ensemble_preset"] = {"flow": flow}
        save_configs(config, WEBUI_CONFIG)


def _ensemble_run_sync(req: EnsembleRunRequest) -> str:
    _ensure_msst_path()
    store_dir = _resolve_output_dir(req.output_dir)
    with msst_workdir_sync():
        if req.mode == "fromResults":
            from webui.ensemble import ensemble_files

            if not req.files or len(req.files) < 2:
                raise ValueError("请上传至少 2 个已分离结果音频")
            return ensemble_files(req.files, req.ensemble_type, req.weights, store_dir, req.output_format)

        from webui.ensemble import inference_audio_func, inference_folder_func

        flow = _normalise_ensemble_flow(req.flow)
        if len(flow) < 2:
            raise ValueError("请至少添加 2 个模型到合奏流程，并为每个模型选择输出音轨")
        _save_ensemble_flow(flow)

        if req.files:
            return inference_audio_func(
                req.ensemble_type,
                req.output_format,
                req.force_cpu,
                req.use_tta,
                store_dir,
                req.files,
                req.extract_inst,
            )
        if not req.input_dir:
            raise ValueError("请上传原始音频或填写输入文件夹")
        return inference_folder_func(
            req.ensemble_type,
            req.output_format,
            req.force_cpu,
            req.use_tta,
            store_dir,
            _resolve_input_dir(req.input_dir),
            req.extract_inst,
            is_audio=False,
        )


@router.post("/preset")
async def preset_run(req: PresetInferRequest):
    """Run a saved preset flow."""
    input_error = _validate_input_source(req.files, req.input_dir)
    if input_error:
        return input_error
    preset_path = _resolve_preset_path(req.preset_name)
    if not os.path.isfile(preset_path):
        return JSONResponse(status_code=404, content={"detail": f"预设流程不存在：{os.path.basename(preset_path)}"})
    if not _inference_lock.acquire(blocking=False):
        return JSONResponse(status_code=409, content={"detail": "另一个推理任务正在运行"})
    try:
        store_dir = _resolve_output_dir(req.store_dir)
        before_files = _snapshot_audio_files(store_dir)
        loop = asyncio.get_running_loop()
        message = await loop.run_in_executor(None, _preset_run_sync, req)
        if _message_looks_failed(message):
            return {"status": "error", "message": message, "generatedFiles": []}
        return {
            "status": "done",
            "message": message,
            "generatedFiles": _new_audio_files(store_dir, before_files),
        }
    except Exception as e:
        return {"status": "error", "message": f"{e}\n{traceback.format_exc()}"}
    finally:
        _inference_lock.release()


@router.post("/ensemble")
async def ensemble_run(req: EnsembleRunRequest):
    """Run ensemble mode."""
    if req.mode == "fromResults":
        input_error = _validate_input_source(req.files, None)
        if input_error:
            return input_error
        if len(req.files or []) < 2:
            return JSONResponse(status_code=400, content={"detail": "请上传至少 2 个已分离结果音频"})
        try:
            weights = [float(w) for w in (req.weights or "").split()]
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "权重只能填写数字，并用空格分隔"})
        if len(weights) != len(req.files or []):
            return JSONResponse(status_code=400, content={"detail": "上传文件数必须与权重数量一致"})
    else:
        input_error = _validate_input_source(req.files, req.input_dir)
        if input_error:
            return input_error
        if len(_normalise_ensemble_flow(req.flow)) < 2:
            return JSONResponse(status_code=400, content={"detail": "请至少添加 2 个模型到合奏流程，并为每个模型选择输出音轨"})

    if not _inference_lock.acquire(blocking=False):
        return JSONResponse(status_code=409, content={"detail": "另一个推理任务正在运行"})
    try:
        store_dir = _resolve_output_dir(req.output_dir)
        before_files = _snapshot_audio_files(store_dir)
        loop = asyncio.get_running_loop()
        message = await loop.run_in_executor(None, _ensemble_run_sync, req)
        if _message_looks_failed(message):
            return {"status": "error", "message": message, "generatedFiles": []}
        return {
            "status": "done",
            "message": message,
            "generatedFiles": _new_audio_files(store_dir, before_files),
        }
    except Exception as e:
        return {"status": "error", "message": f"{e}\n{traceback.format_exc()}"}
    finally:
        _inference_lock.release()


@router.get("/ensemble-preset")
async def get_ensemble_preset():
    """Load saved ensemble flow from MSST webui config."""
    try:
        config = _load_msst_webui_config()
        preset = (config.get("inference") or {}).get("ensemble_preset") or {}
        return {"status": "ok", "flow": preset.get("flow") or []}
    except Exception as e:
        return {"status": "error", "message": str(e), "flow": []}


@router.post("/ensemble-preset")
async def save_ensemble_preset(req: EnsemblePresetRequest):
    """Save ensemble flow so future ensemble runs can reuse it."""
    try:
        flow = _normalise_ensemble_flow(req.flow)
        if len(flow) < 2:
            return {"status": "error", "message": "请至少添加 2 个模型到合奏流程"}
        _save_ensemble_flow(flow)
        return {"status": "ok", "message": "合奏流程已保存", "flow": flow}
    except Exception as e:
        return {"status": "error", "message": f"{e}\n{traceback.format_exc()}"}


@router.post("/stop")
async def stop_inference():
    """Stop current inference task."""
    _stop_event.set()
    return {"status": "stopped"}


@router.get("/status")
async def inference_status():
    """Get current inference status."""
    running = _inference_lock.locked()
    return {"running": running, "progress": 0, "message": ""}
