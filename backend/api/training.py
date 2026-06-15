"""
Training API routes.
Handles MSST model training, validation, and checkpoint management.
"""

import os
import sys
import threading
from datetime import datetime
from subprocess import Popen, STDOUT
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from config import MSST_ROOT, get_config, save_config


router = APIRouter()

MODEL_TYPES = [
    "bs_roformer",
    "mel_band_roformer",
    "segm_models",
    "htdemucs",
    "mdx23c",
    "swin_upernet",
    "bandit",
    "bandit_v2",
    "scnet",
    "scnet_unofficial",
    "torchseg",
    "apollo",
    "bs_mamba2",
]
METRICS = ["sdr", "l1_freq", "si_sdr", "log_wmse", "aura_stft", "aura_mrstft", "bleedless", "fullness"]

_training_process: Optional[Popen] = None
_training_kind = ""
_training_log_path = ""
_training_lock = threading.Lock()


class TrainRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    model_type: str = Field(alias="modelType")
    config_path: str = Field(alias="configPath")
    dataset_type: int = Field(alias="datasetType")
    dataset_path: str = Field(alias="datasetPath")
    valid_path: str = Field(alias="validPath")
    results_path: str = Field(alias="resultsPath")
    num_workers: int = Field(0, alias="numWorkers")
    device_ids: list[str] = Field(default_factory=lambda: ["0"], alias="deviceIds")
    seed: int = 0
    pin_memory: bool = Field(False, alias="pinMemory")
    accelerate: bool = False
    pre_validate: bool = Field(False, alias="preValidate")
    use_multistft_loss: bool = Field(False, alias="useMultistftLoss")
    use_mse_loss: bool = Field(False, alias="useMseLoss")
    use_l1_loss: bool = Field(False, alias="useL1Loss")
    metrics: list[str] = Field(default_factory=lambda: ["sdr"])
    metrics_scheduler: str = Field("sdr", alias="metricsScheduler")
    start_checkpoint: Optional[str] = Field(None, alias="startCheckpoint")


class ValidateRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    model_type: str = Field(alias="modelType")
    config_path: str = Field(alias="configPath")
    model_path: str = Field(alias="modelPath")
    valid_path: str = Field(alias="validPath")
    results_path: str = Field("results/", alias="resultsPath")
    device_ids: list[str] = Field(default_factory=lambda: ["0"], alias="deviceIds")
    num_workers: int = Field(0, alias="numWorkers")
    extension: str = "wav"
    pin_memory: bool = Field(False, alias="pinMemory")
    use_tta: bool = Field(False, alias="useTta")
    metrics: list[str] = Field(default_factory=lambda: ["sdr"])


def _python_executable() -> str:
    bundled = os.path.join(MSST_ROOT, "workenv", "python.exe")
    return bundled if os.path.isfile(bundled) else sys.executable


def _normalise_gpu_ids(device_ids: list[str]) -> list[str]:
    ids = []
    for value in device_ids:
        text = str(value).strip()
        if not text:
            continue
        ids.append(text.split(":", 1)[0])
    if not ids:
        raise HTTPException(status_code=400, detail="请至少选择一个 GPU")
    return ids


def _validate_model_type(model_type: str):
    if model_type not in MODEL_TYPES:
        raise HTTPException(status_code=400, detail=f"模型类型错误：{model_type}")


def _validate_metrics(metrics: list[str], scheduler: Optional[str] = None) -> list[str]:
    valid = [m for m in metrics if m in METRICS]
    if not valid:
        valid = ["sdr"]
    if scheduler and scheduler not in valid:
        valid.append(scheduler)
    return valid


def _ensure_file(path: str, label: str):
    if not path or not os.path.isfile(path):
        raise HTTPException(status_code=400, detail=f"{label}不存在：{path or '未填写'}")


def _ensure_dir(path: str, label: str, create: bool = False):
    if not path:
        raise HTTPException(status_code=400, detail=f"请填写{label}")
    if create:
        os.makedirs(path, exist_ok=True)
    elif not os.path.isdir(path):
        raise HTTPException(status_code=400, detail=f"{label}不存在：{path}")


def _make_log_path(results_path: str, kind: str) -> str:
    os.makedirs(results_path, exist_ok=True)
    logs_dir = os.path.join(results_path, "_webui_logs")
    os.makedirs(logs_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(logs_dir, f"{kind}_{stamp}.log")


def _read_log_tail(log_path: str, max_lines: int = 80) -> str:
    if not log_path or not os.path.isfile(log_path):
        return ""
    safe_lines = max(10, min(int(max_lines or 80), 300))
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()[-safe_lines:]
    return "".join(lines).strip()


def _start_process(args: list[str], log_path: str, kind: str):
    global _training_process, _training_kind, _training_log_path
    with _training_lock:
        if _training_process and _training_process.poll() is None:
            raise HTTPException(status_code=409, detail=f"已有{_training_kind or '训练'}任务正在运行")
        log_file = open(log_path, "w", encoding="utf-8", errors="ignore")
        log_file.write("COMMAND: " + " ".join(args) + "\n\n")
        log_file.flush()
        proc = Popen(
            [_python_executable(), *args],
            cwd=MSST_ROOT,
            stdout=log_file,
            stderr=STDOUT,
            shell=False,
        )
        _training_process = proc
        _training_kind = kind
        _training_log_path = log_path
        threading.Thread(target=lambda: (proc.wait(), log_file.close()), daemon=True).start()
        return proc


@router.get("/model-types")
async def list_model_types():
    """List MSST trainable model types."""
    return {"modelTypes": MODEL_TYPES, "metrics": METRICS}


@router.post("/config")
async def save_training_config(req: TrainRequest):
    """Persist training form values to webui_config.json."""
    config = get_config()
    config["training"] = {
        "model_type": req.model_type,
        "config_path": req.config_path,
        "dataset_type": req.dataset_type,
        "dataset_path": req.dataset_path,
        "valid_path": req.valid_path,
        "num_workers": req.num_workers,
        "device": req.device_ids,
        "seed": req.seed,
        "pin_memory": req.pin_memory,
        "use_multistft_loss": req.use_multistft_loss,
        "use_mse_loss": req.use_mse_loss,
        "use_l1_loss": req.use_l1_loss,
        "accelerate": req.accelerate,
        "pre_valid": req.pre_validate,
        "results_path": req.results_path,
        "metrics": req.metrics,
        "metrics_scheduler": req.metrics_scheduler,
    }
    save_config(config)
    return {"status": "ok", "message": "训练配置已保存"}


@router.post("/start")
async def start_training(req: TrainRequest):
    """Start MSST training in a background subprocess."""
    _validate_model_type(req.model_type)
    _ensure_file(req.config_path, "配置文件")
    _ensure_dir(req.dataset_path, "训练数据集")
    _ensure_dir(req.valid_path, "验证集")
    if req.dataset_type not in [1, 2, 3, 4]:
        raise HTTPException(status_code=400, detail="数据集类型必须为 1、2、3 或 4")
    _ensure_dir(req.results_path, "模型保存目录", create=True)

    device_ids = _normalise_gpu_ids(req.device_ids)
    metrics = _validate_metrics(req.metrics, req.metrics_scheduler)
    args = [
        "train/train_accelerate.py" if req.accelerate else "train/train.py",
        "--model_type", req.model_type,
        "--config_path", req.config_path,
        "--results_path", req.results_path,
        "--data_path", req.dataset_path,
        "--dataset_type", str(req.dataset_type),
        "--valid_path", req.valid_path,
        "--num_workers", str(req.num_workers),
        "--device_ids", *device_ids,
        "--seed", str(req.seed),
    ]
    start_ckpt = os.path.join(req.results_path, req.start_checkpoint or "")
    if req.start_checkpoint and req.start_checkpoint != "None" and os.path.isfile(start_ckpt):
        args.extend(["--start_check_point", start_ckpt])
    if req.pin_memory:
        args.append("--pin_memory")
    if req.use_multistft_loss:
        args.append("--use_multistft_loss")
    if req.use_mse_loss:
        args.append("--use_mse_loss")
    if req.use_l1_loss:
        args.append("--use_l1_loss")
    if req.pre_validate:
        args.append("--pre_valid")
    if not req.accelerate:
        args.extend(["--metrics", *metrics, "--metric_for_scheduler", req.metrics_scheduler])

    log_path = _make_log_path(req.results_path, "train")
    proc = _start_process(args, log_path, "训练")
    return {"status": "started", "message": "训练已启动，请在日志文件查看进度", "pid": proc.pid, "logPath": log_path}


@router.post("/validate")
async def start_validation(req: ValidateRequest):
    """Start MSST validation in a background subprocess."""
    _validate_model_type(req.model_type)
    _ensure_file(req.config_path, "配置文件")
    _ensure_file(req.model_path, "模型文件")
    _ensure_dir(req.valid_path, "验证集")
    _ensure_dir(req.results_path, "输出目录", create=True)

    device_ids = _normalise_gpu_ids(req.device_ids)
    metrics = _validate_metrics(req.metrics)
    args = [
        "train/valid.py",
        "--model_type", req.model_type,
        "--config_path", req.config_path,
        "--start_check_point", req.model_path,
        "--valid_path", req.valid_path,
        "--store_dir", req.results_path,
        "--device_ids", *device_ids,
        "--num_workers", str(req.num_workers),
        "--extension", req.extension,
        "--metrics", *metrics,
    ]
    if req.pin_memory:
        args.append("--pin_memory")
    if req.use_tta:
        args.append("--use_tta")

    log_path = _make_log_path(req.results_path, "valid")
    proc = _start_process(args, log_path, "验证")
    return {"status": "started", "message": "验证已启动，请在日志文件查看进度", "pid": proc.pid, "logPath": log_path}


@router.post("/stop")
async def stop_training():
    """Stop current training task."""
    global _training_process, _training_kind
    with _training_lock:
        if not _training_process or _training_process.poll() is not None:
            _training_process = None
            _training_kind = ""
            return {"status": "idle", "message": "当前没有运行中的训练/验证任务"}
        pid = _training_process.pid
        _training_process.terminate()
        _training_process = None
        _training_kind = ""
        return {"status": "stopped", "message": f"已停止任务 PID {pid}"}


@router.get("/status")
async def training_status():
    """Get current MSST training task status."""
    if not _training_process:
        return {"running": False}
    code = _training_process.poll()
    tail = _read_log_tail(_training_log_path, 60)
    return {
        "running": code is None,
        "pid": _training_process.pid,
        "kind": _training_kind,
        "returnCode": code,
        "logPath": _training_log_path,
        "logTail": tail,
    }


@router.get("/log-tail")
async def training_log_tail(log_path: str, max_lines: int = 120):
    """Return a small tail of a MSST training/validation log for WebUI display."""
    if not log_path:
        return JSONResponse(status_code=400, content={"detail": "请提供日志路径"})
    abs_path = os.path.abspath(log_path)
    if not os.path.isfile(abs_path):
        return JSONResponse(status_code=404, content={"detail": f"日志文件不存在：{log_path}"})
    return {"logPath": abs_path, "content": _read_log_tail(abs_path, max_lines)}


@router.get("/checkpoints")
async def list_checkpoints(results_path: str):
    """List available checkpoints in the results directory."""
    checkpoints = ["None"]
    if os.path.isdir(results_path):
        for f in os.listdir(results_path):
            if f.endswith((".ckpt", ".th", ".chpt", ".pth")):
                checkpoints.append(f)
    return {"checkpoints": checkpoints}
