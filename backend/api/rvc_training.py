"""
RVC Training API Router.
Provides endpoints for the full RVC training pipeline:
preprocess, F0 extraction, feature extraction, training, and index building.
"""

import os
import json
import random
import threading
import traceback
import re
import importlib.util
from subprocess import Popen, STDOUT
from time import sleep
from fastapi import APIRouter
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
from typing import List

from rvc_config import (
    RVC_ROOT, RVC_RUNTIME_PYTHON,
    init_rvc_env, get_rvc_config, _rvc_cwd_lock,
)

router = APIRouter()

# 训练相关全局：所有当前在跑的子进程列表（含多 GPU 并行），主线程通过它来 stop。
# 注意：必须用 list 而不是单个 Popen，否则 extract-f0 / extract-feature 的多 GPU
# 路径只能停掉第一个，剩下的会变成孤儿进程。
_training_processes: list[Popen] = []
_training_running = False
_training_context: dict = {}

SR_DICT = {"32k": 32000, "40k": 40000, "48k": 48000}
VALID_F0_METHODS = {"rmvpe_gpu", "rmvpe", "pm", "harvest", "dio"}
_RVC_TRAIN_REQUIRED_MODULES = {
    "fairseq": "fairseq 声学模型依赖",
    "faiss": "faiss 特征检索",
    "pyworld": "pyworld 音高处理",
    "parselmouth": "praat-parselmouth 音高处理",
    "av": "PyAV 音频解码",
}


def _sse(data: dict) -> str:
    # Shared helper: on status=="error" events, auto-injects missing_module /
    # install_spec when the message is a ModuleNotFoundError, so the desktop
    # client can pop the one-click pip install recovery dialog.
    from services.pip_recovery import sse as _sse_with_diag
    return _sse_with_diag(data)


def _dependency_status() -> dict:
    missing = []
    modules = {}
    for module, label in _RVC_TRAIN_REQUIRED_MODULES.items():
        available = importlib.util.find_spec(module) is not None
        modules[module] = {"label": label, "available": available}
        if not available:
            missing.append(module)
    return {
        "ready": len(missing) == 0,
        "missing": missing,
        "modules": modules,
        "hint": "缺少 RVC 训练依赖，请重新执行环境安装或修复 requirements.lock 安装结果" if missing else "",
    }


def _python_executable() -> str:
    """Path to the Python interpreter that should run RVC training subprocesses."""
    if os.path.isfile(RVC_RUNTIME_PYTHON):
        return RVC_RUNTIME_PYTHON
    import sys as _sys
    return _sys.executable


def _register_training_processes(procs: list[Popen]):
    """登记当前训练步骤的子进程，stop_training 据此终止所有进程。"""
    global _training_processes
    _training_processes = list(procs)


def _clear_training_processes():
    global _training_processes
    _training_processes = []


def _set_training_context(step: str, experiment_name: str, log_path: str = ""):
    global _training_context
    _training_context = {
        "step": step,
        "experimentName": experiment_name,
        "logPath": log_path,
    }


def _clear_training_context():
    global _training_context
    _training_context = {}


def _read_log_tail(path: str, max_lines: int = 120) -> str:
    if not path or not os.path.isfile(path):
        return ""
    safe_lines = max(10, min(int(max_lines or 120), 300))
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return "".join(f.readlines()[-safe_lines:]).strip()


def _read_text_file(path: str) -> str:
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def _poll_log_file(
    log_path: str,
    done_flag: list,
    procs: list[Popen] | None = None,
    success_check=None,
    success_error: str = "任务未生成预期产物，请检查日志",
):
    last_content = ""
    while not done_flag[0]:
        content = _read_text_file(log_path)
        if content and content != last_content:
            last_content = content
            yield _sse({"status": "processing", "message": content, "progress": 50})
        sleep(1)

    content = _read_text_file(log_path)
    # Check success_check first: RVC train.py exits with os._exit(2333333) on
    # success, so a non-zero returncode alone does not indicate failure.
    if success_check is not None and success_check():
        yield _sse({"status": "done", "message": content or "任务完成", "progress": 100})
        return
    failed = [p for p in procs or [] if p.returncode not in (0, None)]
    if failed:
        codes = ", ".join(str(p.returncode) for p in failed)
        message = content or f"训练子进程异常退出，退出码：{codes}"
        if content:
            message = f"{content}\n\n训练子进程异常退出，退出码：{codes}"
        yield _sse({"status": "error", "message": message, "progress": 0})
        return
    if success_check is not None and not success_check():
        message = content or success_error
        if content:
            message = f"{content}\n\n{success_error}"
        yield _sse({"status": "error", "message": message, "progress": 0})
        return
    yield _sse({"status": "done", "message": content or "任务完成", "progress": 100})


def _spawn(args: List[str], log_path: str = "") -> Popen:
    """Spawn a Python subprocess in RVC_ROOT with arguments as a list (no shell).

    When log_path is given, the child's stdout/stderr are merged and appended to
    that file. This is essential for diagnostics: RVC train.py imports torch at
    module top level, before its own FileHandler for train.log is set up. If the
    subprocess crashes during import/CUDA init (e.g. the sm_120 'no kernel image'
    error), the traceback goes to stderr and would otherwise be lost — making it
    impossible to see why training failed. Mirrors the proven pattern in
    backend/api/training.py:_start_process.
    """
    env = os.environ.copy()
    # RVC/fairseq checkpoints are trusted local runtime assets. PyTorch 2.6+
    # defaults to weights_only=True, which breaks these legacy checkpoints in
    # child processes unless explicitly disabled.
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    kwargs: dict = {"cwd": RVC_ROOT, "shell": False, "env": env}
    log_file = None
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        log_file = open(log_path, "a", encoding="utf-8", errors="ignore")
        log_file.write(f"COMMAND: {_python_executable()} {' '.join(args)}\n\n")
        log_file.flush()
        kwargs["stdout"] = log_file
        kwargs["stderr"] = STDOUT
    proc = Popen([_python_executable(), *args], **kwargs)

    if log_file is not None:
        def _close_on_exit():
            proc.wait()
            try:
                log_file.close()
            except Exception:
                pass
        threading.Thread(target=_close_on_exit, daemon=True).start()

    return proc


def _validate_experiment_name(name: str) -> str:
    value = (name or "").strip()
    if not value:
        raise ValueError("请填写实验名称")
    if not re.fullmatch(r"[\w.-]{1,80}", value, flags=re.ASCII):
        raise ValueError("实验名称只能包含英文、数字、下划线、短横线和点，长度不超过 80")
    return value


def _validate_gpu_list(value: str, label: str) -> str:
    text = (value or "").strip()
    if not text:
        raise ValueError(f"请填写{label}")
    parts = text.split("-")
    if any(not part.isdigit() for part in parts):
        raise ValueError(f"{label}只能填写数字，并用 - 分隔，例如 0 或 0-1")
    return text


def _validate_common(sample_rate: str | None = None, version: str | None = None):
    if sample_rate is not None and sample_rate not in SR_DICT:
        raise ValueError("采样率仅支持 32k / 40k / 48k")
    if version is not None and version not in {"v1", "v2"}:
        raise ValueError("版本仅支持 v1 / v2")


def _feature_dir(log_dir: str, version: str) -> str:
    return os.path.join(log_dir, "3_feature256" if version == "v1" else "3_feature768")


def _config_template_path(sample_rate: str, version: str) -> str:
    config_version = "v1" if version == "v1" or sample_rate == "40k" else "v2"
    candidates = [
        os.path.join(RVC_ROOT, "configs", config_version, f"{sample_rate}.json"),
        os.path.join(RVC_ROOT, "configs", "inuse", config_version, f"{sample_rate}.json"),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return candidates[0]


def _stem_set(directory: str, suffix: str) -> set[str]:
    if not os.path.isdir(directory):
        return set()
    stems = set()
    for name in os.listdir(directory):
        if name.endswith(suffix):
            stems.add(name[: -len(suffix)])
    return stems


def _prepare_train_files(req: "TrainModelRequest") -> str:
    """生成 RVC train.py 必需的 filelist.txt 和实验 config.json。"""
    log_dir = os.path.join(RVC_ROOT, "logs", req.experiment_name)
    os.makedirs(log_dir, exist_ok=True)

    gt_wavs_dir = os.path.join(log_dir, "0_gt_wavs")
    feature_dir = _feature_dir(log_dir, req.version)
    if not os.path.isdir(gt_wavs_dir):
        raise ValueError("未找到预处理产物 0_gt_wavs，请先执行「处理数据」")
    if not os.path.isdir(feature_dir):
        raise ValueError("未找到特征提取产物，请先执行「提取特征」")

    names = _stem_set(gt_wavs_dir, ".wav") & _stem_set(feature_dir, ".npy")
    if req.if_f0:
        f0_dir = os.path.join(log_dir, "2a_f0")
        f0nsf_dir = os.path.join(log_dir, "2b-f0nsf")
        if not os.path.isdir(f0_dir) or not os.path.isdir(f0nsf_dir):
            raise ValueError("未找到 F0 提取产物，请先执行「提取 F0」")
        names &= _stem_set(f0_dir, ".wav.npy") & _stem_set(f0nsf_dir, ".wav.npy")

    if not names:
        raise ValueError("训练样本为空，请确认预处理、F0 和特征提取步骤已成功完成")

    rows: list[str] = []
    for name in sorted(names):
        if req.if_f0:
            rows.append(
                "|".join([
                    os.path.join(gt_wavs_dir, f"{name}.wav"),
                    os.path.join(feature_dir, f"{name}.npy"),
                    os.path.join(log_dir, "2a_f0", f"{name}.wav.npy"),
                    os.path.join(log_dir, "2b-f0nsf", f"{name}.wav.npy"),
                    str(req.spk_id),
                ])
            )
        else:
            rows.append(
                "|".join([
                    os.path.join(gt_wavs_dir, f"{name}.wav"),
                    os.path.join(feature_dir, f"{name}.npy"),
                    str(req.spk_id),
                ])
            )

    mute_root = os.path.join(RVC_ROOT, "logs", "mute")
    feature_dim = "256" if req.version == "v1" else "768"
    mute_rows = []
    if req.if_f0:
        mute_rows.append("|".join([
            os.path.join(mute_root, "0_gt_wavs", f"mute{req.sample_rate}.wav"),
            os.path.join(mute_root, f"3_feature{feature_dim}", "mute.npy"),
            os.path.join(mute_root, "2a_f0", "mute.wav.npy"),
            os.path.join(mute_root, "2b-f0nsf", "mute.wav.npy"),
            str(req.spk_id),
        ]))
    else:
        mute_rows.append("|".join([
            os.path.join(mute_root, "0_gt_wavs", f"mute{req.sample_rate}.wav"),
            os.path.join(mute_root, f"3_feature{feature_dim}", "mute.npy"),
            str(req.spk_id),
        ]))
    for row in mute_rows * 2:
        if all(os.path.exists(part) for part in row.split("|")[:-1]):
            rows.append(row)

    random.shuffle(rows)
    filelist_path = os.path.join(log_dir, "filelist.txt")
    with open(filelist_path, "w", encoding="utf-8") as f:
        f.write("\n".join(row.replace("\\", "\\\\") for row in rows))

    config_save_path = os.path.join(log_dir, "config.json")
    if not os.path.exists(config_save_path):
        template_path = _config_template_path(req.sample_rate, req.version)
        if not os.path.isfile(template_path):
            raise ValueError(f"未找到 RVC 配置模板：{template_path}")
        with open(template_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)
        with open(config_save_path, "w", encoding="utf-8") as f:
            json.dump(config_data, f, ensure_ascii=False, indent=4, sort_keys=True)
            f.write("\n")

    return filelist_path


# --- Request Models ---

class PreprocessRequest(BaseModel):
    experiment_name: str
    trainset_dir: str
    sample_rate: str = "40k"
    n_processes: int = 4

class ExtractF0Request(BaseModel):
    experiment_name: str
    n_processes: int = 4
    f0_method: str = "rmvpe_gpu"
    gpus_rmvpe: str = "0-0"

class ExtractFeatureRequest(BaseModel):
    experiment_name: str
    gpus: str = "0"
    version: str = "v2"
    if_f0: bool = True

class TrainModelRequest(BaseModel):
    experiment_name: str
    sample_rate: str = "40k"
    if_f0: bool = True
    spk_id: int = 0
    save_epoch: int = 5
    total_epoch: int = 20
    batch_size: int = 4
    gpus: str = "0"
    if_save_latest: bool = False
    if_cache_gpu: bool = False
    if_save_every_weights: bool = False
    pretrained_G: str = ""
    pretrained_D: str = ""
    version: str = "v2"

class TrainIndexRequest(BaseModel):
    experiment_name: str
    version: str = "v2"


# --- Endpoints ---

@router.post("/preprocess")
async def preprocess(req: PreprocessRequest):
    return StreamingResponse(
        _preprocess_gen(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _preprocess_gen(req: PreprocessRequest):
    global _training_running
    if _training_running:
        yield _sse({"status": "error", "message": "另一个训练任务正在运行", "progress": 0})
        return
    _training_running = True
    try:
        req.experiment_name = _validate_experiment_name(req.experiment_name)
        _validate_common(sample_rate=req.sample_rate)
        if not os.path.isdir(req.trainset_dir):
            raise ValueError(f"训练文件夹不存在：{req.trainset_dir or '未填写'}")
        if req.n_processes < 1 or req.n_processes > 64:
            raise ValueError("CPU 进程数需要在 1-64 之间")
        sr = SR_DICT.get(req.sample_rate, 40000)
        log_dir = os.path.join(RVC_ROOT, "logs", req.experiment_name)
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "preprocess.log")
        open(log_path, "w").close()
        _set_training_context("preprocess", req.experiment_name, log_path)

        config = get_rvc_config()
        args = [
            "infer/modules/train/preprocess.py",
            req.trainset_dir, str(sr), str(req.n_processes),
            log_dir, str(config.noparallel), str(config.preprocess_per),
        ]

        yield _sse({"status": "processing", "message": "Starting preprocessing...", "progress": 5})
        proc = _spawn(args, log_path)
        _register_training_processes([proc])
        done = [False]
        threading.Thread(target=lambda: (proc.wait(), done.__setitem__(0, True)), daemon=True).start()
        yield from _poll_log_file(log_path, done, [proc])
    except Exception as e:
        yield _sse({"status": "error", "message": f"{e}\n{traceback.format_exc()}", "progress": 0})
    finally:
        _training_running = False
        _clear_training_processes()


@router.post("/extract-f0")
async def extract_f0(req: ExtractF0Request):
    return StreamingResponse(
        _extract_f0_gen(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _extract_f0_gen(req: ExtractF0Request):
    global _training_running
    if _training_running:
        yield _sse({"status": "error", "message": "另一个训练任务正在运行", "progress": 0})
        return
    _training_running = True
    try:
        req.experiment_name = _validate_experiment_name(req.experiment_name)
        if req.n_processes < 1 or req.n_processes > 64:
            raise ValueError("CPU 进程数需要在 1-64 之间")
        if req.f0_method not in VALID_F0_METHODS:
            raise ValueError(f"不支持的 F0 算法：{req.f0_method}")

        # Auto-fallback: rmvpe_gpu requires CUDA; fall back to rmvpe (CPU) when unavailable.
        if req.f0_method == "rmvpe_gpu":
            try:
                import torch
                if not torch.cuda.is_available():
                    req.f0_method = "rmvpe"
            except ImportError:
                req.f0_method = "rmvpe"

        if req.f0_method == "rmvpe_gpu":
            _validate_gpu_list(req.gpus_rmvpe, "rmvpe 卡号配置")
        log_dir = os.path.join(RVC_ROOT, "logs", req.experiment_name)
        if not os.path.isdir(os.path.join(log_dir, "0_gt_wavs")):
            raise ValueError("未找到预处理产物 0_gt_wavs，请先执行「处理数据」")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "extract_f0_feature.log")
        open(log_path, "w").close()
        _set_training_context("extractF0", req.experiment_name, log_path)

        if req.f0_method != "rmvpe_gpu":
            args = [
                "infer/modules/train/extract/extract_f0_print.py",
                log_dir, str(req.n_processes), req.f0_method,
            ]
            proc = _spawn(args, log_path)
            _register_training_processes([proc])
            done = [False]
            threading.Thread(target=lambda: (proc.wait(), done.__setitem__(0, True)), daemon=True).start()
        else:
            gpus = req.gpus_rmvpe.split("-")
            leng = len(gpus)
            ps = []
            for idx, n_g in enumerate(gpus):
                args = [
                    "infer/modules/train/extract/extract_f0_rmvpe.py",
                    str(leng), str(idx), n_g, log_dir, "1",
                ]
                ps.append(_spawn(args, log_path))
            _register_training_processes(ps)
            done = [False]
            def wait_all():
                for p in ps:
                    p.wait()
                done[0] = True
            threading.Thread(target=wait_all, daemon=True).start()

        yield _sse({"status": "processing", "message": "Extracting F0...", "progress": 10})
        yield from _poll_log_file(log_path, done, _training_processes)
    except Exception as e:
        yield _sse({"status": "error", "message": f"{e}\n{traceback.format_exc()}", "progress": 0})
    finally:
        _training_running = False
        _clear_training_processes()


@router.post("/extract-feature")
async def extract_feature(req: ExtractFeatureRequest):
    return StreamingResponse(
        _extract_feature_gen(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _extract_feature_gen(req: ExtractFeatureRequest):
    global _training_running
    if _training_running:
        yield _sse({"status": "error", "message": "另一个训练任务正在运行", "progress": 0})
        return
    _training_running = True
    try:
        req.experiment_name = _validate_experiment_name(req.experiment_name)
        _validate_common(version=req.version)
        req.gpus = _validate_gpu_list(req.gpus, "GPU 卡号")
        log_dir = os.path.join(RVC_ROOT, "logs", req.experiment_name)
        if not os.path.isdir(os.path.join(log_dir, "0_gt_wavs")):
            raise ValueError("未找到预处理产物 0_gt_wavs，请先执行「处理数据」")
        log_path = os.path.join(log_dir, "extract_f0_feature.log")
        open(log_path, "w").close()
        _set_training_context("extractFeature", req.experiment_name, log_path)
        gpus = req.gpus.split("-")
        leng = len(gpus)
        ps = []
        for idx, n_g in enumerate(gpus):
            args = [
                "infer/modules/train/extract_feature_print.py",
                f"cuda:{n_g}", str(leng), str(idx),
                log_dir, req.version,
                "1" if req.if_f0 else "0",
            ]
            ps.append(_spawn(args, log_path))
        _register_training_processes(ps)
        done = [False]
        def wait_all():
            for p in ps:
                p.wait()
            done[0] = True
        threading.Thread(target=wait_all, daemon=True).start()
        yield from _poll_log_file(log_path, done, ps)
    except Exception as e:
        yield _sse({"status": "error", "message": f"{e}\n{traceback.format_exc()}", "progress": 0})
    finally:
        _training_running = False
        _clear_training_processes()


@router.post("/start")
async def start_training(req: TrainModelRequest):
    return StreamingResponse(
        _train_model_gen(req),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _train_model_gen(req: TrainModelRequest):
    global _training_running
    if _training_running:
        yield _sse({"status": "error", "message": "另一个训练任务正在运行", "progress": 0})
        return
    _training_running = True
    try:
        req.experiment_name = _validate_experiment_name(req.experiment_name)
        _validate_common(sample_rate=req.sample_rate, version=req.version)
        req.gpus = _validate_gpu_list(req.gpus, "GPU 卡号")
        if req.total_epoch < 1:
            raise ValueError("总轮数必须大于 0")
        if req.save_epoch < 1:
            raise ValueError("保存频率必须大于 0")
        if req.batch_size < 1:
            raise ValueError("Batch Size 必须大于 0")
        # Pre-flight: verify pretrained model files exist before spawning train.py.
        # Users who select 32k/48k sample rate need corresponding pretrained models;
        # if the manifest download was incomplete or the user is on an older install,
        # provide a clear error instead of a cryptic FileNotFoundError deep in train.py.
        for _label, _rel_path in [("生成器 (G)", req.pretrained_G), ("判别器 (D)", req.pretrained_D)]:
            if _rel_path:  # skip if user deliberately passed empty string (no pretrained)
                _abs_path = os.path.join(RVC_ROOT, _rel_path)
                if not os.path.isfile(_abs_path):
                    yield _sse({
                        "status": "error",
                        "message": (
                            f"缺少预训练权重文件（{_label}）：{_rel_path}\n"
                            f"请前往「环境管理」页面重新检验/下载所需模型，"
                            f"或在训练设置中将采样率改为 40k（已内置权重）。"
                        ),
                        "progress": 0,
                    })
                    return

        log_dir = os.path.join(RVC_ROOT, "logs", req.experiment_name)
        filelist_path = _prepare_train_files(req)
        log_path = os.path.join(log_dir, "train.log")
        open(log_path, "w").close()
        _set_training_context("train", req.experiment_name, log_path)
        args = [
            "infer/modules/train/train.py",
            "-e", req.experiment_name,
            "-sr", req.sample_rate,
            "-f0", "1" if req.if_f0 else "0",
            "-bs", str(req.batch_size),
            "-g", req.gpus,
            "-te", str(req.total_epoch),
            "-se", str(req.save_epoch),
            "-pg", req.pretrained_G,
            "-pd", req.pretrained_D,
            "-l", "1" if req.if_save_latest else "0",
            "-c", "1" if req.if_cache_gpu else "0",
            "-sw", "1" if req.if_save_every_weights else "0",
            "-v", req.version,
        ]

        yield _sse({"status": "processing", "message": f"已生成训练清单：{filelist_path}\nStarting training...", "progress": 5})
        proc = _spawn(args, log_path)
        _register_training_processes([proc])
        done = [False]
        threading.Thread(target=lambda: (proc.wait(), done.__setitem__(0, True)), daemon=True).start()
        final_weight = os.path.join(RVC_ROOT, "assets", "weights", f"{req.experiment_name}.pth")

        def training_succeeded() -> bool:
            log_text = _read_text_file(log_path)
            return os.path.isfile(final_weight) or "Training is done. The program is closed." in log_text

        yield from _poll_log_file(
            log_path,
            done,
            [proc],
            success_check=training_succeeded,
            success_error="训练进程已退出，但未生成最终模型文件。请检查控制台日志或降低训练参数后重试。",
        )
    except Exception as e:
        yield _sse({"status": "error", "message": f"{e}\n{traceback.format_exc()}", "progress": 0})
    finally:
        _training_running = False
        _clear_training_processes()


@router.post("/index")
async def train_index(req: TrainIndexRequest):
    init_rvc_env()
    async with _rvc_cwd_lock:
        original_cwd = os.getcwd()
        os.chdir(RVC_ROOT)
        try:
            req.experiment_name = _validate_experiment_name(req.experiment_name)
            _validate_common(version=req.version)
            log_dir = os.path.join(RVC_ROOT, "logs", req.experiment_name)
            feature_dir = _feature_dir(log_dir, req.version)
            if not os.path.isdir(feature_dir):
                return JSONResponse(status_code=400, content={"detail": "请先进行特征提取"})

            import numpy as np

            npys = []
            for name in sorted(os.listdir(feature_dir)):
                if name.endswith(".npy"):
                    phone = np.load(os.path.join(feature_dir, name))
                    npys.append(phone)

            if not npys:
                return JSONResponse(status_code=400, content={"detail": "未找到特征文件，请重新执行「提取特征」"})

            try:
                import faiss
            except ModuleNotFoundError:
                return JSONResponse(status_code=500, content={"detail": "缺少 faiss 依赖，无法建立索引。请确认 RVC 运行环境已完整安装"})

            big_npy = np.concatenate(npys, 0)
            n_ivf = max(1, min(int(16 * np.sqrt(big_npy.shape[0])), big_npy.shape[0] // 39))
            index = faiss.index_factory(256 if req.version == "v1" else 768, f"IVF{n_ivf},Flat")
            index.train(big_npy)
            index.add(big_npy)

            index_path = os.path.join(RVC_ROOT, "logs", req.experiment_name,
                                      f"added_IVF{n_ivf}_Flat_nprobe_1_{req.experiment_name}_{req.version}.index")
            faiss.write_index(index, index_path)
            return {"status": "ok", "message": f"索引已保存：{index_path}"}
        except Exception as e:
            return JSONResponse(status_code=500, content={"detail": str(e)})
        finally:
            os.chdir(original_cwd)


@router.post("/stop")
async def stop_training():
    global _training_running
    terminated = 0
    for p in list(_training_processes):
        try:
            if p.poll() is None:
                p.terminate()
                terminated += 1
        except Exception:
            pass
    _training_running = False
    _clear_training_processes()
    _clear_training_context()
    return {"status": "stopped", "terminated": terminated}


@router.get("/status")
async def get_training_status():
    log_path = _training_context.get("logPath", "")
    return {
        "running": _training_running,
        **_training_context,
        "logTail": _read_log_tail(log_path, 120) if log_path else "",
        "dependencies": _dependency_status(),
    }


@router.get("/log/{experiment_name}")
async def get_training_log(experiment_name: str):
    experiment_name = _validate_experiment_name(experiment_name)
    log_dir = os.path.join(RVC_ROOT, "logs", experiment_name)
    for log_name in ["train.log", "preprocess.log", "extract_f0_feature.log"]:
        log_path = os.path.join(log_dir, log_name)
        if os.path.isfile(log_path):
            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                return {"log_file": log_name, "content": f.read()}
    return {"log_file": "", "content": ""}
