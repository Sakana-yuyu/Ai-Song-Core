"""
Cover Song API routes (filesystem-backed, no database).

任务的真值来自 results/cover/{task_id}/task.json。本文件只做：
1. HTTP 入口（upload / start / fork / stop / status / delete / groups / ui-state）
2. SSE 流式推进 + 调 services.cover_repository 写盘
3. 维护内存里的 stop_event（不持久化）
"""

from __future__ import annotations

import os
import json
import time
import asyncio
import hashlib
import shutil
import re
import logging
import subprocess
from typing import Optional

from fastapi import APIRouter, UploadFile, File, Form
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel

from services.cover_pipeline import run_cover_pipeline
from services import cover_repository as repo

router = APIRouter()
log = logging.getLogger("msst.cover")

# 进程内"哪些 task 当前在跑"的登记表 —— 仅用于 abort-running 找出活跃任务。
# 进程重启时自然清空；task["_stop_event"] 仍然挂在 task dict 里。
_running_tasks: set[str] = set()

# 视频扩展名清单：上传时自动用 ffmpeg 提取音轨为 wav，避免后续 pipeline
# 中 soundfile.read / librosa.load 处理视频容器时失败。
VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv", ".ts", ".m4v"}


def _extract_audio_from_video(src_path: str, dst_wav_path: str) -> None:
    """用 ffmpeg 把视频中的音轨提取为 PCM 16-bit 44.1kHz 立体声 WAV。

    依赖 ffmpeg 在 PATH 中可用（rvc_config.init_rvc_env 已把 RVC 目录
    加入 PATH）。提取失败时抛 RuntimeError，上层会返回 500 + detail。
    """
    cmd = [
        "ffmpeg", "-y", "-i", src_path,
        "-vn",                  # 丢弃视频流
        "-acodec", "pcm_s16le", # 16-bit PCM
        "-ar", "44100",         # 44.1kHz
        "-ac", "2",             # 立体声
        dst_wav_path,
    ]
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
    except FileNotFoundError as e:
        raise RuntimeError("ffmpeg 未安装或未加入 PATH，无法处理视频文件") from e
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-6:]
        raise RuntimeError(
            f"ffmpeg 提取音频失败 (exit={proc.returncode}): " + " | ".join(tail)
        )
    if not os.path.isfile(dst_wav_path) or os.path.getsize(dst_wav_path) == 0:
        raise RuntimeError("ffmpeg 未生成有效的音频文件")


# ────────────────────────── Pydantic ──────────────────────────

class CoverStartRequest(BaseModel):
    task_id: str
    input_path: str
    inference_device: str = "auto"  # 'auto' | 'cpu'
    separation_type: str = "vr"  # 'msst' | 'vr' | 'preset'
    msst_model: str = ""
    msst_category: str = ""
    vr_model: str = ""
    vr_window_size: int = 512
    vr_aggression: int = 5
    preset_name: str = ""  # separation_type=='preset' 时必填，对应预设文件名
    preset_kind: str = "legacy"  # 'legacy' | 'configui'
    rvc_model: str = ""
    rvc_index: str = ""
    rvc_pitch: int = 0
    rvc_index_ratio: float = 0.75
    rvc_f0_method: str = "rmvpe"
    rvc_filter_radius: int = 3
    rvc_resample_sr: int = 0
    rvc_rms_mix_rate: float = 0.25
    rvc_protect: float = 0.33
    vocal_volume: float = 1.0
    instrumental_volume: float = 1.0
    output_format: str = "wav"
    parent_task_id: Optional[str] = None
    name: Optional[str] = None
    # configui 推理：每个主人声节点的 RVC 模型 + 参数（preset_kind=='configui' 时使用）
    # [{node_id, stem, rvc_model, params: {pitch, f0_method, index_ratio, index_file, rms_mix_rate, protect}}]
    configui_bindings: list[dict] = []


class CoverForkRequest(BaseModel):
    parent_task_id: str
    new_task_id: str
    config: CoverStartRequest


class UiStateBody(BaseModel):
    active_task_id: Optional[str] = None
    expanded_groups: list[str] = []


class RenameArtifactBody(BaseModel):
    """重命名产物文件：根据旧绝对路径找到该文件，改名为同目录下的 new_name，
    同时把 task.json 里所有指向旧路径的 artifacts 与 nodeProgress 里的 path 一起改掉。"""
    old_path: str
    new_name: str  # 仅文件名（含扩展名）；不允许带路径分隔符


# ────────────────────────── 公用工具 ──────────────────────────

_VERSION_SUFFIX_RE = re.compile(r"\s*\(v\d+\)$")


def _strip_version_suffix(name: str) -> str:
    return _VERSION_SUFFIX_RE.sub("", name or "")


def _new_task_skeleton(*, task_id: str, name: str, parent_task_id: Optional[str],
                       group_id: Optional[str], version: int, config: dict) -> dict:
    """构造新任务的内存结构（待 save_task）。"""
    return {
        "task_id": task_id,
        "name": name,
        "group_id": group_id or task_id,
        "parent_task_id": parent_task_id,
        "version": version,
        "status": "idle",
        "note": None,
        "created_at": time.time(),
        "updated_at": time.time(),
        "config": config,
        "input_path": None,
        "fingerprints": {},
        "artifacts": {},
        "artifacts_meta": {},
    }


# ────────────────────────── Routes ──────────────────────────

@router.get("/rvc/models")
async def list_rvc_models():
    from rvc_config import list_rvc_models as _list, list_rvc_indices as _list_idx
    return {"models": _list(), "indices": _list_idx()}


@router.post("/upload")
async def upload_audio(file: UploadFile = File(...), task_id: str = Form(...)):
    """上传源音频；同时落首份 task.json（status=idle）。

    保留原始文件名（仅过滤掉 Windows/Posix 都不允许的字符），方便前端在头节点
    上直接显示用户拖入的文件名，而不是被强行重命名为 input.xxx。
    重新上传同一任务时会清掉旧音频，避免任务目录残留。
    """
    raw_name = file.filename or "audio.wav"
    base, ext = os.path.splitext(os.path.basename(raw_name))
    if not ext:
        ext = ".wav"
    # 过滤路径分隔符与 Windows 保留字符；保底用 "audio"
    safe_base = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", base).strip().strip(".") or "audio"
    safe_name = safe_base + ext

    dest_dir = repo.ensure_task_dir(task_id)
    dest_path = os.path.join(dest_dir, safe_name)

    # 清掉同任务此前上传过的源音频（包括旧版本固定命名 input.* 与上一次的真名文件），
    # 避免任务目录里堆叠多份音频。task.json 等其它文件保留。
    try:
        prev = repo.get_task(task_id)
        prev_path = (prev or {}).get("input_path")
        if prev_path and os.path.isfile(prev_path) and os.path.abspath(prev_path) != os.path.abspath(dest_path):
            try:
                os.remove(prev_path)
            except OSError:
                pass
        for entry in os.listdir(dest_dir):
            full = os.path.join(dest_dir, entry)
            if not os.path.isfile(full):
                continue
            if entry == repo.TASK_FILENAME or entry == safe_name:
                continue
            stem, _ = os.path.splitext(entry)
            if stem == "input":
                try:
                    os.remove(full)
                except OSError:
                    pass
    except OSError:
        pass

    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # 视频文件：用 ffmpeg 提取音轨为 wav，删除原视频文件；后续
    # input_path / input_hash 都基于提取后的 wav 进行计算。
    if ext.lower() in VIDEO_EXTS:
        wav_name = (safe_base or "audio") + ".wav"
        wav_path = os.path.join(dest_dir, wav_name)
        try:
            log.info("[cover.upload] extracting audio from video: %s -> %s", dest_path, wav_path)
            _extract_audio_from_video(dest_path, wav_path)
        except RuntimeError as e:
            # 清理半成品
            for p in (dest_path, wav_path):
                if os.path.isfile(p):
                    try: os.remove(p)
                    except OSError: pass
            return JSONResponse(status_code=500, content={"detail": str(e)})
        # 提取成功：删原视频，dest_path 指向 wav
        try: os.remove(dest_path)
        except OSError: pass
        dest_path = wav_path
        ext = ".wav"
        safe_name = wav_name

    # 计算文件的 SHA256 哈希值
    h = hashlib.sha256()
    try:
        with open(dest_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        file_hash = h.hexdigest()
    except Exception:
        file_hash = ""

    # 已存在则只更新 input_path（多次上传），否则建新骨架
    task = repo.get_task(task_id)
    if task is None:
        task = _new_task_skeleton(
            task_id=task_id,
            name=safe_base or "翻唱任务",
            parent_task_id=None,
            group_id=task_id,
            version=1,
            config={},  # 上传时尚未提交 config
        )
    
    # 核心判断：如果上传的音源哈希值与原先不一致，作为一个全新的父节点
    # 检查是否已有 input_hash 或者父任务音频哈希不一致
    is_new_parent = False
    if "input_hash" in task and task["input_hash"] and task["input_hash"] != file_hash:
        is_new_parent = True
    elif task.get("parent_task_id"):
        parent_task = repo.get_task(task["parent_task_id"])
        if parent_task and parent_task.get("input_hash") and parent_task.get("input_hash") != file_hash:
            is_new_parent = True

    if is_new_parent:
        # 重置为父节点
        task["parent_task_id"] = None
        task["group_id"] = task_id
        task["version"] = 1
        # 清掉因为更换音源而失效的已有产物
        task["artifacts"] = {}
        task["artifacts_meta"] = {}
        task["fingerprints"] = {}
        # 更新任务名称为新上传的音源名称
        task["name"] = safe_base or "翻唱任务"

    task["input_path"] = dest_path
    task["input_hash"] = file_hash
    repo.save_task(task)

    return {"task_id": task_id, "input_path": dest_path, "input_hash": file_hash}


@router.get("/groups")
async def list_groups():
    return {"groups": repo.list_groups()}


@router.get("/ui-state")
async def get_ui_state():
    return repo.load_ui_state()


@router.post("/ui-state")
async def set_ui_state(body: UiStateBody):
    repo.save_ui_state(body.model_dump())
    return {"status": "ok"}


@router.post("/start")
async def start_cover(req: CoverStartRequest):
    if not os.path.isfile(req.input_path):
        return JSONResponse(status_code=400, content={"detail": f"输入文件不存在: {req.input_path}"})

    task = repo.get_task(req.task_id)
    if task is None:
        # 没有上传记录：
        # - 无 parent_task_id：按根任务创建
        # - 有 parent_task_id：按派生任务创建，继承父任务 group/version
        parent = repo.get_task(req.parent_task_id) if req.parent_task_id else None
        if req.parent_task_id and parent is not None:
            group_id = parent.get("group_id") or parent["task_id"]
            version = repo.next_version_in_group(group_id)
            base_root = _strip_version_suffix(parent.get("name") or "翻唱任务")
            task_name = req.name or f"{base_root} (v{version})"
        else:
            group_id = req.task_id
            version = 1
            task_name = req.name or "翻唱任务"
        task = _new_task_skeleton(
            task_id=req.task_id,
            name=task_name,
            parent_task_id=req.parent_task_id,
            group_id=group_id,
            version=version,
            config=req.model_dump(),
        )
    else:
        # 已存在：更新 config / name；保留 group/version/parent
        if req.name:
            task["name"] = req.name
        task["config"] = req.model_dump()

    task["input_path"] = req.input_path
    task["status"] = "running"
    task["note"] = None
    task["_stop_event"] = asyncio.Event()
    repo.save_task(task)

    # 派生但未走 fork 接口（兼容旧前端流程）：从父任务取 prev_cache
    prev_cache = _build_prev_cache(task)

    return StreamingResponse(
        _run_stream(req, task, prev_cache),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/fork")
async def fork_task(req: CoverForkRequest):
    parent = repo.get_task(req.parent_task_id)
    if parent is None:
        return JSONResponse(status_code=404, content={"detail": "父任务不存在"})
    if not os.path.isfile(req.config.input_path):
        return JSONResponse(status_code=400, content={"detail": f"输入文件不存在: {req.config.input_path}"})

    group_id = parent["group_id"]
    version = repo.next_version_in_group(group_id)
    base_root = _strip_version_suffix(parent.get("name") or "翻唱任务")
    new_name = req.config.name or f"{base_root} (v{version})"

    cfg_dict = req.config.model_copy(update={
        "task_id": req.new_task_id,
        "input_path": req.config.input_path,
        "parent_task_id": req.parent_task_id,
        "name": new_name,
    }).model_dump()

    task = _new_task_skeleton(
        task_id=req.new_task_id,
        name=new_name,
        parent_task_id=req.parent_task_id,
        group_id=group_id,
        version=version,
        config=cfg_dict,
    )
    task["input_path"] = req.config.input_path
    task["status"] = "running"
    task["_stop_event"] = asyncio.Event()
    repo.save_task(task)

    prev_cache = {
        "fingerprints": parent.get("fingerprints") or {},
        "artifacts": parent.get("artifacts") or {},
    }

    cfg = req.config.model_copy(update={
        "task_id": req.new_task_id,
        "parent_task_id": req.parent_task_id,
        "name": new_name,
    })

    return StreamingResponse(
        _run_stream(cfg, task, prev_cache),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _build_prev_cache(task: dict) -> Optional[dict]:
    """按当前任务的祖系决定 prev_cache：
    - 自身已有 fingerprints + artifacts：用自己的（同 task_id 重跑场景）
    - 否则若有 parent_task_id：取父任务的
    - 都没有：None
    """
    if task.get("fingerprints"):
        return {
            "fingerprints": task.get("fingerprints") or {},
            "artifacts": task.get("artifacts") or {},
        }
    parent_id = task.get("parent_task_id")
    if parent_id:
        parent = repo.get_task(parent_id)
        if parent:
            return {
                "fingerprints": parent.get("fingerprints") or {},
                "artifacts": parent.get("artifacts") or {},
            }
    return None


# ────────────────────────── SSE 推进 ──────────────────────────

async def _run_stream(req: CoverStartRequest, task: dict, prev_cache: Optional[dict]):
    parent_id = task.get("parent_task_id")
    parent = repo.get_task(parent_id) if parent_id else None
    parent_meta = (parent or {}).get("artifacts_meta", {}) if parent else {}

    _running_tasks.add(task["task_id"])
    try:
        async for chunk in run_cover_pipeline(
            task_id=task["task_id"],
            input_path=req.input_path,
            separation_type=req.separation_type,
            msst_model=req.msst_model,
            msst_category=req.msst_category,
            vr_model=req.vr_model,
            vr_window_size=req.vr_window_size,
            vr_aggression=req.vr_aggression,
            rvc_model=req.rvc_model,
            rvc_index=req.rvc_index,
            rvc_pitch=req.rvc_pitch,
            rvc_index_ratio=req.rvc_index_ratio,
            rvc_f0_method=req.rvc_f0_method,
            rvc_filter_radius=req.rvc_filter_radius,
            rvc_resample_sr=req.rvc_resample_sr,
            rvc_rms_mix_rate=req.rvc_rms_mix_rate,
            rvc_protect=req.rvc_protect,
            vocal_volume=req.vocal_volume,
            instrumental_volume=req.instrumental_volume,
            output_format=req.output_format,
            inference_device=req.inference_device,
            stop_event=task["_stop_event"],
            prev_cache=prev_cache,
            preset_name=req.preset_name,
            preset_kind=req.preset_kind,
            configui_bindings=req.configui_bindings,
            task_name=task.get("name") or "",
        ):
            await _persist_event_to_task(task, chunk, parent_id=parent_id, parent_meta=parent_meta)
            yield chunk

        # generator 正常跑完时：仅当流水线确实发出过 stage 0 finished
        # 才落 done；中途 yield failed/stopped 提前 return 的情况下，
        # _persist_event_to_task 已经把 status 同步过去，这里不再覆盖。
        if task["status"] == "running":
            # 兜底：未发 stage0 finished 但又没失败 / 停止信号 → 视为异常完成
            task["status"] = "failed"
            task["note"] = task.get("note") or "流水线异常退出（未发出 finished 事件）"
            await repo.save_task_async(task)
    except Exception as e:
        yield f"data: {json.dumps({'stage': 0, 'status': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"
        task["status"] = "failed"
        task["note"] = str(e)
        await repo.save_task_async(task)
    finally:
        task.pop("_stop_event", None)
        _running_tasks.discard(task["task_id"])


async def _persist_event_to_task(task: dict, sse_chunk: str, *, parent_id: Optional[str],
                                  parent_meta: dict):
    """从 SSE 行中解析阶段产物 + fingerprint 写入 task；命中 skipped 时把
    父任务的源文件硬链接到当前任务目录（保证子任务自包含）。
    """
    if not sse_chunk.startswith("data: "):
        return
    try:
        payload = json.loads(sse_chunk[6:].strip())
    except Exception:
        return

    stage = payload.get("stage")
    status = payload.get("status")
    fp = payload.get("fingerprint")
    new_arts = payload.get("artifacts") or {}
    should_save_progress = False

    if isinstance(stage, int):
        task["current_stage"] = stage
        if payload.get("progress") is not None:
            try:
                task["current_progress"] = max(0, min(100, int(payload.get("progress"))))
            except (TypeError, ValueError):
                task["current_progress"] = 0
        if payload.get("message") is not None:
            task["current_message"] = payload.get("message") or ""
        should_save_progress = status in ("running", "flow_init") or payload.get("sub_stage") is not None

    if stage in (1, 2, 3) and fp and status in ("done", "skipped"):
        task.setdefault("fingerprints", {})[f"stage{stage}"] = fp

    for k, src_abs in new_arts.items():
        if not src_abs:
            continue
        if status == "skipped":
            # 来源任务（origin）：父任务对该 key 的 origin 链上的根
            origin = parent_meta.get(k, {}).get("origin", "self")
            origin_task = parent_id if origin == "self" else origin or parent_id
            # 把跨任务文件硬链接到本任务目录的标准位置
            new_abs = repo.link_artifact_into_task(task["task_id"], k, src_abs, origin=origin_task or "")
            repo.upsert_artifact(task["task_id"], k, new_abs, origin=origin_task or parent_id or "self")
        elif status == "done":
            repo.upsert_artifact(task["task_id"], k, src_abs, origin="self")

    # 把 configui 多主人声调度的产物清单（main_vocals / other_tracks）落到 task，
    # 供前端任务详情浮窗展示并支持点击播放/下载/重命名。
    cu_out = payload.get("configui_outputs")
    if isinstance(cu_out, dict):
        task["configui_outputs"] = cu_out

    if stage == 0 and status == "finished":
        if isinstance(payload.get("fingerprints"), dict):
            task["fingerprints"] = payload["fingerprints"]
        # 流水线明确通报"全部完成" → 这是唯一应该把 task 标 done 的路径
        task["status"] = "done"

    # 阶段事件中的失败/停止信号必须立即同步到 task.status，
    # 否则 generator 结束后 _run_stream 末尾的 `if status=='running': status='done'`
    # 会把失败任务错误地落库为 done。
    if status == "failed":
        task["status"] = "failed"
        task["note"] = payload.get("message") or task.get("note")
    elif status == "stopped":
        task["status"] = "stopped"
    elif stage == 0 and status == "error":
        task["status"] = "failed"
        task["note"] = payload.get("message") or task.get("note")

    if status in ("done", "skipped", "failed", "stopped"):
        await repo.save_task_async(task)
    elif stage == 0 and status in ("finished", "error"):
        await repo.save_task_async(task)
    elif should_save_progress:
        await repo.save_task_async(task)


# ────────────────────────── 状态控制 ──────────────────────────

@router.post("/{task_id}/stop")
async def stop_cover(task_id: str):
    task = repo.get_task(task_id)
    if not task:
        return JSONResponse(status_code=404, content={"detail": "任务不存在"})
    ev = task.get("_stop_event")
    if ev is not None:
        ev.set()
    task["status"] = "stopped"
    await repo.save_task_async(task)
    return {"status": "stopped"}


@router.get("/{task_id}/status")
async def get_status(task_id: str):
    task = repo.get_task(task_id)
    if not task:
        return JSONResponse(status_code=404, content={"detail": "任务不存在"})
    return repo.task_meta(task)


@router.post("/abort-running")
async def abort_running():
    """中止本进程内所有正在跑的任务并删除其目录。

    用于前端关闭/刷新页面时（通过 navigator.sendBeacon）触发清理。
    已完成 / 失败 / 停止 的旧任务不受影响 —— 只动 _running_tasks 里登记的活任务。

    时序：先 set stop_event 让 pipeline 主动退出 → 再轮询等待 _running_tasks
    清空（最多 5 秒）→ 最后才删除目录，避免在线程仍在写文件时把目录删掉。
    """
    targets = list(_running_tasks)
    aborted: list[str] = []

    # 1. 先 set 所有 stop_event，让 pipeline 主动退出
    for tid in targets:
        task = repo.get_task(tid)
        if task is None:
            continue
        ev = task.get("_stop_event")
        if ev is not None:
            try:
                ev.set()
            except Exception:
                pass

    # 2. 轮询等待 pipeline 响应停止信号（最多 5s）
    deadline = asyncio.get_event_loop().time() + 5.0
    while asyncio.get_event_loop().time() < deadline:
        if not any(t in _running_tasks for t in targets):
            break
        await asyncio.sleep(0.2)

    # 3. 删除目录（含部分产物）。删之前从内存里也踢掉。
    for tid in targets:
        try:
            repo.delete_task(tid)
            aborted.append(tid)
        except Exception:
            pass
        _running_tasks.discard(tid)

    return {"status": "ok", "aborted": aborted}


@router.delete("/{task_id}")
async def delete_task(task_id: str):
    """删除任务：硬链接的天然好处——其它任务对同 inode 的硬链接仍有效，无需迁移。"""
    repo.delete_task(task_id)
    _running_tasks.discard(task_id)
    return {"status": "deleted"}


@router.delete("/{task_id}/audio")
async def delete_task_audio(task_id: str):
    """物理删除源音频（input_path）并在 task.json 中清空。
    重新重置其 parent_task_id、group_id、artifacts 等相关字段。
    """
    task = repo.get_task(task_id)
    if not task:
        return JSONResponse(status_code=404, content={"detail": "任务不存在"})

    # 获取当前 input_path 并安全删除
    prev_path = task.get("input_path")
    if prev_path and os.path.isfile(prev_path):
        try:
            os.remove(prev_path)
            log.info("[cover.delete_audio] deleted audio file: %s", prev_path)
        except OSError as e:
            log.warning("[cover.delete_audio] failed to remove file %s: %s", prev_path, e)

    # 在 task.json 骨架中将音源信息和产物全部重置
    task["input_path"] = ""
    task["input_hash"] = ""
    task["parent_task_id"] = None
    task["group_id"] = task_id
    task["version"] = 1
    task["artifacts"] = {}
    task["artifacts_meta"] = {}
    task["fingerprints"] = {}
    task["name"] = "翻唱任务"
    repo.save_task(task)

    return {"status": "ok", "task_id": task_id}


@router.post("/{task_id}/rename-artifact")
async def rename_artifact(task_id: str, body: RenameArtifactBody):
    """对任务目录内的产物文件进行重命名（同目录），并把 task.json 中
    artifacts / artifacts_meta / configui_outputs（如有）里指向旧路径的字段一起更新。
    """
    task = repo.get_task(task_id)
    if not task:
        return JSONResponse(status_code=404, content={"detail": "任务不存在"})

    old_path = body.old_path
    new_name = (body.new_name or "").strip()
    if not new_name or "/" in new_name or "\\" in new_name or "\x00" in new_name or new_name in (".", ".."):
        return JSONResponse(status_code=400, content={"detail": "新文件名非法"})
    if not os.path.isabs(old_path) or not os.path.isfile(old_path):
        return JSONResponse(status_code=400, content={"detail": f"原文件不存在: {old_path}"})

    # 安全闸：只允许重命名当前任务目录下的文件
    abs_task_dir = os.path.abspath(repo.task_dir(task_id))
    abs_old = os.path.abspath(old_path)
    try:
        if os.path.commonpath([abs_old, abs_task_dir]) != abs_task_dir:
            return JSONResponse(status_code=400, content={"detail": "只允许重命名任务目录下的产物"})
    except ValueError:
        return JSONResponse(status_code=400, content={"detail": "路径检查失败（跨盘）"})

    # 保留扩展名：若用户没带扩展名，自动补全旧扩展名
    old_ext = os.path.splitext(abs_old)[1]
    new_ext = os.path.splitext(new_name)[1]
    if not new_ext and old_ext:
        new_name = new_name + old_ext

    new_path = os.path.join(os.path.dirname(abs_old), new_name)
    if os.path.exists(new_path):
        return JSONResponse(status_code=409, content={"detail": f"目标已存在：{new_name}"})

    try:
        os.rename(abs_old, new_path)
    except OSError as e:
        return JSONResponse(status_code=500, content={"detail": f"重命名失败：{e}"})

    # 更新 task.json：扫所有 artifacts、artifacts_meta、configui_outputs.*.path 等字段
    arts = task.get("artifacts") or {}
    for k, v in list(arts.items()):
        if isinstance(v, str) and os.path.abspath(v) == abs_old:
            arts[k] = new_path

    meta = task.get("artifacts_meta") or {}
    for _k, info in list(meta.items()):
        if not isinstance(info, dict):
            continue
        rel = info.get("path")
        if rel:
            cand = os.path.abspath(os.path.join(abs_task_dir, rel))
            if cand == abs_old:
                info["path"] = os.path.relpath(new_path, abs_task_dir).replace("\\", "/")

    cu = task.get("configui_outputs") or {}
    for sub in ("main_vocals", "other_tracks"):
        for it in (cu.get(sub) or []):
            if isinstance(it, dict) and isinstance(it.get("path"), str):
                if os.path.abspath(it["path"]) == abs_old:
                    it["path"] = new_path

    task["artifacts"] = arts
    task["artifacts_meta"] = meta
    task["configui_outputs"] = cu
    repo.save_task(task)
    return {"status": "ok", "new_path": new_path}
