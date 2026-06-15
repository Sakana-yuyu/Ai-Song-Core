"""
Cover task repository: 文件系统作为唯一事实来源（filesystem-of-truth）。

布局：
  results/cover/
    {task_id}/
      task.json
      input.{ext}
      stage1/...
      stage2/...
      stage3/...
    ui_state.json

每个 task.json 自描述任务元数据 + 各阶段产物相对路径。启动时扫描磁盘
重建内存缓存；写入采用 tmp + os.replace 原子 rename。

不引入数据库。任务组（group）只是 task.group_id 的虚拟聚合。
跨任务产物复用使用硬链接（os.link），跨卷不支持时自动降级为 shutil.copy2。
"""

from __future__ import annotations

import os
import json
import time
import shutil
import logging
import asyncio
from typing import Optional, Iterable

log = logging.getLogger("msst.cover.repo")

SCHEMA_VERSION = 1
# 使用 __file__ 定位 backend/ 根目录，避免依赖 CWD（MSST/RVC 的 chdir 会改变工作目录）
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COVER_BASE = os.path.join(_BACKEND_DIR, "results", "cover")
UI_STATE_PATH = os.path.join(COVER_BASE, "ui_state.json")
TASK_FILENAME = "task.json"

# 产物 key → 阶段子目录（用于 relink/copy 时定位目标位置）
ARTIFACT_STAGE_DIR = {
    "vocals": "stage1",
    "instrumental": "stage1",
    "converted_vocals": "stage2",
    "final": "stage3",
}

# 内存缓存：task_id -> task dict（与 task.json 同结构 + 运行时附加字段）
# 运行时附加字段：
#   _stop_event: asyncio.Event  仅 status=running 期间存在
_tasks: dict[str, dict] = {}

# 每个 task 一把锁，保护 task.json 的并发写
_task_locks: dict[str, asyncio.Lock] = {}


# ────────────────────────── 路径工具 ──────────────────────────

def task_dir(task_id: str) -> str:
    """返回任务目录的绝对路径（不保证存在）。"""
    return os.path.join(COVER_BASE, task_id)


def ensure_task_dir(task_id: str) -> str:
    d = task_dir(task_id)
    os.makedirs(d, exist_ok=True)
    return d


def _abs_artifact_path(task_id: str, rel_path: str) -> str:
    return os.path.join(task_dir(task_id), rel_path)


def _rel_artifact_path(task_id: str, abs_path: str) -> str:
    """把绝对路径转换为相对该任务目录的相对路径。

    若文件实际位于其它任务目录（即便是硬链接），仍返回相对本任务目录的相对路径。
    返回的路径中的文件不一定在物理位置上落在 task_dir 内。
    """
    base = task_dir(task_id)
    try:
        return os.path.relpath(abs_path, base).replace("\\", "/")
    except ValueError:
        return abs_path  # 不同盘：直接返回绝对路径


def _task_lock(task_id: str) -> asyncio.Lock:
    lock = _task_locks.get(task_id)
    if lock is None:
        lock = asyncio.Lock()
        _task_locks[task_id] = lock
    return lock


# ────────────────────────── 原子写 task.json ──────────────────────────

def _atomic_write_json(path: str, data: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(payload)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass

    # Windows 上 os.replace 可能因杀毒软件/文件索引/资源管理器占用目标文件
    # 而抛 [WinError 5] 拒绝访问。重试几次（指数退避），仍失败则直接 truncate 写。
    _replace_with_retry(tmp, path)


def _replace_with_retry(tmp: str, path: str, *, retries: int = 5):
    """原子替换 tmp -> path，Windows 上对 WinError 5/32 做退避重试。"""
    import errno
    delay = 0.05
    last_err = None
    for _ in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as e:
            # WinError 5: 目标文件被占用（杀毒/索引/资源管理器）
            last_err = e
            time.sleep(delay)
            delay = min(delay * 2, 0.5)
        except OSError as e:
            # WinError 32: 文件被其他进程锁定
            win_err = getattr(e, "winerror", None) or getattr(e, "errno", None)
            if win_err in (errno.EACCES, 32):
                last_err = e
                time.sleep(delay)
                delay = min(delay * 2, 0.5)
            else:
                raise

    # 重试全失败：降级为直接覆写（非原子，但保证状态不丢）
    log.warning("task.json 原子替换失败（%s），降级为直接覆写: %s", last_err, path)
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(open(tmp, "r", encoding="utf-8").read())
            f.flush()
    except Exception:
        # 最后兜底：删除残留 tmp，把异常抛给调用方
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise last_err  # type: ignore[misc]
    # 覆写成功，清理 tmp
    try:
        os.unlink(tmp)
    except OSError:
        pass


def _serialize_task(task: dict) -> dict:
    """剥离运行时字段，准备写盘。"""
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": task["task_id"],
        "name": task.get("name"),
        "group_id": task.get("group_id"),
        "parent_task_id": task.get("parent_task_id"),
        "version": task.get("version", 1),
        "status": task.get("status", "idle"),
        "note": task.get("note"),
        "created_at": task.get("created_at"),
        "updated_at": task.get("updated_at") or time.time(),
        "config": task.get("config", {}),
        "input_path": task.get("input_path"),
        "input_hash": task.get("input_hash"),
        "fingerprints": task.get("fingerprints", {}),
        "current_stage": task.get("current_stage"),
        "current_progress": task.get("current_progress", 0),
        "current_message": task.get("current_message", ""),
        # artifacts: { key: { path: 相对路径, origin: "self" 或 task_id } }
        "artifacts": task.get("artifacts_meta", {}),
        # ConfigUI 多主人声调度的产物清单（main_vocals / other_tracks）
        "configui_outputs": task.get("configui_outputs"),
    }


def save_task(task: dict):
    """同步原子写 task.json。调用方应已持有 _task_lock。"""
    task_id = task["task_id"]
    ensure_task_dir(task_id)
    task["updated_at"] = time.time()
    data = _serialize_task(task)
    _atomic_write_json(os.path.join(task_dir(task_id), TASK_FILENAME), data)
    _tasks[task_id] = task


async def save_task_async(task: dict):
    """加锁版本：同任务并发写 task.json 时串行化。"""
    async with _task_lock(task["task_id"]):
        save_task(task)


# ────────────────────────── 扫描 / 加载 ──────────────────────────

def init():
    """启动时调用：扫描磁盘填充 _tasks，恢复 running → failed。"""
    os.makedirs(COVER_BASE, exist_ok=True)
    _tasks.clear()

    if not os.path.isdir(COVER_BASE):
        return

    loaded = 0
    skipped = 0
    for entry in os.listdir(COVER_BASE):
        sub = os.path.join(COVER_BASE, entry)
        if not os.path.isdir(sub):
            continue
        task_json = os.path.join(sub, TASK_FILENAME)
        if not os.path.isfile(task_json):
            continue
        try:
            with open(task_json, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            log.warning("跳过损坏的 task.json: %s (%s)", task_json, e)
            skipped += 1
            continue

        ver = data.get("schema_version", 1)
        if ver != SCHEMA_VERSION:
            log.warning("跳过未知 schema_version=%s 的任务: %s", ver, entry)
            skipped += 1
            continue

        # 用 task.json 内的 task_id 为权威；若与目录名不一致打 warning
        task_id = data.get("task_id")
        if not task_id:
            log.warning("跳过缺失 task_id 的目录: %s", entry)
            skipped += 1
            continue
        if task_id != entry:
            log.warning("目录名 %s 与 task.json 中 task_id %s 不一致；以 task.json 为准", entry, task_id)

        task = _inflate_loaded(data, sub)
        _tasks[task_id] = task
        loaded += 1
        # 若加载时发生了 input 文件迁移，持久化新路径到 task.json
        if task.get("input_path") and data.get("input_path") != task["input_path"]:
            try:
                save_task(task)
            except Exception as e:
                log.warning("迁移写盘失败: %s (%s)", task_id, e)

    log.info("加载 cover 任务：%d 条 (跳过 %d)", loaded, skipped)
    _recover_running_tasks()
    _normalize_task_lineage()


def _inflate_loaded(data: dict, actual_task_dir: str) -> dict:
    """把磁盘 task.json 的字段（含相对路径）展开成内存任务结构。

    内存结构里 artifacts 字段是 { key: 绝对路径 } 形式，方便 pipeline 直接使用；
    artifacts_meta 保留原始 { path, origin } 用于回写。
    """
    artifacts_meta = data.get("artifacts") or {}
    abs_artifacts: dict[str, str] = {}
    cleaned_meta: dict[str, dict] = {}

    for k, info in artifacts_meta.items():
        if not isinstance(info, dict):
            continue
        rel = info.get("path")
        if not rel:
            continue
        abs_path = rel if os.path.isabs(rel) else os.path.join(actual_task_dir, rel)
        if not os.path.isfile(abs_path):
            log.warning("产物文件丢失，忽略：%s -> %s", data.get("task_id"), abs_path)
            continue
        abs_artifacts[k] = abs_path
        cleaned_meta[k] = {"path": rel, "origin": info.get("origin", "self")}

    input_rel = data.get("input_path")
    input_abs = None
    note = data.get("note")
    if input_rel:
        candidate = input_rel if os.path.isabs(input_rel) else os.path.join(actual_task_dir, input_rel)
        if os.path.isfile(candidate):
            input_abs = candidate
            # 迁移旧版本：如果文件名为 input.xxx 且 task 有正确的 name，自动重命名
            _input_base, _input_ext = os.path.splitext(os.path.basename(candidate))
            task_name = data.get("name") or ""
            if _input_base == "input" and task_name and task_name != "input":
                import re as _re
                safe_new_base = _re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", task_name).strip().strip(".") or "audio"
                new_path = os.path.join(os.path.dirname(candidate), safe_new_base + _input_ext)
                if not os.path.exists(new_path):
                    try:
                        os.rename(candidate, new_path)
                        input_abs = new_path
                        log.info("迁移旧音频文件名：%s -> %s", candidate, new_path)
                    except OSError:
                        pass
        else:
            log.warning("源音频丢失：%s -> %s", data.get("task_id"), candidate)
            note = (note + "；" if note else "") + "源音频丢失"

    # 全部产物丢失 + 之前是 done → 降级为 partial
    status = data.get("status", "idle")
    if status == "done" and not abs_artifacts and (data.get("artifacts") or {}):
        status = "partial"
        note = (note + "；" if note else "") + "产物文件已丢失"

    return {
        "task_id": data["task_id"],
        "name": data.get("name"),
        "group_id": data.get("group_id") or data["task_id"],
        "parent_task_id": data.get("parent_task_id"),
        "version": int(data.get("version", 1)),
        "status": status,
        "note": note,
        "created_at": data.get("created_at") or time.time(),
        "updated_at": data.get("updated_at") or time.time(),
        "config": data.get("config", {}),
        "input_path": input_abs,
        "input_hash": data.get("input_hash"),
        "fingerprints": data.get("fingerprints", {}),
        "current_stage": data.get("current_stage"),
        "current_progress": data.get("current_progress", 0),
        "current_message": data.get("current_message", ""),
        "artifacts": abs_artifacts,
        "artifacts_meta": cleaned_meta,
        "configui_outputs": data.get("configui_outputs"),
    }


def _recover_running_tasks():
    """启动时把残留 running 任务改写为 failed。"""
    for tid, t in list(_tasks.items()):
        if t.get("status") == "running":
            t["status"] = "failed"
            t["note"] = "上次进程异常退出"
            try:
                save_task(t)
            except Exception as e:
                log.warning("无法回写 recover 状态: %s (%s)", tid, e)


def _normalize_task_lineage():
    """修正历史上被错误落盘的派生任务血缘信息。

    旧逻辑里某些带 parent_task_id 的派生任务会被误建成新的根任务，
    表现为：
    - group_id 等于自己的 task_id
    - version 错误地为 1

    这里按父任务关系重新计算 group_id / version，并把缺失的名称顺带补齐。
    """
    changed = False

    def _root_group_id(task: dict) -> str:
        seen: set[str] = set()
        current = task
        while current.get("parent_task_id") and current["parent_task_id"] not in seen:
            seen.add(current["parent_task_id"])
            parent = _tasks.get(current["parent_task_id"])
            if not parent:
                break
            current = parent
        return current.get("group_id") or current["task_id"]

    ordered = sorted(
        _tasks.values(),
        key=lambda item: (item.get("created_at") or 0, item.get("updated_at") or 0, item["task_id"]),
    )
    versions_by_group: dict[str, int] = {}

    for task in ordered:
        parent_id = task.get("parent_task_id")
        if not parent_id:
            expected_group = task.get("group_id") or task["task_id"]
            expected_version = 1
        else:
            parent = _tasks.get(parent_id)
            if not parent:
                expected_group = task.get("group_id") or task["task_id"]
                expected_version = max(int(task.get("version", 1)), 1)
            else:
                expected_group = _root_group_id(parent)
                expected_version = versions_by_group.get(expected_group, 1) + 1
                if not task.get("name"):
                    base_root = re.sub(r"\s*\(v\d+\)$", "", parent.get("name") or "翻唱任务")
                    task["name"] = f"{base_root} (v{expected_version})"
                    changed = True

        versions_by_group[expected_group] = expected_version

        current_group = task.get("group_id") or task["task_id"]
        current_version = int(task.get("version", 1))
        if current_group != expected_group or current_version != expected_version:
            task["group_id"] = expected_group
            task["version"] = expected_version
            changed = True

    if not changed:
        return

    for task in ordered:
        try:
            save_task(task)
        except Exception as e:
            log.warning("回写修正后的任务血缘失败: %s (%s)", task.get("task_id"), e)


# ────────────────────────── 查询 ──────────────────────────

def get_task(task_id: str) -> Optional[dict]:
    return _tasks.get(task_id)


def all_tasks() -> Iterable[dict]:
    return _tasks.values()


def task_meta(task: dict) -> dict:
    """对外暴露的字段（剥离运行时锁/事件）。"""
    return {
        "task_id": task["task_id"],
        "name": task.get("name"),
        "group_id": task.get("group_id"),
        "parent_task_id": task.get("parent_task_id"),
        "version": task.get("version", 1),
        "status": task.get("status"),
        "note": task.get("note"),
        "created_at": task.get("created_at"),
        "updated_at": task.get("updated_at"),
        "config": task.get("config", {}),
        "input_path": task.get("input_path"),
        "input_hash": task.get("input_hash"),
        "fingerprints": task.get("fingerprints", {}),
        "current_stage": task.get("current_stage"),
        "current_progress": task.get("current_progress", 0),
        "current_message": task.get("current_message", ""),
        "artifacts": task.get("artifacts", {}),
        "artifacts_meta": task.get("artifacts_meta", {}),
        "configui_outputs": task.get("configui_outputs"),
    }


# ────────────────────────── 写入操作 ──────────────────────────

def upsert_artifact(task_id: str, key: str, abs_path: str, origin: str):
    """更新单个产物记录（不立即写盘，由调用方在合适时机 save_task）。

    origin: "self" 表示本任务自己产生；否则为来源任务 ID。
    """
    task = _tasks.get(task_id)
    if not task:
        return
    rel = _rel_artifact_path(task_id, abs_path)
    task.setdefault("artifacts", {})[key] = abs_path
    task.setdefault("artifacts_meta", {})[key] = {"path": rel, "origin": origin}


def reuse_artifact(src_abs: str, dst_abs: str) -> str:
    """优先硬链接；跨卷或文件系统不支持时退回复制。返回 dst_abs。"""
    os.makedirs(os.path.dirname(dst_abs), exist_ok=True)
    if os.path.exists(dst_abs):
        # 已存在（多次派生同一文件可能命中），先移除旧链接/副本
        try:
            os.remove(dst_abs)
        except OSError:
            pass
    try:
        os.link(src_abs, dst_abs)
    except OSError as e:
        log.info("硬链接失败，退回复制: %s -> %s (%s)", src_abs, dst_abs, e)
        shutil.copy2(src_abs, dst_abs)
    return dst_abs


def link_artifact_into_task(task_id: str, key: str, src_abs: str, origin: str) -> str:
    """把跨任务的源文件硬链接到本任务目录的标准位置，返回新位置的绝对路径。

    用于 pipeline 在阶段被 fingerprint 命中跳过时，把父任务的产物文件
    引入到子任务目录（保证子任务目录自包含、用户可独立删除）。
    """
    sub = ARTIFACT_STAGE_DIR.get(key, "stage_misc")
    dst_dir = os.path.join(task_dir(task_id), sub)
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, os.path.basename(src_abs))
    if os.path.abspath(src_abs) == os.path.abspath(dst):
        return src_abs
    return reuse_artifact(src_abs, dst)


# ────────────────────────── 删除 ──────────────────────────

def delete_task(task_id: str) -> bool:
    """删除内存条目 + 物理目录。硬链接的天然好处：其它任务目录里同 inode
    的硬链接仍然有效，无需迁移。"""
    task = _tasks.pop(task_id, None)
    if task is not None:
        ev = task.get("_stop_event")
        if ev is not None:
            try:
                ev.set()
            except Exception:
                pass
    _task_locks.pop(task_id, None)
    d = task_dir(task_id)
    if os.path.isdir(d):
        shutil.rmtree(d, ignore_errors=True)
    return task is not None


# ────────────────────────── 任务组聚合 ──────────────────────────

def list_groups() -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for t in _tasks.values():
        gid = t.get("group_id") or t["task_id"]
        groups.setdefault(gid, []).append(task_meta(t))
    result = []
    for gid, tasks in groups.items():
        tasks.sort(key=lambda x: x.get("version", 1))
        root = tasks[0]
        result.append({
            "group_id": gid,
            "root_name": root.get("name"),
            "root_task_id": root.get("task_id"),
            "tasks": tasks,
        })
    result.sort(key=lambda g: max((t.get("created_at") or 0) for t in g["tasks"]), reverse=True)
    return result


def next_version_in_group(group_id: str) -> int:
    versions = [t.get("version", 1) for t in _tasks.values() if t.get("group_id") == group_id]
    return (max(versions) if versions else 0) + 1


# ────────────────────────── UI 状态 ──────────────────────────

def load_ui_state() -> dict:
    if not os.path.isfile(UI_STATE_PATH):
        return {"active_task_id": None, "expanded_groups": []}
    try:
        with open(UI_STATE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {"active_task_id": None, "expanded_groups": []}


def save_ui_state(state: dict):
    _atomic_write_json(UI_STATE_PATH, {
        "active_task_id": state.get("active_task_id"),
        "expanded_groups": list(state.get("expanded_groups") or []),
    })
