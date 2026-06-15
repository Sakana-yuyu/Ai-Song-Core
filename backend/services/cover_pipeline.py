"""
Cover song pipeline: orchestrates separation (MSST or VR) → RVC conversion → audio merge.
Yields SSE-formatted strings for streaming progress to the frontend.

Real-time per-stage progress is bridged from sub-process internals:
  - MSST/VR: monkey-patch the `tqdm` symbol in upstream modules so chunk/batch
    iteration emits percentage updates.
  - RVC: wrap `Pipeline.vc` to count completed segments (total estimated from
    audio duration / `t_center`).
  - Merge: emit start/end heartbeats (pydub is fast and exposes no progress).

The worker thread emits (stage, pct, msg) tuples via `emit_from_thread` into an
asyncio.Queue; the main generator drains that queue while the future is pending
and yields SSE strings to the client.
"""

import os
import sys
import json
import hashlib
import asyncio
import importlib
import random
import subprocess
from typing import AsyncGenerator, Optional, Callable

from config import MSST_ROOT, MSST_MODEL_MAP_PATH, MODEL_FOLDER, msst_workdir_sync
from gpu_detect import detect_gpu
from rvc_config import RVC_ROOT, RVC_WEIGHT_ROOT, get_rvc_vc, init_rvc_env, _rvc_cwd_lock
from services.audio_merge import merge_audio  # noqa: F401  (kept for compat)
from services import cover_repository as repo
from services.runtime_compat import patch_numpy_legacy_aliases, patch_torch_load_legacy_weights

patch_numpy_legacy_aliases()


# 翻唱阶段 1 选轨用的人声键名别名（小写匹配）。
# 与 backend/api/models.py 的 _scan_vr 保持一致。
VOCAL_ALIASES = {"vocals", "vocal", "voice", "speech", "lead_vocals", "main vocals"}
INSTRUMENTAL_ALIASES = {
    "instrumental", "instruments", "music", "no_vocals",
    "other", "accompaniment", "background", "backing",
}

STEMS_INFO_PATH = os.path.join(MSST_ROOT, "data", "stems_info.json")
VR_MODEL_MAP_PATH = os.path.join(MSST_ROOT, "data", "vr_model_map.json")


def _load_stems_info() -> dict:
    if not os.path.isfile(STEMS_INFO_PATH):
        return {}
    try:
        with open(STEMS_INFO_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _msst_stem_meta(category: str, model_name: str) -> dict:
    """返回 stems_info.json 里某个 MSST 模型的元数据（vocals_stem / has_vocals 等）。"""
    info = _load_stems_info()
    return (info.get(category) or {}).get(model_name) or {}


def _vr_stem_meta(model_filename: str) -> dict:
    """从 vr_model_map.json 推 VR 模型的 vocals_stem。"""
    if not os.path.isfile(VR_MODEL_MAP_PATH):
        return {}
    try:
        with open(VR_MODEL_MAP_PATH, "r", encoding="utf-8") as f:
            vr_map = json.load(f)
    except Exception:
        return {}
    meta = vr_map.get(model_filename) or {}
    primary = meta.get("primary_stem", "") or ""
    secondary = meta.get("secondary_stem", "") or ""
    stems = [s for s in [primary, secondary] if s]
    vocals_stem = next((s for s in stems if s and s.lower() in VOCAL_ALIASES), None)
    instrumental_stem = next((s for s in stems if s and s != vocals_stem), None)
    return {
        "stems": stems,
        "has_vocals": vocals_stem is not None,
        "vocals_stem": vocals_stem,
        "instrumental_stem": instrumental_stem,
    }


def _pick_stem_path(outputs: dict, target_key: Optional[str], aliases: set) -> Optional[str]:
    """优先用 stems_info 给出的精确轨名匹配，再走别名兜底（大小写不敏感）。"""
    if not outputs:
        return None
    if target_key:
        # 严格匹配（保留大小写差异，例如 "Vocals" vs "vocals"）
        if target_key in outputs:
            return outputs[target_key]
        # 退化为忽略大小写匹配
        target_lower = target_key.lower()
        for k, v in outputs.items():
            if k.lower() == target_lower:
                return v
    # 兜底用别名集合扫
    for k, v in outputs.items():
        if k.lower() in aliases:
            return v
    return None


def _filename_tags(p: str) -> set[str]:
    """把产物文件名拆成「轨标签集合」。
    MSST 预设流程产物的命名规律是「上一步输入 basename + _<stem>」累加，
    例如 input_vocals_noreverb_karaoke.wav → {input, vocals, noreverb, karaoke}。
    标签全转小写，便于按集合做语义匹配。
    """
    if not p:
        return set()
    base = os.path.splitext(os.path.basename(p))[0].lower()
    return set(base.split("_"))


# 主人声判定的语义键。同时被「单步选下一步输入」与「最终选主人声」复用。
PRIMARY_VOCAL_TAGS = {"vocals", "vocal", "voice", "speech", "lead_vocals", "lead", "main"}
# 主人声"反向"标签：含这些标签的轨直接排除（即便它也含 vocals）。
NON_PRIMARY_VOCAL_TAGS = {"other", "reverb", "karaoke", "instrumental", "music", "noaccom"}
# 伴奏判定的语义键。
PURE_INSTRUMENTAL_TAGS = {"instrumental", "instruments", "music", "no_vocals", "accompaniment", "backing"}


def _pick_primary_vocals(outputs: dict) -> Optional[str]:
    """从一组产物里挑「主人声」轨：
      - 文件名标签集合含 PRIMARY_VOCAL_TAGS 任一项
      - 且不含 NON_PRIMARY_VOCAL_TAGS 任一项（去掉 other / reverb / karaoke / instrumental ...）
    多个候选按"标签数最少"取（noreverb 比 reverb 优先，因为它更"干净"）。
    """
    if not outputs:
        return None
    candidates: list[tuple[int, str]] = []
    for _key, p in outputs.items():
        if not p:
            continue
        tags = _filename_tags(p)
        if not (tags & PRIMARY_VOCAL_TAGS):
            continue
        # 排除：含 other / reverb / karaoke / instrumental / music / noaccom
        if tags & NON_PRIMARY_VOCAL_TAGS:
            # 但 noreverb 是 "no" + "reverb"？不会，文件名里 noreverb 是一整个 token
            # （`_noreverb` 是一个 stem 名）。这里直接排 reverb 是安全的。
            continue
        candidates.append((len(tags), p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])  # 标签最少 = 最纯净
    return candidates[0][1]


def _pick_primary_vocals_across_steps(all_step_outputs: list[dict]) -> Optional[str]:
    """跨多步预设，从全部累积产物中按主人声规则挑最纯净的一条。

    候选规则：含 PRIMARY_VOCAL_TAGS、不含 NON_PRIMARY_VOCAL_TAGS（other/reverb/karaoke...）。
    多个候选优先级：
      1. 步骤越靠后越优（处理更充分，例如 noreverb 优于原始 vocals）
      2. 同一步骤内 tag 数少的（更"纯净"）
    """
    candidates: list[tuple[int, int, str]] = []  # (-step_idx, tag_count, path)
    for i, outputs in enumerate(all_step_outputs):
        for _key, p in (outputs or {}).items():
            if not p:
                continue
            tags = _filename_tags(p)
            if not (tags & PRIMARY_VOCAL_TAGS):
                continue
            if tags & NON_PRIMARY_VOCAL_TAGS:
                continue
            # 排序键：先按 -i（让靠后步骤排前），再按 tag_count（同步骤内 tag 少的优先）
            candidates.append((-i, len(tags), p))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][2]


def _pick_pure_instrumental(outputs: dict) -> Optional[str]:
    """从一组产物里挑「伴奏」轨：文件名 tag 含 instrumental / music / accompaniment。
    取标签最少的那个（保持简洁链路）。"""
    if not outputs:
        return None
    candidates: list[tuple[int, str]] = []
    for _key, p in outputs.items():
        if not p:
            continue
        tags = _filename_tags(p)
        if tags & PURE_INSTRUMENTAL_TAGS:
            candidates.append((len(tags), p))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[0][1]


def _pick_next_input_for_chain(outputs: dict, hint_key: Optional[str]) -> Optional[str]:
    """中间步骤选「下一步喂给后续模型的轨」：
      1. 优先按主人声语义挑（含 vocals、不含 other / reverb / karaoke / instrumental）
      2. 失败则按预设给的 input_to_next（hint_key）从输出 dict 直拿
      3. 都不行返回 None
    保证多步预设里「人声→去混响→去和声」这种链路每一步都拿正确的轨道。
    """
    primary = _pick_primary_vocals(outputs)
    if primary:
        return primary
    return _pick_stem_path(outputs, hint_key, VOCAL_ALIASES | INSTRUMENTAL_ALIASES)


def _sse(data: dict) -> str:
    # Delegate to the shared pip_recovery.sse() so every router (cover pipeline,
    # RVC inference, training, UVR5) uses ONE missing-module auto-diagnosis path.
    # It matches status == "failed" (cover convention) and injects
    # missing_module/install_spec when the message is a ModuleNotFoundError.
    from services.pip_recovery import sse as _sse_with_diag
    return _sse_with_diag(data)


def _ensure_msst_path():
    if MSST_ROOT not in sys.path:
        sys.path.insert(0, MSST_ROOT)


def _resolve_ffmpeg_binary() -> str:
    candidates = [
        os.path.join(RVC_ROOT, "ffmpeg.exe"),
        os.path.join(os.path.dirname(__file__), "..", "..", ".venv", "Scripts", "ffmpeg.exe"),
        os.path.join(os.path.dirname(__file__), "..", "..", "RVC", "ffmpeg.exe"),
        "ffmpeg",
    ]
    for candidate in candidates:
        if os.path.isabs(candidate) and os.path.isfile(candidate):
            return candidate
        if candidate == "ffmpeg":
            return candidate
    return "ffmpeg"


def _ensure_decodeable_audio(input_path: str, work_dir: str) -> str:
    """确保分离阶段拿到一个稳定可读的 PCM WAV 输入。

    某些本地环境下 librosa/audioread 读取 mp3 依赖系统可见的 ffmpeg 后端，
    而实际运行时 PATH 可能缺失，导致 NoBackendError。这里对非 wav 输入统一
    用项目自带 ffmpeg 转成临时 wav，再交给后续分离模型。
    """
    ext = os.path.splitext(input_path)[1].lower()
    if ext == ".wav":
        return input_path

    ffmpeg_bin = _resolve_ffmpeg_binary()
    os.makedirs(work_dir, exist_ok=True)
    decoded_path = os.path.join(work_dir, "_decoded_input.wav")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        input_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "44100",
        "-ac",
        "2",
        decoded_path,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0 or not os.path.isfile(decoded_path) or os.path.getsize(decoded_path) == 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-8:]
        details = " | ".join(tail) if tail else "未知错误"
        raise RuntimeError(f"输入音频解码失败：{details}")
    return decoded_path


def _msst_logger():
    """构造 MSST 兼容 logger（带 console_handler 属性）。"""
    from services.msst_logger import get_msst_compatible_logger
    return get_msst_compatible_logger("msst_cover")


def _file_signature(path: str) -> str:
    if not path or not os.path.isfile(path):
        return ""
    st = os.stat(path)
    return f"{path}|{st.st_size}|{int(st.st_mtime)}"


def _hash_dict(d: dict) -> str:
    return hashlib.md5(json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# ──────────────────────────── 进度桥 ────────────────────────────

class _ProgressTqdm:
    """tqdm 接口兼容的进度替身，把 (n, total) 透传给类级回调。"""

    _cb: Optional[Callable[[int, str, int, int], None]] = None

    def __init__(self, iterable=None, total=None, desc="", leave=True, **kwargs):
        self.iterable = iterable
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
        self.desc = desc or ""

    @classmethod
    def set_callback(cls, cb):
        cls._cb = cb

    def _emit(self):
        cb = _ProgressTqdm._cb
        if cb is None:
            return
        if self.total > 0:
            pct = int(min(100, max(0, self.n * 100 / self.total)))
        else:
            pct = 0
        try:
            cb(pct, self.desc, int(self.n), int(self.total))
        except Exception:
            pass

    def __iter__(self):
        if self.iterable is None:
            return
        for x in self.iterable:
            yield x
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

    def __exit__(self, *a):
        self.close()


def _patch_tqdm_in(module_names: list, callback) -> Callable[[], None]:
    """把指定模块里的 `tqdm` 名字替换为 _ProgressTqdm。返回 restore() 用于复原。"""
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
        for mod, orig in saved:
            try:
                mod.tqdm = orig
            except Exception:
                pass
        _ProgressTqdm.set_callback(None)

    return restore


def _scale_pct(raw_pct: int, lo: int, hi: int) -> int:
    raw = max(0, min(100, int(raw_pct)))
    return int(lo + (hi - lo) * raw / 100)


# ──────────────────────────── 预设加载 ────────────────────────────

PRESETS_DIR = os.path.join(MSST_ROOT, "presets")
CONFIGUI_DIR = os.path.join(MSST_ROOT, "configui_presets")


def _load_preset(name: str, kind: str = "legacy") -> dict:
    """读预设。`kind` 决定从哪个目录读：

      - legacy   → MSST_ROOT/presets/        （v1 线性 flow，兼容老格式）
      - configui → MSST_ROOT/configui_presets/（v2 节点图）

    解耦初衷：老预设和 configui 是两套独立体系，不互相覆盖。
    """
    if not name:
        raise ValueError("preset_name is empty")
    base_dir = CONFIGUI_DIR if kind == "configui" else PRESETS_DIR
    fname = name if name.lower().endswith(".json") else (name + ".json")
    path = os.path.join(base_dir, fname)
    if not os.path.isfile(path):
        alt = os.path.join(base_dir, name + ".json")
        if os.path.isfile(alt):
            path = alt
        else:
            raise FileNotFoundError(f"预设文件不存在：{path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"预设 {fname} 格式无效")
    if kind == "configui":
        if not (isinstance(data.get("nodes"), list) and isinstance(data.get("edges"), list)):
            raise ValueError(f"ConfigUI 预设 {fname} 缺少 nodes/edges 字段")
    else:
        if not isinstance(data.get("flow"), list):
            raise ValueError(f"预设 {fname} 格式无效（缺少 flow 字段）")
    return data


def _normalize_preset_step_type(model_type: str) -> tuple[str, str]:
    """把 preset step.model_type 归一化为 (大类, 子类)。
    返回的「大类」匹配 cover_pipeline 走哪条路径：'msst' 或 'vr'。
    """
    mt = (model_type or "").lower()
    if mt in ("uvr_vr_models", "vr"):
        return "vr", "vr"
    if mt in ("vocal_models", "multi_stem_models", "single_stem_models"):
        return "msst", mt
    # 老的 msst 大类兜底当 vocal_models 走
    return "msst", "vocal_models"


# ──────────────────────────── 指纹 ────────────────────────────

def compute_fingerprints(
    *,
    input_path: str,
    separation_type: str,
    msst_model: str,
    msst_category: str,
    vr_model: str,
    vr_window_size: int,
    vr_aggression: int,
    rvc_model: str,
    rvc_index: str,
    rvc_pitch: int,
    rvc_index_ratio: float,
    rvc_f0_method: str,
    rvc_filter_radius: int,
    rvc_resample_sr: int,
    rvc_rms_mix_rate: float,
    rvc_protect: float,
    vocal_volume: float,
    instrumental_volume: float,
    output_format: str,
    preset_name: str = "",
    preset_flow: Optional[list] = None,
) -> dict:
    fmt = output_format.lower().lstrip(".")
    src = _file_signature(input_path)

    sep_payload = {"input": src, "type": separation_type, "format": fmt}
    if separation_type == "msst":
        sep_payload.update({"msst_model": msst_model, "msst_category": msst_category})
    elif separation_type == "preset":
        sep_payload.update({
            "preset_name": preset_name,
            "preset_flow": preset_flow or [],
        })
    else:
        sep_payload.update({
            "vr_model": vr_model,
            "vr_window_size": vr_window_size,
            "vr_aggression": vr_aggression,
        })

    rvc_payload = {
        "rvc_model": rvc_model,
        "rvc_index": rvc_index,
        "rvc_pitch": rvc_pitch,
        "rvc_index_ratio": rvc_index_ratio,
        "rvc_f0_method": rvc_f0_method,
        "rvc_filter_radius": rvc_filter_radius,
        "rvc_resample_sr": rvc_resample_sr,
        "rvc_rms_mix_rate": rvc_rms_mix_rate,
        "rvc_protect": rvc_protect,
        "format": fmt,
    }

    merge_payload = {
        "vocal_volume": vocal_volume,
        "instrumental_volume": instrumental_volume,
        "format": fmt,
    }

    return {
        "stage1": _hash_dict(sep_payload),
        "stage2": _hash_dict(rvc_payload),
        "stage3": _hash_dict(merge_payload),
    }


# ──────────────────────────── 主流水线 ────────────────────────────

async def run_cover_pipeline(
    task_id: str,
    input_path: str,
    separation_type: str,
    msst_model: str,
    msst_category: str,
    vr_model: str,
    vr_window_size: int,
    vr_aggression: int,
    rvc_model: str,
    rvc_index: str,
    rvc_pitch: int,
    rvc_index_ratio: float,
    rvc_f0_method: str,
    rvc_filter_radius: int,
    rvc_resample_sr: int,
    rvc_rms_mix_rate: float,
    rvc_protect: float,
    vocal_volume: float,
    instrumental_volume: float,
    output_format: str,
    stop_event: asyncio.Event,
    prev_cache: Optional[dict] = None,
    preset_name: str = "",
    preset_kind: str = "legacy",  # 'legacy'(v1 老预设) | 'configui'(v2 节点图)
    configui_bindings: Optional[list[dict]] = None,
    task_name: str = "",
    inference_device: str = "auto",
) -> AsyncGenerator[str, None]:
    base_dir = repo.task_dir(task_id)
    stage1_dir = os.path.join(base_dir, "stage1")
    stage2_dir = os.path.join(base_dir, "stage2")
    stage3_dir = os.path.join(base_dir, "stage3")
    for d in (stage1_dir, stage2_dir, stage3_dir):
        os.makedirs(d, exist_ok=True)

    fmt = output_format.lower().lstrip(".")
    inference_device = (inference_device or "auto").lower()
    if inference_device not in {"auto", "cpu"}:
        inference_device = "auto"
    force_cpu = inference_device == "cpu"
    detected = detect_gpu()
    runtime_label = (
        "CPU（用户选择）"
        if force_cpu
        else f"{detected.get('backend', 'cpu').upper()} — {detected.get('device_name') or 'CPU'}"
    )

    def with_runtime(payload: dict) -> dict:
        payload.setdefault("inference_device", inference_device)
        payload.setdefault("inference_label", runtime_label)
        return payload

    def _runtime_sse(payload: dict) -> str:
        return _sse(with_runtime(payload))

    configui_bindings = configui_bindings or []
    # configui 多主人声调度：preset_kind=='configui' 且至少有一条 binding 时启用，
    # 启用后会跳过常规 stage 2 / stage 3 走自己的多 RVC 调度 + 多轨合并分支。
    is_configui_multi = (preset_kind == "configui" and len(configui_bindings) >= 1)
    # configui 分支需要拿到 stage 1 跑完后每一步的全部产物，把它从原来的局部变量
    # 提到外层，让后续的多主人声调度能直接读。
    _all_step_outputs_outer: list[dict] = []

    # —— 加载预设（仅当 separation_type=='preset'） ——
    preset_data: Optional[dict] = None
    preset_flow_norm: list[dict] = []
    preset_v2_terminals: list[dict] = []   # v2 末端产物语义清单（含 main_vocals / instrumental / harmony / drums / bass ...）
    preset_is_v2 = False
    if separation_type == "preset":
        try:
            preset_data = _load_preset(preset_name, kind=preset_kind)
        except Exception as e:
            yield _sse(with_runtime({"stage": 1, "status": "failed", "message": f"预设加载失败：{e}"}))
            return

        # 只有 configui 这条链路才走 v2 节点图分支；老预设始终按 v1 flow 处理
        if preset_kind == "configui" and isinstance(preset_data.get("nodes"), list) and isinstance(preset_data.get("edges"), list):
            preset_is_v2 = True
            try:
                from services.preset_schema import topological_order, keep_terminal_outputs
                order = topological_order(preset_data["nodes"], preset_data["edges"])
            except Exception as e:
                yield _sse(with_runtime({"stage": 1, "status": "failed", "message": f"预设图执行失败：{e}"}))
                return
            node_map = {n["id"]: n for n in preset_data["nodes"]}
            for nid in order:
                n = node_map[nid]
                # 该节点的入边告诉它该用哪条上游 stem 作为输入；执行链路里其实是
                # 通过「上一节点 next_path」串联——所以 input_to_next 字段填该节点
                # 自身 outputs 中第一个被下游引用的 stem。如果没有下游，落到 keep
                # 列表的第一个产物名作为 input_to_next（仅占位）。
                downstream_stems_used = [
                    e["from"]["stem"] for e in preset_data["edges"]
                    if e["from"]["node_id"] == nid
                ]
                hint_in_next = downstream_stems_used[0] if downstream_stems_used else ""
                if not hint_in_next:
                    keep_outs = [o["stem"] for o in (n.get("outputs") or []) if o.get("keep")]
                    hint_in_next = keep_outs[0] if keep_outs else ""

                big, sub = _normalize_preset_step_type(n.get("model_type", ""))
                preset_flow_norm.append({
                    "big_type": big,
                    "sub_type": sub,
                    "model_name": n.get("model_name", ""),
                    "input_to_next": hint_in_next,
                    "output_to_storage": [
                        o["stem"] for o in (n.get("outputs") or []) if o.get("keep")
                    ],
                    "_node_id": nid,
                    "_outputs_meta": n.get("outputs") or [],  # 含 keep / terminal_label / zh_label
                })
            preset_v2_terminals = keep_terminal_outputs(preset_data)
        else:
            # v1 老格式
            for step in preset_data.get("flow", []):
                big, sub = _normalize_preset_step_type(step.get("model_type", ""))
                preset_flow_norm.append({
                    "big_type": big,
                    "sub_type": sub,
                    "model_name": step.get("model_name", ""),
                    "input_to_next": step.get("input_to_next", ""),
                    "output_to_storage": step.get("output_to_storage", []),
                    "_outputs_meta": [],
                })

    fingerprints = compute_fingerprints(
        input_path=input_path,
        separation_type=separation_type,
        msst_model=msst_model,
        msst_category=msst_category,
        vr_model=vr_model,
        vr_window_size=vr_window_size,
        vr_aggression=vr_aggression,
        rvc_model=rvc_model,
        rvc_index=rvc_index,
        rvc_pitch=rvc_pitch,
        rvc_index_ratio=rvc_index_ratio,
        rvc_f0_method=rvc_f0_method,
        rvc_filter_radius=rvc_filter_radius,
        rvc_resample_sr=rvc_resample_sr,
        rvc_rms_mix_rate=rvc_rms_mix_rate,
        rvc_protect=rvc_protect,
        vocal_volume=vocal_volume,
        instrumental_volume=instrumental_volume,
        output_format=output_format,
        preset_name=preset_name,
        preset_flow=preset_flow_norm,
    )

    prev_fps = (prev_cache or {}).get("fingerprints") or {}
    prev_arts = (prev_cache or {}).get("artifacts") or {}

    def _stage_reusable(stage_key: str, *required_artifact_keys: str) -> bool:
        if prev_fps.get(stage_key) != fingerprints[stage_key]:
            return False
        for k in required_artifact_keys:
            p = prev_arts.get(k)
            if not p or not os.path.isfile(p):
                return False
        return True

    loop = asyncio.get_running_loop()
    progress_q: asyncio.Queue = asyncio.Queue()

    def emit_from_thread(
        stage: int,
        pct: int,
        msg: str,
        *,
        sub_stage: Optional[int] = None,
        sub_progress: Optional[int] = None,
    ):
        try:
            loop.call_soon_threadsafe(progress_q.put_nowait, {
                "stage": stage,
                "progress": pct,
                "message": msg,
                "sub_stage": sub_stage,
                "sub_progress": sub_progress,
            })
        except RuntimeError:
            pass

    async def _drain_until_done(fut):
        """fut 跑完前不停从 queue 拿 (stage, pct, msg) 并 yield SSE。"""
        last = (None, -1, "", None, None)
        while not fut.done():
            try:
                evt = await asyncio.wait_for(progress_q.get(), timeout=0.2)
            except asyncio.TimeoutError:
                continue
            if isinstance(evt, tuple):
                stage_id, pct, msg = evt
                sub_stage = None
                sub_progress = None
            else:
                stage_id = evt.get("stage")
                pct = evt.get("progress", 0)
                msg = evt.get("message", "")
                sub_stage = evt.get("sub_stage")
                sub_progress = evt.get("sub_progress")
            if (stage_id, pct, msg, sub_stage, sub_progress) == last:
                continue
            last = (stage_id, pct, msg, sub_stage, sub_progress)
            payload = {
                "stage": stage_id,
                "status": "running",
                "progress": int(pct),
                "message": msg or "",
            }
            if sub_stage is not None:
                payload["sub_stage"] = int(sub_stage)
                payload["sub_progress"] = int(sub_progress if sub_progress is not None else pct)
            yield _runtime_sse(payload)
        # drain residue
        while not progress_q.empty():
            try:
                evt = progress_q.get_nowait()
            except asyncio.QueueEmpty:
                break
            if isinstance(evt, tuple):
                stage_id, pct, msg = evt
                sub_stage = None
                sub_progress = None
            else:
                stage_id = evt.get("stage")
                pct = evt.get("progress", 0)
                msg = evt.get("message", "")
                sub_stage = evt.get("sub_stage")
                sub_progress = evt.get("sub_progress")
            payload = {
                "stage": stage_id,
                "status": "running",
                "progress": int(pct),
                "message": msg or "",
            }
            if sub_stage is not None:
                payload["sub_stage"] = int(sub_stage)
                payload["sub_progress"] = int(sub_progress if sub_progress is not None else pct)
            yield _runtime_sse(payload)

    # ── Stage 1: Separation ─────────────────────────────────────────
    can_reuse_stage1 = _stage_reusable("stage1", "vocals", "instrumental")
    if can_reuse_stage1:
        vocals_path = prev_arts["vocals"]
        instrumental_path = prev_arts["instrumental"]
        yield _runtime_sse({
            "stage": 1,
            "status": "skipped",
            "progress": 100,
            "message": "分离阶段未变化，复用上次产物",
            "artifacts": {"vocals": vocals_path, "instrumental": instrumental_path},
            "fingerprint": fingerprints["stage1"],
        })
    elif separation_type == "preset":
        # ── 预设分支：迭代执行 flow，每步发一组 sub_stage 事件 ──────
        if not preset_flow_norm:
            yield _runtime_sse({"stage": 1, "status": "failed", "message": "预设 flow 为空"})
            return

        # 1) 先广播 flow_init 让前端建好 N 个动态步骤格子
        yield _runtime_sse({
            "stage": 1,
            "status": "flow_init",
            "preset_name": preset_name,
            "sub_total": len(preset_flow_norm),
            "sub_steps": [
                {
                    "model_type": s["sub_type"],
                    "big_type": s["big_type"],
                    "model_name": s["model_name"],
                    "input_to_next": s["input_to_next"],
                }
                for s in preset_flow_norm
            ],
        })

        if stop_event.is_set():
            yield _runtime_sse({"stage": 1, "status": "stopped", "message": "已停止"})
            return

        try:
            vocals_path, instrumental_path = None, None
            current_input = input_path
            sub_total = len(preset_flow_norm)
            # 记录每一步的全部产物，最后一步要按"主人声+伴奏"语义跨步骤匹配
            _all_step_outputs: list[dict] = _all_step_outputs_outer  # 共用同一引用，让外层 configui 调度可读

            for idx, step in enumerate(preset_flow_norm):
                step_dir = os.path.join(stage1_dir, f"step_{idx + 1}")
                os.makedirs(step_dir, exist_ok=True)

                # sub-stage 子事件：开始
                yield _runtime_sse({
                    "stage": 1,
                    "sub_stage": idx,
                    "sub_total": sub_total,
                    "sub_model": step["model_name"],
                    "sub_model_type": step["sub_type"],
                    "status": "running",
                    "progress": 0,
                    "message": f"[{idx + 1}/{sub_total}] 正在加载 {step['model_name']}...",
                })

                # 把 emit 内的 stage 全部改成「按当前 sub_stage 计权」：
                # 单步内部的 0..100 在外层折算到 stage 1 的全局百分比。
                def make_emit_for_substep(i: int):
                    def _emit(_stage: int, pct: int, msg: str):
                        # 全局百分比：[(i + pct/100) / sub_total] * 100
                        global_pct = int((i + pct / 100.0) / sub_total * 100)
                        emit_from_thread(1, global_pct, msg, sub_stage=i, sub_progress=pct)
                    return _emit

                step_emit = make_emit_for_substep(idx)

                # 启动该步对应的分离 future
                if step["big_type"] == "vr":
                    fut = _start_vr_separation(
                        input_path=current_input,
                        vr_model=step["model_name"],
                        store_dir=step_dir,
                        window_size=vr_window_size,
                        aggression=vr_aggression,
                        output_format=fmt,
                        emit=step_emit,
                        force_cpu=force_cpu,
                    )
                else:
                    fut = _start_msst_separation(
                        input_path=current_input,
                        msst_model=step["model_name"],
                        msst_category=step["sub_type"],
                        store_dir=step_dir,
                        output_format=fmt,
                        emit=step_emit,
                        force_cpu=force_cpu,
                    )

                # 流式拉子步骤进度
                async for chunk in _drain_until_done(fut):
                    yield chunk

                outputs = fut.result()
                _all_step_outputs.append(outputs)

                # 选下一步输入轨：按文件名语义挑主人声（含 vocals、不含 other/reverb/karaoke/...），
                # 失败则用预设里 input_to_next 兜底。这样多步预设（人声→去混响→去和声）也能正确串联。
                next_path = _pick_next_input_for_chain(outputs, step["input_to_next"])
                if next_path is None:
                    raise RuntimeError(
                        f"步骤 {idx + 1}「{step['model_name']}」未输出可识别的人声/伴奏轨道，"
                        f"实际输出: {list(outputs.keys())}"
                    )

                # 子事件：完成 + 把当前步骤的全部产物发给前端展示
                step_artifacts = {k: v for k, v in outputs.items() if v}
                yield _runtime_sse({
                    "stage": 1,
                    "sub_stage": idx,
                    "sub_total": sub_total,
                    "sub_model": step["model_name"],
                    "status": "done",
                    "progress": 100,
                    "message": f"[{idx + 1}/{sub_total}] {step['model_name']} 完成 → {os.path.basename(next_path)}",
                    "sub_artifacts": step_artifacts,
                    "input_to_next": step["input_to_next"],
                    "next_path": next_path,
                })

                current_input = next_path

                # 最后一步：综合所有步骤的产物按"主人声 + 伴奏"语义匹配。
                if idx == sub_total - 1:
                    # v2 优先：按节点 terminal_label 直接定位
                    v2_picked_vocals: Optional[str] = None
                    v2_picked_instr: Optional[str] = None
                    if preset_is_v2 and preset_v2_terminals:
                        for tinfo in preset_v2_terminals:
                            t_node = tinfo["node_id"]
                            t_stem = tinfo["stem"]
                            t_label = tinfo.get("terminal_label")
                            # 找到该节点在 flow_norm 里的下标
                            for j, step_meta in enumerate(preset_flow_norm):
                                if step_meta.get("_node_id") == t_node and j < len(_all_step_outputs):
                                    cand = _all_step_outputs[j].get(t_stem)
                                    if not cand:
                                        # 兼容大小写
                                        for k, v in _all_step_outputs[j].items():
                                            if k.lower() == t_stem.lower():
                                                cand = v
                                                break
                                    if not cand:
                                        break
                                    if t_label == "main_vocals" and not v2_picked_vocals:
                                        v2_picked_vocals = cand
                                    elif t_label == "instrumental" and not v2_picked_instr:
                                        v2_picked_instr = cand
                                    break

                    # 1) 主人声：v2 标注优先 → 跨步骤回溯（语义规则）→ 单步 → next_path
                    vocals_path = (
                        v2_picked_vocals
                        or _pick_primary_vocals_across_steps(_all_step_outputs)
                        or _pick_primary_vocals(outputs)
                        or next_path
                    )
                    # 2) 伴奏：v2 标注优先 → 当前步 → 跨步骤回溯 → mix-vocals 合成
                    instrumental_path = v2_picked_instr or _pick_pure_instrumental(outputs)
                    if instrumental_path is None:
                        for prev_outputs in reversed(_all_step_outputs):
                            cand = _pick_pure_instrumental(prev_outputs)
                            if cand:
                                instrumental_path = cand
                                break
                    if instrumental_path is None:
                        instrumental_path = _synthesize_instrumental_from_residual(
                            input_path=input_path,
                            vocals_path=vocals_path,
                            store_dir=stage1_dir,
                            output_format=fmt,
                        )
                        emit_from_thread(1, 99, "已合成伴奏（mix - vocals）")

                if stop_event.is_set():
                    yield _runtime_sse({"stage": 1, "status": "stopped", "message": "已停止"})
                    return
        except Exception as e:
            yield _runtime_sse({"stage": 1, "status": "failed", "message": f"预设执行失败：{e}"})
            return

    else:
        yield _runtime_sse({
            "stage": 1,
            "status": "running",
            "progress": 0,
            "message": f"正在加载{'MSST' if separation_type == 'msst' else 'VR'}模型...",
        })

        if stop_event.is_set():
            yield _runtime_sse({"stage": 1, "status": "stopped", "message": "已停止"})
            return

        # 校验模型是否产出人声轨道
        vocal_check = _check_model_has_vocals(
            separation_type=separation_type,
            msst_model=msst_model,
            msst_category=msst_category,
            vr_model=vr_model,
        )
        if vocal_check is not None:
            yield _runtime_sse({"stage": 1, "status": "failed", "message": vocal_check})
            return

        try:
            if separation_type == "msst":
                fut = _start_msst_separation(
                    input_path=input_path,
                    msst_model=msst_model,
                    msst_category=msst_category,
                    store_dir=stage1_dir,
                    output_format=fmt,
                    emit=emit_from_thread,
                    force_cpu=force_cpu,
                )
            else:
                fut = _start_vr_separation(
                    input_path=input_path,
                    vr_model=vr_model,
                    store_dir=stage1_dir,
                    window_size=vr_window_size,
                    aggression=vr_aggression,
                    output_format=fmt,
                    emit=emit_from_thread,
                    force_cpu=force_cpu,
                )

            async for chunk in _drain_until_done(fut):
                yield chunk

            outputs = fut.result()

            # 用 stems_info / vr_model_map 给出的精确 stem key 选轨；
            # 别名集合作为兜底（防御元数据缺失的新模型）。
            if separation_type == "msst":
                stem_meta = _msst_stem_meta(msst_category, msst_model)
                model_label = msst_model
            else:
                stem_meta = _vr_stem_meta(vr_model)
                model_label = vr_model

            vocals_key = stem_meta.get("vocals_stem")
            instr_key = stem_meta.get("instrumental_stem")
            vocals_path = _pick_stem_path(outputs, vocals_key, VOCAL_ALIASES)
            instrumental_path = _pick_stem_path(outputs, instr_key, INSTRUMENTAL_ALIASES)

            if vocals_path is None:
                keys = list(outputs.keys())
                raise RuntimeError(
                    f"模型「{model_label}」分离后未找到人声轨道。"
                    f"实际输出: {keys}。请改选含 vocals 的分离模型。"
                )

            # 多轨模型（HTDemucs4 / 4stems / 6stems / Bandit-DNR 等）只产出
            # vocals/drums/bass/other 等单独乐器轨，没有现成的"伴奏"轨。此时用
            # 原始混音 - 人声合成伴奏写到 stage1 目录，避免把"drums"或"other"
            # 当伴奏送入合并阶段。
            if instrumental_path is None:
                instrumental_path = _synthesize_instrumental_from_residual(
                    input_path=input_path,
                    vocals_path=vocals_path,
                    store_dir=stage1_dir,
                    output_format=fmt,
                )
                emit_from_thread(1, 96, "已合成伴奏（mix - vocals）")
        except Exception as e:
            yield _runtime_sse({"stage": 1, "status": "failed", "message": str(e)})
            return

        if stop_event.is_set():
            yield _runtime_sse({"stage": 1, "status": "stopped", "message": "已停止"})
            return

    # 单模型 / 预设两种分支都走到这里：发 stage1 done 事件
    if not can_reuse_stage1:
        yield _runtime_sse({
            "stage": 1,
            "status": "done",
            "progress": 100,
            "message": "人声分离完成",
            "artifacts": {"vocals": vocals_path, "instrumental": instrumental_path},
            "fingerprint": fingerprints["stage1"],
        })

    # ── ConfigUI 多主人声分支：跳过常规 stage 2/3，走自定义调度 ─────────
    if is_configui_multi:
        async for chunk in _run_configui_multi(
            task_id=task_id,
            input_path=input_path,
            stage2_dir=stage2_dir,
            stage3_dir=stage3_dir,
            preset_data=preset_data or {},
            preset_flow_norm=preset_flow_norm,
            all_step_outputs=_all_step_outputs_outer,
            bindings=configui_bindings,
            instrumental_fallback_path=instrumental_path,
            vocals_fallback_path=vocals_path,
            output_format=fmt,
            vocal_volume=vocal_volume,
            instrumental_volume=instrumental_volume,
            rvc_filter_radius=rvc_filter_radius,
            rvc_resample_sr=rvc_resample_sr,
            stop_event=stop_event,
            emit_from_thread=emit_from_thread,
            drain=_drain_until_done,
            loop=loop,
            fingerprints=fingerprints,
            task_name=task_name,
        ):
            yield chunk
        return

    # ── Stage 2: RVC Conversion ──────────────────────────────────────
    can_reuse_stage2 = (
        can_reuse_stage1
        and _stage_reusable("stage2", "converted_vocals")
    )
    if can_reuse_stage2:
        converted_path = prev_arts["converted_vocals"]
        yield _runtime_sse({
            "stage": 2,
            "status": "skipped",
            "progress": 100,
            "message": "RVC 阶段未变化，复用上次产物",
            "artifacts": {"converted_vocals": converted_path},
            "fingerprint": fingerprints["stage2"],
        })
    else:
        yield _runtime_sse({"stage": 2, "status": "running", "progress": 0, "message": "正在加载 RVC 模型..."})

        try:
            async with _rvc_cwd_lock:
                init_rvc_env()
                original_cwd = os.getcwd()
                os.chdir(RVC_ROOT)
                try:
                    fut = _start_rvc_conversion(
                        input_audio=vocals_path,
                        rvc_model=rvc_model,
                        index_path=rvc_index,
                        f0_up_key=rvc_pitch,
                        index_rate=rvc_index_ratio,
                        f0_method=rvc_f0_method,
                        filter_radius=rvc_filter_radius,
                        resample_sr=rvc_resample_sr,
                        rms_mix_rate=rvc_rms_mix_rate,
                        protect=rvc_protect,
                        output_dir=stage2_dir,
                        output_format=fmt,
                        emit=emit_from_thread,
                        force_cpu=force_cpu,
                    )
                    async for chunk in _drain_until_done(fut):
                        yield chunk
                    converted_path = fut.result()
                finally:
                    os.chdir(original_cwd)
        except Exception as e:
            yield _runtime_sse({"stage": 2, "status": "failed", "message": str(e)})
            return

        if stop_event.is_set():
            yield _runtime_sse({"stage": 2, "status": "stopped", "message": "已停止"})
            return

        yield _runtime_sse({
            "stage": 2,
            "status": "done",
            "progress": 100,
            "message": "音色转换完成",
            "artifacts": {"converted_vocals": converted_path},
            "fingerprint": fingerprints["stage2"],
        })

    # ── Stage 3: Audio Merge ─────────────────────────────────────────
    can_reuse_stage3 = (
        can_reuse_stage2
        and _stage_reusable("stage3", "final")
    )
    if can_reuse_stage3:
        final_path = prev_arts["final"]
        yield _runtime_sse({
            "stage": 3,
            "status": "skipped",
            "progress": 100,
            "message": "合并阶段未变化，复用上次产物",
            "artifacts": {"final": final_path},
            "fingerprint": fingerprints["stage3"],
        })
    else:
        yield _runtime_sse({"stage": 3, "status": "running", "progress": 0, "message": "正在加载音轨..."})

        # 最终输出文件命名：优先使用任务名，否则回退到原音频文件名。
        _orig_base = task_name or os.path.splitext(os.path.basename(input_path))[0]
        final_path = os.path.join(stage3_dir, f"{_orig_base}-翻唱.{fmt}")
        try:
            fut = loop.run_in_executor(
                None,
                _merge_with_progress,
                instrumental_path,
                converted_path,
                final_path,
                vocal_volume,
                instrumental_volume,
                fmt,
                lambda pct, msg: emit_from_thread(3, pct, msg),
            )
            async for chunk in _drain_until_done(fut):
                yield chunk
            fut.result()
        except Exception as e:
            yield _runtime_sse({"stage": 3, "status": "failed", "message": str(e)})
            return

        yield _runtime_sse({
            "stage": 3,
            "status": "done",
            "progress": 100,
            "message": "合并完成",
            "artifacts": {"final": final_path},
            "fingerprint": fingerprints["stage3"],
        })

    yield _runtime_sse({
        "stage": 0,
        "status": "finished",
        "message": "翻唱完成",
        "fingerprints": fingerprints,
        "artifacts": {
            "vocals": vocals_path,
            "instrumental": instrumental_path,
            "converted_vocals": converted_path,
            "final": final_path,
        },
    })


def _check_model_has_vocals(
    separation_type: str,
    msst_model: str,
    msst_category: str,
    vr_model: str,
) -> Optional[str]:
    """检查所选模型是否产出人声轨道。返回 None 表示正常，str 为错误信息。
    元数据缺失时不阻塞（防御未识别的新模型）。"""
    if separation_type == "msst":
        meta = _msst_stem_meta(msst_category, msst_model)
        if not meta:
            return None
        if not meta.get("has_vocals", False):
            stems = meta.get("stems") or []
            note = meta.get("_note") or ""
            msg = (
                f"所选 MSST 模型「{msst_model}」输出音轨: {', '.join(stems) or '未知'}，"
                f"不包含人声轨道，无法用于翻唱。"
            )
            if note:
                msg += f" {note}"
            return msg
    else:
        meta = _vr_stem_meta(vr_model)
        if not meta:
            return None
        if not meta.get("has_vocals", False):
            stems = meta.get("stems") or []
            return (
                f"所选 VR 模型「{vr_model}」输出音轨: {', '.join(stems) or '未知'}，"
                f"不包含人声轨道，无法用于翻唱。"
            )
    return None


def _pick_stem(outputs: dict, aliases: list) -> Optional[str]:
    for k, v in outputs.items():
        if k.lower() in aliases:
            return v
    return None


def _synthesize_instrumental_from_residual(
    *,
    input_path: str,
    vocals_path: str,
    store_dir: str,
    output_format: str,
) -> str:
    """多轨模型不直接输出伴奏轨时，用 mix - vocals 合成。
    采样率/格式以 vocals_path 为准，长度对齐到较短者。
    """
    import numpy as np
    import soundfile as sf

    mix, sr_mix = sf.read(input_path, always_2d=True)
    voc, sr_voc = sf.read(vocals_path, always_2d=True)

    # 采样率不一致时把 mix 重采样到人声轨的采样率
    if sr_mix != sr_voc:
        try:
            import librosa
            mix = librosa.resample(
                mix.T.astype(np.float32), orig_sr=sr_mix, target_sr=sr_voc
            ).T
            sr_mix = sr_voc
        except Exception:
            pass

    # 通道对齐到 2
    if mix.shape[1] == 1 and voc.shape[1] == 2:
        mix = np.repeat(mix, 2, axis=1)
    if voc.shape[1] == 1 and mix.shape[1] == 2:
        voc = np.repeat(voc, 2, axis=1)

    n = min(mix.shape[0], voc.shape[0])
    instr = mix[:n].astype(np.float32) - voc[:n].astype(np.float32)
    # 防止削波
    peak = float(np.max(np.abs(instr))) if instr.size else 0.0
    if peak > 1.0:
        instr = instr / peak

    base = os.path.splitext(os.path.basename(input_path))[0]
    out_path = os.path.join(store_dir, f"{base}_instrumental_residual.{output_format}")
    sf.write(out_path, instr, sr_voc)
    return out_path


# ──────────────────────────── MSST 分离 ────────────────────────────

def _start_msst_separation(
    *,
    input_path: str,
    msst_model: str,
    msst_category: str,
    store_dir: str,
    output_format: str,
    emit: Callable[[int, int, str], None],
    force_cpu: bool = False,
):
    _ensure_msst_path()

    with open(MSST_MODEL_MAP_PATH, "r", encoding="utf-8") as f:
        msst_map = json.load(f)
    if msst_category not in msst_map:
        raise ValueError(f"未知 MSST 分类: {msst_category}")

    entry = next((m for m in msst_map[msst_category] if m["name"] == msst_model), None)
    if entry is None:
        raise FileNotFoundError(f"MSST 模型不存在: {msst_model}")

    model_path = os.path.join(MODEL_FOLDER, msst_category, msst_model)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"MSST 模型文件未找到: {model_path}")
    config_path = os.path.join(MSST_ROOT, entry["config_path"])
    model_type = entry["model_type"]

    def _tqdm_cb(pct, desc, n, total):
        scaled = _scale_pct(pct, 10, 90)
        # 单调，避免多次 demix 调用时进度回退
        if scaled < state["last_pct"]:
            scaled = state["last_pct"]
        else:
            state["last_pct"] = scaled
        msg = f"分离音频块 {n}/{total} ({pct}%)" if total > 0 else (desc or "处理中")
        emit(1, scaled, msg)

    state = {"last_pct": 10}

    def _build_separator(*, device: str, device_ids: list[int]):
        from inference.msst_infer import MSSeparator
        return MSSeparator(
            model_type=model_type,
            config_path=config_path,
            model_path=model_path,
            device=device,
            device_ids=device_ids,
            output_format=output_format,
            use_tta=False,
            store_dirs=store_dir,
            logger=_msst_logger(),
        )

    def _run_once(*, device: str, device_ids: list[int], decode_input: str):
        sep = _build_separator(device=device, device_ids=device_ids)
        try:
            import librosa
            mix, sr = librosa.load(decode_input, sr=None, mono=False)
            emit(1, 10, "开始音频分离...")
            results = sep.separate(mix)
            emit(1, 92, "保存输出文件...")
            base = os.path.splitext(os.path.basename(input_path))[0]
            outputs = {}
            for instr, audio in results.items():
                sep.save_audio(audio, sr, f"{base}_{instr}", store_dir)
                outputs[instr.lower()] = os.path.join(store_dir, f"{base}_{instr}.{output_format}")
            emit(1, 99, "分离完成")
            return outputs
        finally:
            try:
                sep.del_cache()
            except Exception:
                pass

    def _run():
        with msst_workdir_sync():
            emit(1, 2, "正在加载 MSST 模型...")
            restore = _patch_tqdm_in(["utils.utils"], _tqdm_cb)
            try:
                emit(1, 8, "准备输入音频...")
                decode_input = _ensure_decodeable_audio(input_path, store_dir)
                emit(1, 9, "加载源音频...")
                if force_cpu:
                    emit(1, 10, "用户选择 CPU，使用 CPU 分离...")
                    return _run_once(device="cpu", device_ids=[], decode_input=decode_input)
                try:
                    return _run_once(device="auto", device_ids=[0], decode_input=decode_input)
                except RuntimeError as e:
                    msg = str(e).lower()
                    if "cuda" not in msg and "memory allocation failure" not in msg and "out of memory" not in msg:
                        raise
                    emit(1, 14, "CUDA 分离失败，自动切换 CPU 重试...")
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                    return _run_once(device="cpu", device_ids=[], decode_input=decode_input)
            except Exception:
                raise
            finally:
                restore()

    loop = asyncio.get_running_loop()
    return loop.run_in_executor(None, _run)


# ──────────────────────────── VR 分离 ────────────────────────────

def _start_vr_separation(
    *,
    input_path: str,
    vr_model: str,
    store_dir: str,
    window_size: int,
    aggression: int,
    output_format: str,
    emit: Callable[[int, int, str], None],
    force_cpu: bool = False,
):
    _ensure_msst_path()

    model_path = os.path.join(MODEL_FOLDER, "VR_Models", vr_model)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"VR 模型不存在: {vr_model}")

    # VR 内部有三类 tqdm 循环（按耗时占比 + 出现顺序）：
    #   1) loading_mix.process_bands_n  —— 加载频带，~5s，占 stage1 的 10..18%
    #   2) inference_vr.process_batches —— 实际推理，占 stage1 的 18..88%
    #   3) inference_vr.process_patchse —— 仅 debug 模式生效，可忽略
    # 思路：根据 tqdm 的 desc / total 大致区分循环类型，把进度映射到对应子区段；
    # 同时在 worker 内维护单调递增的 last_emit 值，避免新 tqdm 创建时进度倒退。
    state = {"phase": "load", "last_pct": 10}

    def _tqdm_cb(pct, desc, n, total):
        # "Processing batches" 描述明确表示进入主推理循环；切到该 phase 后不再回退
        is_batch_loop = (desc and "batch" in str(desc).lower())
        if is_batch_loop and state["phase"] != "batch":
            state["phase"] = "batch"

        if state["phase"] == "batch":
            scaled = _scale_pct(pct, 18, 88)
            msg = f"VR 推理批次 {n}/{total} ({pct}%)" if total > 0 else (desc or "推理中")
        else:
            # band 加载阶段：tqdm 用 range(bands_n, 0, -1)，total 通常 = bands_n
            scaled = _scale_pct(pct, 10, 18)
            msg = f"VR 频带加载 {n}/{total}" if total > 0 else (desc or "加载频带")

        # 强制单调，避免进度条"倒退"
        if scaled < state["last_pct"]:
            scaled = state["last_pct"]
        else:
            state["last_pct"] = scaled
        emit(1, scaled, msg)

    def _run_once(*, use_cpu: bool, decode_input: str):
        from modules.vocal_remover.separator import Separator
        vr_params = {
            "batch_size": 2,
            "window_size": window_size,
            "aggression": aggression,
            "enable_tta": False,
            "enable_post_process": False,
            "post_process_threshold": 0.2,
            "high_end_process": False,
        }
        separator = Separator(
            logger=_msst_logger(),
            model_file=model_path,
            output_dir=store_dir,
            output_format=output_format,
            invert_using_spec=False,
            use_cpu=use_cpu,
            vr_params=vr_params,
        )
        try:
            import gc
            emit(1, 10, "开始 VR 分离...")
            results = separator.separate(decode_input)
            emit(1, 92, "保存输出文件...")
            base = os.path.splitext(os.path.basename(input_path))[0]
            outputs = {}
            for stem, audio in results.items():
                separator.save_audio(audio, 44100, f"{base}_{stem}", store_dir)
                outputs[stem.lower()] = os.path.join(store_dir, f"{base}_{stem}.{output_format}")
            del results
            gc.collect()
            emit(1, 99, "分离完成")
            return outputs
        finally:
            try:
                separator.del_cache()
            except Exception:
                pass

    def _run():
        with msst_workdir_sync():
            emit(1, 2, "正在加载 VR 模型...")
            restore = _patch_tqdm_in(
                ["modules.vocal_remover.vr_separator", "modules.vocal_remover.separator"],
                _tqdm_cb,
            )
            try:
                decode_input = _ensure_decodeable_audio(input_path, store_dir)
                if force_cpu:
                    emit(1, 10, "用户选择 CPU，使用 CPU 分离...")
                    return _run_once(use_cpu=True, decode_input=decode_input)
                try:
                    return _run_once(use_cpu=False, decode_input=decode_input)
                except RuntimeError as e:
                    msg = str(e).lower()
                    if "cuda" not in msg and "memory allocation failure" not in msg and "out of memory" not in msg:
                        raise
                    emit(1, 14, "CUDA 分离失败，自动切换 CPU 重试...")
                    try:
                        import torch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                    return _run_once(use_cpu=True, decode_input=decode_input)
            finally:
                restore()

    loop = asyncio.get_running_loop()
    return loop.run_in_executor(None, _run)


# ──────────────────────────── RVC 转换 ────────────────────────────

def _start_rvc_conversion(
    *,
    input_audio: str,
    rvc_model: str,
    index_path: str,
    f0_up_key: int,
    index_rate: float,
    f0_method: str,
    filter_radius: int,
    resample_sr: int,
    rms_mix_rate: float,
    protect: float,
    output_dir: str,
    output_format: str,
    emit: Callable[[int, int, str], None],
    force_cpu: bool = False,
):
    """启动 RVC 推理 Future。调用方必须已经持有 _rvc_cwd_lock 并 chdir 到 RVC_ROOT。"""
    model_full = rvc_model if os.path.isabs(rvc_model) else os.path.join(RVC_WEIGHT_ROOT, rvc_model)
    if not os.path.isfile(model_full):
        raise FileNotFoundError(f"RVC 模型不存在: {rvc_model}")

    def _run():
        patch_torch_load_legacy_weights()
        emit(2, 3, "正在加载 RVC 模型...")
        vc = get_rvc_vc()
        original_device = getattr(vc.config, "device", "cpu")
        original_is_half = bool(getattr(vc.config, "is_half", False))
        if force_cpu:
            emit(2, 5, "用户选择 CPU，切换 RVC 推理到 CPU...")
            vc.config.device = "cpu"
            vc.config.is_half = False
            try:
                vc.get_vc("")
            except Exception:
                pass
        try:
            vc.get_vc(rvc_model)
            emit(2, 12, "模型加载完成，准备 F0 提取...")

            # 估算 vc 调用总次数：pipeline.pipeline 内部按 t_center 切段
            try:
                import librosa
                duration_sec = float(librosa.get_duration(path=input_audio))
            except Exception:
                duration_sec = 60.0

            t_center = getattr(vc.pipeline, "t_center", 16000 * 38)
            samples_16k = duration_sec * 16000
            est_chunks = max(1, int(samples_16k // max(1, t_center)) + 1)

            original_vc = vc.pipeline.vc
            state = {"count": 0, "total": est_chunks, "f0_emitted": False}

            def patched_vc(*args, **kwargs):
                if not state["f0_emitted"]:
                    state["f0_emitted"] = True
                    emit(2, 50, "F0 提取完成，开始音色转换...")
                result = original_vc(*args, **kwargs)
                state["count"] += 1
                cnt = state["count"]
                total = max(1, state["total"])
                raw = min(100, int(cnt * 100 / total))
                scaled = _scale_pct(raw, 55, 92)
                emit(2, scaled, f"音色转换 {cnt}/{total} 段")
                return result

            vc.pipeline.vc = patched_vc
            try:
                emit(2, 25, f"正在用 {f0_method} 提取 F0...")
                try:
                    info, audio_opt = vc.vc_single(
                        0, input_audio, f0_up_key, None, f0_method, "",
                        index_path, index_rate, filter_radius, resample_sr,
                        rms_mix_rate, protect,
                    )
                except RuntimeError as e:
                    # CUDA OOM / half-precision kernel crash: fall back to CPU +
                    # fp32 (mirrors the MSST separator fallback above). This
                    # keeps RTX 10-50 cards usable when a long track blows the
                    # VRAM budget, instead of failing the whole task.
                    msg = str(e).lower()
                    cuda_like = ("cuda" in msg or "out of memory" in msg
                                 or "memory allocation" in msg
                                 or "half" in msg or "half precision" in msg)
                    if not cuda_like or force_cpu:
                        raise
                    emit(2, 30, "CUDA/显存不足，自动切换 CPU + fp32 重试 RVC...")
                    try:
                        import torch as _torch
                        if _torch.cuda.is_available():
                            _torch.cuda.empty_cache()
                    except Exception:
                        pass
                    vc.config.device = "cpu"
                    vc.config.is_half = False
                    vc.get_vc(rvc_model)
                    # re-patch vc counter on the rebuilt pipeline
                    vc.pipeline.vc = patched_vc
                    info, audio_opt = vc.vc_single(
                        0, input_audio, f0_up_key, None, f0_method, "",
                        index_path, index_rate, filter_radius, resample_sr,
                        rms_mix_rate, protect,
                    )
                if audio_opt is None or not isinstance(audio_opt, tuple):
                    raise RuntimeError(f"RVC 转换失败: {info}")
                sr, audio_data = audio_opt
                if audio_data is None:
                    raise RuntimeError(f"RVC 转换失败: {info}")

                emit(2, 95, "写入转换后人声...")
                stem = os.path.splitext(os.path.basename(input_audio))[0]
                out_path = os.path.join(output_dir, f"{stem}_rvc.wav")
                os.makedirs(output_dir, exist_ok=True)
                import soundfile as sf
                sf.write(out_path, audio_data, sr)
                emit(2, 99, "音色转换完成")
                return out_path
            finally:
                try:
                    del vc.pipeline.vc
                except AttributeError:
                    vc.pipeline.vc = original_vc
        finally:
            if force_cpu:
                vc.config.device = original_device
                vc.config.is_half = original_is_half

    loop = asyncio.get_running_loop()
    return loop.run_in_executor(None, _run)


# ──────────────────────────── 合并 ────────────────────────────

def _merge_with_progress(
    instrumental_path: str,
    vocals_path: str,
    output_path: str,
    vocal_volume: float,
    instrumental_volume: float,
    output_format: str,
    emit: Callable[[int, str], None],
) -> str:
    """复刻 services.audio_merge.merge_audio，但在每个子步骤之间发射进度。"""
    import math
    from pydub import AudioSegment

    emit(5, "加载伴奏轨...")
    instrumental = AudioSegment.from_file(instrumental_path)
    emit(25, "加载转换后人声...")
    vocals = AudioSegment.from_file(vocals_path)

    if vocal_volume != 1.0:
        vocals = vocals + 20 * math.log10(max(vocal_volume, 1e-6))
    if instrumental_volume != 1.0:
        instrumental = instrumental + 20 * math.log10(max(instrumental_volume, 1e-6))
    emit(45, "音量调整完成")

    if len(vocals) < len(instrumental):
        vocals = vocals + AudioSegment.silent(duration=len(instrumental) - len(vocals))
    elif len(instrumental) < len(vocals):
        instrumental = instrumental + AudioSegment.silent(duration=len(vocals) - len(instrumental))

    emit(60, "正在叠加音轨...")
    mixed = instrumental.overlay(vocals)
    emit(80, f"导出 {output_format.upper()}...")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fmt = output_format.lower().lstrip(".")
    mixed.export(output_path, format=fmt)
    emit(99, "合并完成")
    return output_path


# ──────────────────────────── ConfigUI 多主人声调度 ────────────────────────────


async def _run_configui_multi(
    *,
    task_id: str,
    input_path: str,
    stage2_dir: str,
    stage3_dir: str,
    preset_data: dict,
    preset_flow_norm: list[dict],
    all_step_outputs: list[dict],
    bindings: list[dict],
    instrumental_fallback_path: Optional[str],
    vocals_fallback_path: Optional[str],
    output_format: str,
    vocal_volume: float,
    instrumental_volume: float,
    rvc_filter_radius: int,
    rvc_resample_sr: int,
    stop_event: asyncio.Event,
    emit_from_thread: Callable[[int, int, str], None],
    drain,
    loop: asyncio.AbstractEventLoop,
    fingerprints: dict,
    task_name: str = "",
) -> AsyncGenerator[str, None]:
    """ConfigUI 多主人声调度：

      - Stage 2：按 bindings 顺序逐个 main_vocals 节点跑 RVC（"主人声优先"）
      - 同步把"其余 keep 末端"按 v2 terminal_label 收集（伴奏/和声/鼓/贝斯/背景音/其他）
        并随机排队作为合并素材（"其余随机"）
      - Stage 3：把所有转换后的人声 + 其余末端 mix 成一首 <原文件名>-翻唱.<fmt>
    """
    from services.preset_schema import keep_terminal_outputs

    # 1) 收集所有 keep 末端，把它们按"主人声 vs 其余"分桶
    terminals = keep_terminal_outputs(preset_data)  # [{node_id, model_name, stem, terminal_label, zh_label}]
    # node_id → flow 下标
    node_to_idx: dict[str, int] = {}
    for i, step in enumerate(preset_flow_norm):
        nid = step.get("_node_id")
        if nid:
            node_to_idx[nid] = i

    def _resolve_artifact(node_id: str, stem: str) -> Optional[str]:
        idx = node_to_idx.get(node_id)
        if idx is None or idx >= len(all_step_outputs):
            return None
        outs = all_step_outputs[idx] or {}
        if stem in outs:
            return outs[stem]
        for k, v in outs.items():
            if k.lower() == (stem or "").lower():
                return v
        return None

    main_vocals_terms = [t for t in terminals if t.get("terminal_label") == "main_vocals"]
    other_terms = [t for t in terminals if t.get("terminal_label") and t.get("terminal_label") != "main_vocals"]

    # 2) 跟 bindings 对齐：bindings 的顺序 = 用户在前端的优先级顺序
    # bindings 里没绑的 main_vocals 终端节点（理论上 canStart 已校验）也保留，按默认 RVC 跳过
    ordered_main: list[dict] = []
    for b in bindings:
        nid = b.get("node_id")
        if not nid:
            continue
        term = next((t for t in main_vocals_terms if t["node_id"] == nid), None)
        if term:
            ordered_main.append({"binding": b, "terminal": term})
    # 把 main_vocals 终端中没有 binding 的也兜底加上（用第一个 binding 的参数）
    bound_node_ids = {b.get("node_id") for b in bindings}
    for t in main_vocals_terms:
        if t["node_id"] not in bound_node_ids:
            if bindings:
                ordered_main.append({"binding": bindings[0], "terminal": t})

    if not ordered_main:
        # 极端情况下 bindings 与终端都对不上，回退用 vocals_fallback_path
        if vocals_fallback_path:
            ordered_main = [{
                "binding": bindings[0] if bindings else {"rvc_model": "", "params": {}},
                "terminal": {"node_id": "_fallback", "model_name": "fallback", "stem": "vocals",
                             "terminal_label": "main_vocals", "zh_label": "主人声"},
            }]
        else:
            yield _sse({"stage": 2, "status": "failed", "message": "ConfigUI 调度：找不到任何主人声音轨可供 RVC"})
            return

    # 3) Stage 2：依次跑每条 main_vocals 的 RVC
    yield _sse({"stage": 2, "status": "running", "progress": 0,
                "message": f"ConfigUI 调度：{len(ordered_main)} 个主人声 → RVC，将按优先级顺序执行"})

    converted_vocals: list[dict] = []  # [{node_id, model_name, rvc_model, path}]
    total = len(ordered_main)

    for i, item in enumerate(ordered_main):
        if stop_event.is_set():
            yield _sse({"stage": 2, "status": "stopped", "message": "已停止"})
            return
        binding = item["binding"]
        term = item["terminal"]
        vocals_input = _resolve_artifact(term["node_id"], term["stem"]) or vocals_fallback_path
        if not vocals_input or not os.path.isfile(vocals_input):
            yield _sse({
                "stage": 2, "sub_stage": i, "sub_total": total,
                "status": "failed",
                "message": f"主人声 #{i+1}「{term.get('model_name','')}」找不到分离出的音轨",
            })
            return

        params = (binding.get("params") or {})
        rvc_model = binding.get("rvc_model") or ""
        if not rvc_model:
            yield _sse({
                "stage": 2, "sub_stage": i, "sub_total": total,
                "status": "failed",
                "message": f"主人声 #{i+1}「{term.get('model_name','')}」未绑定 RVC 模型",
            })
            return

        # 子事件：开始
        yield _sse({
            "stage": 2, "sub_stage": i, "sub_total": total,
            "sub_node_id": term.get("node_id"),
            "sub_model": term.get("model_name", ""),
            "sub_rvc": rvc_model,
            "status": "running", "progress": int(i / total * 100),
            "message": f"[{i+1}/{total}] {rvc_model} 处理 {term.get('model_name','')}…",
        })

        # 子步骤的进度桥：把 RVC 内部 0~100 折算到 stage 2 的全局百分比
        def _make_emit(slot: int):
            def _emit(_stage: int, pct: int, msg: str):
                global_pct = int((slot + max(0, min(100, pct)) / 100.0) / total * 100)
                emit_from_thread(2, global_pct, msg)
            return _emit
        sub_emit = _make_emit(i)

        out_dir = os.path.join(stage2_dir, f"main_{i+1}_{term.get('node_id','')[:8]}")
        os.makedirs(out_dir, exist_ok=True)

        try:
            async with _rvc_cwd_lock:
                init_rvc_env()
                original_cwd = os.getcwd()
                os.chdir(RVC_ROOT)
                try:
                    fut = _start_rvc_conversion(
                        input_audio=vocals_input,
                        rvc_model=rvc_model,
                        index_path=params.get("index_file") or "",
                        f0_up_key=int(params.get("pitch", 0)),
                        index_rate=float(params.get("index_ratio", 0.75)),
                        f0_method=params.get("f0_method", "rmvpe"),
                        filter_radius=int(rvc_filter_radius),
                        resample_sr=int(rvc_resample_sr),
                        rms_mix_rate=float(params.get("rms_mix_rate", 0.25)),
                        protect=float(params.get("protect", 0.33)),
                        output_dir=out_dir,
                        output_format=output_format,
                        emit=sub_emit,
                    )
                    async for chunk in drain(fut):
                        yield chunk
                    out_path = fut.result()
                finally:
                    os.chdir(original_cwd)
        except Exception as e:
            yield _sse({
                "stage": 2, "sub_stage": i, "sub_total": total,
                "status": "failed", "message": f"主人声 #{i+1} RVC 失败：{e}",
            })
            return

        converted_vocals.append({
            "node_id": term.get("node_id"),
            "model_name": term.get("model_name", ""),
            "rvc_model": rvc_model,
            "path": out_path,
        })

        yield _sse({
            "stage": 2, "sub_stage": i, "sub_total": total,
            "sub_node_id": term.get("node_id"),
            "sub_model": term.get("model_name", ""),
            "sub_rvc": rvc_model,
            "status": "done", "progress": int((i + 1) / total * 100),
            "message": f"[{i+1}/{total}] {rvc_model} 完成",
            "sub_artifacts": {"converted_vocals": out_path},
        })

    # 收尾：发 stage 2 done
    primary_converted = converted_vocals[0]["path"] if converted_vocals else (vocals_fallback_path or "")
    yield _sse({
        "stage": 2, "status": "done", "progress": 100,
        "message": f"全部 {len(converted_vocals)} 个主人声 RVC 完成",
        "artifacts": {"converted_vocals": primary_converted},
        "fingerprint": fingerprints["stage2"],
    })

    # 4) Stage 3：多轨合并
    if stop_event.is_set():
        yield _sse({"stage": 3, "status": "stopped", "message": "已停止"})
        return

    # "其余 keep 末端"按 zh_label 收集；随机排队（用户要求"其余随机"）
    other_tracks: list[dict] = []
    for t in other_terms:
        path = _resolve_artifact(t["node_id"], t["stem"])
        if path and os.path.isfile(path):
            other_tracks.append({
                "node_id": t["node_id"],
                "stem": t["stem"],
                "label": t.get("terminal_label"),
                "zh_label": t.get("zh_label") or t.get("terminal_label"),
                "path": path,
            })
    if not other_tracks and instrumental_fallback_path and os.path.isfile(instrumental_fallback_path):
        # 老逻辑兜底：至少把伴奏带上
        other_tracks.append({
            "node_id": "_fallback", "stem": "instrumental",
            "label": "instrumental", "zh_label": "伴奏",
            "path": instrumental_fallback_path,
        })
    random.shuffle(other_tracks)

    yield _sse({
        "stage": 3, "status": "running", "progress": 0,
        "message": f"开始合并：{len(converted_vocals)} 主人声 + {len(other_tracks)} 其余末端",
    })

    _orig_base = task_name or os.path.splitext(os.path.basename(input_path))[0]
    final_path = os.path.join(stage3_dir, f"{_orig_base}-翻唱.{output_format}")

    try:
        all_vocal_paths = [c["path"] for c in converted_vocals]
        all_other_paths = [t["path"] for t in other_tracks]
        fut = loop.run_in_executor(
            None,
            _merge_multi_with_progress,
            all_vocal_paths,
            all_other_paths,
            final_path,
            vocal_volume,
            instrumental_volume,
            output_format,
            lambda pct, msg: emit_from_thread(3, pct, msg),
        )
        async for chunk in drain(fut):
            yield chunk
        fut.result()
    except Exception as e:
        yield _sse({"stage": 3, "status": "failed", "message": f"合并失败：{e}"})
        return

    yield _sse({
        "stage": 3, "status": "done", "progress": 100,
        "message": "合并完成",
        "artifacts": {"final": final_path},
        "fingerprint": fingerprints["stage3"],
        "configui_outputs": {
            "main_vocals": converted_vocals,
            "other_tracks": other_tracks,
        },
    })

    yield _sse({
        "stage": 0, "status": "finished", "message": "ConfigUI 翻唱完成",
        "fingerprints": fingerprints,
        "artifacts": {
            "vocals": vocals_fallback_path,
            "instrumental": instrumental_fallback_path,
            "converted_vocals": primary_converted,
            "final": final_path,
        },
    })


def _merge_multi_with_progress(
    vocal_paths: list[str],
    other_paths: list[str],
    output_path: str,
    vocal_volume: float,
    instrumental_volume: float,
    output_format: str,
    emit: Callable[[int, str], None],
) -> str:
    """把多路转换后人声 + 多路其余末端 mix 成一个最终 wav/flac/mp3。

      - 每路人声叠加用 vocal_volume，其余轨用 instrumental_volume
      - 长度对齐到最长的那一路
    """
    import math
    from pydub import AudioSegment

    if not vocal_paths and not other_paths:
        raise RuntimeError("没有任何音轨可合并")

    emit(5, "加载音轨...")
    segments: list[AudioSegment] = []
    voc_gain_db = 20 * math.log10(max(vocal_volume, 1e-6)) if vocal_volume != 1.0 else 0.0
    inst_gain_db = 20 * math.log10(max(instrumental_volume, 1e-6)) if instrumental_volume != 1.0 else 0.0

    total_files = len(vocal_paths) + len(other_paths)
    loaded = 0

    for p in vocal_paths:
        seg = AudioSegment.from_file(p)
        if voc_gain_db != 0:
            seg = seg + voc_gain_db
        segments.append(seg)
        loaded += 1
        emit(5 + int(45 * loaded / max(total_files, 1)), f"已加载 {loaded}/{total_files}")

    for p in other_paths:
        seg = AudioSegment.from_file(p)
        if inst_gain_db != 0:
            seg = seg + inst_gain_db
        segments.append(seg)
        loaded += 1
        emit(5 + int(45 * loaded / max(total_files, 1)), f"已加载 {loaded}/{total_files}")

    # 对齐长度
    max_len = max(len(s) for s in segments)
    for i, s in enumerate(segments):
        if len(s) < max_len:
            segments[i] = s + AudioSegment.silent(duration=max_len - len(s))

    emit(60, "正在叠加多路音轨...")
    base = segments[0]
    for s in segments[1:]:
        base = base.overlay(s)

    emit(82, f"导出 {output_format.upper()}...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fmt = output_format.lower().lstrip(".")
    base.export(output_path, format=fmt)
    emit(99, "合并完成")
    return output_path
