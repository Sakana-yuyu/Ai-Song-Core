"""
Tools API routes.
Audio conversion, merge, SDR calculation, and voice-to-MIDI status handling.
"""

from __future__ import annotations

import hashlib
import math
import os
import shutil
import sys
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf
from fastapi import APIRouter, File, Form, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from config import MSST_ROOT, msst_workdir_sync
from rvc_config import init_rvc_env, configure_pydub_ffmpeg

router = APIRouter()

SUPPORTED_AUDIO_EXTS = {".mp3", ".flac", ".wav", ".ogg", ".m4a", ".wma", ".aac", ".opus", ".aiff", ".aif"}
TOOLS_RESULT_DIR = os.path.abspath(os.path.join(MSST_ROOT, "results", "tools"))
SOME_WEIGHT = os.path.join(MSST_ROOT, "tools", "SOME_weights", "model_steps_64000_simplified.ckpt")
SOME_CONFIG = os.path.join(MSST_ROOT, "configs_backup", "config_some.yaml")


class MergeRequest(BaseModel):
    input_dir: str = "input/"
    output_dir: str = "results/tools"


def _safe_stem(name: str) -> str:
    stem = Path(name or "audio").stem.strip()
    for ch in '\\/:*?"<>|\x00':
        stem = stem.replace(ch, "_")
    return stem.strip(" .") or "audio"


def _safe_ext(ext: str, allowed: Iterable[str]) -> str:
    normalized = "." + (ext or "wav").lower().lstrip(".")
    if normalized not in allowed:
        raise ValueError(f"不支持的格式：{normalized}")
    return normalized


def _ensure_ffmpeg() -> str | None:
    init_rvc_env()
    return configure_pydub_ffmpeg()


def _resolve_output_dir(output_dir: str | None) -> str:
    raw = (output_dir or "").strip().replace("\\", os.sep).replace("/", os.sep)
    if not raw or raw in {".", "results", "results" + os.sep}:
        target = TOOLS_RESULT_DIR
    elif os.path.isabs(raw):
        target = os.path.abspath(raw)
    else:
        target = os.path.abspath(os.path.join(MSST_ROOT, raw))
    os.makedirs(target, exist_ok=True)
    return target


def _resolve_input_dir(input_dir: str | None) -> str:
    raw = (input_dir or "").strip().replace("\\", os.sep).replace("/", os.sep)
    if not raw:
        return os.path.abspath(MSST_ROOT)
    if os.path.isabs(raw):
        return os.path.abspath(raw)
    return os.path.abspath(os.path.join(MSST_ROOT, raw))


def _unique_path(directory: str, filename: str) -> str:
    base = Path(filename).stem
    ext = Path(filename).suffix
    candidate = os.path.join(directory, filename)
    if not os.path.exists(candidate):
        return candidate
    short = hashlib.sha1(filename.encode("utf-8")).hexdigest()[:8]
    return os.path.join(directory, f"{base}_{short}{ext}")


async def _save_upload(upload: UploadFile, directory: str) -> str:
    safe_name = _safe_stem(upload.filename or "audio") + Path(upload.filename or ".wav").suffix.lower()
    path = _unique_path(directory, safe_name)
    with open(path, "wb") as f:
        shutil.copyfileobj(upload.file, f)
    return path


def _validate_audio_uploads(files: list[UploadFile]) -> str | None:
    for upload in files:
        ext = Path(upload.filename or "").suffix.lower()
        if ext not in SUPPORTED_AUDIO_EXTS:
            return f"不支持的音频格式：{upload.filename or '未命名文件'}。支持格式：{', '.join(sorted(SUPPORTED_AUDIO_EXTS))}"
    return None


@router.post("/convert")
async def convert_audio(
    files: list[UploadFile] = File(...),
    output_format: str = Form("wav"),
    output_dir: str = Form("results/tools"),
    sample_rate: int = Form(44100),
    channels: int = Form(2),
    wav_bit_depth: str = Form("PCM-16"),
    flac_bit_depth: str = Form("16-bit"),
    mp3_bit_rate: str = Form("320k"),
    ogg_bit_rate: str = Form("320k"),
):
    """Convert uploaded audio files with ffmpeg and return local output paths."""
    ffmpeg = _ensure_ffmpeg()
    if not ffmpeg:
        return JSONResponse(status_code=500, content={"detail": "ffmpeg 未安装或未加入 PATH，无法转换音频"})
    invalid = _validate_audio_uploads(files)
    if invalid:
        return JSONResponse(status_code=400, content={"detail": invalid})

    try:
        out_ext = _safe_ext(output_format, SUPPORTED_AUDIO_EXTS)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    if sample_rate not in {32000, 44100, 48000}:
        return JSONResponse(status_code=400, content={"detail": "采样率仅支持 32000 / 44100 / 48000"})
    if channels not in {1, 2}:
        return JSONResponse(status_code=400, content={"detail": "声道仅支持单声道或立体声"})

    output_root = _resolve_output_dir(output_dir)
    outputs: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="tools_convert_") as tmp:
        for upload in files:
            src = await _save_upload(upload, tmp)
            dst = _unique_path(output_root, f"{_safe_stem(upload.filename or 'audio')}{out_ext}")
            cmd = [ffmpeg, "-y", "-i", src, "-ar", str(sample_rate), "-ac", str(channels)]
            if out_ext == ".wav":
                cmd += ["-c:a", "pcm_s16le" if wav_bit_depth == "PCM-16" else "pcm_s24le"]
            elif out_ext == ".flac":
                cmd += ["-sample_fmt", "s16" if flac_bit_depth.startswith("16") else "s32"]
            elif out_ext == ".mp3":
                cmd += ["-b:a", mp3_bit_rate]
            elif out_ext == ".ogg":
                cmd += ["-b:a", ogg_bit_rate]
            cmd.append(dst)

            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="ignore")
            if proc.returncode != 0 or not os.path.isfile(dst):
                detail = "\n".join((proc.stderr or "").splitlines()[-8:]) or "ffmpeg 转换失败"
                return JSONResponse(status_code=500, content={"detail": detail})
            outputs.append({"source": upload.filename, "path": dst, "filename": os.path.basename(dst)})

    return {"status": "ok", "message": f"已转换 {len(outputs)} 个文件", "outputs": outputs}


@router.post("/merge")
async def merge_audio(req: MergeRequest):
    """Concatenate all supported audio files in a directory into one wav file."""
    ffmpeg = _ensure_ffmpeg()
    if not ffmpeg:
        return JSONResponse(status_code=500, content={"detail": "ffmpeg 未安装或未加入 PATH，无法合并音频"})

    input_dir = _resolve_input_dir(req.input_dir)
    if not os.path.isdir(input_dir):
        return JSONResponse(status_code=400, content={"detail": f"输入目录不存在：{req.input_dir}"})

    files = [
        os.path.join(input_dir, name)
        for name in sorted(os.listdir(input_dir))
        if Path(name).suffix.lower() in SUPPORTED_AUDIO_EXTS
    ]
    if not files:
        return JSONResponse(status_code=400, content={"detail": "输入目录中没有可合并的音频文件"})

    output_root = _resolve_output_dir(req.output_dir)
    output_path = _unique_path(output_root, f"merged_audio_{_safe_stem(os.path.basename(input_dir))}.wav")
    try:
        from pydub import AudioSegment

        merged = AudioSegment.empty()
        for path in files:
            merged += AudioSegment.from_file(path)
        merged.export(output_path, format="wav")
    except Exception as exc:
        return JSONResponse(status_code=500, content={"detail": f"合并音频失败：{exc}"})

    return {
        "status": "ok",
        "message": f"已合并 {len(files)} 个文件",
        "output": {"path": output_path, "filename": os.path.basename(output_path)},
    }


@router.post("/merge-files")
async def merge_uploaded_audio(
    files: list[UploadFile] = File(...),
    output_dir: str = Form("results/tools"),
):
    """Concatenate uploaded audio files into one wav file."""
    ffmpeg = _ensure_ffmpeg()
    if not ffmpeg:
        return JSONResponse(status_code=500, content={"detail": "ffmpeg 未安装或未加入 PATH，无法合并音频"})
    if len(files) < 2:
        return JSONResponse(status_code=400, content={"detail": "请至少上传 2 个音频文件进行合并"})

    output_root = _resolve_output_dir(output_dir)
    output_path = _unique_path(output_root, "merged_audio_uploads.wav")
    with tempfile.TemporaryDirectory(prefix="tools_merge_") as tmp:
        invalid = _validate_audio_uploads(files)
        if invalid:
            return JSONResponse(status_code=400, content={"detail": invalid})
        saved_files = []
        for upload in files:
            saved_files.append(await _save_upload(upload, tmp))

        try:
            from pydub import AudioSegment

            merged = AudioSegment.empty()
            for path in saved_files:
                merged += AudioSegment.from_file(path)
            merged.export(output_path, format="wav")
        except Exception as exc:
            return JSONResponse(status_code=500, content={"detail": f"合并音频失败：{exc}"})

    return {
        "status": "ok",
        "message": f"已合并 {len(files)} 个文件",
        "output": {"path": output_path, "filename": os.path.basename(output_path)},
    }


@router.post("/sdr")
async def calculate_sdr(reference: UploadFile = File(...), estimated: UploadFile = File(...)):
    """Calculate a basic SDR score between two wav-compatible audio files."""
    invalid = _validate_audio_uploads([reference, estimated])
    if invalid:
        return JSONResponse(status_code=400, content={"detail": invalid})
    with tempfile.TemporaryDirectory(prefix="tools_sdr_") as tmp:
        ref_path = await _save_upload(reference, tmp)
        est_path = await _save_upload(estimated, tmp)
        try:
            ref_data, ref_sr = sf.read(ref_path, always_2d=True)
            est_data, est_sr = sf.read(est_path, always_2d=True)
        except Exception as exc:
            return JSONResponse(status_code=400, content={"detail": f"读取音频失败：{exc}"})

    if ref_sr != est_sr:
        return JSONResponse(status_code=400, content={"detail": f"采样率不一致：参考 {ref_sr} Hz，待估 {est_sr} Hz"})

    min_len = min(len(ref_data), len(est_data))
    min_ch = min(ref_data.shape[1], est_data.shape[1])
    if min_len <= 0 or min_ch <= 0:
        return JSONResponse(status_code=400, content={"detail": "音频为空，无法计算 SDR"})

    ref_arr = ref_data[:min_len, :min_ch].astype(np.float64)
    est_arr = est_data[:min_len, :min_ch].astype(np.float64)
    noise = ref_arr - est_arr
    signal_power = float(np.sum(ref_arr * ref_arr))
    noise_power = float(np.sum(noise * noise))
    if signal_power <= 1e-12:
        return JSONResponse(status_code=400, content={"detail": "参考音频能量过低，无法计算 SDR"})

    sdr = 99.0 if noise_power <= 1e-12 else 10.0 * math.log10(signal_power / noise_power)
    return {"status": "ok", "sdr": round(float(sdr), 4), "message": f"SDR = {sdr:.4f} dB"}


@router.post("/some")
async def voice_to_midi(
    audio: UploadFile = File(...),
    bpm: int = Form(120),
    output_dir: str = Form("results/tools"),
):
    """Convert a clean vocal audio file to MIDI with the bundled SOME runtime."""
    if bpm <= 0 or bpm > 300:
        return JSONResponse(status_code=400, content={"detail": "BPM 需要在 1-300 之间"})
    invalid = _validate_audio_uploads([audio])
    if invalid:
        return JSONResponse(status_code=400, content={"detail": invalid})
    if not os.path.isfile(SOME_WEIGHT):
        return JSONResponse(
            status_code=400,
            content={
                "detail": f"缺少 SOME 权重：{SOME_WEIGHT}。请先在安装模型/资源下载中补齐 model_steps_64000_simplified.ckpt。",
                "status": "missing_weight",
            },
        )
    if not os.path.isfile(SOME_CONFIG):
        return JSONResponse(status_code=500, content={"detail": f"缺少 SOME 配置文件：{SOME_CONFIG}"})

    output_root = _resolve_output_dir(output_dir)
    with tempfile.TemporaryDirectory(prefix="tools_some_") as tmp:
        src = await _save_upload(audio, tmp)
        try:
            if MSST_ROOT not in sys.path:
                sys.path.insert(0, MSST_ROOT)
            with msst_workdir_sync():
                from tools.SOME.infer import infer

                midi_path = infer(SOME_WEIGHT, SOME_CONFIG, src, output_root, float(bpm))
        except Exception as exc:
            return JSONResponse(status_code=500, content={"detail": f"SOME 转换失败：{exc}"})

    if not midi_path or not os.path.isfile(midi_path):
        return JSONResponse(status_code=500, content={"detail": "SOME 未生成 MIDI 文件"})
    return {
        "status": "ok",
        "message": f"MIDI 转换完成：{midi_path}",
        "output": {"path": midi_path, "filename": os.path.basename(midi_path)},
    }


@router.get("/status")
async def tools_status():
    """Return runtime dependency status for the tools page."""
    ffmpeg = _ensure_ffmpeg()
    return {
        "ffmpeg": {
            "available": bool(ffmpeg),
            "path": ffmpeg,
        },
        "some": {
            "weight_ready": os.path.isfile(SOME_WEIGHT),
            "config_ready": os.path.isfile(SOME_CONFIG),
            "weight_path": SOME_WEIGHT,
            "config_path": SOME_CONFIG,
            "asset_id": "some-midi-weight",
        },
    }
