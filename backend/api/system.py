"""
System API routes.
GPU info, platform info, update check, file upload, restart.
"""

import os
import re
import json
import platform
import shutil
import mimetypes
import sys
from fastapi import APIRouter, UploadFile, File, Query
from fastapi.responses import FileResponse, JSONResponse

from config import MSST_ROOT

router = APIRouter()


def _detect_cpu_name() -> str:
    """获取 CPU 型号名称（跨平台 best-effort）。"""
    try:
        if sys.platform == "win32":
            # Windows: 从注册表读 ProcessorNameString
            import subprocess
            r = subprocess.run(
                ["reg", "query", r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                 "/v", "ProcessorNameString"],
                capture_output=True, text=True, timeout=5,
            )
            for line in r.stdout.splitlines():
                if "ProcessorNameString" in line:
                    return line.split("REG_SZ")[-1].strip()
        elif sys.platform == "darwin":
            import subprocess
            r = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True, text=True, timeout=5,
            )
            name = r.stdout.strip()
            if name:
                return name
        else:
            # Linux: /proc/cpuinfo
            try:
                with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if line.lower().startswith("model name"):
                            return line.split(":", 1)[-1].strip()
            except OSError:
                pass
    except Exception:
        pass
    return platform.processor() or "CPU"


def _sanitize_filename(name: str) -> str:
    """剥掉路径分隔符与 Windows 保留字符；保底返回 'upload.bin'。
    防止 ../ 路径穿越和奇异字符破坏文件系统。"""
    base = os.path.basename(name or "").strip()
    base = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", base).strip(".")
    return base or "upload.bin"


@router.get("/info")
async def system_info():
    """Get system information including GPU details."""
    from gpu_detect import detect_gpu

    gpu = detect_gpu()
    info = {
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "cpu_name": _detect_cpu_name(),
        "gpu": {
            "backend": gpu["backend"],
            "device_name": gpu["device_name"],
            "is_half": gpu["is_half"],
            "torch_device": gpu["torch_device"],
        },
        "devices": [],
    }
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                info["devices"].append({
                    "id": i,
                    "name": torch.cuda.get_device_name(i),
                    "type": "cuda",
                })
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info["devices"].append({"id": 0, "name": "MPS", "type": "mps"})
        else:
            info["devices"].append({"id": 0, "name": gpu["device_name"], "type": gpu["backend"]})
    except ImportError:
        info["devices"].append({"id": 0, "name": "CPU (torch not found)", "type": "cpu"})
    return info


@router.get("/check-update")
async def check_update():
    """Compatibility endpoint for the old settings page update check.

    The desktop client now uses /api/client-updates/latest for real cloud
    updates. This endpoint still returns accurate local version metadata so old
    callers do not get a fake hard-coded response.
    """
    current_version = "2.0.2"
    candidates = [
        os.path.join(MSST_ROOT, "data", "version.json"),
        os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "package.json"),
        os.path.join(os.path.dirname(__file__), "..", "..", "package.json"),
    ]
    for path in candidates:
        try:
            if not os.path.isfile(path):
                continue
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            version = data.get("version")
            if version:
                current_version = str(version)
                break
        except (OSError, json.JSONDecodeError):
            continue
    return {
        "current_version": current_version,
        "latest_version": current_version,
        "update_available": False,
        "message": "请使用客户端更新接口 /api/client-updates/latest 检查云端更新",
    }


@router.post("/diagnose-missing-module")
async def diagnose_missing_module(payload: dict = None):
    """Inspect an arbitrary error string and report whether it corresponds to a
    missing / broken Python package that can be fixed by ``pip install``.

    The desktop client calls this whenever a task or the boot sequence fails,
    so it can pop the one-click "install this package" dialog. Always returns
    a dict, never raises.

    Request body: ``{"error": "<traceback or message>"}``
    Response: ``{"missing": true, "module": "cv2", "install_spec": "opencv-python", "kind": "module_not_found", "raw": "..."}``
    or ``{"missing": false}``.
    """
    from pydantic import BaseModel
    from services.pip_recovery import diagnose

    class _Req(BaseModel):
        error: str = ""

    try:
        body = _Req(**(payload or {}))
    except Exception:
        body = _Req(error=str(payload or ""))
    return diagnose(body.error)


@router.post("/restart")
async def restart():
    """Restart the WebUI backend."""
    return JSONResponse(
        status_code=202,
        content={
            "status": "manual_required",
            "message": "当前后端由桌面启动器/开发命令托管，已收到重启请求；请通过客户端重启或关闭后重新启动。",
            "pid": os.getpid(),
            "python": sys.executable,
        },
    )


@router.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a file to the server tmpdir."""
    upload_dir = os.path.join(MSST_ROOT, "tmpdir")
    os.makedirs(upload_dir, exist_ok=True)
    safe_name = _sanitize_filename(file.filename)
    file_path = os.path.join(upload_dir, safe_name)
    # 二次校验：确保最终路径仍在 upload_dir 内（极端情况下 _sanitize 后仍可能拼出怪东西）
    abs_upload = os.path.abspath(upload_dir)
    abs_path = os.path.abspath(file_path)
    if not abs_path.startswith(abs_upload + os.sep):
        return JSONResponse(status_code=400, content={"detail": "非法的文件名"})
    # 流式写入避免大文件 OOM
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"status": "ok", "path": file_path, "filename": safe_name}


@router.get("/local-file")
async def serve_local_file(path: str = Query(..., description="Absolute filesystem path")):
    """Stream a local file by absolute path. Used by the browser dev environment
    where <audio src="D:/..."/> cannot load disk files. The Tauri shell can use
    the asset:// protocol directly and skip this route.

    安全闸：只允许读取项目目录下的文件（MSST_ROOT / RVC_ROOT / 项目根目录），
    防止暴露用户磁盘上的任意文件给本地或局域网内的浏览器。
    """
    if not os.path.isabs(path) or not os.path.isfile(path):
        return JSONResponse(status_code=404, content={"detail": f"File not found: {path}"})

    abs_path = os.path.abspath(path)
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    allowed_roots = [
        os.path.abspath(MSST_ROOT),
        project_root,
    ]
    try:
        from rvc_config import RVC_ROOT
        allowed_roots.append(os.path.abspath(RVC_ROOT))
    except Exception:
        pass

    if not any(
        abs_path == root or abs_path.startswith(root + os.sep)
        for root in allowed_roots
    ):
        return JSONResponse(status_code=403, content={"detail": "拒绝访问：路径不在允许的项目目录内"})

    mime, _ = mimetypes.guess_type(path)
    return FileResponse(path, media_type=mime or "application/octet-stream")
