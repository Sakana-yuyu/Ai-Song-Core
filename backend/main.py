"""
MSST WebUI v2 - FastAPI Backend
Serves as the API layer between the Vue 3 frontend and the Python inference/training engines.
"""

import os
import sys
import shutil
import platform
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import logging_setup

from api.inference import router as inference_router
from api.models import router as models_router
from api.training import router as training_router
from api.tools import router as tools_router
from api.settings import router as settings_router
from api.preset import router as preset_router
from api.configui import router as configui_router
from api.system import router as system_router
from api.ws import router as ws_router
from api.rvc_inference import router as rvc_inference_router
from api.rvc_uvr5 import router as rvc_uvr5_router
from api.rvc_training import router as rvc_training_router
from api.rvc_ckpt import router as rvc_ckpt_router
from api.rvc_model_meta import router as rvc_model_meta_router
from api.rvc_model_upload import router as rvc_model_upload_router
from api.cover import router as cover_router
from config import MSST_ROOT, WEBUI_CONFIG_PATH
from rvc_config import RVC_ROOT, init_rvc_env
from services.runtime_compat import patch_numpy_legacy_aliases, patch_torch_load_legacy_weights


REQUIRED_PY = (3, 11)
APP_VERSION = os.environ.get("ASC_APP_VERSION", "2.0.2")

# Configure logging eagerly — must run before uvicorn imports anything that
# would otherwise install its own basic config.
logging_setup.configure()
log = logging.getLogger("msst.main")


# 启动状态机：splash 页通过 /api/health 拉取这里的内容判断是否进入主界面。
# stage 标识当前正在做的事；ready=True 之后前端才允许跳转。
BOOT_STATE = {
    "ready": False,
    "stage": "starting",
    "stages_done": [],
    "started_at": None,
    "ready_at": None,
    "error": None,
}


def _set_stage(stage: str):
    BOOT_STATE["stage"] = stage
    log.info("[boot] stage → %s", stage)


def _mark_done(stage: str):
    if stage not in BOOT_STATE["stages_done"]:
        BOOT_STATE["stages_done"].append(stage)
    log.info("[boot] stage done: %s", stage)


def _seed_runtime_data():
    """Copy data_backup → data on first launch so MSST has its config files."""
    data_dir = os.path.join(MSST_ROOT, "data")
    backup_dir = os.path.join(MSST_ROOT, "data_backup")
    if os.path.isdir(backup_dir) and not os.path.exists(WEBUI_CONFIG_PATH):
        os.makedirs(data_dir, exist_ok=True)
        for name in os.listdir(backup_dir):
            src = os.path.join(backup_dir, name)
            dst = os.path.join(data_dir, name)
            if os.path.exists(dst):
                continue
            if os.path.isdir(src):
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
        log.info("Seeded %s from data_backup", data_dir)


def _seed_runtime_configs():
    """Copy configs_backup → configs once. MSST 推理时用相对路径如
    `configs/vocal_models/<model>.yaml` 找配置文件，而仓库只在 _backup 中
    自带这些 YAML，需要在首次启动时同步到 configs/。"""
    configs_dir = os.path.join(MSST_ROOT, "configs")
    backup_dir = os.path.join(MSST_ROOT, "configs_backup")
    if not os.path.isdir(backup_dir):
        return
    os.makedirs(configs_dir, exist_ok=True)
    copied = 0
    for name in os.listdir(backup_dir):
        src = os.path.join(backup_dir, name)
        dst = os.path.join(configs_dir, name)
        if os.path.isdir(src):
            if not os.path.isdir(dst):
                shutil.copytree(src, dst)
                copied += 1
        else:
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
                copied += 1
    if copied:
        log.info("Seeded %s entries from configs_backup → configs", copied)


def _check_python_version():
    actual = sys.version_info[:2]
    if actual != REQUIRED_PY:
        log.warning(
            "running under Python %d.%d, but the project is pinned to %d.%d. "
            "Use scripts/bootstrap to install the bundled runtime.",
            actual[0], actual[1], REQUIRED_PY[0], REQUIRED_PY[1],
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    import time
    BOOT_STATE["started_at"] = time.time()
    try:
        _set_stage("checking_python")
        _check_python_version()
        _mark_done("checking_python")

        _set_stage("preparing_paths")
        if MSST_ROOT not in sys.path:
            sys.path.insert(0, MSST_ROOT)
        _mark_done("preparing_paths")

        _set_stage("seeding_data")
        _seed_runtime_data()
        _seed_runtime_configs()
        _mark_done("seeding_data")

        log.info("MSST_ROOT=%s", MSST_ROOT)
        log.info("Platform: %s %s", platform.system(), platform.machine())
        log.info("Python: %s", sys.executable)

        _set_stage("patch_runtime_compat")
        patch_numpy_legacy_aliases()
        # 尽早打 torch.load 补丁：让 weights_only 默认 False，否则 PyTorch ≥2.5
        # 会拒绝加载 fairseq 的 HuBERT checkpoint（UnpicklingError），导致 RVC 推理失败。
        # 必须在 fairseq / RVC 任何模块 import 之前生效。
        patch_torch_load_legacy_weights()
        _mark_done("patch_runtime_compat")

        _set_stage("init_rvc_env")
        init_rvc_env()
        log.info("RVC_ROOT=%s", RVC_ROOT)
        _mark_done("init_rvc_env")

        _set_stage("scan_cover_tasks")
        # 扫描磁盘恢复 cover 任务
        from services import cover_repository
        cover_repository.init()
        _mark_done("scan_cover_tasks")

        BOOT_STATE["ready_at"] = time.time()
        BOOT_STATE["ready"] = True
        _set_stage("ready")
        log.info(
            "[boot] backend ready in %.2fs",
            BOOT_STATE["ready_at"] - BOOT_STATE["started_at"],
        )
    except Exception as e:
        # splash 页轮询 boot-status 时可以读到 error 字段，避免无限挂起
        BOOT_STATE["error"] = f"{type(e).__name__}: {e}"
        log.exception("[boot] startup failed at stage %s", BOOT_STATE["stage"])
        # 让 FastAPI 的健康检查继续可用，但 ready 仍为 False
    yield
    log.info("Shutting down...")


app = FastAPI(
    title="MSST WebUI API",
    version=APP_VERSION,
    lifespan=lifespan,
)

_default_origins = (
    "http://localhost:3000,http://127.0.0.1:3000,"
    "http://localhost:5173,http://127.0.0.1:5173,"
    "tauri://localhost,http://tauri.localhost"
)
_allowed = [o.strip() for o in os.environ.get("MSST_CORS_ORIGINS", _default_origins).split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 本地会话鉴权中间件：所有 /api/* 请求（白名单除外）必须携带云端签发的
# X-Local-Session 票据。防破解核心：本地推理/训练接口不再零鉴权。
# 开发模式（ASC_LOCAL_SESSION_SECRET 未配置）自动放行，便于本地调试。
from auth_middleware import auth_middleware as _local_session_auth_middleware  # noqa: E402

app.middleware("http")(_local_session_auth_middleware)

app.include_router(inference_router, prefix="/api/inference", tags=["Inference"])
app.include_router(models_router, prefix="/api/models", tags=["Models"])
app.include_router(training_router, prefix="/api/training", tags=["Training"])
app.include_router(tools_router, prefix="/api/tools", tags=["Tools"])
app.include_router(settings_router, prefix="/api/settings", tags=["Settings"])
app.include_router(preset_router, prefix="/api/presets", tags=["Presets"])
app.include_router(configui_router, prefix="/api/configui", tags=["ConfigUI"])
app.include_router(system_router, prefix="/api/system", tags=["System"])
app.include_router(ws_router, tags=["WebSocket"])
app.include_router(rvc_inference_router, prefix="/api/rvc/infer", tags=["RVC Inference"])
app.include_router(rvc_uvr5_router, prefix="/api/rvc/uvr5", tags=["RVC UVR5"])
app.include_router(rvc_training_router, prefix="/api/rvc/train", tags=["RVC Training"])
app.include_router(rvc_ckpt_router, prefix="/api/rvc/ckpt", tags=["RVC Checkpoint"])
app.include_router(rvc_model_meta_router, prefix="/api/rvc/model-meta", tags=["RVC Model Meta"])
app.include_router(rvc_model_upload_router, prefix="/api/rvc", tags=["RVC Model Upload"])
app.include_router(cover_router, prefix="/api/cover", tags=["Cover Song"])


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "version": APP_VERSION,
        "python": platform.python_version(),
        # ↓ Splash 页用这两个字段判断是否进入主界面
        "ready": BOOT_STATE["ready"],
        "stage": BOOT_STATE["stage"],
        "stages_done": list(BOOT_STATE["stages_done"]),
    }


@app.get("/api/boot-status")
async def boot_status():
    """Splash 页轮询入口。轻量级，仅返回布尔与阶段标识。"""
    return {
        "ready": BOOT_STATE["ready"],
        "stage": BOOT_STATE["stage"],
        "stages_done": list(BOOT_STATE["stages_done"]),
        "started_at": BOOT_STATE["started_at"],
        "ready_at": BOOT_STATE["ready_at"],
        "error": BOOT_STATE["error"],
    }


@app.get("/api/boot-log")
async def boot_log_stream():
    """SSE 流：tail 本次启动的 backend-boot.log，把每一行实时推给 splash 页。
    ready=True 后再多推 0.5 秒再关闭，让前端能看到「ready」一行。
    """
    import asyncio
    from fastapi.responses import StreamingResponse
    from logging_setup import boot_log_path

    log_file = boot_log_path()

    async def gen():
        # 文件可能还没创建，先等一下
        for _ in range(20):
            if log_file.exists():
                break
            await asyncio.sleep(0.1)
        if not log_file.exists():
            yield "data: [boot-log] file not found\n\n"
            return

        # 先把已经写入的全量推一次（用户开页时可能后端已经跑了几秒）
        try:
            with open(log_file, "r", encoding="utf-8", errors="replace") as f:
                initial = f.read()
        except Exception as e:
            yield f"data: [boot-log] read error: {e}\n\n"
            return
        for line in initial.splitlines():
            if line.strip():
                yield f"data: {line}\n\n"

        # 然后开始 tail 增量
        offset = len(initial.encode("utf-8"))
        idle_after_ready = 0.0
        while True:
            try:
                with open(log_file, "r", encoding="utf-8", errors="replace") as f:
                    f.seek(offset)
                    chunk = f.read()
                    if chunk:
                        offset += len(chunk.encode("utf-8"))
                        for line in chunk.splitlines():
                            if line.strip():
                                yield f"data: {line}\n\n"
            except FileNotFoundError:
                pass
            await asyncio.sleep(0.25)
            # 启动失败也要终止 SSE，否则前端 splash 永远卡住
            if BOOT_STATE["error"]:
                yield f"data: [boot-log] ✘ ERROR: {BOOT_STATE['error']}\n\n"
                break
            if BOOT_STATE["ready"]:
                idle_after_ready += 0.25
                # ready 后再 tail 1 秒，确保最后几条日志推完
                if idle_after_ready > 1.0:
                    yield "data: [boot-log] ✦ READY ✦\n\n"
                    break

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/restart")
async def restart_backend():
    """Restart the backend process. Spawns a new fully-detached process that
    waits for the parent's socket to free before binding, then exits the
    current process.

    设计要点（避免重启失败）：
      1. 子进程关闭 reload watcher（避免双层 uvicorn 进程）。
      2. 子进程通过 MSST_RESTART_WAIT=1 触发启动前的端口轮询等待，让
         TIME_WAIT 释放后再 bind。
      3. 子进程用 DETACHED_PROCESS + 重定向 stdio 到 NUL 完全脱离父，
         否则父退出时会带走子进程的句柄。
      4. 父进程多等 0.8 秒再 os._exit，给子进程足够时间初始化。
    """
    import asyncio
    import subprocess

    async def _restart():
        await asyncio.sleep(0.3)
        log.info("Restart requested — spawning new process and exiting")
        env = {**os.environ}
        env["MSST_RELOAD"] = "0"          # 子进程禁用 reload，避免再 fork
        env["MSST_RESTART_WAIT"] = "1"    # 子进程启动前先等端口可用

        kwargs: dict = {
            "cwd": os.path.dirname(os.path.abspath(__file__)),
            "env": env,
        }
        if sys.platform == "win32":
            DETACHED = 0x00000008  # DETACHED_PROCESS
            CREATE_NEW_GROUP = subprocess.CREATE_NEW_PROCESS_GROUP
            kwargs["creationflags"] = DETACHED | CREATE_NEW_GROUP
            kwargs["close_fds"] = True
            # 把 stdio 切断，免得父进程退出时连累子进程
            kwargs["stdin"]  = subprocess.DEVNULL
            kwargs["stdout"] = subprocess.DEVNULL
            kwargs["stderr"] = subprocess.DEVNULL
        else:
            kwargs["start_new_session"] = True
            kwargs["stdin"]  = subprocess.DEVNULL
            kwargs["stdout"] = subprocess.DEVNULL
            kwargs["stderr"] = subprocess.DEVNULL

        subprocess.Popen([sys.executable, "main.py"], **kwargs)
        # 给子进程 0.8s 准备时间（再被父进程退出影响时它已脱离）
        await asyncio.sleep(0.8)
        os._exit(0)

    asyncio.ensure_future(_restart())
    return {"status": "ok", "message": "Backend is restarting..."}


frontend_dist = os.path.join(os.path.dirname(__file__), "..", "frontend", "dist")

results_dir = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(results_dir, exist_ok=True)
app.mount("/results", StaticFiles(directory=results_dir), name="results")

if os.path.isdir(frontend_dist):
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    # 默认只监听本机回环，防止裸跑后端时被局域网其他设备直接访问。
    # Tauri 启动器会显式设 MSST_HOST=127.0.0.1；裸跑场景也默认安全。
    host = os.environ.get("MSST_HOST", "127.0.0.1")
    port = int(os.environ.get("MSST_PORT", "8000"))
    reload = os.environ.get("MSST_RELOAD", "0") == "1"
    log_level = os.environ.get("MSST_LOG_LEVEL", "info").lower()

    # 重启场景：父进程刚退出但内核可能还在 TIME_WAIT，先轮询端口直到可 bind。
    if os.environ.get("MSST_RESTART_WAIT") == "1":
        import socket
        import time as _t
        deadline = _t.time() + 30.0
        attempts = 0
        while _t.time() < deadline:
            attempts += 1
            try:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind(("0.0.0.0", port))
                s.close()
                log.info("[restart-wait] port %d available after %d attempts", port, attempts)
                break
            except OSError:
                _t.sleep(0.3)
        else:
            log.error("[restart-wait] port %d not free after 30s, exiting", port)
            sys.exit(1)

    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=reload,
        log_level=log_level,
        access_log=True,
    )
