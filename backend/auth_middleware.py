"""
本地后端鉴权中间件（新手免费 + 专业强校验）。

策略：
  - 无票据 → 放行（标记 anonymous）。这是新手模式（QuickCover 一键翻唱，
    未登录、离线模式）的入口——必须可用。
  - 有票据 → 强校验（HMAC 签名 + 过期 + machineId 绑定）。校验失败 → 401。
    这防止伪造票据绕过专业模式的激活码校验。

防破解的强拦截分层：
  1. 前端 feature guard：专业功能（configui_cover / rvc_training 等）必须
     登录 + 激活码才放行；免费功能（quick_cover）离线也放行。
  2. 本中间件：有票据时强校验（防伪造），无票据放行（新手模式）。
  3. 云端配额：登录用户的每日免费额度 / 会员额度。

票据由云端 server/backend 的 LocalSessionService.issue() 用 HMAC-SHA256 签发，
格式（JWT-like 三段式，URL-safe base64）：
    base64url(header).base64url(payload).base64url(HMAC-SHA256(secret, header.payload))
    payload = { uid, username, machineId, tier, iat, exp }
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import time

log = logging.getLogger("msst.auth")

# 启动期必需的接口：前端 splash 页轮询这些判断后端是否 ready，此时还没登录。
# 没有 boot-status 前端无法进入登录页 → 整个流程死锁。
WHITELIST_PREFIXES = (
    "/api/health",
    "/api/boot-status",
    "/api/boot-log",
    "/api/system/info",  # GPU/设备信息，登录页前展示用
    "/ws/",              # WebSocket 握手；连接后由业务层校验
)

TTL_GRACE_SECONDS = 60  # 容忍时钟偏差


def _b64url_decode(s: str) -> bytes:
    """URL-safe base64 解码，补齐 padding。"""
    if isinstance(s, bytes):
        s = s.decode("ascii", errors="ignore")
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)


def _get_secret() -> bytes | None:
    """读取本地会话密钥。未配置返回 None（开发模式）。"""
    secret = os.environ.get("ASC_LOCAL_SESSION_SECRET", "").strip()
    if not secret:
        return None
    return secret.encode("utf-8")


def get_local_machine_id() -> str | None:
    """读取 Tauri 注入的本机机器码（用于票据绑定校验）。"""
    mid = os.environ.get("ASC_LOCAL_MACHINE_ID", "").strip()
    return mid or None


def verify_local_session_token(token: str) -> dict:
    """
    验证本地会话票据。成功返回 payload dict，失败抛 ValueError（带原因）。

    密钥未配置（开发模式）时直接返回空 payload 放行。
    """
    secret = _get_secret()
    if secret is None:
        # 开发模式：未配置密钥，放行。生产环境 Tauri 启动器会注入密钥。
        log.warning(
            "ASC_LOCAL_SESSION_SECRET 未配置，本地后端运行在无鉴权模式（仅开发环境安全）"
        )
        return {"_dev_bypass": True}

    token = (token or "").strip()
    if not token:
        raise ValueError("缺少本地会话票据")

    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("票据格式错误")

    header_b64, payload_b64, sig_b64 = parts
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")

    # 验签（常量时间比较，防时序攻击）
    expected_sig = hmac.new(secret, signing_input, hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
    except Exception as e:
        raise ValueError(f"票据签名解码失败: {e}") from e
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("票据签名无效")

    # 解析 payload
    try:
        payload = json.loads(_b64url_decode(payload_b64))
    except Exception as e:
        raise ValueError(f"票据 payload 解析失败: {e}") from e
    if not isinstance(payload, dict):
        raise ValueError("票据 payload 非对象")

    # 过期校验
    exp = payload.get("exp")
    if not isinstance(exp, (int, float)):
        raise ValueError("票据缺少过期时间")
    if time.time() > exp + TTL_GRACE_SECONDS:
        raise ValueError("票据已过期，请重新登录")

    # machineId 绑定校验：若 Tauri 注入了本机 machineId，票据必须匹配。
    # 这防止用户把 A 机的票据复制到 B 机用。
    expected_mid = get_local_machine_id()
    if expected_mid:
        token_mid = payload.get("machineId")
        if token_mid != expected_mid:
            raise ValueError("票据与本机不匹配")

    return payload


def is_path_whitelisted(path: str) -> bool:
    """路径是否在鉴权白名单内。"""
    if not path:
        return False
    return any(path.startswith(p) for p in WHITELIST_PREFIXES)


async def auth_middleware(request, call_next):
    """
    FastAPI/Starlette HTTP 中间件：校验 X-Local-Session 头。

    request: starlette Request
    call_next: ASGI call_next
    """
    # 延迟导入避免循环依赖
    from fastapi.responses import JSONResponse

    path = request.url.path

    # 白名单放行
    if is_path_whitelisted(path):
        return await call_next(request)

    # 非 /api/ 路径放行（静态资源、docs 等）
    if not path.startswith("/api/"):
        return await call_next(request)

    token = request.headers.get("x-local-session", "")

    # ── 新手模式兼容 ──────────────────────────────────────────────────────
    # 新手模式（QuickCover 一键翻唱）未登录、无票据，必须放行。
    # 所以：无票据 → 放行（标记 anonymous）；有票据 → 强校验。
    # 防破解的强拦截放在前端 feature guard（专业功能必须登录+激活码），
    # 后端中间件主要防"伪造票据"——有票据但签名/过期/machineId 无效 → 401。
    if not token.strip():
        request.state.local_session = {"anonymous": True}
        return await call_next(request)

    # 有票据 → 强校验
    try:
        payload = verify_local_session_token(token)
    except ValueError as e:
        log.info("本地会话鉴权失败 path=%s reason=%s", path, e)
        return JSONResponse(
            status_code=401,
            content={
                "detail": f"本地会话鉴权失败：{e}",
                "code": "LOCAL_SESSION_INVALID",
            },
            headers={"Cache-Control": "no-store"},
        )

    # 开发模式放行时也记录一下，便于排查
    if payload.get("_dev_bypass"):
        log.debug("dev-bypass: %s", path)

    # 把解析出的用户信息挂到 request.state，业务层可选读取
    request.state.local_session = payload
    return await call_next(request)
