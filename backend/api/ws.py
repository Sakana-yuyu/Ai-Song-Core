"""
WebSocket endpoint for real-time progress updates.
Replaces Gradio's callback mechanism for inference/training progress.
"""

import json
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

router = APIRouter()


class ConnectionManager:
    """Manages WebSocket connections for progress broadcasting."""

    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        # 防御性 remove：客户端可能从未注册成功就触发 disconnect（极少见但会抛 ValueError）
        try:
            self.active_connections.remove(websocket)
        except ValueError:
            pass

    async def broadcast(self, message: dict):
        # 把发送失败的连接踢掉，否则它们会无限堆积。
        dead: list[WebSocket] = []
        for connection in self.active_connections:
            try:
                await connection.send_json(message)
            except Exception:
                dead.append(connection)
        for c in dead:
            self.disconnect(c)


manager = ConnectionManager()


@router.websocket("/ws/progress")
async def websocket_progress(websocket: WebSocket):
    """WebSocket endpoint for inference/training progress updates."""
    await manager.connect(websocket)
    try:
        while True:
            data = await websocket.receive_text()
            # Client can send commands like {"action": "subscribe", "task": "inference"}
            msg = json.loads(data)
            await websocket.send_json({"type": "ack", "data": msg})
    except WebSocketDisconnect:
        manager.disconnect(websocket)
