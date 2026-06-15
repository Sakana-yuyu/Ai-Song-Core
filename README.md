# Ai-Song-Core

> **Ai-Song-Creater 的开源核心**：RVC 语音转换 + MSST 音频分离 + Python 后端 API

这是 [Ai-Song-Creater](https://aisongcreate.starmirror.com.cn) 桌面应用的开源部分。  
闭源的 Tauri 客户端前端与激活服务不在此仓库中，但核心推理/训练代码完全开放。

---

## 仓库结构

```
Ai-Song-Core/
├── backend/          # FastAPI 后端：RVC 推理、训练、MSST 分离 API
│   ├── api/          # 各功能路由（rvc_inference / rvc_training / msst 等）
│   ├── services/     # 运行时检测、GPU 检测等工具服务
│   └── main.py       # 入口
├── RVC/              # RVC 语音转换核心（原版 + 本项目集成改动）
│   ├── infer/        # 推理模块
│   ├── tools/        # 训练预处理工具
│   └── configs/      # 模型配置
├── MSST/             # Music Source Separation Tool 核心
│   ├── inference/    # 分离推理
│   ├── train/        # 模型训练
│   └── webui.py      # WebUI 入口（原版）
└── scripts/          # 环境初始化、启动脚本
    ├── start.ps1     # Windows 一键启动
    └── start.sh      # Linux/macOS 一键启动
```

---

## 快速开始

### 环境要求

- Python 3.10+
- CUDA 11.8 / 12.1 / 12.8（GPU 推理）或 CPU-only
- 8GB+ RAM，GPU 推理建议 6GB+ VRAM

### 安装

```bash
git clone https://github.com/Sakana-yuyu/Ai-Song-Core.git
cd Ai-Song-Core

# 创建虚拟环境
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate  # Linux/macOS

# 安装依赖（按你的 GPU 选一个）
pip install -r backend/requirements-torch-cu121.txt   # CUDA 12.1
# pip install -r backend/requirements-torch-cu128.txt # CUDA 12.8
# pip install -r backend/requirements-torch-cpu.txt   # CPU only

pip install -r backend/requirements.txt
```

### 下载预训练模型

RVC 预训练权重需要单独下载（文件较大，未入库）：

```bash
python RVC/tools/download_models.py
```

或手动从 [HuggingFace](https://huggingface.co/lj1995/VoiceConversionWebUI) 下载放至 `RVC/assets/` 目录。

### 启动后端 API

```bash
cd backend
python main.py
# API 默认监听 http://localhost:8765
```

API 文档访问：`http://localhost:8765/docs`

---

## 主要功能

| 模块 | 功能 |
|------|------|
| RVC 推理 | 实时/离线语音音色转换，支持 32k/40k/48k 采样率 |
| RVC 训练 | 完整训练流程：预处理 → F0 提取 → 特征提取 → 训练 |
| MSST 分离 | 人声/伴奏/多轨乐器分离，支持多种模型 |
| 后端 API | RESTful + SSE 流式接口，可对接任意前端 |

---

## 与 Ai-Song-Creater 客户端的关系

```
[Ai-Song-Creater 客户端 (闭源)]
        │  HTTP / SSE
        ▼
[Ai-Song-Core 后端 API]  ← 本仓库
        │
        ├── RVC (本仓库)
        └── MSST (本仓库)
```

你可以用本仓库的后端 API 对接自己的前端，或直接通过 HTTP 调用。

---

## 引用与致谢

本项目核心依赖以下开源项目：

- [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) — Apache 2.0
- [SUC-ViPER/MSST-WebUI](https://github.com/SUC-ViPER/MSST-WebUI) — MIT
- [FastAPI](https://fastapi.tiangolo.com/) — MIT

---

## 许可证

本仓库代码以 [Apache 2.0](LICENSE) 许可证开源。  
RVC / MSST 子目录遵循各自原始许可证（见对应目录内 LICENSE 文件）。

---

## 完整客户端下载

如果你只是想使用而不是开发，可以直接下载预构建的桌面客户端：

👉 [Ai-Song-Creater 客户端下载](https://aisongcreate.starmirror.com.cn)
