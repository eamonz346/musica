# Musica — 开源可商用 AI 自动扒谱与混合音轨重制工作台

严格对齐 [技术路线图.excalidraw](./技术路线图.excalidraw) 与 [PROJECT_SPEC.md](./PROJECT_SPEC.md) 构建的端到端开源免费商用音乐扒谱与混合重制（Hybrid Remake）系统。

## 核心特点

- **最小自研代码 + 无侵入式封装**：仅自研 FastAPI 调度编排器、极薄引擎适配器与 React 三视图工作台，不修改任何上游开源项目源码。
- **全链路开源免费商用 & 严格许可证隔离**：
  - 核心后端与前端 100% 仅使用 MIT / Apache-2.0 / BSD / ISC 宽松协议依赖。
  - 所有 GPL / LGPL 工具（FluidSynth、MuseScore、LilyPond、Surge XT、Dexed、pedalboard、FFmpeg）均通过独立子进程或独立 Docker Worker 隔离运行，进程间仅以文件 + JSON 通信。
  - 完整版权声明与 CC BY 4.0 署名清单见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
- **阶段 5 双 AI 严格互斥校验闭环**：仅允许 5 种合法策略（三选一：`ai_gemini_only` / `ai_gpt63a_only` / `human_only`；人机三选二：`gemini_then_human` / `gpt63a_then_human`），支持语义化 `ScorePatch` 回写 `music21` 重量化（`Max Retry = 2`）。
- **阶段 6 & 7 并行交付 + 快捷重混**：并行导出 MusicXML / MIDI / 五线谱（PDF·SVG·MSCZ）/ 简谱（PDF·SVG·前端实时预览），并通过 FluidSynth / sfizz / 独立 GPL 合成器 / Demucs 原轨缓存回退完成 `-14 LUFS` 自动混音，支持前端微调单轨策略后秒级仅重跑阶段 7。

## 快速启动

### 方式 A · 本机 `uv` 隔离环境直接运行

```bash
cp .env.example .env
# 1. 初始化独立 ML Worker（Demucs v4 / ByteDance Piano / Basic Pitch / MR-MT3）及开源音色库
bash scripts/setup_workers.sh

# 2. 启动后端
cd backend && uv sync --dev
uv run uvicorn musica.main:app --reload --port 8000

# 3. 启动前端（另开终端）
cd frontend && pnpm install && pnpm dev
# 浏览器访问 http://127.0.0.1:5173
```

如需启用阶段 6 离线五线谱/简谱 PDF 导出与阶段 7 FluidSynth 合成，安装系统 CLI：

```bash
sudo apt-get update && sudo apt-get install -y fluidsynth musescore3 xvfb lilypond
```

### 方式 B · Docker Compose 全容器隔离部署（推荐生产环境）

```bash
cp .env.example .env
# 如需启用阶段 5 AI 校验，在 .env 中填入 GEMINI_API_KEY 或 GPT63A_API_KEY（可单配或双配）
docker compose up --build -d
# 前端访问 http://localhost:5173 ，后端 OpenAPI 文档 http://localhost:8000/docs
```

> 若使用 NVIDIA GPU 加速 `ml-worker`（Demucs / ByteDance Piano），请取消 `docker-compose.yml` 中 `ml-worker.deploy` 段注释并确保宿主机已安装 NVIDIA Container Toolkit。

## 质量校验与测试

```bash
# 后端代码规范、严格类型检查与自动化测试（含真实 FFmpeg/librosa/music21/pyloudnorm 链路）
cd backend
uv run ruff check src tests
uv run mypy src
uv run pytest -v

# 前端 OpenAPI 类型同步、严格类型检查与生产构建
make openapi
cd frontend && pnpm typecheck && pnpm build
```
