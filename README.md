# Musica v2.0 — 开源可商用 AI 分轨扒谱、双 AI 审校与多版本风格化重制工作台

严格对齐 [项目架构与逻辑图.excalidraw](./项目架构与逻辑图.excalidraw) 与 [PROJECT_SPEC.md](./PROJECT_SPEC.md) 构建的端到端开源免费商用音乐扒谱、人机协同打谱与 **v2.0 风格化多版本重制（RVC v2 / Seed-VC 换声 + 100% 乐谱重合成）** 系统。

## 核心特点

- **最小自研代码 + 无侵入式封装**：仅自研 FastAPI 调度编排器、极薄引擎适配器与 React 工作台，不修改任何上游开源项目源码。
- **全链路开源免费商用 & 严格许可证隔离**：
  - 核心后端与前端 100% 仅使用 MIT / Apache-2.0 / BSD / ISC 宽松协议依赖。
  - 所有 GPL / LGPL 工具（FluidSynth、MuseScore、LilyPond、Surge XT、Dexed、pedalboard、FFmpeg）均通过独立子进程或独立 Docker Worker 隔离运行，进程间仅以文件 + JSON 通信。
  - 完整版权声明与 CC BY 4.0 署名清单见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
- **阶段 5 双 AI 严格互斥校验闭环**：仅允许 5 种合法策略（三选一：`ai_gemini_only` / `ai_gpt63a_only` / `human_only`；人机三选二：`gemini_then_human` / `gpt63a_then_human`），支持语义化 `ScorePatch` 回写 `music21` 重量化（`Max Retry = 2`）与分句改词。
- **阶段 7 v2.0 风格化多版本重制（告别原轨复刻）**：
  - **乐器轨 100% 乐谱重合成**：取消低置信度原轨回退与原轨 RMS 对齐，默认完全由终审乐谱 + 新音色（`sfizz` 录音室 SFZ / 128 GM / Surge XT · Dexed VST3）重新演绎，仅手动显式开启时保留原轨。
  - **无限人声换声（Seed-VC + RVC v2）**：内置 Apache-2.0 `Seed-VC`（5~15s 参考干声零样本换声）与 MIT `RVC v2`（`.pth` + `.index` 模型换声），亦支持器乐主奏改编与自录干声注入。
  - **三种配器模式与多版本并存**：支持 `manual`（纯手动选色）、`ai_auto`（外部单 AI 按风格自动配器直出，白名单强校验、零本地模板降级）、`ai_draft_then_human`（AI 出草案→人工微调），所有版本独立落盘 `07_remake/v_{version_id}/` 并存入 SQLite `remake_versions` 表，支持随时一键 A/B 试听对比。

## 快速启动

### 方式 A · 本机 `uv` 隔离环境直接运行

```bash
cp .env.example .env
# 1. 初始化独立 ML Worker（Demucs / ByteDance Piano / Basic Pitch / MR-MT3 / Whisper / Seed-VC / RVC v2）及开源音色库
bash scripts/setup_workers.sh

# 2. 启动后端
cd backend && uv sync --dev
uv run uvicorn musica.main:app --reload --port 8000

# 3. 启动前端（另开终端）
cd frontend && pnpm install && pnpm dev
# 浏览器访问 http://127.0.0.1:5173
```

### 方式 B · Docker Compose 全容器隔离部署

```bash
cp .env.example .env
docker compose up --build -d
# 前端访问 http://localhost:5173 ，后端 OpenAPI 文档 http://localhost:8000/docs
```

## 质量校验与测试

```bash
# 后端代码规范、严格类型检查与自动化测试
cd backend
uv run ruff check src tests
uv run mypy src
uv run pytest -v

# 前端 OpenAPI 类型同步、严格类型检查与生产构建
make openapi
cd frontend && pnpm typecheck && pnpm build
```
