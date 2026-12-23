# Musica 项目工程规范（Project Specification）

> **文档状态**：v2.0（含阶段 7 风格化音乐重制重构 & 多版本数据库规范 / Single Source of Truth）  
> **基准蓝图**：[技术路线图.excalidraw](./技术路线图.excalidraw) · [项目架构与逻辑图.excalidraw](./项目架构与逻辑图.excalidraw)  
> **核心理念**：最小自研代码 · 高质量工程 · 全链路开源免费商用 · 无侵入式封装

### 需求访谈锁定决议（`/grill-me` 确认项）
1. **运行与交付形态**：本机 `uv` 隔离环境为主 + 提供可直接用于生产部署的分层 `docker-compose.yml`（含 ML 与 GPL/LGPL 严格进程/容器隔离），并支持全容器化一键部署与端到端验证。
2. **阶段 5 双 AI 互斥校验**：Gemini 走官方 `google-genai` SDK（原生直传音频切片 + 钢琴卷帘图 + 乐谱摘要做多模态音谱比对）；`gpt6.3a` 走可配置 OpenAI-Compatible API（`BASE_URL` + `MODEL_ID` + `API_KEY`，传钢琴卷帘图 + 结构化音符/乐理 JSON 做符号审计）。
3. **阶段 2 & 3 音源分离与定向扒谱**：默认 Demucs 4-Stem（`htdemucs`，配置可切 `htdemucs_6s`）+ 三引擎全封装路由（ByteDance Piano + Basic Pitch + MR-MT3 主 / Omnizart 备），各引擎独立 `uv` venv / Worker 隔离并支持按需启用与优雅降级。
4. **阶段 6 曲谱导出（五线谱 + 简谱）**：五线谱走 MuseScore CLI（headless 导出 PDF / SVG / `.mscz`）；简谱同步封装 `jianpu-ly + LilyPond` 独立子进程/容器导出 PDF / SVG，前端同时内置轻量简谱实时预览；缺失 LilyPond 时优雅降级隐藏离线简谱 PDF 导出。
5. **阶段 7 混合音频重制与快捷重混**：全自动置信度与可合成性分流（FluidSynth + `MuseScore_General.sf2` / `sfizz_render` + GPL Synth Worker (`pedalboard` + Surge XT / Dexed) / Demucs 原轨回退）+ `-14 LUFS` 自动混音；前端交付台支持覆写单轨路由/增益/EQ 并通过 `POST /api/v1/jobs/{job_id}/remake` 秒级仅重跑阶段 7。
6. **阶段 5 Web 审听打谱台交互**：五线谱区用 `OSMD` 只读渲染并高亮 AI 可疑小节（支持切换内置轻量简谱视图）；音符微调在轻量 Canvas 钢琴卷帘完成（增/删/移高/改时值/改力度 + 拍号/调性修改），自动生成 `ScorePatch` 回写 `music21`，并配合 `wavesurfer.js` + `Tone.js` 多轨同步 A/B 审听。

---

## 1. 项目定位与四大设计铁律

**Musica** 是一套端到端、开源可商用的 **AI 自动扒谱与混合音轨重制（Hybrid Remake）系统**。用户上传任意音频（WAV / FLAC / MP3），系统自动完成预处理、音源分离、分轨定向扒谱、乐理量化、AI/人工校验闭环，并最终并行交付 **高精度多格式曲谱** 与 **开源合成器 + 原轨回退混合重制音频**。

为确保“尽量少写代码、每行代码高质量、商用零法律风险”，本项目强制遵守以下四条架构铁律：

1. **最小自研代码原则（Minimal Custom Code）**
   - 自研范围严格收敛为三层：**后端调度编排器（Orchestrator）** + **极薄无侵入引擎适配器（Adapters）** + **前端工作台（Web Workbench）**。
   - 严禁手写 DSP 算法、模型推理代码、复杂乐理排版引擎或音频合成器；一切专业能力复用成熟开源软件。
   - 每个开源引擎的封装适配器原则上 **≤ 150 行代码**，只做参数映射、子进程/API 调度与输出校验。

2. **无侵入式封装原则（Non-Invasive Wrapping）**
   - **严禁 Fork 或修改任何上游开源项目源码**。
   - 所有外部引擎一律作为黑盒运行，通过统一的「**文件输入 + JSON 配置 → 文件输出 + JSON 结果清单**」协议集成。
   - 存在依赖冲突（PyTorch / TensorFlow / NumPy 版本差异）的 ML 引擎，通过 `uv` 管理的独立虚拟环境（或独立容器）运行，与后端主服务完全解耦。

3. **全链路开源免费商用与许可证隔离（Commercial Compliance & Isolation）**
   - 所有选型组件均允许商业使用，无 NC（Non-Commercial）权重或专利限制。
   - 严格区分 **宽松协议（MIT / Apache-2.0 / BSD / ISC / CC BY 4.0）** 与 **强/弱传染协议（GPL-3.0 / LGPL-2.1）** 的运行边界：
     - 凡涉及 GPL / LGPL 的引擎（`MuseScore`、`FluidSynth`、`Surge XT`、`Dexed`、`pedalboard`、`FFmpeg`、`LilyPond`），**强制以独立子进程或独立 Worker 容器运行**，主后端绝不 `import` 或静态/动态链接其库，进程间仅通过文件系统和标准 JSON 通信。
   - 项目根目录维护 `THIRD_PARTY_NOTICES.md`，自动汇总所有上游版权声明与 CC BY 4.0 署名要求（含 ByteDance Piano 预训练权重署名）。

4. **高质量与确定性原则（Determinism & Strict Typing）**
   - **契约先行**：后端使用 Pydantic v2 定义全部领域模型与 API Schema，前端通过 OpenAPI 自动生成 TypeScript 类型与请求客户端，杜绝手写重复类型。
   - **文件系统即真相（Filesystem-First）**：每个任务拥有独立不可变工作目录 `data/jobs/{job_id}/`，分阶段落盘中间件与 `manifest.json`，支持断点续跑、单阶段重算与完整审计数追溯。
   - **可无 GPU 测试**：所有引擎适配器均配备轻量 `MockAdapter`，CI 及本地开发无需下载数 GB 权重即可 100% 跑通状态机、双 AI 互斥路由、JSON Patch 回写重试及前后端联调。

---

## 2. 总体系统架构

系统采用极简的 **「前端工作台 + 单体后端调度器 + 无侵入隔离引擎层」** 三段式架构，单机零外部中间件即可启动（默认 SQLite WAL + 进程调度，无强制 Redis/MQ 依赖），同时保留平滑横向扩展能力。

```mermaid
flowchart TB
    subgraph FE["前端工作台 (React + TypeScript + Vite)"]
        UI_Create["任务创建 & 策略配置\n(双AI互斥防呆)"]
        UI_Monitor["7阶段实时进度监控\n(SSE 事件流)"]
        UI_Review["审听打谱与交付台\nOSMD + wavesurfer.js + Tone.js"]
    end

    subgraph BE["后端调度编排器 (FastAPI + Pydantic v2 + SQLite WAL)"]
        API["REST API + SSE 推送 + Range 音频流"]
        StateMachine["Pipeline 状态机引擎\n(断点续跑 / Max Retry=2 / 并行阶段 6&7)"]
        Router["校验策略路由器\n(5种合法策略 · 双AI XOR互斥)"]
        Registry["引擎注册与健康探测中心\n(Capability Discovery)"]
        Runner["统一子进程执行器\n(超时/进程组回收/GPU互斥锁)"]
    end

    subgraph ADAPTERS["无侵入式引擎层 (黑盒进程 / 独立 venv / 容器隔离)"]
        direction LR
        subgraph A_PERM["宽松协议引擎 (MIT / Apache-2.0 / BSD / CC-BY-4.0)"]
            E_Pre["librosa + soundfile\n节拍与切片分析"]
            E_Sep["Demucs v4 (venv)\n4-Stem / 6-Stem分离"]
            E_Trans["ByteDance Piano / Basic Pitch /\nMR-MT3 / Omnizart (独立venv)"]
            E_Theory["pretty_midi + music21\n清洗/量化/MusicXML"]
            E_AI["AI Reviewer Adapter\nGemini / gpt6.3a"]
            E_Sfizz["sfizz_render CLI\nSFZ 合成渲染"]
            E_Loud["pyloudnorm\nLUFS 计量"]
        end
        subgraph A_COPYLEFT["Copyleft 进程隔离区 (GPL-3.0 / LGPL-2.1 · 仅CLI/IPC通信)"]
            E_FFmpeg["FFmpeg CLI\n转码/滤波/混音"]
            E_Fluid["FluidSynth CLI\n+ MuseScore_General.sf2"]
            E_VST["GPL Synth Worker\npedalboard + Surge XT / Dexed VST3"]
            E_Score["MuseScore CLI / LilyPond\nPDF / SVG / MSCZ / 简谱"]
        end
    end

    subgraph STORE["持久化存储"]
        DB[("SQLite (WAL)\n任务状态 / 审计记录")]
        FS[("本地/挂载卷\ndata/jobs/{job_id}/")]
    end

    FE <-->|HTTP / SSE| API
    API <--> StateMachine
    StateMachine <--> Router
    StateMachine <--> Registry
    StateMachine --> Runner
    Runner -.->|JSON+File IPC| A_PERM
    Runner -.->|严格进程隔离 IPC| A_COPYLEFT
    StateMachine <--> DB
    StateMachine <--> FS
    ADAPTERS <--> FS
```

---

## 3. 开源组件清单与商用合规矩阵（OSS BOM）

| 阶段 | 组件 | 职责 | 协议 | 商用合规 | 无侵入封装方式 | 隔离 / 署名 / 备选说明 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **阶段 1** 预处理 | **FFmpeg** | 格式解码、44.1kHz 重采样、响度初归一 | LGPL-2.1 / GPL | ✅ 允许 | CLI 子进程 | 仅调用 `ffmpeg` 可执行文件，零库链接 |
| **阶段 1** 节拍切片 | **librosa** + **soundfile** | BPM 估算、Beat Grid 提取、乐句分段 | ISC / BSD-3 | ✅ 允许 | 主进程 / 轻量 Worker | 产物 `beat_grid.json` **显式透传给阶段 4**（补全路线图数据流） |
| **阶段 2** 音源分离 | **Meta Demucs v4** | 音源分离并缓存原轨（供阶段 7 回退） | MIT | ✅ 允许 | 独立 venv + `demucs` CLI | 默认 `htdemucs`（4-Stem）；支持配置切换 `htdemucs_6s`（6-Stem 独立 piano/guitar） |
| **阶段 3** 钢琴扒谱 | **ByteDance Piano** (`piano_transcription_inference`) | 高精度钢琴转录（力度 + 延音踏板） | 代码 MIT / 权重 **CC BY 4.0** | ✅ 允许（需署名） | 独立 venv Worker | 必须在 `THIRD_PARTY_NOTICES.md` 标注原作者与 CC BY 4.0 署名 |
| **阶段 3** 通用扒谱 | **Spotify Basic Pitch** | 人声 / 吉他 / 贝斯多复音扒谱 + Pitch Bend | Apache-2.0 | ✅ 允许 | 独立 venv + `basic-pitch` CLI | 轻量快速，ONNX 推理优先避免 TF 冲突 |
| **阶段 3** 多轨/鼓点 | **MR-MT3** / **Omnizart** | 多乐器伴奏、和弦与鼓组转录 | MIT | ✅ 允许 | 独立 venv Worker | 支持二选一或按轨路由（默认鼓点/多乐器优先 MR-MT3，可配置切 Omnizart） |
| **阶段 4** 清洗量化 | **pretty_midi** + **music21** | 鬼音/碎音剔除、时间轴对齐、网格量化、调性推断、MusicXML 生成 | MIT / BSD-3 | ✅ 允许 | 主服务 Python 库 | 结合阶段 1 `beat_grid.json` 量化；并生成钢琴卷帘预览图供阶段 5 使用 |
| **阶段 5** AI 校验 | **Gemini SDK** / **OpenAI 兼容客户端** | `Gemini` 与 `gpt6.3a` 音谱/符号审计与 JSON Patch 生成 | Apache-2.0 / MIT | ✅ 允许（按商业 API 条款） | 统一 `AIReviewerAdapter` | 强制 **XOR 互斥**；`gpt6.3a` 通过标准可配置 BaseURL + Model ID 接入 |
| **阶段 6** 曲谱渲染 | **MuseScore CLI** (`mscore` headless) | MusicXML → PDF / SVG / `.mscz` 渲染导出 | **GPL-3.0** | ✅ 允许（进程隔离） | 独立 CLI 子进程 (`xvfb-run` / offscreen) | 仅通过命令行调用外部已安装二进制 |
| **阶段 6** 简谱渲染 | **jianpu-ly** + **LilyPond**（可选插件） | MusicXML/乐谱转简谱 SVG / PDF | Apache-2.0 / **GPL-3.0** | ✅ 允许（进程隔离） | 独立 CLI 子进程 | 作为可插拔导出器注册；缺失时前端优雅降级隐藏简谱 PDF 选项 |
| **阶段 7** 通用合成 | **FluidSynth** + **MuseScore_General.sf2** | 钢琴 / 弦乐 / 管乐 / 鼓组 MIDI → WAV 渲染 | **LGPL-2.1** + **MIT** | ✅ 允许（进程隔离） | `fluidsynth -ni` CLI 子进程 | **默认音色库用 MIT 协议的 `MuseScore_General.sf2`**；`GeneralUser GS` 允许用户自行挂载（避免再分发样本溯源争议） |
| **阶段 7** SFZ 合成 | **sfizz** (`sfizz_render`) | 高品质 SFZ 采样乐器渲染 | BSD-2-Clause | ✅ 允许 | `sfizz_render` 原生 CLI | 宽松协议、原生无头命令行 |
| **阶段 7** 电子/FM | **Surge XT** / **Dexed** (VST3) + **pedalboard** | Synth Lead / Pad / FM 贝斯合成 | **GPL-3.0** | ✅ 允许（进程隔离） | **独立 GPL Synth Worker 子进程** | 单独 venv/容器封装 `pedalboard` 加载 VST3 离线渲染，与主后端零代码耦合 |
| **阶段 7** 混音母带 | **FFmpeg** + **pyloudnorm** | 相位/采样率对齐、EQ 频段避让、动态压缩、`-14 LUFS` 标准化 | LGPL/GPL + MIT | ✅ 允许 | CLI 子进程 + 轻量计算 | Two-pass EBU R128 `loudnorm` 精确命中 `-14.0 LUFS`（TP ≤ -1.0 dBTP） |
| **前端** 曲谱/音频 | **OSMD** / **wavesurfer.js** / **Tone.js** / **@tonejs/midi** | Web 五线谱渲染、多轨波形审听、MIDI 同步回放 | BSD-3 / BSD-3 / MIT / MIT | ✅ 全宽松商用 | npm 依赖无侵入组件封装 | 全部为 Permissive 协议，零前端传染风险 |

---

## 4. 核心工作流与状态机规范

### 4.1 全链路状态机（Job Lifecycle）

```mermaid
stateDiagram-v2
    [*] --> QUEUED
    QUEUED --> PREPROCESSING : 调度器领取任务
    PREPROCESSING --> SEPARATING : Stage 1 完成 (norm.wav + beat_grid.json)
    SEPARATING --> TRANSCRIBING : Stage 2 完成 (stems/*.wav 已缓存)
    TRANSCRIBING --> POST_PROCESSING : Stage 3 完成 (raw_midi/*.mid)
    POST_PROCESSING --> REVIEW_ROUTING : Stage 4 完成 (review_package)

    state REVIEW_ROUTING <<choice>>
    REVIEW_ROUTING --> REVIEW_AI : 含 AI 策略 (Gemini XOR gpt6.3a)
    REVIEW_ROUTING --> REVIEW_HUMAN_PENDING : 仅人工 (human_only)

    REVIEW_AI --> REVIEW_HUMAN_PENDING : 三选二策略 (转人工终审)
    REVIEW_AI --> REVIEW_DECISION : 三选一单AI直出

    REVIEW_HUMAN_PENDING --> REVIEW_DECISION : 人工提交审核结果 (Pass / Patch)

    state REVIEW_DECISION <<choice>>
    REVIEW_DECISION --> PATCHING : 未通过且 retry_count < 2
    REVIEW_DECISION --> EXPORT_AND_REMAKE : 通过 (Pass) 或 人工强制签发
    REVIEW_DECISION --> REVIEW_HUMAN_PENDING : AI 达 Max Retry=2 仍未过 (降级交人工裁决/或按配置放行)

    PATCHING --> POST_PROCESSING : 回写 ScorePatch 并重量化 (retry_count + 1)

    state EXPORT_AND_REMAKE {
        [*] --> STAGE6_SCORE_EXPORT
        [*] --> STAGE7_HYBRID_REMAKE
        STAGE6_SCORE_EXPORT --> [*]
        STAGE7_HYBRID_REMAKE --> [*]
    }

    EXPORT_AND_REMAKE --> COMPLETED : 阶段 6 & 7 全部完成
    PREPROCESSING --> FAILED : 不可恢复异常
    SEPARATING --> FAILED
    TRANSCRIBING --> FAILED
    POST_PROCESSING --> FAILED
    REVIEW_AI --> FAILED
    EXPORT_AND_REMAKE --> FAILED
    QUEUED --> CANCELLED : 用户取消
    FAILED --> [*]
    COMPLETED --> [*]
    CANCELLED --> [*]
```

### 4.2 校验策略强约束（双 AI 互斥规则）

阶段 5 的 `review_policy` 字段**必须**属于以下 5 种枚举之一，从 Schema、API 校验层、状态机路由层和前端 UI 层四重强制保证 **Gemini 与 gpt6.3a 绝不同时启用**：

| 策略枚举值 (`ReviewPolicy`) | 归类 | 执行链路 |
| :--- | :--- | :--- |
| `ai_gemini_only` | 三选一 | Gemini 音谱比对与初筛 → 直接判定 Pass / Fail(Patch) |
| `ai_gpt63a_only` | 三选一 | gpt6.3a 符号审计与初筛 → 直接判定 Pass / Fail(Patch) |
| `human_only` | 三选一 | 跳过 AI → 直接进入 Web 人工审听台终审签发 |
| `gemini_then_human` | 人机三选二 | Gemini 初筛（可生成建议 Patch）→ 人工 Web 审听台微调与终审签发 |
| `gpt63a_then_human` | 人机三选二 | gpt6.3a 初筛（可生成建议 Patch）→ 人工 Web 审听台微调与终审签发 |

> **重试边界（`Max Retry = 2`）规范**：
> - 初始生成为 `round = 0`，最多允许自动/人工回写 `ScorePatch` 并触发阶段 4 重量化 **2 次**（`round = 1`, `round = 2`）。
> - 在单 AI 模式下，若 `round = 2` 仍返回 `FAIL`，可按任务配置 `on_max_retry_exhausted` 选择：`fallback_to_human`（默认，转人工确认）或 `force_pass_with_warning`（带告警放行至阶段 6/7）。

---

## 5. 任务目录与核心数据契约（Contracts）

### 5.1 确定性任务目录结构（Filesystem-First）

每个任务创建独立目录 `data/jobs/{job_id}/`，所有中间产物只增不改（版本化），确保可回溯、可断点重跑：

```text
data/jobs/{job_id}/
├── manifest.json                  # 任务元数据、当前状态、每阶段耗时/产物路径/校验和
├── job_config.json                # 不可变任务创建配置 (JobConfig)
├── logs/
│   └── {stage}_{adapter}.log      # 每个子进程独立完整 stdout/stderr 日志
├── 00_input/
│   └── original.{ext}             # 用户上传原音频
├── 01_preprocess/
│   ├── normalized_44k.wav         # 44.1kHz 立体声 24-bit/float32 归一化音频
│   └── beat_grid.json             # BPM、节拍时间戳列表、乐句分段 [start, end]
├── 02_stems/
│   ├── vocals.wav                 # Demucs 分轨缓存（同时作为阶段 7 原轨回退源）
│   ├── drums.wav
│   ├── bass.wav
│   ├── other.wav                  # 若启用 6-Stem，额外包含 piano.wav / guitar.wav
│   └── stems_meta.json            # 各轨 RMS 能量、有效静音段检测
├── 03_transcription/
│   ├── piano_bytedance.mid
│   ├── vocals_basicpitch.mid
│   ├── bass_basicpitch.mid
│   ├── drums_mt3.mid
│   ├── other_mt3.mid
│   └── transcription_metrics.json # 每轨音符密度、平均置信度、音域统计（供阶段 7 分流）
├── 04_score_draft/
│   └── round_{0|1|2}/
│       ├── cleaned_multitrack.mid # pretty_midi 清洗与对齐后多轨 MIDI
│       ├── score_draft.musicxml   # music21 量化后 MusicXML 草稿
│       ├── piano_roll.png         # 供 AI 多模态比对与前端快览的钢琴卷帘图
│       ├── slices/                # 按乐句切分的原音频片段 (slice_001.wav ...)
│       └── review_package.json    # 封装给阶段 5 的标准校验包索引
├── 05_review/
│   └── round_{0|1|2}/
│       ├── ai_report.json         # Gemini / gpt6.3a 输出的审计报告与建议 Patch
│       ├── human_review.json      # 人工微调记录与最终签发决定
│       └── applied_patch.json     # 实际回写到阶段 4 的 ScorePatch
├── 06_exports/
│   ├── final_score.musicxml       # 校验通过的终版 MusicXML
│   ├── final_multitrack.mid       # 校验通过的终版多轨净化 MIDI
│   ├── score_staff.pdf            # 五线谱 PDF (MuseScore CLI)
│   ├── score_staff.svg            # 五线谱 SVG 分页或打包
│   ├── score_project.mscz         # MuseScore 工程文件（供二次精修）
│   └── score_jianpu.pdf           # 简谱 PDF（可选，若简谱插件就绪）
└── 07_remake/
    ├── remake_plan.json           # 每轨分流决策 (fluidsynth / synth / fallback)
    ├── rendered_stems/
    │   ├── piano_fluidsynth.wav
    │   ├── synth_lead_surge.wav
    │   └── vocals_fallback.wav    # 软链或复制自 02_stems/vocals.wav
    └── final_remake.{wav|flac|mp3}# -14 LUFS 标准化自动混音成品
```

### 5.2 核心数据 Schema 定义（Pydantic v2 基准）

#### A. 任务创建配置（`JobConfig`）
```json
{
  "separation_model": "htdemucs",
  "review_policy": "gemini_then_human",
  "on_max_retry_exhausted": "fallback_to_human",
  "max_retry": 2,
  "export_formats": ["musicxml", "midi", "pdf", "svg", "mscz"],
  "remake": {
    "enabled": true,
    "output_format": "flac",
    "target_lufs": -14.0,
    "confidence_threshold": 0.65,
    "force_fallback_tracks": ["vocals"],
    "soundfont_id": "musescore_general"
  }
}
```

#### B. 语义化乐谱修补指令（`ScorePatch`）
为避免直接对庞大的 MusicXML 做脆弱的 RFC 6902 字符串级 JSON Patch 导致 XML 结构损坏，阶段 5（无论 AI 还是人工）一律输出**受控的语义化 `ScorePatch`**，由阶段 4 的 `music21` 确定性回写并重新量化：

```json
{
  "schema_version": "1.0",
  "source": "ai_gemini",
  "round": 0,
  "verdict": "FAIL",
  "summary": "第 12 小节钢琴左手存在八度误判，第 16 小节有 32 分碎音鬼音",
  "operations": [
    {
      "op": "update_note",
      "track_id": "piano",
      "note_id": "piano_m12_n04",
      "pitch_midi": 48,
      "velocity": 76,
      "reason": "与原音频低频基频一致，修正高八度误识别"
    },
    {
      "op": "delete_note",
      "track_id": "piano",
      "note_id": "piano_m16_n09",
      "reason": "时值 < 30ms 的瞬态鬼音"
    },
    {
      "op": "add_note",
      "track_id": "bass",
      "start_sec": 24.5,
      "duration_sec": 0.5,
      "pitch_midi": 41,
      "velocity": 82,
      "reason": "补全漏检的 F2 根音"
    },
    {
      "op": "set_key_signature",
      "fifths": 0,
      "mode": "minor",
      "reason": "全曲终止式为 A 小调而非 C 大调"
    }
  ]
}
```

> **稳定 `note_id` 规范**：阶段 4 每次导出 `score_draft` 时，同步生成一个轻量 `note_index.json`（为每个音符赋予确定性 ID，如 `{track}_m{measure}_n{seq}` 及对应起止时间、MIDI 音高、力度），前端钢琴卷帘、AI 审计和回写逻辑全部基于该索引，做到零歧义定位。

#### C. 阶段 7 混合重制分流计划（`TrackRemakePlan`）
```json
{
  "sample_rate": 44100,
  "target_lufs": -14.0,
  "tracks": [
    {
      "track_id": "vocals",
      "route": "original_stem_fallback",
      "reason": "force_fallback_track (真人人声保留原轨)",
      "source_file": "02_stems/vocals.wav",
      "gain_db": 0.0,
      "eq_preset": "vocal_presence"
    },
    {
      "track_id": "piano",
      "route": "fluidsynth",
      "confidence": 0.91,
      "gm_program": 0,
      "soundfont_id": "musescore_general",
      "gain_db": -1.5,
      "eq_preset": "piano_carve_vocal"
    },
    {
      "track_id": "synth_lead",
      "route": "synth_engine",
      "engine": "surge_xt",
      "preset": "init_lead.fxp",
      "confidence": 0.84,
      "gain_db": -3.0,
      "eq_preset": "synth_clean"
    },
    {
      "track_id": "other",
      "route": "original_stem_fallback",
      "confidence": 0.42,
      "reason": "below_confidence_threshold (0.42 < 0.65)",
      "source_file": "02_stems/other.wav",
      "gain_db": -2.0,
      "eq_preset": "background_glue"
    }
  ]
}
```

---

## 6. 无侵入式封装与引擎隔离规范

### 6.1 统一适配器抽象（`BaseAdapter`）

所有外部开源软件必须通过统一基类封装，不允许在业务调度代码中直接写 `subprocess.run(...)` 或散落的 CLI 拼接：

```python
class IsolationMode(str, Enum):
    IN_PROCESS = "in_process"            # 仅限纯宽松协议且无依赖冲突库 (pretty_midi / music21)
    CLI_SUBPROCESS = "cli_subprocess"    # 系统 CLI 二进制 (ffmpeg / fluidsynth / sfizz_render / mscore)
    ISOLATED_VENV = "isolated_venv"      # 独立 uv venv Worker (demucs / bytedance-piano / basic-pitch / mr-mt3 / pedalboard-gpl)
    REMOTE_API = "remote_api"            # AI 校验模型 (Gemini / gpt6.3a)

class AdapterResult(BaseModel):
    success: bool
    artifacts: dict[str, Path]           # 产出文件逻辑名 -> 路径
    metrics: dict[str, Any]              # 耗时、置信度、LUFS 等结构化指标
    warnings: list[str] = []
    error_code: str | None = None
    error_message: str | None = None

class BaseAdapter(ABC):
    name: str
    stage: int
    license_spdx: str
    isolation_mode: IsolationMode

    @abstractmethod
    def healthcheck(self) -> AdapterHealth: ...

    @abstractmethod
    async def execute(self, ctx: StageContext) -> AdapterResult: ...
```

### 6.2 统一子进程执行器（`SubprocessRunner`）硬性要求

1. **禁止 `shell=True`**：全部使用参数列表 `list[str]` 传参，彻底杜绝命令注入（尤其用户上传文件名含空格/特殊字符）。
2. **进程组托管与防僵尸**：在 Linux 下以 `start_new_session=True` 启动子进程；任务取消或超时时，向整个进程组发送 `SIGTERM`，等待 5 秒后 `SIGKILL`。
3. **日志落盘与进度回调**：实时将 stdout/stderr 流式写入 `logs/{stage}_{adapter}.log`，并通过正则/JSON 行解析向 SSE 通道上报百分比进度。
4. **GPU 互斥调度**：内置 `asyncio.Semaphore(1)` GPU 令牌（可配置为 GPU 数量），保证 Demucs / ByteDance Piano / Basic Pitch / MR-MT3 不会并发抢占显存导致 OOM；无 GPU 时自动回退 CPU（带告警提示）。
5. **GPL 隔离红线**：`ISOLATED_VENV` 中的 `env-synth-gpl`（`pedalboard` + Surge XT / Dexed）独立存放在 `workers/gpl_synth_worker/`，由主服务通过命令行参数传入输入/输出 JSON 文件路径调用；主后端 `pyproject.toml` **严禁**出现任何 GPL/LGPL Python 包依赖。

### 6.3 引擎自动探测与优雅降级（Capability Discovery）

后端启动时执行所有已注册适配器的 `healthcheck()`，输出能力清单给前端 `GET /api/v1/system/capabilities`：
- 检测内容：二进制是否存在、独立 venv 是否就绪、预训练权重/SoundFont 文件是否存在、CUDA 是否可用、AI API Key 是否配置。
- **降级规则**：
  - 某合成器引擎未安装（如未安装 Surge XT）→ 自动回退至 FluidSynth 或原轨回退并在 `remake_plan.json` 记录原因。
  - 简谱插件未安装 → 前端隐藏简谱导出勾选项，不影响主流程。
  - 开发/CI 模式开启 `MUSICA_MOCK_ENGINES=1` → 全部外部重引擎切换为秒级 `MockAdapter`，保证核心编排逻辑和前端 UI 随时可验。

---

## 7. 后端调度器与 API 规范

### 7.1 极简仓库目录结构

```text
musica/
├── PROJECT_SPEC.md                # 本文档（项目唯一权威规范）
├── THIRD_PARTY_NOTICES.md         # 开源组件许可证与署名汇总
├── 技术路线图.excalidraw
├── Makefile                       # 一键初始化、校验、测试、启动命令
├── docker-compose.yml             # 可选生产容器编排（Core + ML + GPL Worker）
├── backend/
│   ├── pyproject.toml             # uv 管理，严格仅含 Permissive 依赖
│   ├── src/musica/
│   │   ├── main.py                # FastAPI 入口与生命周期管理
│   │   ├── config.py              # Pydantic Settings（路径/API Key/并发/Mock 开关）
│   │   ├── domain/                # 强类型模型 (models.py / enums.py / patch.py / state.py)
│   │   ├── db/                    # SQLite WAL 持久化 (repository.py)
│   │   ├── orchestrator/          # 核心调度器 (engine.py / router.py / events.py / runner.py)
│   │   ├── adapters/              # 无侵入适配器（每个文件 <= 150 行）
│   │   │   ├── base.py
│   │   │   ├── registry.py
│   │   │   ├── s1_preprocess.py   # FFmpeg + librosa
│   │   │   ├── s2_demucs.py       # Demucs v4
│   │   │   ├── s3_transcribe.py   # ByteDance Piano / Basic Pitch / MR-MT3 / Omnizart
│   │   │   ├── s4_theory.py       # pretty_midi + music21 + ScorePatch 回写
│   │   │   ├── s5_ai_review.py    # Gemini & gpt6.3a 适配器
│   │   │   ├── s6_export.py       # MuseScore CLI / 简谱 CLI
│   │   │   ├── s7_remake.py       # 分流器 + FluidSynth / sfizz / GPL Synth Worker / FFmpeg 混音
│   │   │   └── mock.py            # 开发与 CI 专用 Mock 适配器
│   │   └── api/                   # 极薄路由层 (jobs.py / review.py / artifacts.py / system.py)
│   └── tests/                     # 单元测试 + 状态机测试 + Mock 全链路测试
├── workers/                       # 独立隔离运行脚本（各自独立 uv venv，不混入主后端依赖）
│   ├── ml_demucs/
│   ├── ml_piano/
│   ├── ml_basicpitch/
│   ├── ml_mt3/
│   └── gpl_synth_worker/          # 独立 GPLv3 隔离进程 (pedalboard + Surge XT / Dexed)
└── frontend/
    ├── package.json               # React 19 + TypeScript + Vite + Tailwind
    ├── src/
    │   ├── api/                   # OpenAPI 自动生成的强类型客户端
    │   ├── pages/
    │   │   ├── CreateJobPage.tsx  # 视图 1：上传与策略配置
    │   │   ├── JobMonitorPage.tsx # 视图 2：7 阶段实时流水线监控
    │   │   └── ReviewStudioPage.tsx # 视图 3：审听打谱与成品交付台
    │   └── components/            # OSMD / wavesurfer.js / 轻量钢琴卷帘封装组件
```

### 7.2 核心 API 契约（`/api/v1`）

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /api/v1/system/capabilities` | 返回各阶段开源引擎就绪状态、可用 GPU、可用 AI 提供商与音色库列表 |
| `POST /api/v1/jobs` | `multipart/form-data` 上传音频 + `JobConfig` JSON，创建并入队任务 |
| `GET /api/v1/jobs` | 分页查询历史任务列表与状态摘要 |
| `GET /api/v1/jobs/{job_id}` | 获取任务详情、`manifest.json`、各阶段指标与当前等待动作 |
| `GET /api/v1/jobs/{job_id}/events` | **SSE 实时事件流**（推送阶段切换、百分比进度、重试轮次、错误告警） |
| `POST /api/v1/jobs/{job_id}/cancel` | 取消运行中任务并回收子进程组 |
| `POST /api/v1/jobs/{job_id}/retry` | 从失败阶段或指定阶段断点续跑 |
| `GET /api/v1/jobs/{job_id}/review` | 获取当前轮次的校验包（`note_index.json`、AI 报告、音频切片索引、MusicXML URL） |
| `POST /api/v1/jobs/{job_id}/review/submit` | 人工提交审听决策：`PASS`（签发进入阶段 6&7）或 `PATCH`（附 `ScorePatch` 触发回写重量化） |
| `POST /api/v1/jobs/{job_id}/remake` | 覆写阶段 7 各轨分流计划（合成器 / 原轨回退 / 增益 / EQ 预设）并秒级仅重跑混音 |
| `GET /api/v1/jobs/{job_id}/artifacts/{path}` | 安全路径校验的文件下载与音频流端点（支持 HTTP `Range` 拖动播放） |

---

## 8. 前端框架规范（极简三视图工作台）

前端坚持 **“克制、实用、零冗余状态管理”**，技术栈选用 **React 19 + TypeScript (strict) + Vite + Tailwind CSS + TanStack Query**，不引入重型 Redux。

1. **视图 1 · 任务创建与配置页（Create Job）**
   - 拖拽上传 WAV / FLAC / MP3，展示音频基础信息。
   - **校验策略选择器（内置防呆）**：单选组明确展示「三选一（仅 Gemini / 仅 gpt6.3a / 仅人工）」与「人机三选二（Gemini + 人工 / gpt6.3a + 人工）」，从交互上杜绝双 AI 并选；未配置 API Key 的模型自动置灰并提示原因。
   - 折叠式「高级设置」：4-Stem / 6-Stem 切换、置信度回退阈值、音色库选择、输出格式勾选。

2. **视图 2 · 7 阶段流水线监控页（Pipeline Monitor）**
   - 横向 7 阶段可视化卡片（映射技术路线图 7 大区块），实时通过 SSE 展示当前阶段、子引擎耗时、重试轮次标记（`Round 0/1/2`）及日志抽屉。
   - 支持一键展开试听阶段 2 的分轨缓存，以及失败时一键断点重试。

3. **视图 3 · 审听打谱与交付台（Review & Delivery Studio）**
   - **多轨同步波形播放器（封装 `wavesurfer.js` + `Tone.js`）**：支持原曲、Demucs 分轨、当前草稿 MIDI 合成试听的 A/B 切换与小节循环播放。
   - **双视图联动打谱区**：
     - **五线谱渲染视图（封装 `OSMD`）**：实时渲染当前轮次 `MusicXML`，高亮显示 AI 审计标注的可疑小节。
     - **轻量钢琴卷帘微调视图（Canvas + `@tonejs/midi`）**：针对需要修正的音轨，提供增/删/移高/调时值/改力度五种原子操作，前端自动收集为标准 `ScorePatch` 列表。
   - **审听签发操作栏**：展示 AI 校验报告与修改建议，支持一键「应用 AI 建议并重量化」、「提交人工修正重量化」或「确认通过并签发生成成品」。
   - **交付中心**：阶段 6 & 7 完成后展示成品曲谱预览（PDF/SVG/MusicXML/MIDI/MSCZ）与重制混音成品播放器（附原轨 vs 重制对比与分流明细 `remake_plan.json`）。

---

## 9. 代码质量、安全与测试红线

### 9.1 静态检查与编码规范
- **Python 后端**：
  - 包管理统一使用 `uv`；代码规范与格式化统一 `ruff`；类型检查强制 `mypy --strict`。
  - 路由层（`api/`）禁止写业务逻辑；适配器层（`adapters/`）禁止直接访问数据库。
  - 所有异常必须映射为结构化错误码（如 `ERR_ENGINE_NOT_INSTALLED`, `ERR_GPU_OOM`, `ERR_INVALID_REVIEW_POLICY`, `ERR_PATCH_APPLY_FAILED`）。
- **TypeScript 前端**：
  - `tsconfig.json` 开启 `"strict": true` 与 `"noUncheckedIndexedAccess": true`；严禁 `any`。
  - 通过 `openapi-typescript` 从后端 `/openapi.json` 自动生成接口类型，纳入 CI 一致性校验。

### 9.2 安全红线
- **路径穿越防护**：所有文件下载接口严格校验目标路径解析后必须位于 `data/jobs/{job_id}/` 内。
- **上传校验**：限制单文件大小上限（默认 200MB，可配置）与音频魔数/FFprobe 合法性检查，拒绝伪造后缀文件。
- **密钥隔离**：Gemini / `gpt6.3a` 的 API Key 仅从环境变量或本地 `.env` 读取，绝不写入 `job_config.json`、`manifest.json` 或日志。

### 9.3 分层测试策略
1. **契约与状态机单元测试（必过，秒级）**：
   - 验证双 AI 互斥（尝试同时配置或越权路由直接抛 422 校验错误）。
   - 验证 `Max Retry = 2` 闭环及第 3 次触发降级策略。
   - 验证 `ScorePatch` 全部原子操作（增/删/改音符、调性/拍号修改）在真实 `music21` 上的幂等性与合法性。
2. **Mock 全链路集成测试（必过，无 GPU 要求）**：
   - 开启 `MUSICA_MOCK_ENGINES=1`，通过 FastAPI `TestClient` 端到端跑通 `创建任务 → 阶段 1~4 → 5 种校验策略 → 回写重算 → 阶段 6&7 并行导出 → 成品下载`。
3. **真实引擎冒烟测试（可选标记 `@pytest.mark.real_engines`）**：
   - 使用仓库内置的 5 秒开源无版权合成测试音频（简单钢琴和弦 + 鼓点），验证真实 Demucs → Basic Pitch/ByteDance → music21 → FluidSynth/FFmpeg → MuseScore 产物完整性与 `-14 LUFS` 精度（误差 ±1.0 LU）。

---

## 10. 工程实施里程碑（待规范确认后按序推进）

- **M0 · 项目骨架与契约闭环**：初始化 `backend/` + `frontend/` + `Makefile` + `THIRD_PARTY_NOTICES.md`；实现核心 Schema、SQLite 持久化、7 阶段状态机、5 种校验路由、SSE 推送与 Mock 全链路自动测试。
- **M1 · 核心音频与扒谱管线（阶段 1 ~ 4）**：封装 `FFmpeg` + `librosa`、`Demucs v4`、`Basic Pitch` / `ByteDance Piano` / `MR-MT3`、`pretty_midi` + `music21` + `ScorePatch` 回写与钢琴卷帘生成。
- **M2 · 校验闭环与前端工作台（阶段 5 + Frontend）**：接入 Gemini / `gpt6.3a` 统一 AI 校验适配器；交付前端三视图（含 OSMD 曲谱、wavesurfer 多轨审听、轻量钢琴卷帘微调签发）。
- **M3 · 曲谱渲染与混合音频重制（阶段 6 ~ 7）**：接入 MuseScore CLI（及可选简谱 CLI）、置信度分流器、FluidSynth + `MuseScore_General.sf2`、`sfizz_render`、独立 GPL Synth Worker（Surge XT / Dexed）、FFmpeg + `pyloudnorm` `-14 LUFS` 自动混音。
- **M4 · 验收与交付硬化**：补齐真实引擎端到端冒烟测试、Docker Compose 隔离部署清单、开源合规核查与使用文档。

---

## 11. v2.0 演进规范：阶段 7 风格化音乐重制重构与多版本持久化（`/grill-me` 锁定决议）

> **状态**：架构与数据契约已定稿（对齐 [项目架构与逻辑图.excalidraw](./项目架构与逻辑图.excalidraw)），待后续独立迭代落地代码实现。

### 11.1 重制目标重构（从“复刻原录音”转向“风格化再创作 + 无限人声换声”）

旧版阶段 7 以「尽量贴近原音频」为目标（低置信度 `<0.65` 自动回退 Demucs 原分轨、自动对齐原轨 RMS 比例，且人声仅依赖有限的 DiffSinger 声库）。v2.0 将音乐重制彻底重构为**面向差异化创作的风格化重制引擎**：

1. **乐器轨取消自动原轨回退**：乐器轨（钢琴/贝斯/吉他/鼓/伴奏）默认 **100% 由校验后的乐谱/MIDI + 所选新音色重新合成**，不再因低置信度自动回退原分轨，使编曲质感与原音频明显区分。
2. **人声轨彻底替换为 RVC v2 + Seed-VC 歌声转换（替代 DiffSinger SVS）**：
   - 放弃声库稀少、唱腔偏机械的 DiffSinger SVS，改用 **RVC v2（海量模型库）+ Seed-VC（5~15s 参考音频零样本换声）**，基于阶段 2 分离出的 `vocals.wav`（或用户上传的自录干声）保留真人细腻呼吸、颤音与情感，将声线彻底转换为全新歌手（亦可选用器乐替代人声主奏做纯音乐改编）。
   - **取舍说明**：纯换声方案（SVC）音质情感最接近真人且声线无限，不支持在乐谱中修改歌词后重新唱出新字。
3. **保留显式手动开关**：Demucs 分轨缓存用于阶段 3 扒谱、阶段 5 审听与人声换声输入；仅当用户**显式手动勾选**「保留某原分轨」或**上传自录干声**时，才直接将该干声原样混入阶段 7。
4. **三种音色/声线配器模式（纯手动 / AI 自动 / 人机协同）**：
   - `manual`（纯手动选色）：用户在工作台从 `TimbreCatalog` 逐轨挑选乐器音色与人声声线（RVC 模型 / Seed-VC 参考样本 / 器乐主奏）并试听渲染。
   - `ai_auto`（AI 按风格自动配器直出）：外部大模型根据「目标风格提示词 + 乐谱摘要 + 实时 `TimbreCatalog`」生成完整配器与声线方案并直接渲染。
   - `ai_draft_then_human`（AI 出草案 → 人工试听微调再渲染）：AI 先生成带选色理由的草案，用户试听微调后触发渲染。
5. **AI 自动选音色约束（无本地模板降级）**：
   - 复用 `ai_provider_configs` 中的外部大模型（**Gemini ⊕ GPT 严格单 AI 互斥**），**不提供本地静态模板降级**；未配置可用 AI Provider 时提示配置或切换手动模式。
   - 校验层强制约束 AI 只能返回当前 `TimbreCatalog` 中真实存在的音色 ID、RVC 模型 ID 或 Seed-VC 参考样本 ID。

### 11.2 音色与声线资产来源（Drop-in 自动扫描 → `TimbreCatalog`）

后端 [timbre_service.py](./backend/src/musica/timbre_service.py) 实时扫描以下 **5 大本地开源/合规资产目录**，免改代码即可热插拔扩充，汇总成统一 `TimbreCatalog` 供给前端与 AI：

| 资产类型 | 本地目录 | 渲染引擎 & 隔离方式 | 协议与商用合规说明 |
| :--- | :--- | :--- | :--- |
| **录音室级 SFZ 采样** | `assets/sfz/` | `sfizz_render`（CLI 子进程） | BSD-2 + CC0 / CC-BY（已内置 Salamander 大钢琴、jRhodes3c、Virtuosity 鼓、Emily 吉他、Growlybass、Cello、Erhu、Flute、Synths 等） |
| **128 GM 通用音色库** | `assets/soundfonts/` | `FluidSynth`（LGPL CLI 隔离） | MIT（默认 `MuseScore_General.sf2`） |
| **电子合成器 VST3 预设** | `assets/presets/` & 系统路径 | `gpl_synth_worker`（Surge XT / Dexed） | GPL-3.0（独立子进程/容器严格隔离） |
| **RVC v2 声线模型库** | `assets/rvc_models/`（`.pth` + `.index`） | `workers/ml_rvc/`（独立 `uv` venv / GPU） | 代码 MIT；**商用必须使用合规授权/自录训练模型，严禁未授权真人/明星声纹** |
| **Seed-VC 零样本参考库** | `assets/vc_references/`（5~15s 干声 WAV） | `workers/ml_seedvc/`（独立 `uv` venv / GPU） | 代码 Apache-2.0；**仅限使用 CC0/授权素材或用户本人自录参考样本** |

### 11.3 差异化编曲、换声与非复刻混音链

彻底脱离原轨 RMS 对齐，阶段 7 按目标配器方案执行以下处理链：

1. **全局 / 分轨乐理变换**：支持可选 **移调（`transpose_semitones`，±12 半音）** 与 **速度缩放（`bpm_scale`，`0.85x ~ 1.25x`）**（同步作用于乐器 MIDI 与人声 RVC/Seed-VC 的 `f0_up_key` / 时间拉伸）。
2. **人声换声处理（替代 DiffSinger）**：
   - **RVC v2 模式**：对人声干声执行检索式歌声转换，支持 `f0_up_key`（移调）、`formant_shift`（共振峰男女声/质感调节）、`index_rate`（音色相似度）与 `protect`（清辅音保护）；
   - **Seed-VC 零样本模式**：以 5~15s 目标参考音频直接驱动零样本歌声转换（支持扩散步数与移调），无需训练模型即可获得无限声线；
   - **器乐主奏模式**：跳过人声干声，用所选 SFZ / GM / VST3 器乐演奏校验后的人声主旋律乐谱。
3. **乐器风格化人性化与渲染**：按目标风格选择人性化预设（`natural` / `lofi_swing` / `tight_groove` / `expressive_ballad`），施加确定性微时序、和弦滚奏、连音延伸与钢琴 `CC64` 延音踏板，再由 `sfizz` / `FluidSynth` / `Surge XT · Dexed` 渲染分轨 WAV。
4. **独立风格混音与母带**：
   - 每轨支持独立 **音量推子（`gain_db`）**、**声像定位（`pan` ∈ `[-1.0, +1.0]`）**、**空间混响发送（`reverb_preset` / `reverb_mix`）** 与 **8 种频段避让 EQ**；
   - 总线经 FFmpeg `amix` → 胶水压缩（`acompressor`）→ EBU R128 响度标准化（`-14.0 LUFS` / `TP ≤ -1.0 dBTP`）→ `pyloudnorm` 实测校验 → 编码 WAV 24-bit / FLAC L5 / MP3 320k。

### 11.4 数据库结构扩展：新增 `remake_versions` 表（支持同曲多风格版本）

为支持同一任务保存多版不同风格/声线的重制成品（例如「男声摇滚版」「国风二胡主奏版」「零样本 Lo-fi 女声版」）并随时 A/B 试听切换，SQLite WAL（`data/musica.db`）扩展为 **3 张表**：

1. **`jobs`**（现有）：核心任务元数据、13 态状态机、5 策略 XOR 与 `manifest_json`（与 `data/jobs/{job_id}/manifest.json` 1:1 原子镜像）。
2. **`ai_provider_configs`**（现有）：Gemini / GPT Base URL、掩码 API Key、协议探测、排序模型列表与活体冒烟记录，供阶段 5 校验与阶段 7 AI 自动配器共享。
3. **`remake_versions`**（v2.0 新增）：

```sql
CREATE TABLE IF NOT EXISTS remake_versions (
    version_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    version_name TEXT NOT NULL,
    timbre_mode TEXT NOT NULL,          -- 'manual' | 'ai_auto' | 'ai_draft_then_human'
    vocal_engine TEXT NOT NULL,         -- 'rvc_v2' | 'seed_vc' | 'instrument_lead' | 'manual_original'
    vocal_model_or_ref TEXT,            -- RVC 模型 ID 或 Seed-VC 5~15s 参考音频路径
    style_prompt TEXT NOT NULL DEFAULT '',
    ai_provider TEXT,                   -- NULL | 'gemini' | 'gpt63a'
    transpose_semitones INTEGER NOT NULL DEFAULT 0,
    bpm_scale REAL NOT NULL DEFAULT 1.0,
    humanize_style TEXT NOT NULL DEFAULT 'natural',
    arrangement_plan_json TEXT NOT NULL, -- 结构化 RemakeArrangementPlan（各轨音色/换声参数/声像/混响/EQ/增益）
    output_format TEXT NOT NULL DEFAULT 'flac',
    output_relpath TEXT,                -- data/jobs/{job_id}/07_remake/v_{version_id}/final_remake.{ext}
    measured_lufs REAL,
    status TEXT NOT NULL DEFAULT 'DRAFT', -- DRAFT | RENDERING | COMPLETED | FAILED
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_remake_versions_job_created
    ON remake_versions(job_id, created_at DESC);
```

对应磁盘工作区 `data/jobs/{job_id}/07_remake/` 演进为按版本隔离落盘：

```text
07_remake/
└── v_{version_id}/
    ├── arrangement_plan.json      # AI 或人工最终确认的风格配器与人声换声方案
    ├── track_midis/               # 经移调/变速/人性化后的乐器分轨 MIDI
    ├── rendered_stems/            # 各轨渲染 WAV（RVC/Seed-VC 换声 + SFZ/VST3/FluidSynth + 手动干声）
    └── final_remake.{wav|flac|mp3}# -14.0 LUFS 风格化母带成品
```

### 11.5 v2.0 重制 API 规划（增量扩展）

| 方法与路径 | 说明 |
| :--- | :--- |
| `POST /api/v1/jobs/{job_id}/remake/ai-suggest` | 调用外部 AI（Gemini ⊕ GPT）基于风格提示词 + 乐谱摘要 + 可用 `TimbreCatalog` 生成 `RemakeArrangementPlan` 草案（无本地模板降级） |
| `GET /api/v1/jobs/{job_id}/remake/versions` | 列出该任务全部风格重制版本（支持前端 A/B 对比试听） |
| `POST /api/v1/jobs/{job_id}/remake/versions` | 创建新重制版本（支持手动方案、AI 直出或基于 AI 草案微调）并触发阶段 7 独立渲染 |
| `DELETE /api/v1/jobs/{job_id}/remake/versions/{version_id}` | 删除指定重制版本及其 `07_remake/v_{version_id}/` 产物目录 |
