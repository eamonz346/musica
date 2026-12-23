# Third-Party Open-Source Software Notices

Musica follows a strict **non-invasive wrapping** and **license isolation** architecture. All third-party open-source software, soundfonts, and model weights listed below are commercially usable under their respective licenses.

## 1. Core Permissive Libraries & Models

### Meta Demucs v4
- **License**: MIT License
- **Copyright**: Copyright (c) Meta Platforms, Inc. and affiliates.
- **Usage**: Invoked as an isolated CLI/worker subprocess for 4-Stem / 6-Stem audio source separation.

### ByteDance Piano Transcription (`piano_transcription_inference`)
- **Code License**: MIT License
- **Pre-trained Weights License**: Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Attribution**: Qiuqiang Kong, Bochen Li, Xuchen Song, Yuan Wan, and Yuxuan Wang, *"High-resolution Piano Transcription with Pedals by Regressing Onset and Offset Times"*, IEEE/ACM Transactions on Audio, Speech, and Language Processing, 2021 (ByteDance).
- **Usage**: Invoked as an isolated worker subprocess. Original model weights are used without modification.

### Spotify Basic Pitch (`basic-pitch`)
- **License**: Apache License 2.0
- **Copyright**: Copyright (c) Spotify AB.
- **Usage**: Invoked as an isolated CLI/worker subprocess for polyphonic instrument & vocal transcription with pitch bend.

### MR-MT3 (`gudgud96/MR-MT3`) & Omnizart
- **License**: MIT License
- **Copyright**: Copyright (c) Hao Hao Tan, Kin Wai Cheuk, Taemin Cho, Wei-Hsiang Liao, and Yuki Mitsufuji (MR-MT3); Music and Culture Technology Lab, Academia Sinica (Omnizart).
- **Usage**: Invoked as an isolated worker subprocess for multi-track accompaniment and drum transcription.

### faster-whisper (`SYSTRAN/faster-whisper`)
- **License**: MIT License
- **Usage**: Invoked inside isolated `workers/ml_lyrics` subprocess for word-level vocal lyric transcription.

### Seed-VC (`Plachtaa/seed-vc`) — v2.0 Zero-Shot Singing Voice Conversion
- **License**: Apache License 2.0
- **Copyright**: Copyright (c) Plachtaa (`https://github.com/Plachtaa/seed-vc`).
- **Usage**: Cloned unmodified and invoked as an isolated black-box CLI subprocess (`workers/ml_seedvc`) for zero-shot singing voice conversion using 5~15s reference dry vocal clips. Commercial use requires authorized/CC0 reference vocal clips.

### RVC v2 Inference (`IAHispano/Applio` / `RVC-Project`) — v2.0 Singing Voice Conversion
- **License**: MIT License (`https://github.com/IAHispano/Applio`)
- **Usage**: Cloned unmodified and invoked as an isolated black-box CLI subprocess (`workers/ml_rvc`) for retrieval-based singing voice conversion (`.pth` + `.index` models in `assets/rvc_models/`). Commercial deployments must strictly use self-trained or commercially licensed `.pth` voice models and never unauthorized celebrity/artist voiceprints.

### Python Audio & Music Theory Core
- **pretty_midi**: MIT License (Colin Raffel)
- **music21**: BSD 3-Clause License (Michael Scott Asato Cuthbert / MIT)
- **librosa**: ISC License (librosa development team)
- **soundfile**: BSD 3-Clause License
- **pyloudnorm**: MIT License (Christian Steinmetz)
- **FastAPI / Pydantic**: MIT License
- **google-genai**: Apache License 2.0

### SoundFonts & SFZ Studio Library
- **MuseScore_General.sf2**: MIT License (S. Christian Collins et al., MuseScore) — Default bundled/recommended SoundFont.
- **FluidR3_GM.sf2 (`fluid-soundfont-gm`)**: MIT License (Frank Wen) — Optional system SoundFont.
- **GeneralUser GS**: Free for commercial music production under GeneralUser GS License v2.0 (S. Christian Collins) — Optional user-mounted SoundFont (not redistributed by Musica).
- **sfizz (`sfizz_render`)**: BSD 2-Clause License (SFZTools).
- **jRhodes3c SFZ**: CC BY 4.0 (samples) & CC0 (control files), Jeffrey Learman (`https://github.com/sfzinstruments/jlearman.jRhodes3d`).
- **Ixox Flute SFZ**: CC BY 4.0, Xavier Hosxe (`https://github.com/sfzinstruments/Ixox.Flute`).
- **Karoryfer Caveman Cosmonaut / Emilyguitar / Growlybass / Bigcat Cello / AliExpress Erhu / Virtuosity Drums SFZ**: CC0 1.0 Universal (`https://github.com/sfzinstruments`).
- **Salamander Grand Piano V3 SFZ**: CC BY 3.0, Alexander Holm (`https://github.com/sfzinstruments/SalamanderGrandPiano`).

### Frontend Web Components
- **React / Vite / Tailwind CSS / TanStack Query**: MIT License
- **OpenSheetMusicDisplay (OSMD)**: BSD 3-Clause License
- **wavesurfer.js**: BSD 3-Clause License
- **Tone.js & @tonejs/midi**: MIT License

---

## 2. Process-Isolated Copyleft External Tools (GPL / LGPL)

The following tools are **NEVER linked into or imported by** Musica's core backend or frontend source code. They are strictly invoked as external standalone CLI executables or isolated worker containers communicating exclusively over files and JSON IPC:

- **FFmpeg & Rubber Band filter**: LGPL-2.1 / GPL-2.0+ (invoked via `ffmpeg` / `ffprobe` CLI subprocess)
- **FluidSynth**: LGPL-2.1 (invoked via `fluidsynth -ni` CLI subprocess)
- **MuseScore**: GPL-3.0 (invoked via `mscore` / `musescore` headless CLI subprocess)
- **LilyPond & jianpu-ly**: GPL-3.0 / Apache-2.0 (invoked via isolated CLI subprocess)
- **Surge XT**: GPL-3.0 (invoked inside isolated `workers/gpl_synth_worker` process/container)
- **Dexed**: GPL-3.0 (invoked inside isolated `workers/gpl_synth_worker` process/container)
- **Spotify Pedalboard** (inside `workers/gpl_synth_worker` only): GPL-3.0 (isolated worker process strictly separated from core backend)
