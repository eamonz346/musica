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

### MR-MT3 (`gudgud96/MR-MT3`)
- **License**: MIT License
- **Copyright**: Copyright (c) Hao Hao Tan, Kin Wai Cheuk, Taemin Cho, Wei-Hsiang Liao, and Yuki Mitsufuji.
- **Usage**: Invoked as an isolated worker subprocess for multi-track accompaniment and drum transcription.

### Omnizart (`Music-and-Culture-Technology-Lab/omnizart`)
- **License**: MIT License
- **Copyright**: Copyright (c) Music and Culture Technology Lab, Academia Sinica.
- **Usage**: Optional isolated worker subprocess for multi-instrument / chord / drum transcription.

### Python Audio & Music Theory Core
- **pretty_midi**: MIT License (Colin Raffel)
- **music21**: BSD 3-Clause License (Michael Scott Asato Cuthbert / MIT)
- **librosa**: ISC License (librosa development team)
- **soundfile**: BSD 3-Clause License
- **pyloudnorm**: MIT License (Christian Steinmetz)
- **FastAPI / Pydantic**: MIT License
- **google-genai**: Apache License 2.0

### SoundFonts & SFZ Engine
- **MuseScore_General.sf2**: MIT License (S. Christian Collins et al., MuseScore) — Default bundled/recommended SoundFont.
- **GeneralUser GS**: Free for commercial music production under GeneralUser GS License v2.0 (S. Christian Collins) — Optional user-mounted SoundFont (not redistributed by Musica).
- **sfizz (`sfizz_render`)**: BSD 2-Clause License (SFZTools).

### Frontend Web Components
- **React / Vite / Tailwind CSS / TanStack Query**: MIT License
- **OpenSheetMusicDisplay (OSMD)**: BSD 3-Clause License
- **wavesurfer.js**: BSD 3-Clause License
- **Tone.js & @tonejs/midi**: MIT License

---

## 2. Process-Isolated Copyleft External Tools (GPL / LGPL)

The following tools are **NEVER linked into or imported by** Musica's core backend or frontend source code. They are strictly invoked as external standalone CLI executables or isolated worker containers communicating exclusively over files and JSON IPC:

- **FFmpeg**: LGPL-2.1 / GPL-2.0+ (invoked via `ffmpeg` / `ffprobe` CLI subprocess)
- **FluidSynth**: LGPL-2.1 (invoked via `fluidsynth -ni` CLI subprocess)
- **MuseScore**: GPL-3.0 (invoked via `mscore` / `musescore` headless CLI subprocess)
- **LilyPond & jianpu-ly**: GPL-3.0 / Apache-2.0 (invoked via isolated CLI subprocess)
- **Surge XT**: GPL-3.0 (invoked inside isolated `workers/gpl_synth_worker` process/container)
- **Dexed**: GPL-3.0 (invoked inside isolated `workers/gpl_synth_worker` process/container)
- **Spotify Pedalboard** (inside `workers/gpl_synth_worker` only): GPL-3.0 (isolated worker process strictly separated from core backend)
