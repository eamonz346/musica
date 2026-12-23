"""v2.0 Timbre & Voice Catalog discovery, RVC/Seed-VC invocation, stereo FIR reverb, and styled mixing."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import httpx
import numpy as np
import pretty_midi
import pyloudnorm as pyln
import soundfile as sf

from musica.config import Settings
from musica.domain.enums import (
    HumanizeStyle,
    ReverbPreset,
    SynthBackend,
    TrackRoute,
)
from musica.domain.humanize import humanize_instrument
from musica.domain.models import (
    JobManifest,
    MidiPreviewRequest,
    RemakeArrangementPlan,
    TrackArrangementEntry,
    VocalVCParams,
)
from musica.domain.patch import NoteIndex
from musica.domain.timbres import (
    GM_DRUM_KITS,
    GM_INSTRUMENTS,
    AuditionResponse,
    RVCModelInfo,
    SampleAuditionRequest,
    SoundFontInfo,
    SynthBackendInfo,
    SynthPresetInfo,
    TimbreCatalog,
    VCReferenceInfo,
)
from musica.orchestrator.router import RemakeRouter
from musica.orchestrator.runner import SubprocessRunner

_SKIP_SFZ_DIRS = {"mappings", "keymaps", "samples", "includes", "include", "data", ".git"}

EQ_FILTERS: dict[str, str] = {
    "flat": "anull",
    "vocal_presence": "highpass=f=85,equalizer=f=3200:t=q:w=1.2:g=2.5",
    "piano_carve_vocal": "highpass=f=60,equalizer=f=2800:t=q:w=1.4:g=-2.5",
    "bass_tight": "highpass=f=35,lowpass=f=340,equalizer=f=90:t=q:w=1.0:g=2.0",
    "drums_punch": "highpass=f=40,equalizer=f=100:t=q:w=1.2:g=1.5,equalizer=f=8000:t=q:w=1.0:g=1.5",
    "guitar_mid": "highpass=f=90,equalizer=f=1200:t=q:w=1.2:g=1.5",
    "synth_clean": "highpass=f=100,equalizer=f=2500:t=q:w=1.2:g=-1.5",
    "background_glue": "highpass=f=120,lowpass=f=12000",
}

# Role-based active loudness targets (LUFS) replacing legacy original-stem RMS cloning
_ROLE_TARGET_LUFS: dict[str, float] = {
    "vocals": -16.5,
    "drums": -17.5,
    "bass": -18.5,
    "piano": -19.5,
    "guitar": -19.5,
    "other": -21.0,
}


def find_sfizz_bin(settings: Settings) -> str | None:
    """Locate sfizz_render binary from system PATH or repo-local workers/bin."""
    system_bin = shutil.which("sfizz_render")
    if system_bin:
        return system_bin
    local_bin = (settings.workers_dir / "bin/sfizz_render").resolve()
    if local_bin.exists() and local_bin.is_file():
        return str(local_bin)
    return None


def find_rvc_worker(settings: Settings) -> tuple[Path, Path] | None:
    """Locate isolated RVC v2 worker venv python, run.py, and cloned upstream Applio CLI."""
    workers_root = settings.workers_dir.resolve()
    rvc_py = workers_root / "ml_rvc/.venv/bin/python"
    rvc_script = workers_root / "ml_rvc/run.py"
    upstream_core = workers_root / "ml_rvc/_upstream/Applio/core.py"
    if rvc_py.exists() and rvc_script.exists() and upstream_core.exists():
        return rvc_py, rvc_script
    return None


def find_seedvc_worker(settings: Settings) -> tuple[Path, Path] | None:
    """Locate isolated Seed-VC worker venv python & run.py + cloned upstream repo."""
    workers_root = settings.workers_dir.resolve()
    svc_py = workers_root / "ml_seedvc/.venv/bin/python"
    svc_script = workers_root / "ml_seedvc/run.py"
    upstream_infer = workers_root / "ml_seedvc/_upstream/seed-vc/inference.py"
    if svc_py.exists() and svc_script.exists() and upstream_infer.exists():
        return svc_py, svc_script
    return None


def find_soundfonts(settings: Settings) -> dict[str, Path]:
    """Discover commercially safe SoundFonts (.sf2), deduplicating symlinks cleanly."""
    found: dict[str, Path] = {}
    seen_resolved: set[Path] = set()
    search_dirs = [
        settings.soundfont_dir.resolve(),
        Path("/opt/musica/soundfonts"),
        Path("/usr/share/sounds/sf2"),
        Path("/usr/share/soundfonts"),
    ]
    for sdir in search_dirs:
        if not sdir.exists():
            continue
        candidates = sorted(sdir.glob("*.sf2"), key=lambda p: (p.is_symlink(), p.name.lower()))
        for sf2 in candidates:
            try:
                resolved = sf2.resolve()
            except OSError:
                continue
            if not resolved.exists() or resolved in seen_resolved:
                continue
            seen_resolved.add(resolved)
            key = sf2.stem.lower().replace("-", "_").replace(" ", "_")
            if "musescore" in key:
                key = "musescore_general"
            elif "generaluser" in key:
                key = "generaluser_gs"
            found.setdefault(key, resolved)
    return found


def resolve_soundfont_path(settings: Settings, soundfont_id: str | None) -> tuple[str, Path] | None:
    sfs = find_soundfonts(settings)
    if not sfs:
        return None
    if soundfont_id:
        norm = soundfont_id.lower().replace("-", "_").replace(" ", "_")
        if norm in sfs:
            return norm, sfs[norm]
        for k, p in sfs.items():
            if norm in k or norm in p.stem.lower():
                return k, p
    first_k = next(iter(sfs))
    return first_k, sfs[first_k]


def _humanize_soundfont_label(key: str, path: Path) -> str:
    special = {
        "musescore_general": "MuseScore General (MIT · 推荐)",
        "fluidr3_gm": "FluidR3 GM (MIT)",
        "generaluser_gs": "GeneralUser GS",
    }
    if key in special:
        return special[key]
    return re.sub(r"[_-]+", " ", path.stem).strip()


def build_soundfont_infos(settings: Settings) -> list[SoundFontInfo]:
    sfs = find_soundfonts(settings)
    infos: list[SoundFontInfo] = []
    for sf_id, path in sfs.items():
        try:
            size_mb = round(path.stat().st_size / (1024 * 1024), 1)
        except OSError:
            size_mb = 0.0
        infos.append(
            SoundFontInfo(
                id=sf_id,
                label=_humanize_soundfont_label(sf_id, path),
                filename=path.name,
                size_mb=size_mb,
            )
        )
    return infos


def _is_internal_sfz_fragment(rel: Path) -> bool:
    if any(part.lower() in _SKIP_SFZ_DIRS for part in rel.parts[:-1]):
        return True
    stem_l = rel.stem.lower()
    if "_map" in stem_l or stem_l.endswith("_map_mw"):
        return True
    if stem_l.startswith(("vc_arco_", "vc_pizz_")):
        return True
    return "keyswitch" in stem_l


def _friendly_sfz_label_and_category(rel: Path) -> tuple[str, str]:
    parts = [p.lower() for p in rel.parts]
    stem = rel.stem.lstrip("_")
    clean_stem = re.sub(r"[_-]+", " ", stem).strip()

    if any("salamander" in p for p in parts):
        return "雅马哈 C5 音乐会大钢琴 (Salamander 16层力度)", "钢琴 (录音室级)"
    if any("virtuosity" in p for p in parts):
        return f"真多麦采样鼓组 · {clean_stem} (Virtuosity)", "真实鼓组 (CC0)"
    if any("emilyguitar" in p for p in parts):
        zh = {
            "emily clean": "清音木/电吉他 (Emily Clean)",
            "emily basic": "基础吉他 (Emily Basic)",
            "emily chords": "吉他扫弦和弦 (Emily Chords)",
            "emily chords wide": "宽声场吉他和弦 (Emily Chords Wide)",
        }.get(clean_stem.lower(), f"真实吉他 · {clean_stem}")
        return zh, "吉他 (CC0)"
    if any("growlybass" in p for p in parts):
        zh = {
            "growlybass clean": "清音真实电贝斯 (Growlybass Clean)",
            "growlybass dirty": "微失真摇滚贝斯 (Growlybass Dirty)",
            "growlybass angry": "重型摇滚贝斯 (Growlybass Angry)",
        }.get(clean_stem.lower(), f"真实贝斯 · {clean_stem}")
        return zh, "贝斯 (CC0)"
    if any("cello" in p for p in parts):
        if "bowed" in clean_stem.lower():
            return f"真实拉弦大提琴 ({clean_stem})", "弦乐 (CC0)"
        if "plucked" in clean_stem.lower():
            return "真实拨奏大提琴 (Plucked)", "弦乐 (CC0)"
        return f"真实大提琴 · {clean_stem}", "弦乐 (CC0)"
    if any("erhu" in p for p in parts):
        zh = {
            "02 erhu long": "真实二胡 · 长音连奏 (Erhu Long)",
            "03 erhu short": "真实二胡 · 短音断奏 (Erhu Short)",
            "04 erhu marcato": "真实二胡 · 强奏 (Erhu Marcato)",
            "05 erhu sul tasto": "真实二胡 · 柔音 (Erhu Sul Tasto)",
        }.get(clean_stem.lower(), f"真实二胡 · {clean_stem}")
        return zh, "民族乐器 (CC0)"
    if "synths" in parts:
        zh_map = {
            "Warm Analog Pad": "温暖模拟铺底 (Warm Analog Pad)",
            "Classic Saw Lead": "经典锯齿主音 (Classic Saw Lead)",
            "Deep Sub Bass": "深沉次低音贝斯 (Deep Sub Bass)",
            "Soft Electric Pluck": "柔和电音拨弦 (Soft Electric Pluck)",
        }
        return zh_map.get(clean_stem, clean_stem), "合成器 (CC0)"
    if any("jrhodes" in p for p in parts):
        if "stereo" in clean_stem.lower():
            return "1977 Rhodes 经典电钢琴 · 立体声 (jRhodes3c)", "电钢琴 (CC BY 4.0)"
        if "mono" in clean_stem.lower():
            return "1977 Rhodes 经典电钢琴 · 单声道 (jRhodes3c)", "电钢琴 (CC BY 4.0)"
        return f"1977 Rhodes 经典电钢琴 · {clean_stem}", "电钢琴 (CC BY 4.0)"
    if any("flute" in p for p in parts):
        return "真实长笛 (Ixox Flute)", "吹管 (CC BY 4.0)"
    if any("caveman" in p for p in parts):
        return "复古晶体管风琴合成器 (Caveman Cosmonaut)", "复古合成器 (CC0)"

    parent = rel.parent.name if rel.parent.name else "SFZ"
    label = f"{parent} · {clean_stem}" if clean_stem.lower() == "main" else clean_stem
    return label, parent


def discover_synth_presets(settings: Settings) -> dict[SynthBackend, list[SynthPresetInfo]]:
    """Scan local directories for playable SFZ, Surge XT, and Dexed presets."""
    result: dict[SynthBackend, list[SynthPresetInfo]] = {
        SynthBackend.SFIZZ: [],
        SynthBackend.SURGE_XT: [],
        SynthBackend.DEXED: [],
    }

    sfz_root = settings.sfz_dir.resolve()
    if sfz_root.exists():
        sfz_list: list[SynthPresetInfo] = []
        for sfz_file in sorted(sfz_root.rglob("*.sfz")):
            rel = sfz_file.relative_to(sfz_root)
            if _is_internal_sfz_fragment(rel):
                continue
            rel_posix = rel.as_posix()
            label, category = _friendly_sfz_label_and_category(rel)
            sfz_list.append(
                SynthPresetInfo(
                    id=rel_posix,
                    label=label,
                    backend=SynthBackend.SFIZZ,
                    category=category,
                    relpath=rel_posix,
                )
            )
        priority_cats = {
            "钢琴 (录音室级)": 0,
            "电钢琴 (CC BY 4.0)": 1,
            "真实鼓组 (CC0)": 2,
            "吉他 (CC0)": 3,
            "贝斯 (CC0)": 4,
            "弦乐 (CC0)": 5,
            "民族乐器 (CC0)": 6,
            "吹管 (CC BY 4.0)": 7,
            "合成器 (CC0)": 8,
            "复古合成器 (CC0)": 9,
        }
        sfz_list.sort(key=lambda x: (priority_cats.get(x.category, 50), x.label))
        result[SynthBackend.SFIZZ] = sfz_list

    presets_root = settings.presets_dir.resolve()
    surge_dirs = [
        presets_root / "surge_xt",
        Path("/usr/share/surge-xt/patches_factory"),
        Path("/usr/share/surge-xt/patches_3rdparty"),
    ]
    surge_presets: list[SynthPresetInfo] = []
    seen_surge: set[str] = set()
    for sdir in surge_dirs:
        if not sdir.exists():
            continue
        for p in sorted(list(sdir.rglob("*.fxp")) + list(sdir.rglob("*.vstpreset")))[:80]:
            rel_str = str(p)
            if rel_str in seen_surge:
                continue
            seen_surge.add(rel_str)
            surge_presets.append(
                SynthPresetInfo(
                    id=rel_str,
                    label=f"{p.parent.name} · {p.stem}",
                    backend=SynthBackend.SURGE_XT,
                    category=p.parent.name,
                    relpath=rel_str,
                )
            )
    result[SynthBackend.SURGE_XT] = surge_presets

    dexed_dirs = [
        presets_root / "dexed",
        Path.home() / ".local/share/DigitalSuburban/Dexed/Cartridges",
    ]
    dexed_presets: list[SynthPresetInfo] = []
    seen_dexed: set[str] = set()
    for ddir in dexed_dirs:
        if not ddir.exists():
            continue
        for p in sorted(list(ddir.rglob("*.vstpreset")) + list(ddir.rglob("*.syx")))[:80]:
            rel_str = str(p)
            if rel_str in seen_dexed:
                continue
            seen_dexed.add(rel_str)
            dexed_presets.append(
                SynthPresetInfo(
                    id=rel_str,
                    label=p.stem,
                    backend=SynthBackend.DEXED,
                    category=p.parent.name,
                    relpath=rel_str,
                )
            )
    result[SynthBackend.DEXED] = dexed_presets

    return result


def default_studio_sfz_by_track(settings: Settings) -> dict[str, str]:
    """Map standard track roles to distinct studio SFZ instruments."""
    presets = discover_synth_presets(settings)[SynthBackend.SFIZZ]
    if not presets:
        return {}

    def _pick(*keywords: str) -> str | None:
        for kw in keywords:
            for p in presets:
                if kw.lower() in p.id.lower():
                    return p.id
        return None

    mapping: dict[str, str] = {}
    if p := _pick("jrhodes-stereo", "jrhodes", "salamander"):
        mapping["piano"] = p
    if p := _pick("02-full-kit", "01-basic-kit", "virtuosity_drums"):
        mapping["drums"] = p
    if p := _pick("emily_clean", "emily_basic", "emilyguitar"):
        mapping["guitar"] = p
    if p := _pick("growlybass_clean", "growlybass", "deep_sub_bass"):
        mapping["bass"] = p
    if p := _pick("01- bowed", "cello", "warm_analog_pad"):
        mapping["other"] = p
    if p := _pick("02-erhu_long", "flute", "01- bowed"):
        mapping["vocals_lead"] = p
    return mapping


def _infer_gender_from_name(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("female", "girl", "woman", "soprano", "alto", "女")):
        return "female"
    if any(k in low for k in ("male", "boy", "man", "baritone", "tenor", "bass_vocal", "男")):
        return "male"
    return "neutral"


def discover_rvc_models(settings: Settings) -> list[RVCModelInfo]:
    """Drop-in scan of assets/rvc_models/ for .pth + optional .index RVC v2 voice models."""
    root = settings.rvc_models_dir.resolve()
    if not root.exists():
        return []
    worker_ready = find_rvc_worker(settings) is not None or settings.ml_worker_url is not None
    models: list[RVCModelInfo] = []

    for pth in sorted(root.rglob("*.pth")):
        if pth.name.startswith(".") or "hubert" in pth.name.lower() or "rmvpe" in pth.name.lower():
            continue
        rel = pth.relative_to(root)
        model_id = rel.with_suffix("").as_posix().replace("/", "__")
        # Locate companion .index in same folder if present
        idx_candidates = sorted(pth.parent.glob("*.index"))
        idx_rel = idx_candidates[0].relative_to(root).as_posix() if idx_candidates else None
        try:
            size_mb = round(pth.stat().st_size / (1024 * 1024), 1)
        except OSError:
            size_mb = 0.0
        clean_name = re.sub(r"[_-]+", " ", pth.stem).strip()
        parent_tag = pth.parent.name if pth.parent != root else ""
        label = f"{parent_tag} · {clean_name}" if parent_tag and parent_tag != pth.stem else clean_name
        gender = _infer_gender_from_name(f"{parent_tag} {pth.stem}")
        models.append(
            RVCModelInfo(
                id=model_id,
                label=f"{label} ({'含索引' if idx_rel else '纯权重'} · {size_mb}MB)",
                gender=gender,  # type: ignore[arg-type]
                pth_relpath=rel.as_posix(),
                index_relpath=idx_rel,
                size_mb=size_mb,
                available=worker_ready,
                detail="RVC v2 模型已就绪" if worker_ready else "需初始化 workers/ml_rvc 环境",
            )
        )
    return models


def resolve_rvc_model(settings: Settings, model_id: str | None) -> tuple[RVCModelInfo, Path, Path | None] | None:
    root = settings.rvc_models_dir.resolve()
    models = discover_rvc_models(settings)
    if not models:
        return None
    chosen = next((m for m in models if m.id == model_id or m.pth_relpath == model_id), models[0])
    pth_abs = (root / chosen.pth_relpath).resolve()
    if not pth_abs.is_relative_to(root) or not pth_abs.exists():
        return None
    idx_abs: Path | None = None
    if chosen.index_relpath:
        cand = (root / chosen.index_relpath).resolve()
        if cand.is_relative_to(root) and cand.exists():
            idx_abs = cand
    return chosen, pth_abs, idx_abs


def _friendly_vc_ref_label(stem: str, dur: float) -> tuple[str, str]:
    special: dict[str, tuple[str, str]] = {
        "cc0_soprano_clear": ("清亮女高音参考干声 (CC0 预置)", "female"),
        "cc0_baritone_warm": ("温暖男中音参考干声 (CC0 预置)", "male"),
        "cc0_alto_airy_lofi": ("慵懒气声女中音 · Lo-fi 参考 (CC0 预置)", "female"),
    }
    if stem in special:
        lbl, gen = special[stem]
        return f"{lbl} · {dur:.1f}s", gen
    clean = re.sub(r"^(seedvc_|user_)", "", stem)
    clean = re.sub(r"[_-]+", " ", clean).strip()
    gen = _infer_gender_from_name(stem)
    prefix = "用户上传 · " if stem.startswith("user_") else "参考声线 · "
    return f"{prefix}{clean} ({dur:.1f}s)", gen


def discover_vc_references(settings: Settings) -> list[VCReferenceInfo]:
    """Drop-in scan of assets/vc_references/ for 5~15s Seed-VC dry reference audio clips."""
    root = settings.vc_references_dir.resolve()
    if not root.exists():
        return []
    refs: list[VCReferenceInfo] = []
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        if p.suffix.lower() not in {".wav", ".flac", ".mp3"}:
            continue
        dur = _audio_duration_sync(p)
        rel = p.relative_to(root).as_posix()
        label, gender = _friendly_vc_ref_label(p.stem, dur)
        is_uploaded = p.stem.startswith("user_")
        refs.append(
            VCReferenceInfo(
                id=p.stem,
                label=label,
                gender=gender,  # type: ignore[arg-type]
                duration_sec=dur,
                relpath=rel,
                source="uploaded" if is_uploaded else "builtin",
                license="User Authorized Reference" if is_uploaded else "CC0-1.0 / Apache-2.0",
                audio_url=f"/api/v1/system/timbres/vc-references/{p.name}",
            )
        )
    # Put uploaded & real human Seed-VC examples first, then CC0 synthetic references
    refs.sort(
        key=lambda r: (
            0 if r.source == "uploaded" else (1 if r.id.startswith("seedvc_") else 2),
            r.id,
        )
    )
    return refs


def resolve_vc_reference_path(settings: Settings, ref_id: str | None) -> tuple[VCReferenceInfo, Path] | None:
    root = settings.vc_references_dir.resolve()
    refs = discover_vc_references(settings)
    if not refs:
        return None
    chosen = next(
        (r for r in refs if r.id == ref_id or r.relpath == ref_id),
        refs[0],
    )
    abs_p = (root / chosen.relpath).resolve()
    if not abs_p.is_relative_to(root) or not abs_p.exists():
        return None
    return chosen, abs_p


async def save_uploaded_vc_reference(
    settings: Settings,
    runner: SubprocessRunner,
    *,
    filename: str,
    file_bytes: bytes,
    label: str | None = None,
) -> VCReferenceInfo:
    """Normalize an uploaded vocal reference audio clip to a clean 5~15s 44.1kHz dry WAV."""
    suffix = Path(filename).suffix.lower()
    if suffix not in {".wav", ".flac", ".mp3", ".ogg", ".m4a"}:
        raise ValueError(f"不支持的参考音频格式: {suffix}（请上传 WAV/FLAC/MP3/M4A）")

    root = settings.vc_references_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    raw_stem = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff-]+", "_", Path(label or Path(filename).stem).stem).strip("_")
    slug = raw_stem[:36] or "custom_ref"
    digest = hashlib.sha256(file_bytes[:65536]).hexdigest()[:6]
    out_id = f"user_{slug}_{digest}"
    tmp_in = root / f".tmp_{out_id}{suffix}"
    out_wav = root / f"{out_id}.wav"
    tmp_in.write_bytes(file_bytes)

    try:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("未找到 ffmpeg，无法解码参考音频")
        # Trim to max 15.0s, resample 44.1kHz mono PCM
        await runner.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(tmp_in),
                "-af",
                "atrim=0:15.0,aresample=44100",
                "-ar",
                "44100",
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ],
            job_id=f"vcref_{digest}",
            log_path=settings.data_dir / f"_timbre_cache/vcref_{digest}.log",
        )
        dur = await asyncio.to_thread(_audio_duration_sync, out_wav)
        if dur < 1.5:
            out_wav.unlink(missing_ok=True)
            raise ValueError("参考干声时长过短（建议上传 5~15 秒清晰人声干声）")
    finally:
        tmp_in.unlink(missing_ok=True)

    found = resolve_vc_reference_path(settings, out_id)
    if not found:
        raise RuntimeError("保存参考干声失败")
    return found[0]


def resolve_sfz_path(settings: Settings, preset_id: str | None) -> Path | None:
    sfz_root = settings.sfz_dir.resolve()
    presets = discover_synth_presets(settings)[SynthBackend.SFIZZ]
    if not presets:
        return None
    if preset_id:
        for item in presets:
            if item.id == preset_id or item.label == preset_id:
                candidate = (sfz_root / item.relpath).resolve()
                if candidate.is_relative_to(sfz_root) and candidate.exists():
                    return candidate
    first = (sfz_root / presets[0].relpath).resolve()
    return first if first.exists() else None


def detect_available_synths(settings: Settings) -> set[SynthBackend]:
    avail: set[SynthBackend] = set()
    if find_sfizz_bin(settings) and discover_synth_presets(settings)[SynthBackend.SFIZZ]:
        avail.add(SynthBackend.SFIZZ)
    if settings.gpl_worker_url:
        avail.update({SynthBackend.SURGE_XT, SynthBackend.DEXED, SynthBackend.SFIZZ})
    else:
        gpl_py = settings.workers_dir.resolve() / "gpl_synth_worker/.venv/bin/python"
        if gpl_py.exists() and settings.vst3_dir.exists():
            if any(settings.vst3_dir.rglob("*Surge*.vst3")):
                avail.add(SynthBackend.SURGE_XT)
            if any(settings.vst3_dir.rglob("*Dexed*.vst3")):
                avail.add(SynthBackend.DEXED)
    return avail


def build_timbre_catalog(settings: Settings) -> TimbreCatalog:
    """Build live v2.0 TimbreCatalog returned by GET /api/v1/system/timbres."""
    avail = detect_available_synths(settings)
    presets = discover_synth_presets(settings)
    sfizz_bin = find_sfizz_bin(settings)

    rvc_worker_ok = find_rvc_worker(settings) is not None or settings.ml_worker_url is not None
    rvc_models = discover_rvc_models(settings)
    rvc_ok = rvc_worker_ok and len(rvc_models) > 0

    seedvc_worker_ok = find_seedvc_worker(settings) is not None or settings.ml_worker_url is not None
    vc_refs = discover_vc_references(settings)
    seedvc_ok = seedvc_worker_ok and len(vc_refs) > 0

    sfizz_detail = (
        f"已就绪（{len(presets[SynthBackend.SFIZZ])} 套录音室级 SFZ 采样）"
        if SynthBackend.SFIZZ in avail
        else (
            "已安装 sfizz_render，但 assets/sfz/ 下暂无 .sfz 音色"
            if sfizz_bin
            else "未安装 sfizz_render"
        )
    )
    surge_detail = (
        f"已就绪（{len(presets[SynthBackend.SURGE_XT])} 个预设）"
        if SynthBackend.SURGE_XT in avail
        else "未安装 Surge XT VST3 插件"
    )
    dexed_detail = (
        f"已就绪（{len(presets[SynthBackend.DEXED])} 个预设）"
        if SynthBackend.DEXED in avail
        else "未安装 Dexed FM VST3 插件"
    )
    rvc_detail = (
        f"RVC v2 已就绪（已加载 {len(rvc_models)} 套 .pth 声线模型）"
        if rvc_ok
        else (
            "RVC v2 推理引擎已就绪（将 .pth 模型放入 assets/rvc_models/ 即可启用；当前默认使用 Seed-VC 零样本换声）"
            if rvc_worker_ok
            else "未初始化 workers/ml_rvc 环境（执行 bash scripts/setup_workers.sh）"
        )
    )
    seedvc_detail = (
        f"Seed-VC 零样本换声已就绪（{len(vc_refs)} 条参考干声，支持随时上传 5~15s 新参考声线）"
        if seedvc_ok
        else (
            "Seed-VC 引擎已就绪，但 assets/vc_references/ 暂无参考音频"
            if seedvc_worker_ok
            else "未初始化 workers/ml_seedvc 环境（执行 bash scripts/setup_workers.sh）"
        )
    )

    backends = [
        SynthBackendInfo(
            id=SynthBackend.SFIZZ,
            label="sfizz (高精度 SFZ 真实乐器库)",
            available=SynthBackend.SFIZZ in avail,
            detail=sfizz_detail,
            presets=presets[SynthBackend.SFIZZ],
        ),
        SynthBackendInfo(
            id=SynthBackend.SURGE_XT,
            label="Surge XT (开源波表合成器)",
            available=SynthBackend.SURGE_XT in avail,
            detail=surge_detail,
            presets=presets[SynthBackend.SURGE_XT],
        ),
        SynthBackendInfo(
            id=SynthBackend.DEXED,
            label="Dexed (DX7 FM 合成器)",
            available=SynthBackend.DEXED in avail,
            detail=dexed_detail,
            presets=presets[SynthBackend.DEXED],
        ),
    ]

    return TimbreCatalog(
        soundfonts=build_soundfont_infos(settings),
        gm_instruments=list(GM_INSTRUMENTS),
        drum_kits=list(GM_DRUM_KITS),
        synth_backends=backends,
        rvc_models=rvc_models,
        rvc_worker_ready=rvc_worker_ok,
        rvc_available=rvc_ok,
        rvc_detail=rvc_detail,
        vc_references=vc_refs,
        seed_vc_worker_ready=seedvc_worker_ok,
        seed_vc_available=seedvc_ok,
        seed_vc_detail=seedvc_detail,
    )


def apply_gm_programs_to_midi(midi_path: Path, programs_by_track: dict[str, int]) -> bool:
    if not midi_path.exists() or not programs_by_track:
        return False
    pm = pretty_midi.PrettyMIDI(str(midi_path))
    changed = False
    for idx, inst in enumerate(pm.instruments):
        tid = (inst.name or f"track_{idx}").strip().lower()
        if tid in programs_by_track:
            new_prog = max(0, min(127, int(programs_by_track[tid])))
            if inst.program != new_prog:
                inst.program = new_prog
                changed = True
    if changed:
        tmp = midi_path.with_suffix(".tmp.mid")
        pm.write(str(tmp))
        tmp.replace(midi_path)
    return changed


def write_single_track_midi(
    inst: pretty_midi.Instrument,
    out_path: Path,
    *,
    bpm: float,
    gm_program: int,
    is_drum: bool,
    humanize: bool = True,
    preset_hint: str = "",
    humanize_style: HumanizeStyle = HumanizeStyle.NATURAL,
    transpose_semitones: int = 0,
    bpm_scale: float = 1.0,
) -> None:
    """Write a single-instrument MIDI file with v2.0 stylized humanization, transpose & tempo scale."""
    eff_bpm = max(35.0, min(260.0, (bpm if bpm > 0 else 120.0) * bpm_scale))
    single = pretty_midi.PrettyMIDI(initial_tempo=eff_bpm)
    if humanize:
        cloned = humanize_instrument(
            inst,
            track_id=inst.name or "track",
            bpm=bpm,
            gm_program=gm_program,
            is_drum=is_drum,
            preset_hint=preset_hint,
            style=humanize_style,
            transpose_semitones=transpose_semitones,
            bpm_scale=bpm_scale,
        )
    else:
        inv_scale = 1.0 / max(0.85, min(1.25, bpm_scale))
        shift = 0 if is_drum else transpose_semitones
        cloned = pretty_midi.Instrument(
            program=max(0, min(127, int(gm_program))),
            is_drum=bool(is_drum),
            name=inst.name,
        )
        cloned.notes = [
            pretty_midi.Note(
                velocity=n.velocity,
                pitch=max(12, min(108, n.pitch + shift)) if not is_drum else n.pitch,
                start=n.start * inv_scale,
                end=n.end * inv_scale,
            )
            for n in inst.notes
        ]
    single.instruments.append(cloned)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    single.write(str(out_path))


def _chained_atempo_filter(bpm_scale: float) -> str:
    factors: list[float] = []
    rem = float(bpm_scale)
    while rem < 0.5:
        factors.append(0.5)
        rem /= 0.5
    while rem > 2.0:
        factors.append(2.0)
        rem /= 2.0
    factors.append(round(rem, 5))
    return ",".join(f"atempo={f}" for f in factors)


async def transform_stem_tempo_and_pitch(
    runner: SubprocessRunner,
    *,
    src_wav: Path,
    out_wav: Path,
    job_id: str,
    bpm_scale: float = 1.0,
    semitones: int = 0,
    max_src_sec: float | None = None,
    log_path: Path | None = None,
) -> Path:
    """Formant-preserving time-stretch (bpm_scale) & optional pitch-shift via FFmpeg rubberband."""
    needs_tempo = abs(bpm_scale - 1.0) > 1e-3
    needs_pitch = semitones != 0
    if not needs_tempo and not needs_pitch and max_src_sec is None:
        return src_wav

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        shutil.copy2(src_wav, out_wav)
        return out_wav

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    eff_log = log_path or out_wav.with_suffix(".stretch.log")
    pitch_ratio = round(float(2.0 ** (semitones / 12.0)), 6)
    trim_prefix = f"atrim=0:{max_src_sec:.2f}," if max_src_sec is not None else ""
    rb_filter = (
        f"{trim_prefix}rubberband=tempo={bpm_scale:.5f}:pitch={pitch_ratio}:"
        f"formant=preserved:transients=crisp"
    )
    try:
        await runner.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(src_wav),
                "-af",
                rb_filter,
                "-ar",
                "44100",
                "-ac",
                "2",
                "-c:a",
                "pcm_s24le",
                str(out_wav),
            ],
            job_id=job_id,
            log_path=eff_log,
        )
        if out_wav.exists() and out_wav.stat().st_size > 1024:
            return out_wav
    except Exception:
        pass

    # Fallback: asetrate+atempo chain if rubberband filter unavailable in container FFmpeg
    net_atempo = bpm_scale / pitch_ratio
    fb_filter = (
        f"{trim_prefix}aresample=44100,asetrate=44100*{pitch_ratio},"
        f"aresample=44100,{_chained_atempo_filter(net_atempo)}"
    )
    await runner.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src_wav),
            "-af",
            fb_filter,
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s24le",
            str(out_wav),
        ],
        job_id=job_id,
        log_path=eff_log,
    )
    return out_wav if out_wav.exists() else src_wav


async def render_vocal_conversion_wav(
    *,
    settings: Settings,
    runner: SubprocessRunner,
    job_id: str,
    route: TrackRoute,
    source_vocal_wav: Path,
    out_wav: Path,
    vocal_model_or_ref: str | None,
    transpose_semitones: int = 0,
    bpm_scale: float = 1.0,
    vc_params: VocalVCParams | None = None,
    max_src_sec: float | None = None,
    log_path: Path | None = None,
) -> tuple[bool, str, str | None]:
    """Run isolated Seed-VC or RVC v2 singing voice conversion aligned to bpm_scale & transpose."""
    params = vc_params or VocalVCParams()
    total_semitones = max(-24, min(24, int(transpose_semitones) + int(params.f0_up_key)))
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    eff_log = log_path or out_wav.with_suffix(".vc.log")

    # Pre-align dry vocal duration to 1/bpm_scale (pitch shift stays inside neural vocoder!)
    stretched_tmp = out_wav.with_suffix(".pre_vc.wav")
    prepared_src = await transform_stem_tempo_and_pitch(
        runner,
        src_wav=source_vocal_wav,
        out_wav=stretched_tmp,
        job_id=job_id,
        bpm_scale=bpm_scale,
        semitones=0,
        max_src_sec=max_src_sec,
        log_path=eff_log,
    )

    try:
        if route == TrackRoute.VOCAL_SEED_VC:
            ref_resolved = resolve_vc_reference_path(settings, vocal_model_or_ref)
            if not ref_resolved:
                return False, "none", "assets/vc_references/ 下未找到可用的 Seed-VC 参考干声"
            ref_info, ref_abs = ref_resolved

            if settings.ml_worker_url:
                async with httpx.AsyncClient(timeout=settings.subprocess_timeout_sec) as client:
                    resp = await client.post(
                        f"{settings.ml_worker_url.rstrip('/')}/convert-vocal",
                        json={
                            "job_id": job_id,
                            "engine": "seed_vc",
                            "source_wav": str(prepared_src),
                            "output_wav": str(out_wav),
                            "target_ref_wav": str(ref_abs),
                            "f0_up_key": total_semitones,
                            "formant_shift": params.formant_shift,
                            "diffusion_steps": params.diffusion_steps,
                        },
                    )
                if resp.status_code == 200 and out_wav.exists():
                    return True, f"seed_vc ({ref_info.id})", None
                return False, "none", f"远程 Seed-VC 换声失败: {resp.text[:240]}"

            worker = find_seedvc_worker(settings)
            if not worker:
                return False, "none", "未初始化 workers/ml_seedvc 环境"
            svc_py, svc_script = worker
            spec_file = out_wav.with_suffix(".seedvc.spec.json")
            spec_file.write_text(
                json.dumps(
                    {
                        "source_wav": str(prepared_src),
                        "target_ref_wav": str(ref_abs),
                        "output_wav": str(out_wav),
                        "semi_tone_shift": total_semitones,
                        "diffusion_steps": params.diffusion_steps,
                        "formant_shift": params.formant_shift,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            try:
                await runner.run(
                    [str(svc_py), str(svc_script), "--spec", str(spec_file)],
                    job_id=job_id,
                    log_path=eff_log,
                    use_gpu=True,
                )
                if out_wav.exists() and out_wav.stat().st_size > 1024:
                    return True, f"seed_vc ({ref_info.id})", None
                return False, "none", "Seed-VC 未产出有效音频"
            except Exception as exc:
                return False, "none", f"Seed-VC 换声失败: {exc}"
            finally:
                spec_file.unlink(missing_ok=True)

        if route == TrackRoute.VOCAL_RVC:
            rvc_resolved = resolve_rvc_model(settings, vocal_model_or_ref)
            if not rvc_resolved:
                return False, "none", "assets/rvc_models/ 下未找到 .pth 声线模型"
            rvc_info, pth_abs, idx_abs = rvc_resolved

            if settings.ml_worker_url:
                async with httpx.AsyncClient(timeout=settings.subprocess_timeout_sec) as client:
                    resp = await client.post(
                        f"{settings.ml_worker_url.rstrip('/')}/convert-vocal",
                        json={
                            "job_id": job_id,
                            "engine": "rvc_v2",
                            "source_wav": str(prepared_src),
                            "output_wav": str(out_wav),
                            "pth_path": str(pth_abs),
                            "index_path": str(idx_abs) if idx_abs else None,
                            "f0_up_key": total_semitones,
                            "formant_shift": params.formant_shift,
                            "index_rate": params.index_rate,
                            "protect": params.protect,
                        },
                    )
                if resp.status_code == 200 and out_wav.exists():
                    return True, f"rvc_v2 ({rvc_info.id})", None
                return False, "none", f"远程 RVC v2 换声失败: {resp.text[:240]}"

            worker = find_rvc_worker(settings)
            if not worker:
                return False, "none", "未初始化 workers/ml_rvc 环境"
            rvc_py, rvc_script = worker
            spec_file = out_wav.with_suffix(".rvc.spec.json")
            spec_file.write_text(
                json.dumps(
                    {
                        "source_wav": str(prepared_src),
                        "pth_path": str(pth_abs),
                        "index_path": str(idx_abs) if idx_abs else None,
                        "output_wav": str(out_wav),
                        "f0_up_key": total_semitones,
                        "index_rate": params.index_rate,
                        "protect": params.protect,
                        "formant_shift": params.formant_shift,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            try:
                await runner.run(
                    [str(rvc_py), str(rvc_script), "--spec", str(spec_file)],
                    job_id=job_id,
                    log_path=eff_log,
                    use_gpu=True,
                )
                if out_wav.exists() and out_wav.stat().st_size > 1024:
                    return True, f"rvc_v2 ({rvc_info.id})", None
                return False, "none", "RVC v2 未产出有效音频"
            except Exception as exc:
                return False, "none", f"RVC v2 换声失败: {exc}"
            finally:
                spec_file.unlink(missing_ok=True)

        return False, "none", f"不支持的换声路由: {route}"
    finally:
        if stretched_tmp != source_vocal_wav:
            stretched_tmp.unlink(missing_ok=True)


def ensure_reverb_ir_wav(settings: Settings, preset: ReverbPreset) -> Path | None:
    """Deterministically synthesize & cache a lush 44.1kHz stereo impulse response WAV for FFmpeg afir."""
    if preset == ReverbPreset.DRY:
        return None
    cache_dir = settings.data_dir / "_timbre_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ir_path = cache_dir / f"ir_v2_{preset.value}.wav"
    if ir_path.exists() and ir_path.stat().st_size > 1024:
        return ir_path

    sr = 44100
    specs: dict[ReverbPreset, tuple[float, float, float]] = {
        # (rt60_sec, pre_delay_sec, hf_damping)
        ReverbPreset.ROOM: (0.48, 0.008, 0.35),
        ReverbPreset.PLATE: (0.92, 0.012, 0.18),
        ReverbPreset.HALL: (1.65, 0.024, 0.30),
        ReverbPreset.LOFI_AMBIENT: (1.30, 0.018, 0.62),
    }
    rt60, pre_delay, damping = specs.get(preset, (0.6, 0.01, 0.3))
    n_samples = int(sr * (rt60 + pre_delay + 0.05))
    rng = np.random.default_rng(abs(hash(preset.value)) % (2**31))

    t = np.arange(n_samples, dtype=np.float64) / sr
    decay = np.where(
        t >= pre_delay,
        np.exp(-6.907755 * (t - pre_delay) / rt60),
        0.0,
    )
    # Decorrelated stereo late tail + early reflections
    left = rng.standard_normal(n_samples) * decay
    right = rng.standard_normal(n_samples) * decay

    # Discrete early reflections for natural room dimension
    for delay_ms, amp in ((7.0, 0.45), (13.5, 0.34), (19.2, 0.26), (27.8, 0.19)):
        idx_l = int((pre_delay + delay_ms / 1000.0) * sr)
        idx_r = int((pre_delay + (delay_ms + 1.7) / 1000.0) * sr)
        if idx_l < n_samples:
            left[idx_l] += amp
        if idx_r < n_samples:
            right[idx_r] += amp

    # One-pole HF damping filter (warm natural decay)
    for ch in (left, right):
        prev = 0.0
        for i in range(len(ch)):
            prev = (1.0 - damping) * float(ch[i]) + damping * prev
            ch[i] = prev

    stereo = np.stack([left, right], axis=1)
    energy = float(np.sqrt(np.sum(stereo**2))) or 1.0
    # Normalize total IR L2 energy so afir wet output stays unity-gain matched to dry input!
    stereo = (stereo / energy * 1.35).astype(np.float32)
    sf.write(str(ir_path), stereo, sr, subtype="PCM_24")
    return ir_path


def compute_role_staging_gain_db(wav_path: Path, track_id: str, is_drum: bool) -> float:
    """Measure active track loudness and return pre-fader gain (dB) matching its musical role target."""
    try:
        data, rate = sf.read(str(wav_path), dtype="float64")
    except Exception:
        return 0.0
    if data.size == 0:
        return 0.0
    mono = data.mean(axis=1) if data.ndim > 1 else data
    # Measure active frames above silence floor (-46 dBFS) so sparse tracks aren't over-boosted
    active = mono[np.abs(mono) > 0.005]
    if active.size < int(rate * 0.15):
        return 0.0

    stereo_act = np.stack([active, active], axis=1)
    if len(stereo_act) >= int(rate * 0.45):
        meter = pyln.Meter(rate)
        measured = float(meter.integrated_loudness(stereo_act))
    else:
        rms = float(np.sqrt(np.mean(active**2)))
        measured = 20.0 * math.log10(max(rms, 1e-6)) - 0.691

    if not np.isfinite(measured):
        return 0.0

    tid = "drums" if is_drum else track_id.lower()
    role_target = _ROLE_TARGET_LUFS.get(tid, -20.0)
    if "vocal" in tid:
        role_target = _ROLE_TARGET_LUFS["vocals"]
    elif "bass" in tid:
        role_target = _ROLE_TARGET_LUFS["bass"]
    elif "piano" in tid or "key" in tid:
        role_target = _ROLE_TARGET_LUFS["piano"]
    elif "guitar" in tid:
        role_target = _ROLE_TARGET_LUFS["guitar"]

    delta = role_target - measured
    return round(max(-14.0, min(12.0, delta)), 2)


def _equal_power_pan_filter(pan: float) -> str:
    p = max(-1.0, min(1.0, float(pan)))
    if abs(p) < 0.02:
        return "anull"
    # Constant-power pan law preserving stereo content
    angle = (p + 1.0) * (math.pi / 4.0)
    l_gain = round(math.cos(angle) * math.sqrt(2.0), 4)
    r_gain = round(math.sin(angle) * math.sqrt(2.0), 4)
    return f"pan=stereo|c0={l_gain}*c0|c1={r_gain}*c1"


async def mix_styled_tracks_ffmpeg(
    *,
    settings: Settings,
    runner: SubprocessRunner,
    ffmpeg_bin: str,
    job_id: str,
    mix_inputs: list[tuple[Path, TrackArrangementEntry]],
    out_wav: Path,
    max_out_sec: float,
    target_lufs: float,
    log_path: Path,
) -> None:
    """Execute v2.0 non-replica styled mix: Role Staging -> EQ -> Pan -> FIR Reverb -> Bus Comp -> -14 LUFS."""
    cmd: list[str] = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
    for wav_path, _ in mix_inputs:
        cmd.extend(["-i", str(wav_path)])

    # Deduplicate IR inputs appended after track inputs
    ir_index_by_preset: dict[ReverbPreset, int] = {}
    next_input_idx = len(mix_inputs)
    for _, entry in mix_inputs:
        if (
            entry.reverb_preset != ReverbPreset.DRY
            and entry.reverb_mix >= 0.02
            and entry.reverb_preset not in ir_index_by_preset
        ):
            ir_file = await asyncio.to_thread(ensure_reverb_ir_wav, settings, entry.reverb_preset)
            if ir_file and ir_file.exists():
                cmd.extend(["-i", str(ir_file)])
                ir_index_by_preset[entry.reverb_preset] = next_input_idx
                next_input_idx += 1

    filter_parts: list[str] = []
    # Split each shared IR input as many times as needed
    ir_consumers: dict[ReverbPreset, list[int]] = {}
    for i, (_, entry) in enumerate(mix_inputs):
        if entry.reverb_preset in ir_index_by_preset and entry.reverb_mix >= 0.02:
            ir_consumers.setdefault(entry.reverb_preset, []).append(i)

    for preset, consumers in ir_consumers.items():
        ir_idx = ir_index_by_preset[preset]
        if len(consumers) == 1:
            filter_parts.append(f"[{ir_idx}:a]anull[ir_{consumers[0]}]")
        else:
            splits = "".join(f"[ir_{c}]" for c in consumers)
            filter_parts.append(f"[{ir_idx}:a]asplit={len(consumers)}{splits}")

    mix_labels: list[str] = []
    for i, (wav_path, entry) in enumerate(mix_inputs):
        staged_db = await asyncio.to_thread(
            compute_role_staging_gain_db, wav_path, entry.track_id, entry.is_drum
        )
        total_gain = round(staged_db + entry.gain_db, 2)
        eq = EQ_FILTERS.get(entry.eq_preset, "anull")
        pan_f = _equal_power_pan_filter(entry.pan)
        pre_lbl = f"[pre{i}]"
        out_lbl = f"[t{i}]"

        base_chain = (
            f"[{i}:a]aresample=44100,aformat=channel_layouts=stereo,atrim=0:{max_out_sec},"
            f"{eq},{pan_f}"
        )
        has_rev = entry.reverb_preset in ir_index_by_preset and entry.reverb_mix >= 0.02
        if has_rev:
            wet = round(min(0.85, max(0.0, entry.reverb_mix)), 3)
            dry = round(1.0 - wet * 0.45, 3)
            filter_parts.append(f"{base_chain},asplit=2[dry{i}][rin{i}]")
            filter_parts.append(f"[rin{i}][ir_{i}]afir=dry=10:wet=10[wet{i}]")
            filter_parts.append(
                f"[dry{i}]volume={dry}[d{i}];[wet{i}]volume={wet}[w{i}];"
                f"[d{i}][w{i}]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
                f"atrim=0:{max_out_sec},volume={total_gain}dB{out_lbl}"
            )
        else:
            filter_parts.append(f"{base_chain},volume={total_gain}dB{pre_lbl}")
            out_lbl = pre_lbl

        mix_labels.append(out_lbl)

    n_inputs = len(mix_labels)
    if n_inputs == 1:
        filter_parts.append(
            f"{mix_labels[0]}acompressor=threshold=-18dB:ratio=2.5:attack=15:release=180,"
            f"loudnorm=I={target_lufs}:TP=-1.0:LRA=11[out]"
        )
    else:
        joined = "".join(mix_labels)
        filter_parts.append(
            f"{joined}amix=inputs={n_inputs}:duration=longest:dropout_transition=0:normalize=0,"
            f"acompressor=threshold=-18dB:ratio=2.5:attack=15:release=180,"
            f"loudnorm=I={target_lufs}:TP=-1.0:LRA=11[out]"
        )

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[out]",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s24le",
            str(out_wav),
        ]
    )
    await runner.run(cmd, job_id=job_id, log_path=log_path)


def _build_sample_midi(
    out_path: Path,
    *,
    gm_program: int,
    is_drum: bool,
    preset_hint: str = "",
) -> None:
    pm = pretty_midi.PrettyMIDI(initial_tempo=112.0)
    inst = pretty_midi.Instrument(
        program=max(0, min(127, int(gm_program))),
        is_drum=is_drum,
        name="audition",
    )
    is_drum_preset = is_drum or ("drum" in preset_hint.lower())
    if is_drum_preset:
        inst.is_drum = True
        step = 0.25
        for i in range(8):
            t = i * step
            inst.notes.append(pretty_midi.Note(velocity=82, pitch=42, start=t, end=t + 0.12))
            if i in (0, 3, 4):
                inst.notes.append(pretty_midi.Note(velocity=110, pitch=36, start=t, end=t + 0.2))
            if i in (2, 6):
                inst.notes.append(pretty_midi.Note(velocity=104, pitch=38, start=t, end=t + 0.2))
        inst.notes.append(pretty_midi.Note(velocity=96, pitch=49, start=0.0, end=0.9))
    elif (32 <= gm_program <= 39) or ("bass" in preset_hint.lower()):
        bass_phrase = [
            (36, 0.0, 0.42, 96),
            (43, 0.45, 0.85, 88),
            (45, 0.90, 1.30, 92),
            (41, 1.35, 1.75, 88),
            (36, 1.80, 2.25, 94),
        ]
        for pitch, s, e, vel in bass_phrase:
            inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=s, end=e))
    else:
        arp = [
            (60, 0.00, 0.48, 86),
            (64, 0.28, 0.76, 84),
            (67, 0.56, 1.04, 88),
            (71, 0.84, 1.32, 84),
            (72, 1.12, 2.20, 90),
            (60, 1.12, 2.20, 72),
            (64, 1.12, 2.20, 70),
            (67, 1.12, 2.20, 72),
        ]
        for pitch, s, e, vel in arp:
            inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=s, end=e))

    humanized = humanize_instrument(
        inst,
        track_id="drums" if is_drum_preset else "audition",
        bpm=112.0,
        gm_program=gm_program,
        is_drum=is_drum_preset,
        preset_hint=preset_hint,
    )
    pm.instruments.append(humanized)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(out_path))


async def render_midi_track_wav(
    *,
    settings: Settings,
    runner: SubprocessRunner,
    job_id: str,
    route: TrackRoute,
    midi_path: Path,
    out_wav: Path,
    soundfont_id: str | None = None,
    synth_backend: SynthBackend | None = None,
    synth_preset: str | None = None,
    log_path: Path | None = None,
) -> tuple[bool, str, str | None]:
    """Render a single MIDI file to WAV using sfizz / VST3 / FluidSynth."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    effective_log = log_path or out_wav.with_suffix(".render.log")
    warning: str | None = None

    if route == TrackRoute.SYNTH_ENGINE:
        backend = synth_backend or SynthBackend.SFIZZ
        if backend == SynthBackend.SFIZZ:
            sfizz_bin = find_sfizz_bin(settings)
            sfz_path = resolve_sfz_path(settings, synth_preset)
            if sfizz_bin and sfz_path:
                try:
                    await runner.run(
                        [
                            sfizz_bin,
                            "--sfz",
                            str(sfz_path),
                            "--midi",
                            str(midi_path),
                            "--wav",
                            str(out_wav),
                            "--samplerate",
                            "44100",
                        ],
                        job_id=job_id,
                        log_path=effective_log,
                    )
                    if out_wav.exists() and out_wav.stat().st_size > 1024:
                        return True, f"sfizz ({sfz_path.stem})", None
                except Exception as exc:
                    warning = f"sfizz 渲染失败，已回退至 FluidSynth: {exc}"
            else:
                warning = "sfizz 或 SFZ 预设不可用，已回退至 FluidSynth"
        else:
            if settings.gpl_worker_url:
                try:
                    async with httpx.AsyncClient(timeout=settings.subprocess_timeout_sec) as client:
                        resp = await client.post(
                            f"{settings.gpl_worker_url.rstrip('/')}/render-synth",
                            json={
                                "job_id": job_id,
                                "backend": backend.value,
                                "midi_path": str(midi_path),
                                "output_wav": str(out_wav),
                                "synth_preset": synth_preset,
                                "sample_rate": 44100,
                            },
                        )
                    if resp.status_code == 200 and out_wav.exists():
                        return True, backend.value, None
                except Exception as exc:
                    warning = f"{backend.value} 远程渲染失败，已回退至 FluidSynth: {exc}"
            else:
                workers_root = settings.workers_dir.resolve()
                gpl_py = workers_root / "gpl_synth_worker/.venv/bin/python"
                gpl_script = workers_root / "gpl_synth_worker/run.py"
                if gpl_py.exists() and gpl_script.exists():
                    spec_file = out_wav.with_suffix(".spec.json")
                    spec_file.write_text(
                        json.dumps(
                            {
                                "backend": backend.value,
                                "midi_path": str(midi_path),
                                "output_wav": str(out_wav),
                                "vst3_dir": str(settings.vst3_dir),
                                "synth_preset": synth_preset,
                                "sample_rate": 44100,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    try:
                        await runner.run(
                            [str(gpl_py), str(gpl_script), "--spec", str(spec_file)],
                            job_id=job_id,
                            log_path=effective_log,
                        )
                        if out_wav.exists() and out_wav.stat().st_size > 1024:
                            return True, backend.value, None
                    except Exception as exc:
                        warning = f"{backend.value} 渲染失败，已回退至 FluidSynth: {exc}"
                    finally:
                        spec_file.unlink(missing_ok=True)
                else:
                    warning = f"{backend.value} 未安装，已回退至 FluidSynth"

    if settings.gpl_worker_url:
        try:
            async with httpx.AsyncClient(timeout=settings.subprocess_timeout_sec) as client:
                resp = await client.post(
                    f"{settings.gpl_worker_url.rstrip('/')}/render-fluidsynth",
                    json={
                        "job_id": job_id,
                        "midi_path": str(midi_path),
                        "output_wav": str(out_wav),
                        "soundfont_id": soundfont_id or "musescore_general",
                        "sample_rate": 44100,
                    },
                )
            if resp.status_code == 200 and out_wav.exists():
                return True, f"fluidsynth ({soundfont_id or 'musescore_general'})", warning
        except Exception as exc:
            return False, "none", f"FluidSynth 远程渲染失败: {exc}"

    fs_bin = shutil.which("fluidsynth")
    sf_resolved = resolve_soundfont_path(settings, soundfont_id)
    if not fs_bin or not sf_resolved:
        return False, "none", warning or "未检测到 FluidSynth 或 .sf2 音色库"

    sf_key, sf_path = sf_resolved
    await runner.run(
        [
            fs_bin,
            "-ni",
            "-r",
            "44100",
            "-g",
            "0.85",
            "-o",
            "synth.reverb.active=no",
            "-o",
            "synth.chorus.active=no",
            "-F",
            str(out_wav),
            str(sf_path),
            str(midi_path),
        ],
        job_id=job_id,
        log_path=effective_log,
    )
    if out_wav.exists() and out_wav.stat().st_size > 1024:
        return True, f"fluidsynth ({sf_key})", warning
    return False, "none", warning or "FluidSynth 未生成有效音频"


def _audio_duration_sync(path: Path) -> float:
    try:
        info = sf.info(str(path))
        return round(float(info.duration), 2)
    except Exception:
        return 0.0


async def _encode_preview_audio(
    runner: SubprocessRunner,
    wav_path: Path,
    out_mp3: Path,
    *,
    job_id: str,
    max_sec: float | None = None,
) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        fallback = out_mp3.with_suffix(".wav")
        shutil.copy2(wav_path, fallback)
        return fallback

    af = "aresample=44100,aformat=channel_layouts=stereo"
    if max_sec is not None:
        af = f"{af},atrim=0:{max_sec:.2f},afade=t=out:st={max(0.2, max_sec - 0.22):.2f}:d=0.22"
    af = f"{af},loudnorm=I=-14.0:TP=-1.0:LRA=11"

    await runner.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-af",
            af,
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(out_mp3),
        ],
        job_id=job_id,
        log_path=out_mp3.with_suffix(".ffmpeg.log"),
    )
    return out_mp3 if out_mp3.exists() else wav_path


async def render_sample_audition(
    settings: Settings,
    runner: SubprocessRunner,
    req: SampleAuditionRequest,
) -> AuditionResponse:
    """Render & cache a ~3s musical sample phrase (FluidSynth / sfizz / Seed-VC ref / RVC sample)."""
    cache_dir = settings.data_dir / "_timbre_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if req.route == TrackRoute.VOCAL_SEED_VC:
        ref_found = resolve_vc_reference_path(settings, req.vocal_model_or_ref)
        if not ref_found:
            raise RuntimeError("assets/vc_references/ 下暂无可试听的参考干声")
        ref_info, ref_abs = ref_found
        return AuditionResponse(
            audio_url=ref_info.audio_url or f"/api/v1/system/timbres/vc-references/{ref_abs.name}",
            cached=True,
            engine_used=f"vc_reference ({ref_info.id})",
            duration_sec=ref_info.duration_sec,
        )

    sf_resolved = resolve_soundfont_path(settings, req.soundfont_id)
    eff_sf = sf_resolved[0] if sf_resolved else (req.soundfont_id or "musescore_general")
    eff_route = (
        req.route
        if req.route not in (TrackRoute.MANUAL_ORIGINAL,)
        else TrackRoute.FLUIDSYNTH
    )
    key_payload = {
        "v": 5,
        "route": eff_route.value,
        "gm_program": req.gm_program,
        "is_drum": req.is_drum,
        "soundfont_id": eff_sf if eff_route == TrackRoute.FLUIDSYNTH else None,
        "synth_backend": req.synth_backend.value if req.synth_backend else None,
        "synth_preset": req.synth_preset,
        "vocal_model": req.vocal_model_or_ref if eff_route == TrackRoute.VOCAL_RVC else None,
        "f0_up_key": req.f0_up_key if eff_route == TrackRoute.VOCAL_RVC else 0,
    }
    digest = hashlib.sha256(json.dumps(key_payload, sort_keys=True).encode()).hexdigest()[:16]
    cached_mp3 = cache_dir / f"sample_{digest}.mp3"

    if cached_mp3.exists() and cached_mp3.stat().st_size > 1024:
        return AuditionResponse(
            audio_url=f"/api/v1/system/timbres/cache/{cached_mp3.name}",
            cached=True,
            engine_used="cache",
            duration_sec=2.8,
        )

    tmp_midi = cache_dir / f"_tmp_{digest}.mid"
    tmp_wav = cache_dir / f"_tmp_{digest}.wav"
    try:
        if eff_route == TrackRoute.VOCAL_RVC:
            refs = discover_vc_references(settings)
            if not refs:
                raise RuntimeError("缺少试听源干声")
            _, src_wav = resolve_vc_reference_path(settings, refs[0].id) or (refs[0], Path())
            ok, engine_used, warning = await render_vocal_conversion_wav(
                settings=settings,
                runner=runner,
                job_id=f"audition_{digest}",
                route=TrackRoute.VOCAL_RVC,
                source_vocal_wav=src_wav,
                out_wav=tmp_wav,
                vocal_model_or_ref=req.vocal_model_or_ref,
                transpose_semitones=req.f0_up_key,
                max_src_sec=4.0,
            )
            if not ok:
                raise RuntimeError(warning or "RVC 声线样音渲染失败")
        else:
            await asyncio.to_thread(
                _build_sample_midi,
                tmp_midi,
                gm_program=req.gm_program,
                is_drum=req.is_drum,
                preset_hint=req.synth_preset or "",
            )
            ok, engine_used, warning = await render_midi_track_wav(
                settings=settings,
                runner=runner,
                job_id=f"audition_{digest}",
                route=eff_route,
                midi_path=tmp_midi,
                out_wav=tmp_wav,
                soundfont_id=eff_sf,
                synth_backend=req.synth_backend,
                synth_preset=req.synth_preset,
            )
            if not ok:
                raise RuntimeError(warning or "无法渲染音色样音，请检查 FluidSynth 或合成器安装状态")

        final_file = await _encode_preview_audio(
            runner,
            tmp_wav,
            cached_mp3,
            job_id=f"audition_{digest}",
            max_sec=3.2,
        )
        return AuditionResponse(
            audio_url=f"/api/v1/system/timbres/cache/{final_file.name}",
            cached=False,
            engine_used=engine_used,
            duration_sec=await asyncio.to_thread(_audio_duration_sync, final_file),
            warning=warning,
        )
    finally:
        tmp_midi.unlink(missing_ok=True)
        tmp_wav.unlink(missing_ok=True)


async def render_job_midi_preview(
    settings: Settings,
    runner: SubprocessRunner,
    *,
    job_id: str,
    job_dir: Path,
    manifest: JobManifest,
    req: MidiPreviewRequest,
) -> AuditionResponse:
    """Render fast WYSIWYG preview (default 16s snippet) using the exact v2.0 styled mixing chain."""
    round_num = manifest.retry_round
    draft_dir = job_dir / f"04_score_draft/round_{round_num}"
    src_midi = job_dir / "06_exports/final_multitrack.mid"
    if not src_midi.exists():
        src_midi = draft_dir / "cleaned_multitrack.mid"
    if not src_midi.exists():
        raise FileNotFoundError("当前任务尚未生成可试听的校验乐谱 MIDI")

    ni_path = draft_dir / "note_index.json"
    ni = NoteIndex.model_validate(json.loads(ni_path.read_text(encoding="utf-8"))) if ni_path.exists() else None

    stage2 = manifest.stages.get("2")
    stem_relpaths = (
        {
            k: v
            for k, v in stage2.artifacts.items()
            if k != "stems_meta" and v.endswith(".wav")
        }
        if stage2 is not None
        else {}
    )
    if manifest.custom_vocal_relpath:
        stem_relpaths["vocals"] = manifest.custom_vocal_relpath

    if req.arrangement_plan is not None:
        base_plan = req.arrangement_plan.model_copy(deep=True)
    elif manifest.remake_plan is not None:
        base_plan = manifest.remake_plan.model_copy(deep=True)
    elif ni is not None:
        rvc_list = discover_rvc_models(settings)
        ref_list = discover_vc_references(settings)
        base_plan = RemakeRouter.build_plan(
            config=manifest.config,
            note_index=ni,
            stem_relpaths=stem_relpaths,
            available_synths=detect_available_synths(settings),
            track_timbres=manifest.track_timbres,
            preferred_sfz_by_track=default_studio_sfz_by_track(settings),
            default_rvc_model=rvc_list[0].id if rvc_list else None,
            default_vc_ref=ref_list[0].id if ref_list else None,
        )
    else:
        base_plan = RemakeArrangementPlan()

    if req.tracks:
        base_plan = RemakeRouter.apply_overrides(base_plan, req.tracks)

    pm = await asyncio.to_thread(pretty_midi.PrettyMIDI, str(src_midi))
    bpm = ni.bpm if ni else 120.0
    inst_by_id: dict[str, pretty_midi.Instrument] = {
        (inst.name or f"track_{idx}").strip().lower(): inst
        for idx, inst in enumerate(pm.instruments)
    }
    solo = req.solo_track_id.lower() if req.solo_track_id else None

    active_entries: list[TrackArrangementEntry] = []
    for entry in base_plan.tracks:
        tid = entry.track_id.lower()
        if solo and tid != solo:
            continue
        if entry.muted and not solo:
            continue
        if tid == "vocals" and manifest.custom_vocal_relpath:
            entry = entry.model_copy(update={"source_stem_relpath": manifest.custom_vocal_relpath})
        elif not entry.source_stem_relpath and tid in stem_relpaths:
            entry = entry.model_copy(update={"source_stem_relpath": stem_relpaths[tid]})
        active_entries.append(entry)

    if not active_entries:
        raise ValueError("没有可试听的活跃音轨（请检查轨道是否全部静音）")

    max_out_sec = float(req.max_duration_sec or 16.0)
    max_src_sec = round(max_out_sec * base_plan.bpm_scale + 1.0, 2)

    digest = hashlib.sha256(
        json.dumps(
            {
                "v": 7,
                "mtime": src_midi.stat().st_mtime_ns,
                "solo": solo,
                "max_sec": max_out_sec,
                "tr": base_plan.transpose_semitones,
                "bpm_s": base_plan.bpm_scale,
                "hum": base_plan.humanize_style.value,
                "tracks": [e.model_dump() for e in active_entries],
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:16]

    previews_dir = job_dir / "05_review/previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    cached_mp3 = previews_dir / f"v2_preview_{digest}.mp3"
    if cached_mp3.exists() and cached_mp3.stat().st_size > 1024:
        rel = cached_mp3.relative_to(job_dir).as_posix()
        return AuditionResponse(
            audio_url=f"/api/v1/jobs/{job_id}/artifacts/{rel}",
            cached=True,
            engine_used="cache",
            duration_sec=await asyncio.to_thread(_audio_duration_sync, cached_mp3),
        )

    work_dir = previews_dir / f"_tmp_{digest}"
    work_dir.mkdir(parents=True, exist_ok=True)
    mix_inputs: list[tuple[Path, TrackArrangementEntry]] = []
    engines_used: list[str] = []
    warnings: list[str] = []

    try:
        for entry in active_entries:
            tid = entry.track_id.lower()
            inst = inst_by_id.get(tid)
            rendered_wav: Path | None = None

            if entry.route in (TrackRoute.VOCAL_SEED_VC, TrackRoute.VOCAL_RVC):
                v_rel = entry.source_stem_relpath or stem_relpaths.get("vocals")
                if v_rel and (job_dir / v_rel).exists():
                    target = work_dir / f"{tid}_vc.wav"
                    ok, eng, warn = await render_vocal_conversion_wav(
                        settings=settings,
                        runner=runner,
                        job_id=f"{job_id}_prev",
                        route=entry.route,
                        source_vocal_wav=job_dir / v_rel,
                        out_wav=target,
                        vocal_model_or_ref=entry.vocal_model_or_ref,
                        transpose_semitones=base_plan.transpose_semitones,
                        bpm_scale=base_plan.bpm_scale,
                        vc_params=VocalVCParams(
                            f0_up_key=entry.vc_params.f0_up_key,
                            formant_shift=entry.vc_params.formant_shift,
                            index_rate=entry.vc_params.index_rate,
                            protect=entry.vc_params.protect,
                            diffusion_steps=min(12, entry.vc_params.diffusion_steps),
                        ),
                        max_src_sec=max_src_sec,
                        log_path=job_dir / f"logs/preview_vc_{tid}.log",
                    )
                    if ok and target.exists():
                        rendered_wav = target
                        if eng not in engines_used:
                            engines_used.append(eng)
                    elif warn:
                        warnings.append(f"{tid}: {warn}")
                if rendered_wav is None and inst is not None:
                    entry = entry.model_copy(
                        update={"route": TrackRoute.FLUIDSYNTH, "gm_program": entry.gm_program or 73}
                    )

            elif entry.route == TrackRoute.MANUAL_ORIGINAL and entry.source_stem_relpath:
                src_p = job_dir / entry.source_stem_relpath
                if src_p.exists():
                    target = work_dir / f"{tid}_orig.wav"
                    rendered_wav = await transform_stem_tempo_and_pitch(
                        runner,
                        src_wav=src_p,
                        out_wav=target,
                        job_id=f"{job_id}_prev",
                        bpm_scale=base_plan.bpm_scale,
                        semitones=0 if entry.is_drum else base_plan.transpose_semitones,
                        max_src_sec=max_src_sec,
                    )
                    if "manual_original" not in engines_used:
                        engines_used.append("manual_original")

            if rendered_wav is None and inst is not None:
                single_mid = work_dir / f"{tid}.mid"
                single_wav = work_dir / f"{tid}.wav"
                await asyncio.to_thread(
                    write_single_track_midi,
                    inst,
                    single_mid,
                    bpm=bpm,
                    gm_program=entry.gm_program,
                    is_drum=entry.is_drum,
                    humanize=True,
                    preset_hint=entry.synth_preset or "",
                    humanize_style=base_plan.humanize_style,
                    transpose_semitones=base_plan.transpose_semitones,
                    bpm_scale=base_plan.bpm_scale,
                )
                eff_route = (
                    entry.route
                    if entry.route in (TrackRoute.SYNTH_ENGINE, TrackRoute.FLUIDSYNTH)
                    else TrackRoute.FLUIDSYNTH
                )
                ok, eng, warn = await render_midi_track_wav(
                    settings=settings,
                    runner=runner,
                    job_id=f"{job_id}_prev",
                    route=eff_route,
                    midi_path=single_mid,
                    out_wav=single_wav,
                    soundfont_id=entry.soundfont_id,
                    synth_backend=entry.synth_backend,
                    synth_preset=entry.synth_preset,
                    log_path=job_dir / f"logs/preview_{tid}.log",
                )
                if warn:
                    warnings.append(f"{tid}: {warn}")
                if ok and single_wav.exists():
                    rendered_wav = single_wav
                    if eng not in engines_used:
                        engines_used.append(eng)

            if rendered_wav is not None and rendered_wav.exists():
                mix_inputs.append((rendered_wav, entry))

        if not mix_inputs:
            raise RuntimeError(warnings[0] if warnings else "无法渲染试听音频")

        ffmpeg = shutil.which("ffmpeg")
        premix_wav = work_dir / "_preview_mix.wav"
        if ffmpeg:
            await mix_styled_tracks_ffmpeg(
                settings=settings,
                runner=runner,
                ffmpeg_bin=ffmpeg,
                job_id=f"{job_id}_prev",
                mix_inputs=mix_inputs,
                out_wav=premix_wav,
                max_out_sec=max_out_sec,
                target_lufs=base_plan.target_lufs,
                log_path=job_dir / "logs/preview_mix.log",
            )
            final_file = await _encode_preview_audio(
                runner,
                premix_wav,
                cached_mp3,
                job_id=f"{job_id}_prev",
                max_sec=max_out_sec,
            )
        else:
            shutil.copy2(mix_inputs[0][0], cached_mp3.with_suffix(".wav"))
            final_file = cached_mp3.with_suffix(".wav")

        rel = final_file.relative_to(job_dir).as_posix()
        return AuditionResponse(
            audio_url=f"/api/v1/jobs/{job_id}/artifacts/{rel}",
            cached=False,
            engine_used=", ".join(engines_used) or "v2_styled",
            duration_sec=await asyncio.to_thread(_audio_duration_sync, final_file),
            warning="; ".join(warnings) if warnings else None,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
