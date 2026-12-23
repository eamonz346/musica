"""General MIDI 128 instruments, drum kits, SFZ/VST3/SoundFont catalog, and RVC/Seed-VC voice catalog."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from musica.domain.enums import SynthBackend, TrackRoute


class GMInstrumentInfo(BaseModel):
    program: int = Field(ge=0, le=127)
    name_en: str
    name_zh: str
    family_id: str
    family_zh: str


class GMDrumKitInfo(BaseModel):
    program: int = Field(ge=0, le=127)
    name_en: str
    name_zh: str


class SoundFontInfo(BaseModel):
    id: str
    label: str
    filename: str
    size_mb: float


class SynthPresetInfo(BaseModel):
    id: str
    label: str
    backend: SynthBackend
    category: str = "General"
    relpath: str = ""


class SynthBackendInfo(BaseModel):
    id: SynthBackend
    label: str
    available: bool
    detail: str = ""
    presets: list[SynthPresetInfo] = Field(default_factory=list)


class RVCModelInfo(BaseModel):
    """Drop-in RVC v2 (.pth + optional .index) voice model under assets/rvc_models/."""

    id: str
    label: str
    gender: Literal["female", "male", "neutral"] = "neutral"
    pth_relpath: str
    index_relpath: str | None = None
    size_mb: float = 0.0
    license: str = "User / Authorized Commercial Model"
    available: bool = True
    detail: str = ""


class VCReferenceInfo(BaseModel):
    """5~15s dry singing reference WAV under assets/vc_references/ for Seed-VC zero-shot conversion."""

    id: str
    label: str
    gender: Literal["female", "male", "neutral"] = "neutral"
    duration_sec: float = 0.0
    relpath: str
    source: Literal["builtin", "uploaded"] = "builtin"
    license: str = "CC0-1.0 / User Authorized"
    audio_url: str | None = None


class TimbreCatalog(BaseModel):
    soundfonts: list[SoundFontInfo] = Field(default_factory=list)
    gm_instruments: list[GMInstrumentInfo] = Field(default_factory=list)
    drum_kits: list[GMDrumKitInfo] = Field(default_factory=list)
    synth_backends: list[SynthBackendInfo] = Field(default_factory=list)
    rvc_models: list[RVCModelInfo] = Field(default_factory=list)
    rvc_worker_ready: bool = False
    rvc_available: bool = False
    rvc_detail: str = ""
    vc_references: list[VCReferenceInfo] = Field(default_factory=list)
    seed_vc_worker_ready: bool = False
    seed_vc_available: bool = False
    seed_vc_detail: str = ""


class SampleAuditionRequest(BaseModel):
    route: TrackRoute = TrackRoute.FLUIDSYNTH
    gm_program: int = Field(default=0, ge=0, le=127)
    is_drum: bool = False
    soundfont_id: str | None = None
    synth_backend: SynthBackend | None = None
    synth_preset: str | None = None
    vocal_model_or_ref: str | None = None
    f0_up_key: int = Field(default=0, ge=-24, le=24)


class AuditionResponse(BaseModel):
    audio_url: str
    cached: bool = False
    engine_used: str
    duration_sec: float = 0.0
    warning: str | None = None


_GM_FAMILIES: list[tuple[str, str]] = [
    ("piano", "钢琴"),
    ("chromatic_percussion", "色彩打击乐"),
    ("organ", "风琴"),
    ("guitar", "吉他"),
    ("bass", "贝斯"),
    ("strings", "弦乐"),
    ("ensemble", "合奏 / 合唱"),
    ("brass", "铜管"),
    ("reed", "簧管"),
    ("pipe", "吹管"),
    ("synth_lead", "合成主音"),
    ("synth_pad", "合成铺底"),
    ("synth_effects", "合成特效"),
    ("ethnic", "民族乐器"),
    ("percussive", "打击乐器"),
    ("sound_effects", "环境音效"),
]

_GM_RAW: list[tuple[str, str]] = [
    # 0-7 Piano
    ("Acoustic Grand Piano", "音乐会大钢琴"),
    ("Bright Acoustic Piano", "明亮立式钢琴"),
    ("Electric Grand Piano", "电大钢琴"),
    ("Honky-tonk Piano", "酒吧钢琴"),
    ("Electric Piano 1", "电钢琴 1 (Rhodes)"),
    ("Electric Piano 2", "电钢琴 2 (Chorused)"),
    ("Harpsichord", "羽管键琴"),
    ("Clavinet", "击弦古钢琴"),
    # 8-15 Chromatic Percussion
    ("Celesta", "钢片琴"),
    ("Glockenspiel", "钟琴"),
    ("Music Box", "八音盒"),
    ("Vibraphone", "颤音琴"),
    ("Marimba", "马林巴"),
    ("Xylophone", "木琴"),
    ("Tubular Bells", "管钟"),
    ("Dulcimer", "扬琴"),
    # 16-23 Organ
    ("Drawbar Organ", "音栓风琴 (Hammond)"),
    ("Percussive Organ", "打击风琴"),
    ("Rock Organ", "摇滚风琴"),
    ("Church Organ", "教堂管风琴"),
    ("Reed Organ", "簧风琴"),
    ("Accordion", "手风琴"),
    ("Harmonica", "口琴"),
    ("Tango Accordion", "探戈手风琴"),
    # 24-31 Guitar
    ("Acoustic Guitar (nylon)", "古典尼龙弦吉他"),
    ("Acoustic Guitar (steel)", "民谣钢弦吉他"),
    ("Electric Guitar (jazz)", "爵士电吉他"),
    ("Electric Guitar (clean)", "清音电吉他"),
    ("Electric Guitar (muted)", "闷音电吉他"),
    ("Overdriven Guitar", "过载电吉他"),
    ("Distortion Guitar", "失真电吉他"),
    ("Guitar Harmonics", "吉他泛音"),
    # 32-39 Bass
    ("Acoustic Bass", "原声低音提琴"),
    ("Electric Bass (finger)", "指弹电贝斯"),
    ("Electric Bass (pick)", "拨片电贝斯"),
    ("Fretless Bass", "无品贝斯"),
    ("Slap Bass 1", "击弦贝斯 1"),
    ("Slap Bass 2", "击弦贝斯 2"),
    ("Synth Bass 1", "合成贝斯 1"),
    ("Synth Bass 2", "合成贝斯 2"),
    # 40-47 Strings
    ("Violin", "小提琴"),
    ("Viola", "中提琴"),
    ("Cello", "大提琴"),
    ("Contrabass", "低音提琴"),
    ("Tremolo Strings", "颤弓弦乐"),
    ("Pizzicato Strings", "拨奏弦乐"),
    ("Orchestral Harp", "交响竖琴"),
    ("Timpani", "定音鼓"),
    # 48-55 Ensemble
    ("String Ensemble 1", "弦乐合奏 1"),
    ("String Ensemble 2", "弦乐合奏 2 (慢起音)"),
    ("Synth Strings 1", "合成弦乐 1"),
    ("Synth Strings 2", "合成弦乐 2"),
    ("Choir Aahs", "人声合唱 Ah"),
    ("Voice Oohs", "人声哼唱 Ooh"),
    ("Synth Choir", "合成人声"),
    ("Orchestra Hit", "交响重击"),
    # 56-63 Brass
    ("Trumpet", "小号"),
    ("Trombone", "长号"),
    ("Tuba", "大号"),
    ("Muted Trumpet", "弱音小号"),
    ("French Horn", "圆号"),
    ("Brass Section", "铜管组"),
    ("Synth Brass 1", "合成铜管 1"),
    ("Synth Brass 2", "合成铜管 2"),
    # 64-71 Reed
    ("Soprano Sax", "高音萨克斯"),
    ("Alto Sax", "中音萨克斯"),
    ("Tenor Sax", "次中音萨克斯"),
    ("Baritone Sax", "上低音萨克斯"),
    ("Oboe", "双簧管"),
    ("English Horn", "英国管"),
    ("Bassoon", "巴松管"),
    ("Clarinet", "单簧管"),
    # 72-79 Pipe
    ("Piccolo", "短笛"),
    ("Flute", "长笛"),
    ("Recorder", "竖笛"),
    ("Pan Flute", "排箫"),
    ("Blown Bottle", "吹瓶音"),
    ("Shakuhachi", "尺八"),
    ("Whistle", "口哨"),
    ("Ocarina", "陶笛"),
    # 80-87 Synth Lead
    ("Lead 1 (square)", "合成主音 1 (方波)"),
    ("Lead 2 (sawtooth)", "合成主音 2 (锯齿波)"),
    ("Lead 3 (calliope)", "合成主音 3 (汽笛)"),
    ("Lead 4 (chiff)", "合成主音 4 (吹管)"),
    ("Lead 5 (charang)", "合成主音 5 (吉他感)"),
    ("Lead 6 (voice)", "合成主音 6 (人声感)"),
    ("Lead 7 (fifths)", "合成主音 7 (五度)"),
    ("Lead 8 (bass + lead)", "合成主音 8 (贝斯+主音)"),
    # 88-95 Synth Pad
    ("Pad 1 (new age)", "合成铺底 1 (新世纪)"),
    ("Pad 2 (warm)", "合成铺底 2 (温暖)"),
    ("Pad 3 (polysynth)", "合成铺底 3 (复音)"),
    ("Pad 4 (choir)", "合成铺底 4 (合唱)"),
    ("Pad 5 (bowed)", "合成铺底 5 (拉弦)"),
    ("Pad 6 (metallic)", "合成铺底 6 (金属)"),
    ("Pad 7 (halo)", "合成铺底 7 (光环)"),
    ("Pad 8 (sweep)", "合成铺底 8 (扫频)"),
    # 96-103 Synth Effects
    ("FX 1 (rain)", "合成音效 1 (雨声)"),
    ("FX 2 (soundtrack)", "合成音效 2 (电影感)"),
    ("FX 3 (crystal)", "合成音效 3 (水晶)"),
    ("FX 4 (atmosphere)", "合成音效 4 (氛围)"),
    ("FX 5 (brightness)", "合成音效 5 (明亮)"),
    ("FX 6 (goblins)", "合成音效 6 (精灵)"),
    ("FX 7 (echoes)", "合成音效 7 (回声)"),
    ("FX 8 (sci-fi)", "合成音效 8 (科幻)"),
    # 104-111 Ethnic
    ("Sitar", "西塔琴"),
    ("Banjo", "班卓琴"),
    ("Shamisen", "三味线"),
    ("Koto", "日本筝 / 古筝"),
    ("Kalimba", "卡林巴拇指琴"),
    ("Bagpipe", "风笛"),
    ("Fiddle", "民间小提琴"),
    ("Shanai", "唢呐 / 印度管"),
    # 112-119 Percussive
    ("Tinkle Bell", "叮当铃"),
    ("Agogo", "阿哥哥铃"),
    ("Steel Drums", "钢鼓"),
    ("Woodblock", "木鱼"),
    ("Taiko Drum", "日本太鼓"),
    ("Melodic Tom", "旋律通鼓"),
    ("Synth Drum", "合成鼓"),
    ("Reverse Cymbal", "倒放钹"),
    # 120-127 Sound Effects
    ("Guitar Fret Noise", "吉他品丝摩擦声"),
    ("Breath Noise", "呼吸声"),
    ("Seashore", "海浪声"),
    ("Bird Tweet", "鸟鸣"),
    ("Telephone Ring", "电话铃"),
    ("Helicopter", "直升机"),
    ("Applause", "掌声"),
    ("Gunshot", "枪声"),
]

GM_INSTRUMENTS: list[GMInstrumentInfo] = [
    GMInstrumentInfo(
        program=idx,
        name_en=name_en,
        name_zh=name_zh,
        family_id=_GM_FAMILIES[idx // 8][0],
        family_zh=_GM_FAMILIES[idx // 8][1],
    )
    for idx, (name_en, name_zh) in enumerate(_GM_RAW)
]

GM_DRUM_KITS: list[GMDrumKitInfo] = [
    GMDrumKitInfo(program=0, name_en="Standard Kit", name_zh="标准鼓组"),
    GMDrumKitInfo(program=8, name_en="Room Kit", name_zh="房间鼓组"),
    GMDrumKitInfo(program=16, name_en="Power Kit", name_zh="强力摇滚鼓组"),
    GMDrumKitInfo(program=24, name_en="Electronic Kit", name_zh="电子鼓组"),
    GMDrumKitInfo(program=25, name_en="TR-808 Kit", name_zh="TR-808 鼓机"),
    GMDrumKitInfo(program=32, name_en="Jazz Kit", name_zh="爵士鼓组"),
    GMDrumKitInfo(program=40, name_en="Brush Kit", name_zh="鼓刷爵士鼓组"),
    GMDrumKitInfo(program=48, name_en="Orchestra Kit", name_zh="交响打击乐组"),
]


def gm_instrument_label(program: int, *, is_drum: bool = False) -> str:
    """Return concise human-readable label for a GM program or drum kit."""
    if is_drum:
        for kit in GM_DRUM_KITS:
            if kit.program == program:
                return f"{kit.name_zh} ({kit.name_en})"
        return f"鼓组 #{program}"
    if 0 <= program < len(GM_INSTRUMENTS):
        item = GM_INSTRUMENTS[program]
        return f"{item.program:03d} {item.name_zh} ({item.name_en})"
    return f"GM #{program}"
