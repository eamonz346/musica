import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, Disc3, Loader2, Mic2, Music2, Search, Square, Volume2, X } from "lucide-react";
import {
  api,
  type SampleAuditionRequest,
  type SynthBackend,
  type TimbreCatalog,
  type TrackRoute,
} from "../api/client";

let sharedAudio: HTMLAudioElement | null = null;
let sharedStopListener: (() => void) | null = null;

function stopSharedSampleAudio() {
  if (sharedAudio) {
    sharedAudio.pause();
    sharedAudio.currentTime = 0;
    sharedAudio = null;
  }
  if (sharedStopListener) {
    const cb = sharedStopListener;
    sharedStopListener = null;
    cb();
  }
}

export interface TimbreSelectionPatch {
  route?: TrackRoute;
  keep_original_stem?: boolean;
  gm_program?: number;
  soundfont_id?: string;
  synth_backend?: SynthBackend | null;
  synth_preset?: string | null;
  vocal_model_or_ref?: string | null;
}

interface TimbreSelectorProps {
  catalog?: TimbreCatalog;
  trackId?: string;
  route: TrackRoute;
  gmProgram: number;
  isDrum: boolean;
  soundfontId: string;
  synthBackend?: SynthBackend | null;
  synthPreset?: string | null;
  vocalModelOrRef?: string | null;
  f0UpKey?: number;
  onChange: (patch: TimbreSelectionPatch) => void;
  showRouteSelect?: boolean;
}

export function TimbreSelector({
  catalog,
  trackId,
  route,
  gmProgram,
  isDrum,
  soundfontId,
  synthBackend,
  synthPreset,
  vocalModelOrRef,
  f0UpKey = 0,
  onChange,
  showRouteSelect = true,
}: TimbreSelectorProps) {
  const [pickerOpen, setPickerOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [activeFamily, setActiveFamily] = useState<string>("all");
  const [auditionKey, setAuditionKey] = useState<string | null>(null);
  const [loadingKey, setLoadingKey] = useState<string | null>(null);
  const [auditionError, setAuditionError] = useState<string | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!pickerOpen) return;
    const handleOutside = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setPickerOpen(false);
      }
    };
    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, [pickerOpen]);

  const gmInstruments = catalog?.gm_instruments ?? [];
  const drumKits = catalog?.drum_kits ?? [];
  const soundfonts = catalog?.soundfonts ?? [];
  const synthBackends = catalog?.synth_backends ?? [];
  const rvcModels = catalog?.rvc_models ?? [];
  const vcRefs = catalog?.vc_references ?? [];
  const isVocalsTrack = (trackId ?? "").toLowerCase().includes("vocal");

  const availableBackend = useMemo(
    () => synthBackends.find((b) => b.available) ?? null,
    [synthBackends],
  );

  const selectedBackendObj = useMemo(() => {
    if (synthBackend) {
      const found = synthBackends.find((b) => b.id === synthBackend);
      if (found) return found;
    }
    return availableBackend ?? synthBackends[0] ?? null;
  }, [synthBackend, synthBackends, availableBackend]);

  const families = useMemo(() => {
    const map = new Map<string, string>();
    for (const inst of gmInstruments) {
      if (!map.has(inst.family_id)) {
        map.set(inst.family_id, inst.family_zh);
      }
    }
    return Array.from(map.entries()).map(([id, label]) => ({ id, label }));
  }, [gmInstruments]);

  const filteredGm = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return gmInstruments.filter((inst) => {
      if (activeFamily !== "all" && inst.family_id !== activeFamily) return false;
      if (!q) return true;
      return (
        inst.name_zh.toLowerCase().includes(q) ||
        inst.name_en.toLowerCase().includes(q) ||
        inst.family_zh.toLowerCase().includes(q) ||
        String(inst.program).padStart(3, "0").includes(q) ||
        String(inst.program) === q
      );
    });
  }, [gmInstruments, activeFamily, searchQuery]);

  const currentGmInfo = gmInstruments.find((i) => i.program === gmProgram);
  const currentDrumInfo = drumKits.find((d) => d.program === gmProgram);

  const currentTimbreLabel = isDrum
    ? currentDrumInfo
      ? `${currentDrumInfo.name_zh} (${currentDrumInfo.name_en})`
      : `鼓组 #${gmProgram}`
    : currentGmInfo
      ? `${String(currentGmInfo.program).padStart(3, "0")} ${currentGmInfo.name_zh}`
      : `GM #${gmProgram}`;

  const presetsByCategory = useMemo(() => {
    const groups = new Map<
      string,
      NonNullable<typeof selectedBackendObj>["presets"]
    >();
    for (const p of selectedBackendObj?.presets ?? []) {
      const cat = p.category || "默认预设";
      const list = groups.get(cat) ?? [];
      list.push(p);
      groups.set(cat, list);
    }
    return Array.from(groups.entries());
  }, [selectedBackendObj]);

  const playSample = async (key: string, req: SampleAuditionRequest) => {
    setAuditionError(null);
    if (auditionKey === key) {
      stopSharedSampleAudio();
      return;
    }
    stopSharedSampleAudio();
    setLoadingKey(key);
    try {
      const res = await api.auditionTimbreSample(req);
      const audio = new Audio(res.audio_url);
      sharedAudio = audio;
      sharedStopListener = () => setAuditionKey(null);
      setAuditionKey(key);
      audio.onended = () => {
        if (sharedAudio === audio) {
          sharedAudio = null;
          sharedStopListener = null;
        }
        setAuditionKey(null);
      };
      audio.onerror = () => {
        setAuditionKey(null);
        setAuditionError("浏览器解码样音失败");
      };
      await audio.play();
    } catch (err) {
      setAuditionKey(null);
      setAuditionError(err instanceof Error ? err.message : "样音渲染失败");
    } finally {
      setLoadingKey(null);
    }
  };

  const handleRouteChange = (nextRoute: TrackRoute) => {
    if (nextRoute === "synth_engine") {
      const chosenBackend = selectedBackendObj?.available
        ? selectedBackendObj
        : availableBackend ?? selectedBackendObj;
      const defaultPreset =
        synthPreset && chosenBackend?.presets?.some((p) => p.id === synthPreset)
          ? synthPreset
          : chosenBackend?.presets?.[0]?.id ?? null;
      onChange({
        route: "synth_engine",
        keep_original_stem: false,
        synth_backend: chosenBackend?.id ?? "sfizz",
        synth_preset: defaultPreset,
      });
    } else if (nextRoute === "vocal_seed_vc") {
      const defaultRef =
        vocalModelOrRef && vcRefs.some((r) => r.id === vocalModelOrRef)
          ? vocalModelOrRef
          : vcRefs[0]?.id ?? null;
      onChange({
        route: "vocal_seed_vc",
        keep_original_stem: false,
        vocal_model_or_ref: defaultRef,
      });
    } else if (nextRoute === "vocal_rvc") {
      const defaultRvc =
        vocalModelOrRef && rvcModels.some((m) => m.id === vocalModelOrRef)
          ? vocalModelOrRef
          : rvcModels[0]?.id ?? null;
      onChange({
        route: "vocal_rvc",
        keep_original_stem: false,
        vocal_model_or_ref: defaultRvc,
      });
    } else if (nextRoute === "manual_original") {
      onChange({ route: "manual_original", keep_original_stem: true });
    } else {
      onChange({ route: "fluidsynth", keep_original_stem: false });
    }
  };

  const handleSelectGm = (program: number) => {
    onChange({
      route: "fluidsynth",
      keep_original_stem: false,
      gm_program: program,
    });
    setPickerOpen(false);
  };

  const handleSelectSoundFont = (nextSf: string) => {
    onChange({
      route: "fluidsynth",
      keep_original_stem: false,
      soundfont_id: nextSf,
    });
  };

  const handleSelectSynthBackend = (nextBackend: SynthBackend) => {
    const obj = synthBackends.find((b) => b.id === nextBackend);
    onChange({
      route: "synth_engine",
      keep_original_stem: false,
      synth_backend: nextBackend,
      synth_preset: obj?.presets?.[0]?.id ?? null,
    });
  };

  const handleSelectSynthPreset = (nextPreset: string) => {
    onChange({
      route: "synth_engine",
      keep_original_stem: false,
      synth_backend: selectedBackendObj?.id ?? "sfizz",
      synth_preset: nextPreset || null,
    });
  };

  const isManualOrig = route === "manual_original";
  const isSynth = route === "synth_engine";
  const isSeedVc = route === "vocal_seed_vc";
  const isRvc = route === "vocal_rvc";

  const activeVcRef =
    (vocalModelOrRef && vcRefs.some((r) => r.id === vocalModelOrRef) ? vocalModelOrRef : vcRefs[0]?.id) ?? "";
  const activeRvcModel =
    (vocalModelOrRef && rvcModels.some((m) => m.id === vocalModelOrRef) ? vocalModelOrRef : rvcModels[0]?.id) ?? "";

  const currentSampleReq: SampleAuditionRequest = isSeedVc
    ? {
        route: "vocal_seed_vc",
        gm_program: 0,
        is_drum: false,
        vocal_model_or_ref: activeVcRef || null,
        f0_up_key: 0,
      }
    : isRvc
      ? {
          route: "vocal_rvc",
          gm_program: 0,
          is_drum: false,
          vocal_model_or_ref: activeRvcModel || null,
          f0_up_key: f0UpKey,
        }
      : isSynth
        ? {
            route: "synth_engine",
            gm_program: gmProgram,
            is_drum: isDrum,
            synth_backend: selectedBackendObj?.id ?? "sfizz",
            synth_preset: synthPreset ?? selectedBackendObj?.presets?.[0]?.id ?? null,
            f0_up_key: 0,
          }
        : {
            route: "fluidsynth",
            gm_program: gmProgram,
            is_drum: isDrum,
            soundfont_id: soundfontId || soundfonts[0]?.id || "musescore_general",
            f0_up_key: 0,
          };

  const mainAuditionKey = `main_${route}_${soundfontId}_${gmProgram}_${synthBackend ?? ""}_${synthPreset ?? ""}_${vocalModelOrRef ?? ""}_${f0UpKey}`;

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-2">
        {showRouteSelect && (
          <select
            value={route}
            onChange={(e) => handleRouteChange(e.target.value as TrackRoute)}
            aria-label="音轨渲染引擎路由"
            className="rounded-lg border bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent-border)] focus:outline-none"
          >
            {isVocalsTrack && (
              <>
                <option value="vocal_seed_vc" disabled={vcRefs.length === 0}>
                  Seed-VC 零样本换声 ({vcRefs.length} 参考声线)
                </option>
                <option value="vocal_rvc" disabled={rvcModels.length === 0}>
                  RVC v2 模型换声 ({rvcModels.length > 0 ? `${rvcModels.length} 模型` : "未放入 .pth"})
                </option>
              </>
            )}
            <option value="synth_engine" disabled={!availableBackend}>
              {isVocalsTrack ? "器乐主奏 · SFZ/VST3" : "录音室采样 / 合成器 (SFZ·VST3)"}
            </option>
            <option value="fluidsynth">
              {isVocalsTrack ? "器乐主奏 · 128 GM" : "FluidSynth 128 GM 音色库"}
            </option>
            <option value="manual_original">
              显式手动保留原分轨 / 自录干声
            </option>
          </select>
        )}

        {/* Seed-VC Zero-Shot Reference Picker */}
        {isSeedVc && (
          <div className="flex min-w-[220px] flex-1 items-center gap-1.5">
            <Mic2 className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
            <select
              value={activeVcRef}
              onChange={(e) =>
                onChange({
                  route: "vocal_seed_vc",
                  keep_original_stem: false,
                  vocal_model_or_ref: e.target.value || null,
                })
              }
              aria-label="Seed-VC 参考声线"
              className="w-full rounded-lg border bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent-border)] focus:outline-none"
            >
              {vcRefs.map((ref) => (
                <option key={ref.id} value={ref.id}>
                  {ref.label}
                </option>
              ))}
              {vcRefs.length === 0 && <option value="">请先上传 5~15s 参考干声</option>}
            </select>
          </div>
        )}

        {/* RVC v2 Model Picker */}
        {isRvc && (
          <div className="flex min-w-[220px] flex-1 items-center gap-1.5">
            <Mic2 className="h-3.5 w-3.5 shrink-0 text-violet-500" />
            <select
              value={activeRvcModel}
              onChange={(e) =>
                onChange({
                  route: "vocal_rvc",
                  keep_original_stem: false,
                  vocal_model_or_ref: e.target.value || null,
                })
              }
              aria-label="RVC v2 声线模型"
              className="w-full rounded-lg border bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent-border)] focus:outline-none"
            >
              {rvcModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
              {rvcModels.length === 0 && (
                <option value="">assets/rvc_models/ 下暂无 .pth 模型</option>
              )}
            </select>
          </div>
        )}

        {/* FluidSynth GM 128 / Drum Kit + SoundFont */}
        {!isSynth && !isSeedVc && !isRvc && !isManualOrig && (
          <>
            {isDrum ? (
              <select
                value={gmProgram}
                onChange={(e) => handleSelectGm(Number(e.target.value))}
                aria-label="GM 鼓组音色"
                className="min-w-[170px] flex-1 rounded-lg border bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent-border)] focus:outline-none"
              >
                {(drumKits.length > 0
                  ? drumKits
                  : [{ program: 0, name_en: "Standard Kit", name_zh: "标准鼓组" }]
                ).map((kit) => (
                  <option key={kit.program} value={kit.program}>
                    🥁 {kit.name_zh} ({kit.name_en})
                  </option>
                ))}
              </select>
            ) : (
              <div className="relative min-w-[190px] flex-1" ref={popoverRef}>
                <button
                  type="button"
                  onClick={() => setPickerOpen((v) => !v)}
                  className="flex w-full items-center justify-between gap-2 rounded-lg border bg-[var(--bg-surface)] px-2.5 py-1.5 text-left text-xs text-[var(--text-primary)] transition hover:border-[var(--border-strong)]"
                >
                  <span className="flex min-w-0 items-center gap-1.5 truncate">
                    <Music2 className="h-3.5 w-3.5 shrink-0 text-[var(--accent)]" />
                    <span className="truncate font-medium">{currentTimbreLabel}</span>
                  </span>
                  <ChevronDown
                    className={`h-3.5 w-3.5 shrink-0 text-[var(--text-muted)] transition-transform ${
                      pickerOpen ? "rotate-180" : ""
                    }`}
                  />
                </button>

                {pickerOpen && (
                  <div className="absolute left-0 top-full z-40 mt-1.5 w-[340px] max-w-[90vw] rounded-xl border bg-[var(--bg-surface)] p-2.5 shadow-xl">
                    <div className="relative mb-2">
                      <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
                      <input
                        type="text"
                        value={searchQuery}
                        onChange={(e) => setSearchQuery(e.target.value)}
                        placeholder="搜索中/英文乐器名或编号（如 古筝、Sax、024）…"
                        autoFocus
                        className="w-full rounded-lg border bg-[var(--bg-subtle)] py-1.5 pl-8 pr-7 text-xs text-[var(--text-primary)] placeholder:text-[var(--text-muted)] focus:border-[var(--accent-border)] focus:outline-none"
                      />
                      {searchQuery && (
                        <button
                          type="button"
                          onClick={() => setSearchQuery("")}
                          className="absolute right-2 top-1/2 -translate-y-1/2 text-[var(--text-muted)] hover:text-[var(--text-primary)]"
                        >
                          <X className="h-3 w-3" />
                        </button>
                      )}
                    </div>

                    <div className="mb-2 flex max-h-[68px] flex-wrap gap-1 overflow-y-auto pb-1">
                      <button
                        type="button"
                        onClick={() => setActiveFamily("all")}
                        className={`rounded-md px-2 py-0.5 text-[10px] font-medium transition ${
                          activeFamily === "all"
                            ? "bg-[var(--accent)] text-white"
                            : "bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                        }`}
                      >
                        全部 (128)
                      </button>
                      {families.map((fam) => (
                        <button
                          key={fam.id}
                          type="button"
                          onClick={() => setActiveFamily(fam.id)}
                          className={`rounded-md px-2 py-0.5 text-[10px] font-medium transition ${
                            activeFamily === fam.id
                              ? "bg-[var(--accent)] text-white"
                              : "bg-[var(--bg-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                          }`}
                        >
                          {fam.label}
                        </button>
                      ))}
                    </div>

                    <div className="max-h-[240px] space-y-0.5 overflow-y-auto pr-0.5">
                      {filteredGm.map((inst) => {
                        const selected = inst.program === gmProgram;
                        const rowKey = `gm_${soundfontId}_${inst.program}`;
                        const isRowLoading = loadingKey === rowKey;
                        const isRowPlaying = auditionKey === rowKey;
                        return (
                          <div
                            key={inst.program}
                            className={`flex items-center justify-between gap-1 rounded-lg px-2 py-1 text-xs transition ${
                              selected
                                ? "bg-[var(--accent-soft)] font-semibold text-[var(--accent)]"
                                : "text-[var(--text-primary)] hover:bg-[var(--bg-subtle)]"
                            }`}
                          >
                            <button
                              type="button"
                              onClick={() => handleSelectGm(inst.program)}
                              className="flex min-w-0 flex-1 items-center gap-2 text-left"
                            >
                              <span className="w-7 shrink-0 font-mono text-[10px] text-[var(--text-muted)]">
                                {String(inst.program).padStart(3, "0")}
                              </span>
                              <span className="truncate">{inst.name_zh}</span>
                              <span className="hidden truncate text-[10px] text-[var(--text-muted)] sm:inline">
                                {inst.name_en}
                              </span>
                            </button>
                            <button
                              type="button"
                              onClick={(e) => {
                                e.stopPropagation();
                                void playSample(rowKey, {
                                  route: "fluidsynth",
                                  gm_program: inst.program,
                                  is_drum: false,
                                  soundfont_id:
                                    soundfontId || soundfonts[0]?.id || "musescore_general",
                                  f0_up_key: 0,
                                });
                              }}
                              title="试听约 2.5 秒真实样音"
                              className={`shrink-0 rounded-md p-1 transition ${
                                isRowPlaying
                                  ? "bg-emerald-500 text-white"
                                  : "text-[var(--text-muted)] hover:bg-[var(--bg-hover)] hover:text-[var(--text-primary)]"
                              }`}
                            >
                              {isRowLoading ? (
                                <Loader2 className="h-3 w-3 animate-spin" />
                              ) : isRowPlaying ? (
                                <Square className="h-3 w-3" />
                              ) : (
                                <Volume2 className="h-3 w-3" />
                              )}
                            </button>
                          </div>
                        );
                      })}
                      {filteredGm.length === 0 && (
                        <div className="py-6 text-center text-[11px] text-[var(--text-muted)]">
                          没有匹配的 GM 乐器音色
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            )}

            {soundfonts.length > 0 && (
              <select
                value={soundfontId || soundfonts[0]?.id || "musescore_general"}
                onChange={(e) => handleSelectSoundFont(e.target.value)}
                aria-label="SoundFont 音色库"
                className="max-w-[190px] rounded-lg border bg-[var(--bg-surface)] px-2 py-1.5 text-[11px] text-[var(--text-secondary)] focus:border-[var(--accent-border)] focus:outline-none"
              >
                {soundfonts.map((sf) => (
                  <option key={sf.id} value={sf.id}>
                    SF2: {sf.label} ({sf.size_mb}MB)
                  </option>
                ))}
              </select>
            )}
          </>
        )}

        {/* Studio SFZ / Surge XT / Dexed */}
        {isSynth && (
          <>
            <select
              value={selectedBackendObj?.id ?? "sfizz"}
              onChange={(e) => handleSelectSynthBackend(e.target.value as SynthBackend)}
              aria-label="开源合成器后端"
              className="rounded-lg border bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent-border)] focus:outline-none"
            >
              {synthBackends.map((b) => (
                <option key={b.id} value={b.id} disabled={!b.available}>
                  {b.label}
                  {b.available ? "" : "（未安装）"}
                </option>
              ))}
            </select>

            <select
              value={synthPreset ?? selectedBackendObj?.presets?.[0]?.id ?? ""}
              onChange={(e) => handleSelectSynthPreset(e.target.value)}
              disabled={
                !selectedBackendObj?.available ||
                (selectedBackendObj?.presets?.length ?? 0) === 0
              }
              aria-label="合成器预设"
              className="min-w-[200px] flex-1 rounded-lg border bg-[var(--bg-surface)] px-2.5 py-1.5 text-xs text-[var(--text-primary)] focus:border-[var(--accent-border)] focus:outline-none disabled:opacity-50"
            >
              {presetsByCategory.length > 0 ? (
                presetsByCategory.map(([cat, list]) => (
                  <optgroup key={cat} label={cat}>
                    {(list ?? []).map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))}
                  </optgroup>
                ))
              ) : (
                <option value="">
                  {selectedBackendObj?.available ? "默认音色" : "后端未安装"}
                </option>
              )}
            </select>
          </>
        )}

        {isManualOrig && (
          <span className="rounded-lg border border-dashed border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-800 dark:text-amber-300">
            已显式开启保留原分轨干声（自动同步全局移调与变速）
          </span>
        )}

        {!isManualOrig && (
          <button
            type="button"
            onClick={() => void playSample(mainAuditionKey, currentSampleReq)}
            disabled={loadingKey === mainAuditionKey}
            title={
              isSeedVc
                ? "试听当前选中的 Seed-VC 参考声线干声"
                : isRvc
                  ? "试听 RVC v2 转换样音"
                  : "试听约 2.5 秒真实引擎渲染的乐器样音"
            }
            className={`inline-flex shrink-0 items-center gap-1 rounded-lg border px-2.5 py-1.5 text-[11px] font-medium transition ${
              auditionKey === mainAuditionKey
                ? "border-emerald-500/40 bg-emerald-500 text-white"
                : "bg-[var(--bg-surface)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text-primary)]"
            }`}
          >
            {loadingKey === mainAuditionKey ? (
              <Loader2 className="h-3 w-3 animate-spin" />
            ) : auditionKey === mainAuditionKey ? (
              <Square className="h-3 w-3" />
            ) : (
              <Disc3 className="h-3 w-3" />
            )}
            <span>{auditionKey === mainAuditionKey ? "停止" : isSeedVc ? "听参考声" : "听样音"}</span>
          </button>
        )}
      </div>

      {auditionError && (
        <div className="text-[11px] text-rose-600 dark:text-rose-400">{auditionError}</div>
      )}
    </div>
  );
}
