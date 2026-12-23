import type { components } from "./schema";

export type JobConfig = components["schemas"]["JobConfig"];
export type RemakeConfig = components["schemas"]["RemakeConfig"];
export type JobManifest = components["schemas"]["JobManifest"];
export type JobSummary = components["schemas"]["JobSummary"];
export type JobStatus = components["schemas"]["JobStatus"];
export interface JobEvent {
  job_id: string;
  event_type: string;
  status: JobStatus;
  stage: number;
  progress: number;
  message: string;
  timestamp: string;
  data: Record<string, unknown>;
}
export type ReviewPolicy = components["schemas"]["ReviewPolicy"];
export type ReviewPackage = components["schemas"]["ReviewPackage"];
export type EngravingProfile = components["schemas"]["EngravingProfile"];
export type ScoreRenderArtifacts = components["schemas"]["ScoreRenderArtifacts"];
export type ReEngraveRequest = components["schemas"]["ReEngraveRequest"];
export type ChordEntry = components["schemas"]["ChordEntry"];
export type LyricsConfig = components["schemas"]["LyricsConfig"];
export type LyricsAlignmentSummary = components["schemas"]["LyricsAlignmentSummary"];
export type NoteIndex = components["schemas"]["NoteIndex"];
export type NoteEntry = components["schemas"]["NoteEntry"];
export type HumanReviewSubmission = components["schemas"]["HumanReviewSubmission"];

export type TimbreMode = components["schemas"]["TimbreMode"];
export type VocalEngine = components["schemas"]["VocalEngine"];
export type HumanizeStyle = components["schemas"]["HumanizeStyle"];
export type ReverbPreset = components["schemas"]["ReverbPreset"];
export type RemakeVersionStatus = components["schemas"]["RemakeVersionStatus"];
export type VocalVCParams = components["schemas"]["VocalVCParams"];
export type TrackArrangementEntry = components["schemas"]["TrackArrangementEntry"];
export type RemakeArrangementPlan = components["schemas"]["RemakeArrangementPlan"];
export type RemakeVersionRecord = components["schemas"]["RemakeVersionRecord"];
export type AIRemakeSuggestRequest = components["schemas"]["AIRemakeSuggestRequest"];
export type CreateRemakeVersionRequest = components["schemas"]["CreateRemakeVersionRequest"];
export type UpdateRemakeVersionRequest = components["schemas"]["UpdateRemakeVersionRequest"];

export type TrackOverride = components["schemas"]["TrackOverride"];
export type TrackRoute = components["schemas"]["TrackRoute"];
export type SynthBackend = components["schemas"]["SynthBackend"];
export type TrackTimbreUpdateRequest = components["schemas"]["TrackTimbreUpdateRequest"];
export type MidiPreviewRequest = components["schemas"]["MidiPreviewRequest"];
export type TimbreCatalog = components["schemas"]["TimbreCatalog"];
export type GMInstrumentInfo = components["schemas"]["GMInstrumentInfo"];
export type GMDrumKitInfo = components["schemas"]["GMDrumKitInfo"];
export type SoundFontInfo = components["schemas"]["SoundFontInfo"];
export type SynthBackendInfo = components["schemas"]["SynthBackendInfo"];
export type SynthPresetInfo = components["schemas"]["SynthPresetInfo"];
export type RVCModelInfo = components["schemas"]["RVCModelInfo"];
export type VCReferenceInfo = components["schemas"]["VCReferenceInfo"];
export type SampleAuditionRequest = components["schemas"]["SampleAuditionRequest"];
export type AuditionResponse = components["schemas"]["AuditionResponse"];
export type SystemCapabilities = components["schemas"]["SystemCapabilities"];
export type AIProviderPublicConfig = components["schemas"]["AIProviderPublicConfig"];
export type AIProviderUpdateRequest = components["schemas"]["AIProviderUpdateRequest"];
export type AIProviderSmokeTestRequest = components["schemas"]["AIProviderSmokeTestRequest"];
export type SmokeTestResult = components["schemas"]["SmokeTestResult"];
export type AIProviderId = "gemini" | "gpt63a";
export type AIProtocol = "auto" | "gemini_native" | "openai_compatible";
export type ExportFormat = components["schemas"]["ExportFormat"];
export type SeparationModel = components["schemas"]["SeparationModel"];
export type MultiTrackEngine = components["schemas"]["MultiTrackEngine"];
export type RemakeOutputFormat = components["schemas"]["RemakeOutputFormat"];

export type PatchOperation = NonNullable<HumanReviewSubmission["operations"]>[number];

const API_BASE = "/api/v1";

async function parseJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) msg = body.detail;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export function artifactUrl(jobId: string, relpath: string): string {
  return `${API_BASE}/jobs/${encodeURIComponent(jobId)}/artifacts/${relpath
    .split("/")
    .map(encodeURIComponent)
    .join("/")}`;
}

export const api = {
  async getCapabilities(): Promise<SystemCapabilities> {
    return parseJson(await fetch(`${API_BASE}/system/capabilities`));
  },

  async getTimbreCatalog(): Promise<TimbreCatalog> {
    return parseJson(await fetch(`${API_BASE}/system/timbres`));
  },

  async auditionTimbreSample(payload: SampleAuditionRequest): Promise<AuditionResponse> {
    return parseJson(
      await fetch(`${API_BASE}/system/timbres/audition-sample`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
    );
  },

  async uploadVCReference(file: File, label?: string): Promise<VCReferenceInfo> {
    const form = new FormData();
    form.append("file", file);
    if (label && label.trim()) {
      form.append("label", label.trim());
    }
    return parseJson(
      await fetch(`${API_BASE}/system/timbres/vc-references`, {
        method: "POST",
        body: form,
      }),
    );
  },

  async getAIProviders(): Promise<Record<AIProviderId, AIProviderPublicConfig>> {
    return parseJson(await fetch(`${API_BASE}/system/ai-providers`));
  },

  async updateAIProvider(
    provider: AIProviderId,
    payload: AIProviderUpdateRequest,
  ): Promise<AIProviderPublicConfig> {
    return parseJson(
      await fetch(`${API_BASE}/system/ai-providers/${encodeURIComponent(provider)}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
    );
  },

  async clearAIProvider(provider: AIProviderId): Promise<AIProviderPublicConfig> {
    return parseJson(
      await fetch(`${API_BASE}/system/ai-providers/${encodeURIComponent(provider)}`, {
        method: "DELETE",
      }),
    );
  },

  async smokeTestAIProvider(
    provider: AIProviderId,
    payload: AIProviderSmokeTestRequest,
  ): Promise<SmokeTestResult> {
    try {
      return await parseJson(
        await fetch(`${API_BASE}/system/ai-providers/${encodeURIComponent(provider)}/smoke-test`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
          signal: AbortSignal.timeout(25_000),
        }),
      );
    } catch (err) {
      if (err instanceof DOMException && (err.name === "TimeoutError" || err.name === "AbortError")) {
        throw new Error("冒烟测试请求超时（25s），请检查 Base URL 网络连通性或稍后重试");
      }
      throw err;
    }
  },

  async listJobs(): Promise<JobSummary[]> {
    return parseJson(await fetch(`${API_BASE}/jobs`));
  },

  async getJob(jobId: string): Promise<JobManifest> {
    return parseJson(await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}`));
  },

  async createJob(file: File, config: Partial<JobConfig>): Promise<JobManifest> {
    const form = new FormData();
    form.append("file", file);
    form.append("config_json", JSON.stringify(config));
    return parseJson(await fetch(`${API_BASE}/jobs`, { method: "POST", body: form }));
  },

  async cancelJob(jobId: string): Promise<JobManifest> {
    return parseJson(
      await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }),
    );
  },

  async retryJob(jobId: string, fromStage?: number): Promise<JobManifest> {
    const qs = fromStage ? `?from_stage=${fromStage}` : "";
    return parseJson(
      await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/retry${qs}`, { method: "POST" }),
    );
  },

  async getReviewPackage(jobId: string): Promise<ReviewPackage> {
    return parseJson(await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/review`));
  },

  async submitHumanReview(
    jobId: string,
    payload: HumanReviewSubmission,
  ): Promise<JobManifest> {
    return parseJson(
      await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/review/submit`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
    );
  },

  async reEngraveScore(jobId: string, payload: ReEngraveRequest): Promise<ReviewPackage> {
    return parseJson(
      await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/score/re-engrave`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
    );
  },

  async openInMuseScore(
    jobId: string,
  ): Promise<{ mscz_relpath: string; mscz_abspath: string; launched: string; message: string }> {
    return parseJson(
      await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/score/open-musescore`, {
        method: "POST",
      }),
    );
  },

  async importExternalScore(jobId: string, file: File): Promise<ReviewPackage> {
    const form = new FormData();
    form.append("file", file);
    return parseJson(
      await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/score/import-score`, {
        method: "POST",
        body: form,
      }),
    );
  },

  async aiSuggestRemakePlan(
    jobId: string,
    payload: AIRemakeSuggestRequest,
  ): Promise<RemakeArrangementPlan> {
    return parseJson(
      await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/remake/ai-suggest`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
    );
  },

  async listRemakeVersions(jobId: string): Promise<RemakeVersionRecord[]> {
    return parseJson(await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/remake/versions`));
  },

  async createRemakeVersion(
    jobId: string,
    payload: CreateRemakeVersionRequest,
  ): Promise<RemakeVersionRecord> {
    return parseJson(
      await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/remake/versions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
    );
  },

  async updateRemakeVersion(
    jobId: string,
    versionId: string,
    payload: UpdateRemakeVersionRequest,
  ): Promise<RemakeVersionRecord> {
    return parseJson(
      await fetch(
        `${API_BASE}/jobs/${encodeURIComponent(jobId)}/remake/versions/${encodeURIComponent(versionId)}`,
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        },
      ),
    );
  },

  async deleteRemakeVersion(jobId: string, versionId: string): Promise<{ deleted: string }> {
    return parseJson(
      await fetch(
        `${API_BASE}/jobs/${encodeURIComponent(jobId)}/remake/versions/${encodeURIComponent(versionId)}`,
        { method: "DELETE" },
      ),
    );
  },

  async updateTrackTimbres(
    jobId: string,
    payload: TrackTimbreUpdateRequest,
  ): Promise<JobManifest> {
    return parseJson(
      await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/timbres`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
    );
  },

  async previewJobMidi(
    jobId: string,
    payload: MidiPreviewRequest,
  ): Promise<AuditionResponse> {
    return parseJson(
      await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/preview-midi`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
    );
  },

  async importCustomVocalWav(jobId: string, file: File): Promise<JobManifest> {
    const form = new FormData();
    form.append("file", file);
    return parseJson(
      await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/vocals/import-wav`, {
        method: "POST",
        body: form,
      }),
    );
  },
};

export function subscribeJobEvents(
  jobId: string,
  onEvent: (event: JobEvent) => void,
): () => void {
  const es = new EventSource(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/events`);
  const handle = (ev: MessageEvent<string>) => {
    try {
      onEvent(JSON.parse(ev.data) as JobEvent);
    } catch {
      // ignore malformed event
    }
  };
  for (const type of [
    "status",
    "progress",
    "stage_done",
    "review_ready",
    "remake_version",
    "warning",
    "error",
    "completed",
  ]) {
    es.addEventListener(type, handle as EventListener);
  }
  return () => es.close();
}
