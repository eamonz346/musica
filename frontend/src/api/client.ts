import type { components } from "./schema";

export type JobConfig = components["schemas"]["JobConfig"];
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
export type TrackRemakePlan = components["schemas"]["TrackRemakePlan"];
export type TrackRemakeEntry = components["schemas"]["TrackRemakeEntry"];
export type TrackRoute = components["schemas"]["TrackRoute"];
export type RemakeOverrideRequest = components["schemas"]["RemakeOverrideRequest"];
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
    return parseJson(
      await fetch(`${API_BASE}/system/ai-providers/${encodeURIComponent(provider)}/smoke-test`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
    );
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

  async triggerRemake(
    jobId: string,
    override: RemakeOverrideRequest,
  ): Promise<JobManifest> {
    return parseJson(
      await fetch(`${API_BASE}/jobs/${encodeURIComponent(jobId)}/remake`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(override),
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
  for (const type of ["status", "progress", "stage_done", "review_ready", "warning", "error", "completed"]) {
    es.addEventListener(type, handle as EventListener);
  }
  return () => es.close();
}
