import type { JobStatus, ReviewPolicy } from "../api/client";

export interface StatusMeta {
  label: string;
  dotClass: string;
  badgeClass: string;
  isActive: boolean;
}

export function getStatusMeta(status: JobStatus): StatusMeta {
  switch (status) {
    case "COMPLETED":
      return {
        label: "已完成",
        dotClass: "bg-emerald-500",
        badgeClass:
          "bg-emerald-500/12 text-emerald-700 dark:text-emerald-300 ring-1 ring-emerald-500/25",
        isActive: false,
      };
    case "REVIEW_HUMAN_PENDING":
      return {
        label: "待人工终审",
        dotClass: "bg-amber-500 animate-pulse",
        badgeClass:
          "bg-amber-500/12 text-amber-700 dark:text-amber-300 ring-1 ring-amber-500/30",
        isActive: false,
      };
    case "FAILED":
      return {
        label: "执行失败",
        dotClass: "bg-rose-500",
        badgeClass:
          "bg-rose-500/12 text-rose-700 dark:text-rose-300 ring-1 ring-rose-500/25",
        isActive: false,
      };
    case "CANCELLED":
      return {
        label: "已取消",
        dotClass: "bg-zinc-400 dark:bg-zinc-500",
        badgeClass:
          "bg-zinc-500/12 text-zinc-600 dark:text-zinc-400 ring-1 ring-zinc-500/25",
        isActive: false,
      };
    case "QUEUED":
      return {
        label: "排队中",
        dotClass: "bg-zinc-400 animate-pulse",
        badgeClass:
          "bg-zinc-500/12 text-zinc-700 dark:text-zinc-300 ring-1 ring-zinc-500/25",
        isActive: true,
      };
    case "REMAKING":
      return {
        label: "重制混音中",
        dotClass: "bg-sky-500 animate-pulse",
        badgeClass:
          "bg-sky-500/12 text-sky-700 dark:text-sky-300 ring-1 ring-sky-500/25",
        isActive: true,
      };
    default:
      return {
        label: getRunningStageLabel(status),
        dotClass: "bg-zinc-900 dark:bg-white animate-pulse",
        badgeClass:
          "bg-zinc-900/8 text-zinc-800 dark:bg-white/10 dark:text-zinc-100 ring-1 ring-zinc-900/15 dark:ring-white/20",
        isActive: true,
      };
  }
}

function getRunningStageLabel(status: JobStatus): string {
  const map: Partial<Record<JobStatus, string>> = {
    PREPROCESSING: "预处理中",
    SEPARATING: "音源分轨中",
    TRANSCRIBING: "AI 扒谱中",
    POST_PROCESSING: "乐理量化中",
    REVIEW_AI: "AI 校验中",
    PATCHING: "应用修补中",
    EXPORT_AND_REMAKE: "导出与重制中",
  };
  return map[status] ?? status;
}

export const POLICY_SHORT_LABELS: Record<ReviewPolicy, string> = {
  human_only: "仅人工",
  ai_gemini_only: "Gemini 直出",
  ai_gpt63a_only: "GPT 直出",
  gemini_then_human: "Gemini + 人工",
  gpt63a_then_human: "GPT + 人工",
};
