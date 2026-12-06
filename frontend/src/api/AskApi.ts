import type { AnswerResult, ConfigInfo, HealthInfo, PipelineConfig } from "../types";

/** The port the UI depends on; `api/index.ts` picks the implementation. */
export interface AskApi {
  health(): Promise<HealthInfo>;
  config(): Promise<ConfigInfo>;
  ask(question: string, config: Partial<PipelineConfig>): Promise<AnswerResult>;
}

/** A non-2xx response; `detail` is the backend's `{"detail": ...}` message when there is one. */
export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(`${status}: ${detail}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}
