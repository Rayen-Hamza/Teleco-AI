import type { AnswerResult, ConfigInfo, HealthInfo, PipelineConfig } from "../types";
import { ApiError, type AskApi } from "./AskApi";

/** Talks to the FastAPI service (proxied from `/api` by Vite in dev). */
export class HttpAskApi implements AskApi {
  private readonly base: string;

  constructor(base = "/api") {
    this.base = base;
  }

  health(): Promise<HealthInfo> {
    // 503 still carries a HealthInfo body ("not_ready" + detail), so accept it.
    return this.request<HealthInfo>("/health", undefined, [503]);
  }

  config(): Promise<ConfigInfo> {
    return this.request<ConfigInfo>("/config");
  }

  ask(question: string, config: Partial<PipelineConfig>): Promise<AnswerResult> {
    return this.request<AnswerResult>("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, config }),
    });
  }

  private async request<T>(path: string, init?: RequestInit, okStatuses: number[] = []): Promise<T> {
    let response: Response;
    try {
      response = await fetch(this.base + path, init);
    } catch {
      throw new ApiError(0, "The API is unreachable. Is `spec-rag serve` running?");
    }
    const body: unknown = await response.json().catch(() => null);
    if (!response.ok && !okStatuses.includes(response.status)) {
      throw new ApiError(response.status, describe(body) ?? response.statusText);
    }
    return body as T;
  }
}

function describe(body: unknown): string | null {
  if (body === null || typeof body !== "object" || !("detail" in body)) return null;
  const { detail } = body;
  return typeof detail === "string" ? detail : JSON.stringify(detail);
}
