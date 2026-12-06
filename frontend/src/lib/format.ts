// Pure formatting helpers.
import type { PipelineConfig, Spec } from "../types";

/** "hybrid · rerank · llm router · k=6" (only non-default extras are appended). */
export function configSummary(cfg: PipelineConfig): string {
  const parts = [
    cfg.search,
    cfg.rerank ? "rerank" : "no rerank",
    cfg.router === "none" ? "no routing" : `${cfg.router} router`,
  ];
  if (cfg.decompose) parts.push("decompose");
  if (cfg.expand_parents) parts.push("parents");
  if (cfg.prompt !== "strict") parts.push(`${cfg.prompt} prompt`);
  parts.push(`k=${cfg.k}`);
  if (cfg.max_per_section !== null) parts.push(`≤${cfg.max_per_section}/section`);
  return parts.join(" · ");
}

export function formatScore(score: number): string {
  return score.toFixed(3);
}

export function formatLatency(ms: number): string {
  return ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(1)} s`;
}

export function routeLabel(route: Spec[] | null): string {
  if (route === null) return "unrouted";
  return route.map((spec) => `TS ${spec}`).join(" + ");
}
