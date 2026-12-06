import type { PipelineConfig } from "../types";

/** PipelineConfig defaults (schemas.py), used until `/api/config` answers. */
export const DEFAULTS: PipelineConfig = {
  search: "hybrid",
  rerank: true,
  router: "llm",
  decompose: false,
  expand_parents: false,
  prompt: "strict",
  k: 6,
  candidates: 30,
  max_per_section: null,
};
