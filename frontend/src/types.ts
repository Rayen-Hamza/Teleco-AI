// Mirrors backend/src/spec_rag/schemas.py and api/dto.py (snake_case kept on purpose).

export type Spec = "23.501" | "24.501";
export type SearchMode = "hybrid" | "dense" | "bm25";
export type RouterName = "keyword" | "llm" | "none";
export type PromptName = "strict" | "paper";
export type Stage = "dense" | "bm25" | "fused" | "rerank" | "parent";

export interface PipelineConfig {
  search: SearchMode;
  rerank: boolean;
  router: RouterName;
  decompose: boolean;
  expand_parents: boolean;
  prompt: PromptName;
  k: number;
  candidates: number;
  max_per_section: number | null;
}

export type ConfigField = keyof PipelineConfig;
export type ConfigValue = PipelineConfig[ConfigField];

export interface Chunk {
  chunk_id: string; // "24.501:5.5.1.2.4:0"
  section_id: string; // "24.501:5.5.1.2.4"
  spec: Spec;
  version: string;
  release: string;
  section: string;
  title: string;
  path: string[];
  parent: string | null;
  text: string;
}

export interface Hit {
  chunk: Chunk;
  score: number;
  rank: number; // 1-based, final order: never re-sort
  stage: Stage;
}

export interface AnswerResult {
  question: string;
  answer: string;
  refused: boolean;
  citations: string[]; // normalised ids, "24.501:A.1"
  invalid_citations: string[];
  route: Spec[] | null;
  sub_queries: string[];
  hits: Hit[];
  config: PipelineConfig;
}

export interface FieldOptions {
  kind: "choice" | "bool" | "int";
  choices: string[] | null;
  min: number | null;
  max: number | null;
  nullable: boolean;
}

export interface ConfigInfo {
  defaults: PipelineConfig;
  options: Record<string, FieldOptions>;
}

export interface SpecSummary {
  spec: Spec;
  version: string;
  release: string;
  title: string;
}

export interface HealthInfo {
  status: "ok" | "not_ready";
  chunks: number;
  specs: SpecSummary[];
  detail: string | null;
}
