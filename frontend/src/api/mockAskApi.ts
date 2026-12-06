import type { AnswerResult, Chunk, ConfigInfo, HealthInfo, Hit, PipelineConfig } from "../types";
import type { AskApi } from "./AskApi";
import { DEFAULTS } from "../lib/defaults";
import { CAUSE9_CHUNKS, CONFIG_INFO, HEALTH, REFUSAL, RRC_CHUNKS } from "./fixtures";

const DELAY_MS = 400;
const OUT_OF_CORPUS = /\b(rrc|capital|weather|lte)\b/i;

const wait = <T,>(value: T) => new Promise<T>((resolve) => setTimeout(() => resolve(value), DELAY_MS));

/** Fixture-backed AskApi: one cited answer, one refusal; reacts to rerank/router like the real one. */
export class MockAskApi implements AskApi {
  health(): Promise<HealthInfo> {
    return wait(HEALTH);
  }

  config(): Promise<ConfigInfo> {
    return wait(CONFIG_INFO);
  }

  ask(question: string, partial: Partial<PipelineConfig>): Promise<AnswerResult> {
    const config = { ...DEFAULTS, ...partial };
    const refused = OUT_OF_CORPUS.test(question);
    const hits = toHits(refused ? RRC_CHUNKS : CAUSE9_CHUNKS, config);
    const answer = refused
      ? REFUSAL
      : "Cause #9 means that the UE identity cannot be derived by the network: the AMF could not " +
        "map the 5G-GUTI or 5G-S-TMSI sent by the UE to a known UE context [TS 24.501 §A.1]. It is " +
        "typically returned in a REGISTRATION REJECT or SERVICE REJECT, after which the UE deletes its " +
        "5G-GUTI and performs a new initial registration [TS 24.501 §5.5.1.2.5]. It can also follow a " +
        "failed integrity check [TS 24.501 §4.4.4.3] [TS 24.501 §9.11.3.2].";
    const citations = refused ? [] : ["24.501:A.1", "24.501:5.5.1.2.5", "24.501:4.4.4.3", "24.501:9.11.3.2"];
    const provided = new Set(hits.map((hit) => hit.chunk.section_id));
    return wait({
      question,
      answer,
      refused,
      citations,
      invalid_citations: citations.filter((id) => !provided.has(id)),
      route: config.router === "none" ? null : refused ? ["23.501", "24.501"] : ["24.501"],
      sub_queries: config.decompose && !refused ? [question, "5GMM cause values UE identification"] : [question],
      hits,
      config,
    });
  }
}

function toHits(chunks: Chunk[], config: PipelineConfig): Hit[] {
  // Without rerank the fused order differs a little, as it does with the real pipeline.
  const ordered = config.rerank ? chunks : [...chunks.slice(1, 3), chunks[0], ...chunks.slice(3)];
  return ordered.slice(0, config.k).map((chunk, index) => ({
    chunk,
    rank: index + 1,
    stage: config.rerank ? "rerank" : "fused",
    score: config.rerank ? 0.96 / (1 + index * 0.6) : 1 / (60 + index + 1) + 1 / (60 + index + 3),
  }));
}
