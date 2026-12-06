import { useEffect, useRef } from "react";
import type { Focus } from "../hooks/useAsk";
import type { AnswerResult } from "../types";
import { Doc } from "./icons";
import { SourceCard } from "./SourceCard";

interface Props {
  result: AnswerResult | null;
  focus: Focus | null;
}

/** The retrieved passages of the selected answer, in the API's final order (never re-sorted). */
export function SourcesPanel({ result, focus }: Props) {
  const list = useRef<HTMLDivElement>(null);
  const sectionId = focus?.sectionId ?? null;

  useEffect(() => {
    const root = list.current;
    if (!root) return;
    if (sectionId === null) {
      root.scrollTo({ top: 0, behavior: "smooth" });
      return;
    }
    const card = root.querySelector(`[data-section="${CSS.escape(sectionId)}"]`);
    card?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, [sectionId, focus?.nonce]);

  if (!result) {
    return (
      <aside className="sources sources--empty">
        <Doc />
        <p>Retrieved passages appear here, with their section, version and score.</p>
      </aside>
    );
  }

  const cited = new Set(result.citations);
  const specs = new Set(result.hits.map((hit) => hit.chunk.spec));
  return (
    <aside className="sources">
      <header className="sources__head">
        <h2>Sources</h2>
        <span>
          {result.hits.length} passages · {[...specs].map((spec) => `TS ${spec}`).join(" + ") || "none"}
        </span>
      </header>
      <div className="sources__list" ref={list}>
        {result.hits.length === 0 && <p className="sources__none">No passage was retrieved.</p>}
        {result.hits.map((hit) => (
          <SourceCard
            key={hit.chunk.chunk_id}
            hit={hit}
            cited={cited.has(hit.chunk.section_id)}
            highlighted={sectionId !== null && hit.chunk.section_id === sectionId}
            flash={focus?.nonce ?? 0}
          />
        ))}
      </div>
    </aside>
  );
}
