import { Fragment } from "react";
import type { Message } from "../hooks/useAsk";
import { splitByCitations } from "../lib/citations";
import { configSummary, formatLatency, routeLabel } from "../lib/format";
import type { AnswerResult } from "../types";
import { CitationChip } from "./CitationChip";
import { Info, Retry, Sparkle } from "./icons";

interface Props {
  message: Message;
  selected: boolean;
  onSelect: (sectionId: string | null) => void;
  onRetry: () => void;
}

/** One question and its answer (pending, error, refusal or cited answer with a meta line). */
export function MessageBubble({ message, selected, onSelect, onRetry }: Props) {
  const { result, status } = message;
  return (
    <article className={selected ? "turn turn--selected" : "turn"}>
      <p className="turn__question">{message.question}</p>
      <div className="turn__answer">
        <span className="turn__avatar"><Sparkle /></span>
        <div className="turn__body">
          {status === "pending" && <Pending />}
          {status === "error" && (
            <div className="answer-error">
              <span>{message.error}</span>
              <button type="button" className="ghost" onClick={onRetry}><Retry /> Retry</button>
            </div>
          )}
          {status === "done" && result && (
            <>
              {result.refused ? <Refusal text={result.answer} /> : <AnswerText result={result} onSelect={onSelect} />}
              <Meta result={result} ms={message.ms} onShowSources={() => onSelect(null)} />
            </>
          )}
        </div>
      </div>
    </article>
  );
}

function Pending() {
  return (
    <p className="pending">
      <span className="pending__dots"><i /><i /><i /></span>
      Searching TS 23.501 and TS 24.501…
    </p>
  );
}

function Refusal({ text }: { text: string }) {
  return (
    <div className="refusal">
      <Info />
      <div>
        <p className="refusal__text">{text}</p>
        <p className="refusal__hint">The answer is not in the indexed specifications, so nothing is invented.</p>
      </div>
    </div>
  );
}

function AnswerText({ result, onSelect }: { result: AnswerResult; onSelect: (id: string) => void }) {
  const invalid = new Set(result.invalid_citations);
  const paragraphs = result.answer.trim().split(/\n\s*\n/);
  return (
    <div className="answer">
      {paragraphs.map((paragraph, p) => (
        <p key={p}>
          {splitByCitations(paragraph).map((token, index) =>
            typeof token === "string" ? (
              <Fragment key={index}>{token}</Fragment>
            ) : (
              <CitationChip key={index} label={token.label} invalid={invalid.has(token.sectionId)}
                onSelect={() => onSelect(token.sectionId)} />
            ),
          )}
        </p>
      ))}
    </div>
  );
}

function Meta({ result, ms, onShowSources }: { result: AnswerResult; ms?: number; onShowSources: () => void }) {
  const subQueries = result.sub_queries.length > 1 ? result.sub_queries : [];
  return (
    <div className="meta">
      <span className="meta__route">{routeLabel(result.route)}</span>
      <span>{configSummary(result.config)}</span>
      {ms !== undefined && <span>{formatLatency(ms)}</span>}
      <button type="button" className="meta__sources" onClick={onShowSources}>
        {result.hits.length} sources
      </button>
      {subQueries.length > 0 && (
        <ol className="meta__subqueries">
          {subQueries.map((query) => <li key={query}>{query}</li>)}
        </ol>
      )}
    </div>
  );
}
