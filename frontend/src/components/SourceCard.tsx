import { useState } from "react";
import { formatScore } from "../lib/format";
import type { Hit } from "../types";

const LONG_TEXT = 420; // roughly six clamped lines

interface Props {
  hit: Hit;
  cited: boolean;
  highlighted: boolean;
  flash: number; // changes on every chip click, to replay the highlight animation
}

/** One retrieved passage: spec badge, §section and title, version, rank/score/stage, text. */
export function SourceCard({ hit, cited, highlighted, flash }: Props) {
  const [open, setOpen] = useState(false);
  const { chunk } = hit;
  const breadcrumb = chunk.path.slice(0, -1).join(" › ");

  return (
    <article
      key={highlighted ? flash : undefined}
      className={highlighted ? "source source--highlight" : "source"}
      data-section={chunk.section_id}
    >
      <header className="source__head">
        <span className="source__rank">#{hit.rank}</span>
        <span className="badge">TS {chunk.spec}</span>
        <span className="source__version">V{chunk.version} · {chunk.release}</span>
        {cited && <span className="badge badge--cited">cited</span>}
        <span className="source__score" title={`Score after the ${hit.stage} stage`}>
          {formatScore(hit.score)} <em>{hit.stage}</em>
        </span>
      </header>
      <h3 className="source__title">
        <span className="source__section">§{chunk.section}</span> {chunk.title}
      </h3>
      {breadcrumb && <p className="source__path">{breadcrumb}</p>}
      <p className={open ? "source__text" : "source__text source__text--clamped"}>{chunk.text}</p>
      {chunk.text.length > LONG_TEXT && (
        <button type="button" className="source__more" onClick={() => setOpen((value) => !value)}>
          {open ? "Show less" : "Show more"}
        </button>
      )}
    </article>
  );
}
