import type { ReactNode } from "react";
import type { HealthInfo } from "../types";
import { Sparkle } from "./icons";

export interface Example {
  label: string;
  question: string;
}

interface Props {
  health: HealthInfo | null;
  offline: boolean;
  examples: Example[];
  onPick: (question: string) => void;
  children: ReactNode; // the composer
}

/** Empty state: announcement note, thin headline, composer, glass-pill examples. */
export function Hero({ health, offline, examples, onPick, children }: Props) {
  return (
    <section className="hero">
      <p className="hero__note">
        <Sparkle />
        <CorpusNote health={health} offline={offline} />
      </p>
      <h1 className="hero__title">Ask the 5G specs</h1>
      <p className="hero__subtitle">
        Grounded answers from 3GPP Release 18, every claim cited to its section.
      </p>
      <div className="hero__composer">{children}</div>
      <div className="hero__examples">
        {examples.map((example) => (
          <button key={example.label} type="button" className="glass-pill" onClick={() => onPick(example.question)}>
            {example.label}
          </button>
        ))}
      </div>
    </section>
  );
}

export function CorpusNote({ health, offline }: { health: HealthInfo | null; offline: boolean }) {
  if (offline) return <span>API unreachable: start it with spec-rag serve</span>;
  if (!health) return <span>Connecting to the corpus…</span>;
  if (health.status !== "ok") return <span>Index not ready: {health.detail}</span>;
  const specs = health.specs.map((s) => `TS ${s.spec} V${s.version}`).join(" · ");
  return (
    <span>
      {specs} · {health.specs[0]?.release} · {health.chunks.toLocaleString("en")} passages
    </span>
  );
}
