import { useState } from "react";
import "./App.css";
import { api, isMock } from "./api";
import { ChatPanel } from "./components/ChatPanel";
import { Composer } from "./components/Composer";
import { Hero, type Example } from "./components/Hero";
import { SourcesPanel } from "./components/SourcesPanel";
import { TopBar } from "./components/TopBar";
import { useAsk } from "./hooks/useAsk";
import { useBackend } from "./hooks/useBackend";
import { DEFAULTS } from "./lib/defaults";
import type { PipelineConfig } from "./types";

const EXAMPLES: Example[] = [
  { label: "What does 5GMM cause #9 mean?", question: "What does cause #9 mean in 5GMM?" },
  {
    label: "Registration across both specs",
    question: "Describe the registration procedure and the NAS messages exchanged between the UE and the AMF.",
  },
  { label: "Role of the AMF", question: "What are the main responsibilities of the AMF in the 5G core network?" },
  { label: "Out of corpus: RRC", question: "Which RRC message carries the NR measurement configuration?" },
];

/** Container: owns the API-backed state and wires the presentational components. */
export default function App() {
  const { health, configInfo, offline } = useBackend(api);
  const { messages, ask, retry, reset, loading, focus, select } = useAsk(api);
  const [draftConfig, setConfig] = useState<PipelineConfig | null>(null);
  const config = draftConfig ?? configInfo?.defaults ?? DEFAULTS;

  const composer = (
    <Composer
      config={config}
      configInfo={configInfo}
      disabled={loading}
      autoFocus
      onConfigChange={setConfig}
      onSubmit={(question) => ask(question, config)}
    />
  );

  if (messages.length === 0) {
    return (
      <div className="app app--hero">
        <TopBar health={null} offline={false} mock={isMock} onNewChat={null} />
        <Hero health={health} offline={offline} examples={EXAMPLES} onPick={(q) => ask(q, config)}>
          {composer}
        </Hero>
      </div>
    );
  }

  const selected = messages.find((m) => m.id === focus?.messageId) ?? null;
  return (
    <div className="app">
      <TopBar health={health} offline={offline} mock={isMock} onNewChat={loading ? null : reset} />
      <main className="workspace">
        <section className="chat">
          <ChatPanel messages={messages} selectedId={focus?.messageId ?? null} onSelect={select} onRetry={retry} />
          <div className="chat__composer">{composer}</div>
        </section>
        <SourcesPanel result={selected?.result ?? null} focus={focus} />
      </main>
    </div>
  );
}
