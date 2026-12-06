import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import type { ConfigInfo, PipelineConfig } from "../types";
import { CHIP_FIELDS } from "./chipSpecs";
import { ArrowUp, Sliders } from "./icons";
import { SettingChips } from "./SettingChips";
import { SettingsPanel } from "./SettingsPanel";

interface Props {
  config: PipelineConfig;
  configInfo: ConfigInfo | null;
  disabled: boolean;
  autoFocus?: boolean;
  onConfigChange: (config: PipelineConfig) => void;
  onSubmit: (question: string) => void;
}

const MIN_LENGTH = 3; // the API rejects shorter questions (422)

/** DeepSeek `prompt-card`: frosted glass, borderless textarea, setting chips, cobalt send. */
export function Composer({ config, configInfo, disabled, autoFocus, onConfigChange, onSubmit }: Props) {
  const [draft, setDraft] = useState("");
  const [advanced, setAdvanced] = useState(false);
  const card = useRef<HTMLFormElement>(null);
  const canSend = !disabled && draft.trim().length >= MIN_LENGTH;

  useEffect(() => {
    if (!advanced) return;
    const close = (event: MouseEvent) => {
      if (!card.current?.contains(event.target as Node)) setAdvanced(false);
    };
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, [advanced]);

  const submit = (event?: FormEvent | KeyboardEvent) => {
    event?.preventDefault();
    if (!canSend) return;
    onSubmit(draft.trim());
    setDraft("");
    setAdvanced(false);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) submit(event);
  };

  return (
    <form className="prompt-card" ref={card} onSubmit={submit}>
      <textarea
        className="prompt-card__input"
        placeholder="Ask about 5G system architecture or NAS procedures…"
        value={draft}
        autoFocus={autoFocus}
        maxLength={1000}
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={onKeyDown}
      />
      <div className="prompt-card__bar">
        <SettingChips config={config} options={configInfo?.options ?? null} onChange={onConfigChange} />
        <button
          type="button"
          className={advanced ? "toggle toggle--icon toggle--open" : "toggle toggle--icon"}
          title="Advanced settings"
          aria-expanded={advanced}
          disabled={!configInfo}
          onClick={() => setAdvanced((open) => !open)}
        >
          <Sliders />
        </button>
        <button type="submit" className="send" aria-label="Send" disabled={!canSend}>
          {disabled ? <span className="send__spinner" /> : <ArrowUp />}
        </button>
      </div>
      {advanced && configInfo && (
        <SettingsPanel
          config={config}
          defaults={configInfo.defaults}
          options={configInfo.options}
          hidden={CHIP_FIELDS.map((chip) => chip.field)}
          onChange={onConfigChange}
        />
      )}
    </form>
  );
}
