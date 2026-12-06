import type { ConfigField, ConfigValue, FieldOptions, PipelineConfig } from "../types";

const LABELS: Partial<Record<ConfigField, string>> = {
  expand_parents: "Expand parents",
  prompt: "Prompt",
  k: "Passages (k)",
  candidates: "Candidates",
  max_per_section: "Max per section",
};

interface Props {
  config: PipelineConfig;
  defaults: PipelineConfig | null;
  options: Record<string, FieldOptions>;
  hidden: ConfigField[]; // fields already shown as composer chips
  onChange: (config: PipelineConfig) => void;
}

/** Advanced settings, rendered from `/api/config` options: a new backend field appears here as is. */
export function SettingsPanel({ config, defaults, options, hidden, onChange }: Props) {
  const fields = (Object.keys(options) as ConfigField[]).filter((name) => !hidden.includes(name));
  const set = (name: ConfigField, value: ConfigValue) => onChange({ ...config, [name]: value });

  return (
    <div className="settings" role="dialog" aria-label="Advanced settings">
      {fields.map((name) => (
        <div className="settings__row" key={name}>
          <span className="settings__label">{LABELS[name] ?? name.replaceAll("_", " ")}</span>
          <FieldControl name={name} value={config[name]} options={options[name]} onSet={set} />
        </div>
      ))}
      {defaults && (
        <button type="button" className="ghost settings__reset" onClick={() => onChange(defaults)}>
          Reset to defaults
        </button>
      )}
    </div>
  );
}

interface FieldProps {
  name: ConfigField;
  value: ConfigValue;
  options: FieldOptions;
  onSet: (name: ConfigField, value: ConfigValue) => void;
}

function FieldControl({ name, value, options, onSet }: FieldProps) {
  if (options.kind === "bool") {
    return (
      <button type="button" className={value ? "toggle toggle--active" : "toggle"} aria-pressed={Boolean(value)}
        onClick={() => onSet(name, !value)}>
        {value ? "On" : "Off"}
      </button>
    );
  }
  if (options.kind === "choice") {
    return (
      <div className="segmented">
        {(options.choices ?? []).map((choice) => (
          <button key={choice} type="button" aria-pressed={value === choice}
            className={value === choice ? "segmented__item segmented__item--on" : "segmented__item"}
            onClick={() => onSet(name, choice as ConfigValue)}>
            {choice}
          </button>
        ))}
      </div>
    );
  }
  return (
    <input
      className="number"
      type="number"
      min={options.min ?? undefined}
      max={options.max ?? undefined}
      placeholder={options.nullable ? "no cap" : undefined}
      value={value === null ? "" : String(value)}
      onChange={(event) => {
        const raw = event.target.value;
        if (raw === "") {
          if (options.nullable) onSet(name, null);
          return;
        }
        const n = Math.round(Number(raw));
        const lo = options.min ?? -Infinity;
        const hi = options.max ?? Infinity;
        if (Number.isFinite(n)) onSet(name, Math.min(hi, Math.max(lo, n)));
      }}
    />
  );
}
