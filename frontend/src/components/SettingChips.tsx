import type { ConfigValue, FieldOptions, PipelineConfig } from "../types";
import { CHIP_FIELDS } from "./chipSpecs";

/** Next value of a field: toggle a bool, cycle a choice through the API's allowed values. */
function nextValue(value: ConfigValue, options: FieldOptions | undefined): ConfigValue {
  if (typeof value === "boolean") return !value;
  const choices = options?.choices ?? [];
  if (choices.length === 0) return value;
  return choices[(choices.indexOf(String(value)) + 1) % choices.length] as ConfigValue;
}

interface Props {
  config: PipelineConfig;
  options: Record<string, FieldOptions> | null;
  onChange: (config: PipelineConfig) => void;
}

export function SettingChips({ config, options, onChange }: Props) {
  return (
    <>
      {CHIP_FIELDS.map(({ field, icon, hint, label, active }) => {
        const value = config[field];
        const on = active(value);
        return (
          <button
            key={field}
            type="button"
            className={on ? "toggle toggle--active" : "toggle"}
            aria-pressed={on}
            title={hint}
            onClick={() => onChange({ ...config, [field]: nextValue(value, options?.[field]) })}
          >
            {icon}
            {label(value)}
          </button>
        );
      })}
    </>
  );
}
