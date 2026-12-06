interface Props {
  label: string; // "24.501 §A.1"
  invalid: boolean;
  onSelect: () => void;
}

/** An inline citation: click scrolls to its source card; invalid ones are red and inert. */
export function CitationChip({ label, invalid, onSelect }: Props) {
  if (invalid) {
    return (
      <span className="cite cite--invalid" title="Not in retrieved passages" aria-label={`TS ${label}: not in retrieved passages`}>
        TS {label}
      </span>
    );
  }
  return (
    <button type="button" className="cite" title="Show this source" aria-label={`Show source TS ${label}`} onClick={onSelect}>
      TS {label}
    </button>
  );
}
