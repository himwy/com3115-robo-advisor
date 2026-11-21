import type { ReactNode } from "react";

interface SegmentedOption<T extends string | number> {
  value: T;
  label: ReactNode;
}

interface SegmentedProps<T extends string | number> {
  name: string;
  /** Read aloud by screen readers; shown above the control when `showLegend` is set. */
  legend: string;
  showLegend?: boolean;
  value: T;
  options: SegmentedOption<T>[];
  onChange: (value: T) => void;
}

/**
 * A row of mutually exclusive choices built from native radio buttons, so the
 * arrow keys, tab order and screen-reader behaviour come from the browser.
 */
export function Segmented<T extends string | number>({ name, legend, showLegend = false, value, options, onChange }: SegmentedProps<T>) {
  return (
    <fieldset className="segmented">
      <legend className={showLegend ? "field-label" : "sr-only"}>{legend}</legend>
      <div className="segmented__row">
        {options.map((option) => (
          <label key={String(option.value)} className="segmented__option">
            <input
              type="radio"
              className="sr-only"
              name={name}
              checked={option.value === value}
              onChange={() => onChange(option.value)}
            />
            <span>{option.label}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

interface ChipProps {
  label: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  /** A colour and dash pattern that match the series this chip switches on and off. */
  swatch?: { color: string; dash?: string };
}

/** A toggle for one series in a chart, shown with a sample of its line style. */
export function Chip({ label, checked, onChange, swatch }: ChipProps) {
  return (
    <label className="chip">
      <input type="checkbox" className="sr-only" checked={checked} onChange={(event) => onChange(event.target.checked)} />
      <span className="chip__body">
        {swatch && (
          <svg width="16" height="8" aria-hidden="true">
            <line x1="0" x2="16" y1="4" y2="4" stroke={swatch.color} strokeWidth="2" strokeDasharray={swatch.dash} />
          </svg>
        )}
        {label}
      </span>
    </label>
  );
}
