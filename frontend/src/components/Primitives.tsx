import type { ReactNode } from "react";

interface PanelProps {
  title?: string;
  /** One quiet sentence under the title explaining what the panel shows. */
  note?: ReactNode;
  actions?: ReactNode;
  children: ReactNode;
}

/** A flat, hairline-bordered container; the only box style the dashboard uses. */
export function Panel({ title, note, actions, children }: PanelProps) {
  return (
    <section className="panel">
      {(title || actions) && (
        <header className="panel__head">
          <div>
            {title && <h2 className="panel__title">{title}</h2>}
            {note && <p className="panel__note">{note}</p>}
          </div>
          {actions}
        </header>
      )}
      {children}
    </section>
  );
}

interface PageHeadProps {
  eyebrow: string;
  title: string;
  lead?: ReactNode;
}

/** The title block at the top of every view. */
export function PageHead({ eyebrow, title, lead }: PageHeadProps) {
  return (
    <header className="page-head">
      <p className="eyebrow">{eyebrow}</p>
      <h1 className="page-title">{title}</h1>
      {lead && <p className="lead">{lead}</p>}
    </header>
  );
}

interface StatProps {
  label: string;
  value: string;
  hint?: string;
}

/** A single headline figure: a small label, the number in the monospace face, and an optional caveat. */
export function Stat({ label, value, hint }: StatProps) {
  return (
    <div className="stat">
      <dt className="stat__label">{label}</dt>
      <dd className="stat__value num">{value}</dd>
      {hint && <dd className="stat__hint">{hint}</dd>}
    </div>
  );
}

export function StatRow({ children }: { children: ReactNode }) {
  return <dl className="stat-row">{children}</dl>;
}

export type Tone = "neutral" | "blue" | "green" | "red" | "yellow";

/** A small label with a washed-out background. Colour is used only where it carries meaning. */
export function Tag({ tone = "neutral", children }: { tone?: Tone; children: ReactNode }) {
  return <span className={`tag tag--${tone}`}>{children}</span>;
}

/**
 * Wraps a table so that on narrow screens only the table scrolls sideways, never the page.
 * It can take keyboard focus so the scroll can be operated without a mouse.
 */
export function TableWrap({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="table-wrap" role="region" aria-label={label} tabIndex={0}>
      {children}
    </div>
  );
}

interface ThinBarProps {
  /** Fill amount between 0 and 1. */
  value: number;
  tone?: "ink" | "muted" | "blue";
}

/** A 4px bar used inside table cells and score rows. Decorative: the number beside it carries the value. */
export function ThinBar({ value, tone = "ink" }: ThinBarProps) {
  const share = Math.max(0, Math.min(1, value));
  return (
    <span className="thin-bar" aria-hidden="true">
      <span className={`thin-bar__fill thin-bar__fill--${tone}`} style={{ width: `${share * 100}%` }} />
    </span>
  );
}
