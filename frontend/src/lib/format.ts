/**
 * Number and date formatting used across the dashboard.
 *
 * Returns and volatilities arrive as fractions, so every percentage helper
 * multiplies by 100. Negative values use a true minus sign so that columns of
 * figures line up in the monospace face.
 */

const MINUS = "−";

const groupedInteger = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });

/** Swaps the hyphen for a true minus, and drops the sign when the number rounds to zero ("-0.0" is shown as "0.0"). */
function withMinus(text: string): string {
  if (!text.startsWith("-")) return text;
  return Number(text) === 0 ? text.slice(1) : MINUS + text.slice(1);
}

/** 0.0614 -> "6.1%". Pass `signed` to prefix gains with "+". */
export function pct(value: number, digits = 1, signed = false): string {
  const text = withMinus((value * 100).toFixed(digits));
  return signed && value > 0 ? `+${text}%` : `${text}%`;
}

/** A plain decimal such as a Sharpe ratio: 0.4231 -> "0.42". */
export function dec(value: number, digits = 2): string {
  return withMinus(value.toFixed(digits));
}

/** 100000 -> "HK$100,000". */
export function hkd(value: number): string {
  return `HK$${groupedInteger.format(Math.round(value))}`;
}

function trimZeros(text: string): string {
  return text.includes(".") ? text.replace(/0+$/, "").replace(/\.$/, "") : text;
}

/** 1250000 -> "HK$1.25m"; used for chart axes and captions where space is tight. */
export function hkdCompact(value: number): string {
  const abs = Math.abs(value);
  if (abs >= 1_000_000) return `HK$${trimZeros((value / 1_000_000).toFixed(2))}m`;
  if (abs >= 1_000) return `HK$${trimZeros((value / 1_000).toFixed(abs >= 100_000 ? 0 : 1))}k`;
  return `HK$${Math.round(value)}`;
}

/** A price with two decimals and thousands separators: 1234.5 -> "1,234.50". */
export function price(value: number): string {
  return withMinus(value.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 }));
}

/** A multiple of the starting value: 2.345 -> "2.35x". */
export function multiple(value: number): string {
  return `${value.toFixed(2)}x`;
}

/** An axis label for a growth multiple with no trailing zeros: 1.5 -> "1.5x", 12 -> "12x". */
export function multipleTick(value: number): string {
  return `${Number(value.toPrecision(3))}x`;
}

/** Parses what a person typed into an amount field ("1,250,000" or "HK$ 90000") into a number, or null. */
export function parseAmount(text: string): number | null {
  const cleaned = text.replace(/[^0-9.]/g, "");
  if (cleaned === "" || cleaned === ".") return null;
  const value = Number(cleaned);
  return Number.isFinite(value) ? value : null;
}

/** Formats an amount for display inside an input: 100000 -> "100,000". */
export function groupDigits(value: number): string {
  return groupedInteger.format(Math.round(value));
}

/** "2026-11-20T14:03:11Z" -> "2026-11-20 14:03 UTC". Falls back to the original text if it cannot be parsed. */
export function utcStamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  const text = date.toISOString();
  return `${text.slice(0, 10)} ${text.slice(11, 16)} UTC`;
}

/** Milliseconds since the epoch for an ISO date, so dates can sit on a numeric axis. */
export function toTime(isoDate: string): number {
  return Date.parse(isoDate.length === 10 ? `${isoDate}T00:00:00Z` : isoDate);
}

/** The colour class used for gains and losses in table cells. */
export function tone(value: number): "pos" | "neg" | "" {
  if (value > 0) return "pos";
  if (value < 0) return "neg";
  return "";
}
