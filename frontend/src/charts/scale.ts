/**
 * Scales and tick helpers for the hand-built SVG charts.
 *
 * A scale maps a data value onto a pixel position. Charts here only ever need
 * three kinds: linear (returns, volatility), logarithmic (growth of HK$1, where
 * equal vertical distances mean equal percentage moves) and time (dates).
 */

export interface Scale {
  (value: number): number;
  /** Pixel position back to a data value. */
  invert(pixel: number): number;
  domain: [number, number];
  range: [number, number];
}

export interface Tick {
  value: number;
  label: string;
}

/** Straight-line mapping of [d0, d1] onto [r0, r1]. */
export function linearScale(domain: [number, number], range: [number, number]): Scale {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const span = d1 - d0 || 1;
  const scale = (value: number) => r0 + ((value - d0) / span) * (r1 - r0);
  return Object.assign(scale, {
    invert: (pixel: number) => d0 + ((pixel - r0) / (r1 - r0 || 1)) * span,
    domain,
    range,
  });
}

/** Logarithmic mapping; the domain must be strictly positive. */
export function logScale(domain: [number, number], range: [number, number]): Scale {
  const [d0, d1] = domain;
  const [r0, r1] = range;
  const l0 = Math.log(d0);
  const span = Math.log(d1) - l0 || 1;
  const scale = (value: number) => r0 + ((Math.log(value) - l0) / span) * (r1 - r0);
  return Object.assign(scale, {
    invert: (pixel: number) => Math.exp(l0 + ((pixel - r0) / (r1 - r0 || 1)) * span),
    domain,
    range,
  });
}

/** Round step sizes (1, 2, 5 times a power of ten) that give about `target` ticks across a range. */
function niceStep(span: number, target: number): number {
  const raw = span / Math.max(1, target);
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const normal = raw / magnitude;
  const factor = normal < 1.5 ? 1 : normal < 3 ? 2 : normal < 7 ? 5 : 10;
  return factor * magnitude;
}

/** Evenly spaced round-number ticks inside [min, max]. */
export function linearTicks(min: number, max: number, target = 5): number[] {
  if (!(max > min)) return [min];
  const step = niceStep(max - min, target);
  const first = Math.ceil(min / step - 1e-9) * step;
  const ticks: number[] = [];
  for (let value = first; value <= max + step * 1e-9; value += step) {
    ticks.push(Number(value.toPrecision(12)));
  }
  return ticks;
}

/** Widens [min, max] outwards to the nearest round tick values, so the axis ends on a labelled tick. */
export function niceDomain(min: number, max: number, target = 5): [number, number] {
  if (!(max > min)) return [min - 1, max + 1];
  const step = niceStep(max - min, target);
  return [Math.floor(min / step + 1e-9) * step, Math.ceil(max / step - 1e-9) * step];
}

/** Ticks at 1, 2 and 5 times each power of ten that fall inside a logarithmic range. */
export function logTicks(min: number, max: number): number[] {
  const build = (multipliers: number[]) => {
    const ticks: number[] = [];
    for (let power = Math.floor(Math.log10(min)); power <= Math.ceil(Math.log10(max)); power += 1) {
      for (const m of multipliers) {
        const value = Number((m * 10 ** power).toPrecision(12));
        if (value >= min && value <= max) ticks.push(value);
      }
    }
    return ticks;
  };
  const coarse = build([1, 2, 5]);
  return coarse.length >= 3 ? coarse : build([1, 1.5, 2, 3, 5, 7]);
}

const MONTH_MS = 30.44 * 24 * 3600 * 1000;

/** Calendar ticks: whole years for long spans, every three months for spans under two years. */
export function timeTicks(minMs: number, maxMs: number, maxCount: number): Tick[] {
  const spanYears = (maxMs - minMs) / (12 * MONTH_MS);
  if (spanYears < 2) return quarterTicks(minMs, maxMs);
  const firstYear = new Date(minMs).getUTCFullYear();
  const lastYear = new Date(maxMs).getUTCFullYear();
  const step = [1, 2, 5, 10, 20].find((s) => (lastYear - firstYear) / s <= maxCount) ?? 20;
  const ticks: Tick[] = [];
  for (let year = Math.ceil(firstYear / step) * step; year <= lastYear; year += step) {
    const value = Date.UTC(year, 0, 1);
    if (value >= minMs && value <= maxMs) ticks.push({ value, label: String(year) });
  }
  return ticks;
}

function quarterTicks(minMs: number, maxMs: number): Tick[] {
  const ticks: Tick[] = [];
  const start = new Date(minMs);
  let year = start.getUTCFullYear();
  let month = Math.ceil(start.getUTCMonth() / 3) * 3;
  for (;;) {
    const value = Date.UTC(year, month, 1);
    if (value > maxMs) return ticks;
    if (value >= minMs) ticks.push({ value, label: `${year}-${String(month + 1).padStart(2, "0")}` });
    month += 3;
    if (month >= 12) {
      month -= 12;
      year += 1;
    }
  }
}

/** Index of the entry in a sorted array that is closest to `target`. */
export function nearestIndex(sorted: number[], target: number): number {
  let low = 0;
  let high = sorted.length - 1;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (sorted[mid] < target) low = mid + 1;
    else high = mid;
  }
  if (low > 0 && Math.abs(sorted[low - 1] - target) <= Math.abs(sorted[low] - target)) return low - 1;
  return low;
}
