import type { Strategy } from "../../api/types";
import { dec } from "../../lib/format";

/** A change in Sharpe ratio smaller than this is described as no difference. */
const NEGLIGIBLE_SHARPE_CHANGE = 0.01;
/** When all variants sit within this Sharpe range, the ranking should not be over-read. */
const NOISE_SHARPE_RANGE = 0.1;

export interface AblationRow {
  key: string;
  label: string;
  sharpe: number;
  cagr: number;
  maxDrawdown: number;
}

export interface AblationSummary {
  rows: AblationRow[];
  sentences: string[];
}

/** "raised Sharpe from 0.52 to 0.55", "lowered Sharpe from ...", or "left Sharpe about the same (0.52 and 0.52)". */
function sharpeChange(from: Strategy, to: Strategy): string {
  const before = from.metrics.sharpe;
  const after = to.metrics.sharpe;
  if (Math.abs(after - before) < NEGLIGIBLE_SHARPE_CHANGE) {
    return `left Sharpe about the same (${dec(before)} and ${dec(after)})`;
  }
  return `${after > before ? "raised" : "lowered"} Sharpe from ${dec(before)} to ${dec(after)}`;
}

/** Whether Sharpe moved the same way at every step as the weight on the return forecasts went up. */
function sharpeTrend(steps: Strategy[]): string {
  const changes = steps.slice(1).map((s, i) => s.metrics.sharpe - steps[i].metrics.sharpe);
  if (changes.every((c) => c > 0)) return "rose at every step";
  if (changes.every((c) => c < 0)) return "fell at every step";
  return "did not move in one direction";
}

/**
 * Compares the Balanced profile with four simplified versions of itself.
 *
 * An ablation removes one ingredient at a time to see what it contributes. The
 * sentences are built from the numbers in the data, so they change if the
 * backtest is re-run. Returns null if the expected strategies are not present.
 */
export function summariseAblations(strategies: Strategy[], viewConfidence: number): AblationSummary | null {
  const find = (key: string) => strategies.find((s) => s.key === key);
  const full = find("robo_3");
  const noMl = find("abl_no_ml");
  const volOnly = find("abl_vol_only");
  const half = find("abl_conf_50");
  const all = find("abl_conf_100");
  if (!full || !noMl || !volOnly || !half || !all) return null;

  const ordered = [noMl, volOnly, full, half, all];
  const rows = ordered.map((s) => ({
    key: s.key,
    label: s.key === full.key ? `${s.label} (forecast weight ${dec(viewConfidence)})` : s.label,
    sharpe: s.metrics.sharpe,
    cagr: s.metrics.cagr,
    maxDrawdown: s.metrics.max_drawdown,
  }));

  const sentences = [
    `Volatility forecasts ${sharpeChange(noMl, volOnly)}, compared with a Ledoit-Wolf covariance matrix alone.`,
    `Return forecasts at a weight of ${dec(viewConfidence)} ${sharpeChange(volOnly, full)}, compared with volatility forecasts alone.`,
    `Sharpe ${sharpeTrend([full, half, all])} as the weight on the return forecasts went from ${dec(viewConfidence)} to 0.5 to 1.0 (${[full, half, all]
      .map((s) => dec(s.metrics.sharpe))
      .join(", ")}).`,
  ];
  const sharpes = rows.map((r) => r.sharpe);
  if (Math.max(...sharpes) - Math.min(...sharpes) < NOISE_SHARPE_RANGE) {
    sentences.push("The five variants are close together. Gaps this small come from one historical path and are not evidence that one variant is better.");
  }
  return { rows, sentences };
}
