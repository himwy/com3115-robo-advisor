/**
 * Colours used inside charts.
 *
 * Colour carries meaning here and nothing else: Harbour portfolios are drawn in
 * blues, benchmarks in greys, the ablation variants in their own muted tones and
 * dash patterns, losses in muted red. Asset classes and price lines use
 * low-chroma tones so that no series shouts.
 */

export const INK = "#1F6C9F";
export const TEXT = "#2F3437";
export const MUTED = "#787774";
export const ASSET_DOT = "#9B9A97";
export const LOSS = "#9F2F2D";
export const LOSS_LINE = "#B4524F";

/** One tone per asset class, shown in the allocation bar. */
export const CLASS_COLORS: Record<string, string> = {
  Equity: "#3B5A74",
  "Real estate": "#8A7F6B",
  Bonds: "#6E8B74",
  "Cash-like": "#B5B2A8",
  Commodities: "#B08D57",
};
export const CLASS_FALLBACK = "#9B9A97";

export function classColor(assetClass: string): string {
  return CLASS_COLORS[assetClass] ?? CLASS_FALLBACK;
}

export interface LineStyle {
  color: string;
  dash?: string;
}

/** Line styles for backtest strategies: blue family for the Harbour profiles, greys for benchmarks, one muted tone each for the ablations. */
const STRATEGY_STYLES: Record<string, LineStyle> = {
  robo_1: { color: "#8DB7D3" },
  robo_2: { color: "#5B93BA" },
  robo_3: { color: INK },
  robo_4: { color: "#17527A" },
  robo_5: { color: "#0E3A58" },
  equal_weight: { color: "#9B9A97" },
  sixty_forty: { color: "#2F3437" },
  max_sharpe_sample: { color: "#8A8884", dash: "6 3" },
  min_variance: { color: "#5E5D5A", dash: "2 3" },
  abl_v1: { color: "#B08D57", dash: "6 3" },
  abl_v2: { color: "#8A7F6B", dash: "2 3" },
  abl_no_overlay: { color: "#4F8A8B", dash: "9 3" },
  abl_ewma_overlay: { color: "#6E8B74", dash: "1 3 6 3" },
  abl_no_views: { color: "#5B93BA", dash: "6 3 1 3" },
  abl_no_band: { color: "#3B5A74", dash: "3 3" },
  abl_conf_100: { color: "#17527A", dash: "12 3" },
};
const STRATEGY_FALLBACK: LineStyle = { color: "#B5B2A8" };

export function strategyStyle(key: string): LineStyle {
  return STRATEGY_STYLES[key] ?? STRATEGY_FALLBACK;
}

/** Muted tones for the rebased price chart; fourteen assets, so a few are separated by dashes as well. */
const ASSET_LINES: LineStyle[] = [
  { color: INK },
  { color: "#B08D57" },
  { color: "#6E8B74" },
  { color: "#2F3437" },
  { color: "#8A7F6B" },
  { color: "#4F8A8B" },
  { color: "#9B9A97" },
  { color: "#3B5A74", dash: "5 3" },
  { color: "#B08D57", dash: "5 3" },
  { color: "#6E8B74", dash: "5 3" },
  { color: "#2F3437", dash: "5 3" },
  { color: "#8A7F6B", dash: "5 3" },
  { color: "#4F8A8B", dash: "5 3" },
  { color: "#9B9A97", dash: "5 3" },
];

/** A stable style per asset, chosen by its position in the universe. */
export function assetLineStyle(index: number): LineStyle {
  return ASSET_LINES[index % ASSET_LINES.length];
}

const WHITE: [number, number, number] = [255, 255, 255];
const PALE_BLUE: [number, number, number] = [143, 195, 227];
const PALE_RED: [number, number, number] = [236, 160, 156];

function mix(from: [number, number, number], to: [number, number, number], amount: number): string {
  const channel = (i: 0 | 1 | 2) => Math.round(from[i] + (to[i] - from[i]) * amount);
  return `rgb(${channel(0)} ${channel(1)} ${channel(2)})`;
}

/** Diverging scale for correlations: washed-out red at -1, white at 0, washed-out blue at +1. */
export function correlationColor(value: number): string {
  const amount = Math.min(1, Math.abs(value));
  return value >= 0 ? mix(WHITE, PALE_BLUE, amount) : mix(WHITE, PALE_RED, amount);
}
