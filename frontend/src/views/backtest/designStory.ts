import type { BacktestResponse, Strategy, StrategyMetrics, ViewSkillPoint } from "../../api/types";
import { dec, pct, toTime } from "../../lib/format";

/** The three versions of Harbour Balanced, in the order they were built. */
export const VERSION_KEYS = ["abl_v1", "abl_v2", "robo_3"] as const;
const VERSION_NAMES = ["Version 1", "Version 2", "Version 3"] as const;

/** The variants of the final design that each change one ingredient. */
export const INGREDIENT_KEYS = ["abl_no_overlay", "abl_ewma_overlay", "abl_no_views", "abl_no_band", "abl_conf_100"] as const;

/** A change in Sharpe ratio smaller than this is described as no difference. */
const NEGLIGIBLE_SHARPE_CHANGE = 0.02;
/** A change in volatility, turnover or drawdown smaller than this (as a fraction) is described as no difference. */
const NEGLIGIBLE_FRACTION_CHANGE = 0.005;
const DAYS_PER_YEAR = 365.25;
const MS_PER_DAY = 86_400_000;

function find(strategies: Strategy[], key: string): Strategy | undefined {
  return strategies.find((s) => s.key === key);
}

/** "rose from 0.22 to 0.34", "fell from ... to ...", or "stayed about the same (0.42 and 0.42)". */
function movement(before: number, after: number, format: (value: number) => string, tolerance: number): string {
  if (Math.abs(after - before) < tolerance) return `stayed about the same (${format(before)} and ${format(after)})`;
  return `${after > before ? "rose" : "fell"} from ${format(before)} to ${format(after)}`;
}

/** Drawdowns are negative, so "rose" would read as a worse fall: say shallower or deeper instead. */
function depthMovement(before: number, after: number): string {
  if (Math.abs(after - before) < NEGLIGIBLE_FRACTION_CHANGE) return `stayed about the same (${pct(before)} and ${pct(after)})`;
  return `became ${after > before ? "shallower" : "deeper"}, from ${pct(before)} to ${pct(after)}`;
}

/** "0.40 instead of 0.42", or "about the same (0.42 and 0.42)" when the two are within the noise. */
function sharpeVersus(variant: Strategy, base: Strategy): string {
  const a = variant.metrics.sharpe;
  const b = base.metrics.sharpe;
  if (Math.abs(a - b) < NEGLIGIBLE_SHARPE_CHANGE) return `about the same (${dec(a)} and ${dec(b)})`;
  return `${dec(a)} instead of ${dec(b)}`;
}

/** How a strategy's Sharpe ratio compares with a reference: "better than", "about the same as" or "worse than". */
function sharpeVerdict(strategy: Strategy, reference: Strategy): string {
  const difference = strategy.metrics.sharpe - reference.metrics.sharpe;
  if (Math.abs(difference) < NEGLIGIBLE_SHARPE_CHANGE) return "about the same as";
  return difference > 0 ? "better than" : "worse than";
}

/** Annual growth rate between two points of a growth-of-1 series. */
function cagrBetween(strategy: Strategy, dates: string[], from: number, to: number): number {
  const years = (toTime(dates[to]) - toTime(dates[from])) / (DAYS_PER_YEAR * MS_PER_DAY);
  return (strategy.equity[to] / strategy.equity[from]) ** (1 / years) - 1;
}

/* ---------- Version 1, 2 and 3 ---------- */

export interface StoryRow {
  key: string;
  name: string;
  strategy: Strategy;
}

export interface SplitRow {
  key: string;
  label: string;
  beforeViews: number;
  withViews: number;
}

/** Growth rates before the return model had a track record (no views) and after it (views active). */
export interface ViewSplit {
  /** Month-end label of the first rebalance at which the views were active. */
  from: string;
  /** Number of monthly rebalances without views. */
  warmUpMonths: number;
  rows: SplitRow[];
  sentences: string[];
}

export interface DesignStory {
  rows: StoryRow[];
  /** One sentence per step: version 1 to 2, then 2 to 3. */
  steps: string[];
  split: ViewSplit | null;
}

function stepSentence(from: StoryRow, to: StoryRow): string {
  const a = from.strategy.metrics;
  const b = to.strategy.metrics;
  return (
    `From ${from.name.toLowerCase()} to ${to.name.toLowerCase()}, Sharpe ${movement(a.sharpe, b.sharpe, dec, NEGLIGIBLE_SHARPE_CHANGE)}, ` +
    `the worst fall ${depthMovement(a.max_drawdown, b.max_drawdown)}, and average turnover per rebalance ` +
    `${movement(a.avg_turnover, b.avg_turnover, pct, NEGLIGIBLE_FRACTION_CHANGE)}.`
  );
}

/** Index of the last weekly date on or before an ISO date label. */
function lastDateOnOrBefore(dates: string[], label: string): number {
  let index = 0;
  for (let i = 0; i < dates.length; i += 1) {
    if (dates[i] <= label) index = i;
  }
  return index;
}

/**
 * Splits the test at the first month in which the return model had a track record.
 *
 * Before that month Harbour holds no return views, so any difference between
 * version 2 and version 3 there has nothing to do with the views being scaled by
 * skill. Showing the two periods apart keeps the comparison honest.
 */
function splitAtFirstViews(data: BacktestResponse, v2: Strategy, v3: Strategy): ViewSplit | null {
  const first = data.view_skill.findIndex((point) => point.ic > 0);
  if (first <= 0) return null;
  const from = data.view_skill[first].from;
  const cut = lastDateOnOrBefore(data.dates, from);
  const end = data.dates.length - 1;
  if (cut <= 0 || cut >= end) return null;

  const noViews = find(data.strategies, "abl_no_views");
  const members: Strategy[] = noViews ? [v2, v3, noViews] : [v2, v3];
  const rows = members.map((strategy) => ({
    key: strategy.key,
    label: strategy.label,
    beforeViews: cagrBetween(strategy, data.dates, 0, cut),
    withViews: cagrBetween(strategy, data.dates, cut, end),
  }));
  const [row2, row3] = rows;

  const sentences = [
    `For the first ${first} monthly rebalances the return model had no out-of-sample track record, so version 3 held no return views. ` +
      `Over that stretch it grew ${pct(row3.beforeViews)} a year, against ${pct(row2.beforeViews)} for version 2, which used the raw forecasts.`,
    `From ${from} on, with the views active, version 3 grew ${pct(row3.withViews)} a year against ${pct(row2.withViews)} for version 2` +
      (rows[2] ? ` and ${pct(rows[2].withViews)} with the views switched off.` : "."),
  ];
  if (row3.beforeViews > row2.beforeViews && row3.withViews <= row2.withViews) {
    sentences.push("So the improvement of version 3 over version 2 comes from the months without views, not from the skill-scaled views themselves.");
  }
  return { from, warmUpMonths: first, rows, sentences };
}

/** Version 1, 2 and 3 of Harbour Balanced side by side, with sentences computed from the numbers. Null if one is missing. */
export function summariseDesignStory(data: BacktestResponse): DesignStory | null {
  const rows: StoryRow[] = [];
  for (const [i, key] of VERSION_KEYS.entries()) {
    const strategy = find(data.strategies, key);
    if (!strategy) return null;
    rows.push({ key, name: VERSION_NAMES[i], strategy });
  }
  return {
    rows,
    steps: [stepSentence(rows[0], rows[1]), stepSentence(rows[1], rows[2])],
    split: splitAtFirstViews(data, rows[1].strategy, rows[2].strategy),
  };
}

/* ---------- One ingredient at a time ---------- */

export interface IngredientRow {
  key: string;
  label: string;
  metrics: StrategyMetrics;
  overlayShare?: number;
}

export interface Ingredients {
  rows: IngredientRow[];
  sentences: string[];
}

function row(strategy: Strategy): IngredientRow {
  return { key: strategy.key, label: strategy.label, metrics: strategy.metrics, overlayShare: strategy.overlay_share };
}

/** Whether the values fall at every step, rise at every step, or do neither. */
function trend(values: number[]): "falls" | "rises" | "mixed" {
  const changes = values.slice(1).map((value, i) => value - values[i]);
  if (changes.every((c) => c < 0)) return "falls";
  if (changes.every((c) => c > 0)) return "rises";
  return "mixed";
}

const TREND_TEXT = {
  falls: "Sharpe fell each time more weight was given to the return forecasts.",
  rises: "Sharpe rose each time more weight was given to the return forecasts.",
  mixed: "Sharpe did not move in one direction as the weight on the return forecasts changed.",
} as const;

/** Names the variant with the best Sharpe ratio and says where the full design stands, so the table cannot be read as a win by default. */
function highestSharpe(base: Strategy, variants: Strategy[]): string {
  const best = [base, ...variants].reduce((top, s) => (s.metrics.sharpe > top.metrics.sharpe ? s : top));
  if (best.key === base.key) return `Highest Sharpe among these variants: the full design, at ${dec(base.metrics.sharpe)}.`;
  return `Highest Sharpe among these variants: ${best.label}, at ${dec(best.metrics.sharpe)}; the full design is at ${dec(base.metrics.sharpe)}.`;
}

/**
 * What switching each ingredient of Harbour Balanced off, or turning it up, does.
 *
 * An ablation changes one ingredient at a time to see what it contributes. Every
 * sentence is built from the numbers in the data, so it changes if the backtest
 * is re-run. Returns null if the expected strategies are not present.
 */
export function summariseIngredients(data: BacktestResponse): Ingredients | null {
  const base = find(data.strategies, "robo_3");
  const noOverlay = find(data.strategies, "abl_no_overlay");
  const ewma = find(data.strategies, "abl_ewma_overlay");
  const noViews = find(data.strategies, "abl_no_views");
  const noBand = find(data.strategies, "abl_no_band");
  const full = find(data.strategies, "abl_conf_100");
  if (!base || !noOverlay || !ewma || !noViews || !noBand || !full) return null;

  const budget = base.target_vol === null ? "" : ` (the budget is ${pct(base.target_vol, 0)})`;
  const weight = pct(data.view_confidence, 0);
  const band = `${Math.round(data.rebalance_band * 100)} percentage points`;

  const sentences: string[] = [
    `Risk overlay. Without it, volatility was ${pct(noOverlay.metrics.volatility)} instead of ${pct(base.metrics.volatility)}${budget}, ` +
      `the worst fall was ${pct(noOverlay.metrics.max_drawdown)} instead of ${pct(base.metrics.max_drawdown)}, and Sharpe was ${sharpeVersus(noOverlay, base)}.` +
      (base.overlay_share !== undefined && base.avg_scale !== undefined
        ? ` The overlay held back part of the core at ${pct(base.overlay_share, 0)} of rebalance dates and kept ${pct(base.avg_scale, 0)} of it on average.`
        : ""),
    `Machine-learning volatility forecast. Using a plain EWMA volatility estimate for the overlay instead gave a Sharpe ratio of ${dec(ewma.metrics.sharpe)} and a worst fall of ` +
      `${pct(ewma.metrics.max_drawdown)}, against ${dec(base.metrics.sharpe)} and ${pct(base.metrics.max_drawdown)} with the forecast. The forecast did ${sharpeVerdict(base, ewma)} the simple estimate on Sharpe.`,
    `Return views. Sharpe was ${dec(noViews.metrics.sharpe)} with no return views, ${dec(base.metrics.sharpe)} at the recommended weight of ${weight} and ` +
      `${dec(full.metrics.sharpe)} at 100%, and average turnover per rebalance was ${pct(noViews.metrics.avg_turnover)}, ${pct(base.metrics.avg_turnover)} and ${pct(full.metrics.avg_turnover)}. ` +
      TREND_TEXT[trend([noViews.metrics.sharpe, base.metrics.sharpe, full.metrics.sharpe])],
    `Rebalancing band of ${band}. Average turnover was ${pct(base.metrics.avg_turnover)} with the band and ${pct(noBand.metrics.avg_turnover)} without it, and Sharpe was ${sharpeVersus(noBand, base)}.`,
    highestSharpe(base, [noOverlay, ewma, noViews, noBand, full]),
    "These results come from one historical path. Differences this small are not evidence that one variant is better.",
  ];
  return { rows: [base, noOverlay, ewma, noViews, noBand, full].map(row), sentences };
}

/* ---------- Skill of the return forecasts over time ---------- */

export interface SkillSummary {
  /** Monthly rebalances with no views because the model had no track record yet. */
  warmUpMonths: number;
  /** The rebalances at which the views were active. */
  active: ViewSkillPoint[];
  min: number;
  max: number;
  mean: number;
  /** Active months in which the skill was zero or negative. */
  withoutSkill: number;
  sentence: string;
}

/** Describes the IC path: how long the warm-up lasted and how the skill ranged afterwards. Null if there is no active month. */
export function summariseSkill(path: ViewSkillPoint[]): SkillSummary | null {
  const first = path.findIndex((point) => point.ic > 0);
  if (first < 0) return null;
  const active = path.slice(first);
  const values = active.map((point) => point.ic);
  const mean = values.reduce((sum, v) => sum + v, 0) / values.length;
  const min = Math.min(...values);
  const max = Math.max(...values);
  const withoutSkill = values.filter((v) => v <= 0).length;
  const flat = first > 0 ? `The first ${first} rebalances had no views because the model had no track record. ` : "";
  const sentence =
    `${flat}Since ${active[0].from} the rank IC has ranged from ${dec(min, 3)} to ${dec(max, 3)}, averaging ${dec(mean, 3)}, ` +
    (withoutSkill === 0 ? "and it has never been zero or negative." : `and it was zero or negative in ${withoutSkill} of ${values.length} months.`);
  return { warmUpMonths: first, active, min, max, mean, withoutSkill, sentence };
}
