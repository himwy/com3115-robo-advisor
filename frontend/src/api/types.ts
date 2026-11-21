/**
 * Payload types for the Harbour API.
 *
 * Each interface mirrors a response (or request body) documented in the API
 * section of SPEC.md. Field names are snake_case on purpose so that parsed JSON
 * can be used without a mapping layer. Returns and volatilities are annual
 * fractions (0.06 means 6% a year) unless a field name says otherwise.
 */

/* ---------- Questionnaire and risk profile ---------- */

/** The two halves of a suitability assessment. */
export type Dimension = "capacity" | "willingness";

export interface QuestionOption {
  value: number;
  label: string;
}

export interface Question {
  id: string;
  text: string;
  help: string;
  dimension: Dimension;
  options: QuestionOption[];
}

/** One of the five risk levels. `target_vol` is the annual volatility the portfolio aims for. */
export interface RiskProfile {
  level: number;
  name: string;
  target_vol: number;
  description: string;
  typical_mix: string;
}

export interface QuestionnaireResponse {
  questions: Question[];
  profiles: RiskProfile[];
}

/** Answers keyed by question id; the value is the chosen option's `value`. */
export type Answers = Record<string, number>;

export interface ProfileRequest {
  answers: Answers;
}

export interface DimensionScore {
  /** 0 to 100. */
  score: number;
  level: number;
}

/** Which input set the final level: a dimension, both equally, or a hard rule such as a short horizon. */
export type Binding = "capacity" | "willingness" | "both" | "rule";

export interface ProfileResult {
  level: number;
  profile: RiskProfile;
  capacity: DimensionScore;
  willingness: DimensionScore;
  binding: Binding;
  caps_applied: string[];
  reasons: string[];
  warnings: string[];
  /** Identifies this assessment in the audit log; pass it to the portfolio request to link the advice to it. */
  profile_id?: string;
}

/* ---------- Portfolio ---------- */

export interface PortfolioRequest {
  level: number | null;
  amount: number;
  target_vol: number | null;
  view_confidence: number;
  /** The `profile_id` of the assessment this request follows; leave out (or null) when the level was picked by hand. */
  profile_id?: string | null;
}

export interface Holding {
  ticker: string;
  name: string;
  asset_class: string;
  /** Final weight, after the risk overlay. */
  weight: number;
  /** Weight of the strategic core, before the risk overlay. */
  core_weight: number;
  /** Currency amount allocated to this holding. */
  amount: number;
  /** Equilibrium (market-implied) total return. */
  prior_return: number;
  /**
   * Annual tilt the machine-learning forecast adds to the equilibrium return: IC x volatility x score, so it is zero
   * when the return model has shown no skill.
   */
  ml_alpha: number;
  /** The view handed to Black-Litterman, as a total return: equilibrium return plus `ml_alpha`. */
  ml_view: number;
  /** Black-Litterman blend of prior and view. */
  posterior_return: number;
  ml_vol: number;
  hist_vol: number;
  /** Share of portfolio variance; the column sums to 1. */
  risk_contribution: number;
}

export interface ClassWeight {
  asset_class: string;
  weight: number;
}

export interface FrontierPoint {
  volatility: number;
  return: number;
}

export interface ProfilePoint extends FrontierPoint {
  level: number;
  name: string;
}

export interface AssetPoint extends FrontierPoint {
  ticker: string;
}

/** Monte Carlo percentile paths in currency, one value per year in `years`. */
export interface Projection {
  years: number[];
  p5: number[];
  p25: number[];
  p50: number[];
  p75: number[];
  p95: number[];
}

export interface MethodNotes {
  covariance: string;
  expected_returns: string;
  view_confidence: number;
  /** Mean rank IC of the selected return model over its walk-forward: the skill that sizes the views. */
  view_skill_ic: number;
  tau: number;
  risk_aversion: number;
  max_weight: number;
  /** Rebalancing band as a fraction of the portfolio (0.05 = five percentage points). */
  rebalance_band: number;
  model_version: string;
}

/**
 * What the machine-learning risk overlay did. When the model forecasts that the core mix will be riskier than the
 * client's budget, only `scale` of the core is kept and the rest is held in `into` (short-term Treasuries).
 */
export interface Overlay {
  /** Forecast volatility of the core mix before the overlay (annual fraction). */
  core_forecast_vol: number;
  /** Share of the core that is kept, in (0, 1]; 1 means no de-risking. */
  scale: number;
  /** True when `scale` is below 1. */
  applied: boolean;
  /** Ticker that absorbs the de-risked share. */
  into: string;
  /** One plain-English sentence describing the decision. */
  explanation: string;
}

export interface PortfolioResponse {
  advice_id: string;
  /** When the recommendation was issued, as recorded in the audit log. */
  timestamp_utc: string;
  asof: string;
  level: number;
  profile_name: string;
  target_vol: number;
  amount: number;
  expected_return: number;
  volatility: number;
  sharpe: number;
  risk_free: number;
  holdings: Holding[];
  by_class: ClassWeight[];
  frontier: FrontierPoint[];
  profile_points: ProfilePoint[];
  asset_points: AssetPoint[];
  projection: Projection;
  overlay: Overlay;
  method: MethodNotes;
}

/* ---------- Backtest ---------- */

export type StrategyGroup = "benchmark" | "robo" | "ablation";

export interface StrategyMetrics {
  cagr: number;
  volatility: number;
  sharpe: number;
  sortino: number;
  max_drawdown: number;
  calmar: number;
  var_95: number;
  cvar_95: number;
  avg_turnover: number;
  total_return: number;
  best_month: number;
  worst_month: number;
}

export interface Strategy {
  key: string;
  label: string;
  group: StrategyGroup;
  target_vol: number | null;
  /** One sentence on how the strategy is built. */
  description: string;
  /** Share of rebalance dates on which the risk overlay de-risked; only strategies with an overlay have it. */
  overlay_share?: number;
  /** Average share of the core that was kept (1 means never de-risked); only strategies with an overlay have it. */
  avg_scale?: number;
  metrics: StrategyMetrics;
  /** Growth of 1.0, aligned to `BacktestResponse.dates`. */
  equity: number[];
  /** Fraction below the previous peak (zero or negative), aligned to dates. */
  drawdown: number[];
  weights_last: Record<string, number>;
}

export interface RiskTargetRow {
  level: number;
  name: string;
  target_vol: number;
  realized_vol: number;
  ratio: number;
}

/** The models the backtest used from a refit date until the next one, chosen only from results that existed by then. */
export interface ModelChoice {
  from: string;
  vol: string;
  ret: string;
}

/** Demonstrated skill of the return model in force: its mean rank IC on out-of-sample forecasts dated before `from`. */
export interface ViewSkillPoint {
  from: string;
  ic: number;
}

export interface BacktestResponse {
  generated_at_utc: string;
  start: string;
  end: string;
  cost_bps: number;
  view_confidence: number;
  /** Rebalancing band as a fraction of the portfolio (0.05 = five percentage points). */
  rebalance_band: number;
  dates: string[];
  strategies: Strategy[];
  risk_targeting: RiskTargetRow[];
  /** The yearly model choices the backtest made. */
  model_selection: ModelChoice[];
  /** One entry per monthly rebalance; the IC is 0 until the model has 24 months of out-of-sample history. */
  view_skill: ViewSkillPoint[];
}

/* ---------- Market ---------- */

export interface DataMeta {
  source: string;
  fetched_at_utc: string;
  first_date: string;
  last_date: string;
}

export interface MarketAsset {
  ticker: string;
  name: string;
  asset_class: string;
  last_price: number;
  ret_1m: number;
  ret_1y: number;
  vol_1y: number;
  max_drawdown_1y: number;
}

export interface MarketResponse {
  asof: string;
  meta: DataMeta;
  macro: { risk_free: number; ten_year: number; vix: number };
  assets: MarketAsset[];
  history: { dates: string[]; series: Record<string, number[]> };
  correlation: { tickers: string[]; matrix: number[][] };
}

/** Result of POST /api/refresh. On failure `meta` still describes the data being kept. */
export type RefreshResponse =
  | { ok: true; meta: DataMeta }
  | { ok: false; error: string; meta: DataMeta };

/* ---------- Model evaluation ---------- */

export interface VolModelRow {
  key: string;
  label: string;
  rmse: number;
  mae: number;
  r2: number;
  qlike: number;
  /** Diebold-Mariano t-statistic that this model's QLIKE loss is below the naive forecast's. Null for the naive model itself. */
  dm_t_vs_naive?: number | null;
}

export interface ReturnModelRow {
  key: string;
  label: string;
  r2_oos: number;
  ic_mean: number;
  ic_tstat: number;
  hit_rate: number;
}

export interface FeatureImportance {
  feature: string;
  importance: number;
}

export interface AssetR2 {
  ticker: string;
  r2_selected: number;
  r2_naive: number;
}

export interface VolSample {
  ticker: string;
  dates: string[];
  actual: number[];
  predicted: number[];
  naive: number[];
}

export interface ModelResponse {
  generated_at_utc: string;
  eval_start: string;
  eval_end: string;
  n_obs: number;
  volatility: {
    target: string;
    selected: string;
    models: VolModelRow[];
    feature_importance: FeatureImportance[];
    by_asset: AssetR2[];
    sample: VolSample;
  };
  returns: {
    target: string;
    selected: string;
    models: ReturnModelRow[];
    note: string;
  };
}
