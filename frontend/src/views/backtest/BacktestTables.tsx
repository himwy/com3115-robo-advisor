import type { BacktestResponse, ModelChoice, Strategy, StrategyGroup, StrategyMetrics } from "../../api/types";
import { Panel, TableWrap, ThinBar } from "../../components/Primitives";
import { dec, pct, tone } from "../../lib/format";
import { modelName } from "../../lib/models";

export const GROUP_LABELS: Record<StrategyGroup, string> = {
  benchmark: "Benchmarks",
  robo: "Harbour profiles",
  ablation: "Ablations of Harbour Balanced",
};

const GROUP_ORDER: StrategyGroup[] = ["benchmark", "robo", "ablation"];

interface MetricColumn {
  key: keyof StrategyMetrics;
  label: string;
  format: (value: number) => string;
  /** Colour gains and losses in this column. Not used for columns that are always negative or always positive. */
  signed?: boolean;
}

const COLUMNS: MetricColumn[] = [
  { key: "cagr", label: "CAGR", format: (v) => pct(v), signed: true },
  { key: "total_return", label: "Total return", format: (v) => pct(v, 0), signed: true },
  { key: "volatility", label: "Volatility", format: (v) => pct(v) },
  { key: "sharpe", label: "Sharpe", format: (v) => dec(v) },
  { key: "sortino", label: "Sortino", format: (v) => dec(v) },
  { key: "max_drawdown", label: "Max drawdown", format: (v) => pct(v) },
  { key: "calmar", label: "Calmar", format: (v) => dec(v) },
  { key: "var_95", label: "Daily VaR 95%", format: (v) => pct(v, 2) },
  { key: "cvar_95", label: "Daily CVaR 95%", format: (v) => pct(v, 2) },
  { key: "worst_month", label: "Worst month", format: (v) => pct(v) },
  { key: "avg_turnover", label: "Turnover", format: (v) => pct(v) },
];

/**
 * Every strategy's risk and return measures, grouped.
 *
 * CAGR is the steady yearly growth rate that would give the same end value.
 * Sharpe and Sortino divide excess return by total and by downside volatility.
 * Max drawdown is the worst fall from a peak; Calmar is CAGR divided by it.
 * VaR and CVaR are the loss on a bad day (the 95th-percentile day, and the average of days worse than that).
 */
export function MetricsPanel({ strategies }: { strategies: Strategy[] }) {
  return (
    <Panel
      title="Performance measures"
      note="All figures are annual unless stated. Turnover is the average share of the portfolio traded at each monthly rebalance."
    >
      <TableWrap label="Performance measures by strategy. This table scrolls sideways on narrow screens.">
        <table className="table table--metrics">
          <thead>
            <tr>
              <th scope="col">Strategy</th>
              {COLUMNS.map((c) => (
                <th key={c.key} scope="col" className="num-col">
                  {c.label}
                </th>
              ))}
            </tr>
          </thead>
          {GROUP_ORDER.map((group) => {
            const members = strategies.filter((s) => s.group === group);
            if (members.length === 0) return null;
            return (
              <tbody key={group}>
                <tr className="group-row">
                  <th colSpan={COLUMNS.length + 1} scope="rowgroup">
                    {GROUP_LABELS[group]}
                  </th>
                </tr>
                {members.map((s) => (
                  <tr key={s.key}>
                    <th scope="row">{s.label}</th>
                    {COLUMNS.map((c) => (
                      <td key={c.key} className={`num-col num ${c.signed ? tone(s.metrics[c.key]) : ""}`}>
                        {c.format(s.metrics[c.key])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            );
          })}
        </table>
      </TableWrap>
    </Panel>
  );
}

/**
 * What each strategy is, in the words the backtest records, and how often the risk overlay stepped in.
 *
 * "Overlay active" is the share of monthly rebalances at which the machine-learning
 * volatility forecast was above the strategy's budget, so part of the portfolio
 * was held in short-term Treasuries. "Core kept" is the average share of the
 * strategic mix that stayed invested.
 */
export function StrategyPanel({ strategies }: { strategies: Strategy[] }) {
  return (
    <Panel
      title="How each strategy is built"
      note="Strategies with a risk overlay move part of the portfolio into short-term Treasuries when the forecast volatility is above their budget."
    >
      <TableWrap label="Strategy descriptions and overlay use. This table scrolls sideways on narrow screens.">
        <table className="table table--strategies">
          <thead>
            <tr>
              <th scope="col">Strategy</th>
              <th scope="col">How it is built</th>
              <th scope="col" className="num-col">
                Overlay active
              </th>
              <th scope="col" className="num-col">
                Core kept, on average
              </th>
            </tr>
          </thead>
          {GROUP_ORDER.map((group) => {
            const members = strategies.filter((s) => s.group === group);
            if (members.length === 0) return null;
            return (
              <tbody key={group}>
                <tr className="group-row">
                  <th colSpan={4} scope="rowgroup">
                    {GROUP_LABELS[group]}
                  </th>
                </tr>
                {members.map((s) => (
                  <tr key={s.key}>
                    <th scope="row">{s.label}</th>
                    <td className="description-cell">{s.description}</td>
                    <td className="num-col num">{s.overlay_share === undefined ? "none" : pct(s.overlay_share, 0)}</td>
                    <td className="num-col num">{s.avg_scale === undefined ? "none" : pct(s.avg_scale, 0)}</td>
                  </tr>
                ))}
              </tbody>
            );
          })}
        </table>
      </TableWrap>
    </Panel>
  );
}

/** Share of target volatility within which a profile counts as having hit its target. */
const TARGET_TOLERANCE = 0.2;

/**
 * Whether each profile delivered the risk it promised.
 *
 * A risk-targeted portfolio aims for a set volatility. The ratio of realised to
 * target volatility shows how close the method came over the whole test.
 */
export function RiskTargetPanel({ data }: { data: BacktestResponse }) {
  const rows = data.risk_targeting;
  const close = rows.filter((r) => Math.abs(r.ratio - 1) <= TARGET_TOLERANCE).length;
  const meanRatio = rows.reduce((sum, r) => sum + r.ratio, 0) / Math.max(1, rows.length);
  const direction = meanRatio >= 1 ? "above" : "below";
  const barScale = Math.max(1.5, ...rows.map((r) => r.ratio));

  return (
    <Panel
      title="Risk targeting"
      note={`Volatility each profile aimed for, against what it delivered from ${data.start} to ${data.end}.`}
    >
      <TableWrap label="Target and realised volatility by profile. This table scrolls sideways on narrow screens.">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Profile</th>
              <th scope="col" className="num-col">
                Target
              </th>
              <th scope="col" className="num-col">
                Realised
              </th>
              <th scope="col" className="num-col">
                Realised as share of target
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.level}>
                <th scope="row">
                  <span className="num">{r.level}</span> {r.name}
                </th>
                <td className="num-col num">{pct(r.target_vol)}</td>
                <td className="num-col num">{pct(r.realized_vol)}</td>
                <td className="num-col">
                  <span className="weight-cell">
                    <ThinBar value={r.ratio / barScale} tone="blue" />
                    <span className="num">{pct(r.ratio, 0)}</span>
                  </span>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableWrap>
      <p className="panel__foot">
        Realised volatility was within {pct(TARGET_TOLERANCE, 0)} of the target for <span className="num">{close}</span> of{" "}
        <span className="num">{rows.length}</span> profiles, and on average <span className="num">{pct(Math.abs(meanRatio - 1), 0)}</span> {direction} target.
      </p>
    </Panel>
  );
}

/** "1 time", "2 times", with the number in the monospace face. */
function Times({ count }: { count: number }) {
  return (
    <>
      <span className="num">{count}</span> {count === 1 ? "time" : "times"}
    </>
  );
}

/** How many times the model named by `pick` differs from the one chosen at the refit before it. */
function countChanges(choices: ModelChoice[], pick: (choice: ModelChoice) => string): number {
  return choices.filter((choice, i) => i > 0 && pick(choice) !== pick(choices[i - 1])).length;
}

/**
 * Which volatility and return models the backtest used in each year.
 *
 * Choosing the best model by looking at the whole test would flatter the
 * result, because the choice would use information from the future. Instead
 * the backtest refits once a year and picks only from forecasts made before
 * that date. Listing the choices lets a reader see how stable they were.
 */
export function ModelChoicePanel({ choices }: { choices: ModelChoice[] }) {
  if (choices.length === 0) return null;
  return (
    <Panel
      title="Which models the backtest used"
      note="At each yearly refit the backtest picked its volatility and return models using only forecasts made before that date, so the choice does not look ahead."
    >
      <p className="panel__foot panel__foot--flush">
        Across <span className="num">{choices.length}</span> refits, the volatility model changed <Times count={countChanges(choices, (c) => c.vol)} /> and the return model changed{" "}
        <Times count={countChanges(choices, (c) => c.ret)} />.
      </p>
      <details className="disclosure">
        <summary>Show the choice at each refit</summary>
        <TableWrap label="Models chosen at each yearly refit. This table scrolls sideways on narrow screens.">
          <table className="table">
            <thead>
              <tr>
                <th scope="col">From</th>
                <th scope="col">Volatility model</th>
                <th scope="col">Return model</th>
              </tr>
            </thead>
            <tbody>
              {choices.map((choice) => (
                <tr key={choice.from}>
                  <th scope="row" className="num">
                    {choice.from}
                  </th>
                  <td>{modelName(choice.vol)}</td>
                  <td>{modelName(choice.ret)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </TableWrap>
      </details>
    </Panel>
  );
}
