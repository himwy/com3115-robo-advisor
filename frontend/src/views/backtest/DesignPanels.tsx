import { useMemo } from "react";
import type { BacktestResponse, StrategyMetrics, ViewSkillPoint } from "../../api/types";
import { LineChart } from "../../charts/LineChart";
import { Panel, TableWrap } from "../../components/Primitives";
import { dec, pct, toTime } from "../../lib/format";
import { INK } from "../../lib/palette";
import { summariseDesignStory, summariseIngredients, summariseSkill } from "./designStory";
import type { ViewSplit } from "./designStory";

/** The columns shared by the two comparison tables. */
function MetricCells({ metrics }: { metrics: StrategyMetrics }) {
  return (
    <>
      <td className="num-col num">{pct(metrics.cagr)}</td>
      <td className="num-col num">{pct(metrics.volatility)}</td>
      <td className="num-col num">{dec(metrics.sharpe)}</td>
      <td className="num-col num">{pct(metrics.max_drawdown)}</td>
      <td className="num-col num">{pct(metrics.avg_turnover)}</td>
    </>
  );
}

function MetricHeads({ first }: { first: string }) {
  return (
    <tr>
      <th scope="col">{first}</th>
      <th scope="col" className="num-col">
        CAGR
      </th>
      <th scope="col" className="num-col">
        Volatility
      </th>
      <th scope="col" className="num-col">
        Sharpe
      </th>
      <th scope="col" className="num-col">
        Max drawdown
      </th>
      <th scope="col" className="num-col">
        Turnover
      </th>
    </tr>
  );
}

/**
 * The three versions of Harbour Balanced, as a design story.
 *
 * Version 1 re-optimised on a machine-learning covariance every month. Version 2
 * kept a slow covariance for the mix and used the machine-learning forecast only
 * as a ceiling on risk. Version 3 scales the return forecasts by their measured
 * skill. The sentences compare the numbers; they are not written in advance.
 */
export function DesignStoryPanel({ data }: { data: BacktestResponse }) {
  const story = summariseDesignStory(data);
  if (!story) return null;
  return (
    <Panel title="How the design changed" note="Three versions of Harbour Balanced, each a response to what the backtest showed about the one before.">
      <TableWrap label="Version 1, 2 and 3 of Harbour Balanced. This table scrolls sideways on narrow screens.">
        <table className="table table--story">
          <thead>
            <MetricHeads first="Version" />
          </thead>
          <tbody>
            {story.rows.map((row) => (
              <tr key={row.key}>
                <th scope="row">
                  <span className="cell-title">{row.name}</span>
                  <span className="cell-sub">{row.strategy.description}</span>
                </th>
                <MetricCells metrics={row.strategy.metrics} />
              </tr>
            ))}
          </tbody>
        </table>
      </TableWrap>
      <ul className="plain-list plain-list--spaced panel__foot">
        {story.steps.map((sentence) => (
          <li key={sentence}>{sentence}</li>
        ))}
      </ul>
      {story.split && <ViewSplitBlock split={story.split} />}
    </Panel>
  );
}

/** Growth rates before and after the first month with views, so the gain from version 2 to 3 can be traced. */
function ViewSplitBlock({ split }: { split: ViewSplit }) {
  return (
    <div className="split">
      <h3 className="split__title">Where the difference came from</h3>
      <TableWrap label="Annual growth before and after the views were switched on. This table scrolls sideways on narrow screens.">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Strategy</th>
              <th scope="col" className="num-col">
                Before {split.from}, no views in version 3
              </th>
              <th scope="col" className="num-col">
                From {split.from}, views active
              </th>
            </tr>
          </thead>
          <tbody>
            {split.rows.map((row) => (
              <tr key={row.key}>
                <th scope="row">{row.label}</th>
                <td className="num-col num">{pct(row.beforeViews)} a year</td>
                <td className="num-col num">{pct(row.withViews)} a year</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableWrap>
      <ul className="plain-list plain-list--spaced panel__foot">
        {split.sentences.map((sentence) => (
          <li key={sentence}>{sentence}</li>
        ))}
      </ul>
    </div>
  );
}

/** What switching each ingredient of Harbour Balanced off, or turning it up, does. */
export function IngredientsPanel({ data }: { data: BacktestResponse }) {
  const ingredients = summariseIngredients(data);
  if (!ingredients) return null;
  return (
    <Panel
      title="What each ingredient adds"
      note="Version 3 of Harbour Balanced with one ingredient removed or changed at a time. The first row is the full design."
    >
      <TableWrap label="Ablation results. This table scrolls sideways on narrow screens.">
        <table className="table">
          <thead>
            <MetricHeads first="Variant" />
          </thead>
          <tbody>
            {ingredients.rows.map((row, i) => (
              <tr key={row.key} className={i === 0 ? "is-focus" : undefined}>
                <th scope="row">{i === 0 ? `${row.label} (version 3)` : row.label}</th>
                <MetricCells metrics={row.metrics} />
              </tr>
            ))}
          </tbody>
        </table>
      </TableWrap>
      <ul className="plain-list plain-list--spaced panel__foot">
        {ingredients.sentences.map((sentence) => (
          <li key={sentence}>{sentence}</li>
        ))}
      </ul>
    </Panel>
  );
}

/**
 * The measured skill of the return model at each monthly rebalance.
 *
 * Skill is the rank information coefficient (IC): the correlation between the
 * model's ranking of the 14 ETFs and what they then returned, using only
 * forecasts made before the date. Harbour sizes its return views in proportion
 * to it, so the views are off while the IC is zero.
 */
export function SkillPanel({ path }: { path: ViewSkillPoint[] }) {
  const x = useMemo(() => path.map((point) => toTime(point.from)), [path]);
  const values = useMemo(() => path.map((point) => point.ic), [path]);
  const summary = summariseSkill(path);
  return (
    <Panel
      title="Skill of the return forecasts"
      note="Rank correlation (IC) between the model's ranking of the 14 ETFs and what they returned next month, using only forecasts made before each date. 0 is no skill."
    >
      <LineChart
        x={x}
        xKind="time"
        series={[{ key: "ic", label: "Rank IC", color: INK, values, strokeWidth: 2 }]}
        yFormat={(v) => dec(v, 2)}
        xFormat={(t) => new Date(t).toISOString().slice(0, 10)}
        height={220}
        label="Rank information coefficient of the return model at each monthly rebalance"
      />
      <p className="panel__foot">
        {summary
          ? `${summary.sentence} Harbour scales its return views by this number, so they are off while it is zero.`
          : "The return model never showed skill in this test, so Harbour held no return views."}
      </p>
    </Panel>
  );
}
