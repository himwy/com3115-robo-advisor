import { api } from "../api/client";
import type { AssetR2, FeatureImportance, ModelResponse, ReturnModelRow, VolModelRow } from "../api/types";
import { LineChart } from "../charts/LineChart";
import { RemoteView } from "../components/Feedback";
import { PageHead, Panel, TableWrap, Tag, ThinBar } from "../components/Primitives";
import { useRemote } from "../hooks/useRemote";
import { dec, pct, toTime, tone } from "../lib/format";
import { ASSET_DOT, INK, TEXT } from "../lib/palette";

const MAX_FEATURES_SHOWN = 12;

/**
 * Evidence on the machine-learning forecasts.
 *
 * Every figure comes from a walk-forward test: the models are refitted as time
 * passes and each forecast is scored on a month the model had not seen. That
 * is the only honest way to judge a forecast, because a model always looks good on the data it was fitted to.
 */
export function ModelView() {
  const remote = useRemote(api.model, []);
  return (
    <>
      <PageHead
        eyebrow="Evidence"
        title="Model"
        lead="How well the forecasts did on months they had not seen. Each forecast uses only information available at the time it was made."
      />
      <RemoteView remote={remote} label="the model evaluation">
        {(data) => <ModelBody data={data} />}
      </RemoteView>
    </>
  );
}

function ModelBody({ data }: { data: ModelResponse }) {
  return (
    <div className="stack">
      <p className="fine-print fine-print--flush">
        Test period <span className="num">{data.eval_start}</span> to <span className="num">{data.eval_end}</span>, covering{" "}
        <span className="num">{data.n_obs.toLocaleString("en-US")}</span> ETF-months.
      </p>
      <VolatilityPanel data={data} />
      <VolatilityChartPanel data={data} />
      <FeaturePanel features={data.volatility.feature_importance} />
      <AssetPanel rows={data.volatility.by_asset} />
      <ReturnsPanel data={data} />
    </div>
  );
}

/** Index of the best value in a column: lowest for error measures, highest for fit measures. */
function bestOf(values: number[], direction: "min" | "max"): number {
  const target = direction === "min" ? Math.min(...values) : Math.max(...values);
  return values.indexOf(target);
}

function VolatilityPanel({ data }: { data: ModelResponse }) {
  const { models, selected, target } = data.volatility;
  const best = {
    rmse: bestOf(models.map((m) => m.rmse), "min"),
    mae: bestOf(models.map((m) => m.mae), "min"),
    r2: bestOf(models.map((m) => m.r2), "max"),
    qlike: bestOf(models.map((m) => m.qlike), "min"),
  };
  const cell = (column: keyof typeof best, index: number) => (best[column] === index ? "num-col num strong" : "num-col num");
  const showDm = models.some((m) => typeof m.dm_t_vs_naive === "number");

  return (
    <Panel title="Volatility forecasts" note={`Forecast target: ${target}. The best figure in each column is in bold.`}>
      <TableWrap label="Volatility model comparison. This table scrolls sideways on narrow screens.">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col" className="num-col">
                RMSE
              </th>
              <th scope="col" className="num-col">
                MAE
              </th>
              <th scope="col" className="num-col">
                R-squared
              </th>
              <th scope="col" className="num-col">
                QLIKE
              </th>
              {showDm && (
                <th scope="col" className="num-col">
                  Better than naive? (t-statistic)
                </th>
              )}
            </tr>
          </thead>
          <tbody>
            {models.map((m: VolModelRow, i) => (
              <tr key={m.key}>
                <th scope="row">
                  {m.label} {m.key === selected && <Tag tone="blue">Selected</Tag>}
                </th>
                <td className={cell("rmse", i)}>{pct(m.rmse)}</td>
                <td className={cell("mae", i)}>{pct(m.mae)}</td>
                <td className={cell("r2", i)}>{dec(m.r2)}</td>
                <td className={cell("qlike", i)}>{dec(m.qlike, 3)}</td>
                {showDm &&
                  (typeof m.dm_t_vs_naive === "number" ? (
                    <td className="num-col num">{dec(m.dm_t_vs_naive, 1)}</td>
                  ) : (
                    <td className="num-col muted">baseline</td>
                  ))}
              </tr>
            ))}
          </tbody>
        </table>
      </TableWrap>
      <div className="panel__foot">
        <p>
          RMSE and MAE are average forecast errors in points of annual volatility. R-squared compares the model with always predicting the average, and a negative
          value is worse than that. QLIKE penalises forecasting too little risk more heavily than too much, which suits a method that is meant to control risk.
        </p>
        {showDm && (
          <p>
            The last column is a Diebold-Mariano test of whether a model&apos;s QLIKE loss is lower than the naive forecast&apos;s, month by month. A value above about 2 means the
            improvement is unlikely to be luck. Each test is run on its own, with no adjustment for comparing several models, so treat a value only just above 2 with caution.
          </p>
        )}
        <p>The selection rule was fixed before the test results were seen: the volatility model with the lowest QLIKE is used.</p>
      </div>
    </Panel>
  );
}

function VolatilityChartPanel({ data }: { data: ModelResponse }) {
  const { sample, models, selected } = data.volatility;
  const selectedLabel = models.find((m) => m.key === selected)?.label ?? "Selected model";
  const x = sample.dates.map(toTime);
  return (
    <Panel
      title={`${sample.ticker}: forecast and actual volatility`}
      note="Annualised volatility over the following month, one point per month. Each forecast was made at the end of the month before."
    >
      <LineChart
        x={x}
        xKind="time"
        series={[
          { key: "actual", label: "Actual", color: TEXT, values: sample.actual, strokeWidth: 1.5 },
          { key: "predicted", label: selectedLabel, color: INK, values: sample.predicted, strokeWidth: 1.75 },
          { key: "naive", label: "Last month (naive)", color: ASSET_DOT, values: sample.naive, dash: "4 3", strokeWidth: 1.25 },
        ]}
        yFormat={(v) => pct(v, 0)}
        xFormat={(t) => new Date(t).toISOString().slice(0, 10)}
        height={300}
        label={`${sample.ticker} realised volatility compared with the selected model and a naive forecast`}
      />
      <div className="legend">
        <span className="legend__item">
          <svg width="18" height="10" aria-hidden="true">
            <line x1="0" x2="18" y1="5" y2="5" stroke={TEXT} strokeWidth="1.5" />
          </svg>
          Actual
        </span>
        <span className="legend__item">
          <svg width="18" height="10" aria-hidden="true">
            <line x1="0" x2="18" y1="5" y2="5" stroke={INK} strokeWidth="1.75" />
          </svg>
          {selectedLabel}
        </span>
        <span className="legend__item">
          <svg width="18" height="10" aria-hidden="true">
            <line x1="0" x2="18" y1="5" y2="5" stroke={ASSET_DOT} strokeWidth="1.25" strokeDasharray="4 3" />
          </svg>
          Last month (naive)
        </span>
      </div>
    </Panel>
  );
}

function FeaturePanel({ features }: { features: FeatureImportance[] }) {
  const ranked = [...features].sort((a, b) => b.importance - a.importance).slice(0, MAX_FEATURES_SHOWN);
  const top = Math.max(...ranked.map((f) => f.importance), Number.EPSILON);
  return (
    <Panel
      title="What the volatility model relies on"
      note="Permutation importance: how much the forecast error grows when one input is shuffled. A longer bar means the model leans on that input more."
    >
      <ul className="bar-list">
        {ranked.map((f) => (
          <li key={f.feature} className="bar-list__row">
            <span className="bar-list__label">{f.feature}</span>
            <ThinBar value={f.importance / top} tone="blue" />
            <span className="bar-list__value num">{dec(f.importance, 4)}</span>
          </li>
        ))}
      </ul>
    </Panel>
  );
}

function AssetPanel({ rows }: { rows: AssetR2[] }) {
  return (
    <Panel title="Accuracy by ETF" note="R-squared of the selected model against the naive forecast, for each ETF over the test period.">
      <TableWrap label="R-squared by ETF. This table scrolls sideways on narrow screens.">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">ETF</th>
              <th scope="col" className="num-col">
                Selected model
              </th>
              <th scope="col" className="num-col">
                Naive
              </th>
              <th scope="col" className="num-col">
                Difference
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const gap = r.r2_selected - r.r2_naive;
              return (
                <tr key={r.ticker}>
                  <th scope="row" className="mono-cell">
                    {r.ticker}
                  </th>
                  <td className="num-col num">{dec(r.r2_selected)}</td>
                  <td className="num-col num">{dec(r.r2_naive)}</td>
                  <td className={`num-col num ${tone(gap)}`}>{gap > 0 ? `+${dec(gap)}` : dec(gap)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </TableWrap>
    </Panel>
  );
}

function ReturnsPanel({ data }: { data: ModelResponse }) {
  const { models, selected, target, note } = data.returns;
  return (
    <Panel title="Return forecasts" note={`Forecast target: ${target}.`}>
      <div className="callout" role="note">
        <p className="callout__title">What this means</p>
        <p className="callout__text">{note}</p>
      </div>
      <TableWrap label="Return model comparison. This table scrolls sideways on narrow screens.">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col" className="num-col">
                R-squared against historical mean
              </th>
              <th scope="col" className="num-col">
                Rank correlation (IC)
              </th>
              <th scope="col" className="num-col">
                IC t-statistic
              </th>
              <th scope="col" className="num-col">
                Right direction
              </th>
            </tr>
          </thead>
          <tbody>
            {models.map((m: ReturnModelRow) => (
              <tr key={m.key}>
                <th scope="row">
                  {m.label} {m.key === selected && <Tag tone="blue">Selected</Tag>}
                </th>
                <td className={`num-col num ${tone(Number(m.r2_oos.toFixed(3)))}`}>{dec(m.r2_oos, 3)}</td>
                <td className="num-col num">{dec(m.ic_mean, 3)}</td>
                <td className="num-col num">{dec(m.ic_tstat)}</td>
                <td className="num-col num">{pct(m.hit_rate)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableWrap>
      <div className="panel__foot">
        <p>
          R-squared against the historical mean is positive only if the model forecasts better than simply assuming each ETF earns its past average; this is a hard test
          because monthly returns are mostly noise. The rank correlation (IC) measures, month by month, whether the ETFs the model ranked higher did earn more. A t-statistic
          above about 2 in size is the usual threshold for calling it more than chance. Right direction is the share of months the sign of the forecast matched the outcome, where
          50% is what guessing gives.
        </p>
        <p>
          Because return forecasts are weak, they enter the portfolio only through Black-Litterman. Each forecast is first cut down to a tilt in proportion to the model&apos;s
          measured rank correlation (IC), and the result is blended with the market-implied returns at the weight set on the Portfolio page. They nudge the market-implied returns
          rather than replace them.
        </p>
      </div>
    </Panel>
  );
}
