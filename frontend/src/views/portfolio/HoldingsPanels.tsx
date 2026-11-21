import { useState } from "react";
import type { ClassWeight, Holding, PortfolioResponse } from "../../api/types";
import { Panel, TableWrap, Tag, ThinBar } from "../../components/Primitives";
import { dec, hkd, pct } from "../../lib/format";
import { classColor } from "../../lib/palette";

/** Weights below this are shown as "no allocation" (a rounding-level position is not a real holding). */
const NEGLIGIBLE_WEIGHT = 0.0005;

function byWeight(holdings: Holding[]): Holding[] {
  return [...holdings].sort((a, b) => b.weight - a.weight);
}

/**
 * Every ETF the optimiser could use, with what it chose.
 *
 * "Risk share" is each holding's contribution to total portfolio variance. A 10%
 * holding in a volatile asset can carry far more than 10% of the risk, which is
 * why risk share, not weight, is the figure to watch when judging diversification.
 */
export function HoldingsPanel({ portfolio }: { portfolio: PortfolioResponse }) {
  const [showUnused, setShowUnused] = useState(false);
  const all = byWeight(portfolio.holdings);
  const used = all.filter((h) => h.weight >= NEGLIGIBLE_WEIGHT);
  const unused = all.length - used.length;
  const rows = showUnused ? all : used;
  const barScale = Math.max(portfolio.method.max_weight, ...all.map((h) => h.weight));

  return (
    <Panel
      title="Holdings"
      note={`${hkd(portfolio.amount)} spread across ${used.length} of ${all.length} ETFs. No ETF is allowed more than ${pct(portfolio.method.max_weight, 0)}.`}
    >
      <TableWrap label="Holdings. This table scrolls sideways on narrow screens.">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Ticker</th>
              <th scope="col">Name</th>
              <th scope="col">Class</th>
              <th scope="col" className="num-col">
                Weight
              </th>
              <th scope="col" className="num-col">
                Amount
              </th>
              <th scope="col" className="num-col">
                Risk share
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((h) => (
              <tr key={h.ticker} className={h.weight < NEGLIGIBLE_WEIGHT ? "is-muted" : undefined}>
                <th scope="row" className="mono-cell">
                  {h.ticker}
                </th>
                <td>{h.name}</td>
                <td>
                  <Tag>{h.asset_class}</Tag>
                </td>
                <td className="num-col">
                  <span className="weight-cell">
                    <ThinBar value={h.weight / barScale} />
                    <span className="num">{pct(h.weight)}</span>
                  </span>
                </td>
                <td className="num-col num">{hkd(h.amount)}</td>
                <td className="num-col num">{pct(h.risk_contribution)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableWrap>
      {unused > 0 && (
        <button type="button" className="link-button table-toggle" onClick={() => setShowUnused((v) => !v)}>
          {showUnused ? "Hide ETFs with no allocation" : `Show ${unused} ETFs with no allocation`}
        </button>
      )}
    </Panel>
  );
}

/** One stacked bar for the split between asset classes, with a labelled key beneath it. */
export function ClassAllocationPanel({ byClass }: { byClass: ClassWeight[] }) {
  const classes = [...byClass].filter((c) => c.weight >= NEGLIGIBLE_WEIGHT).sort((a, b) => b.weight - a.weight);
  return (
    <Panel title="Allocation by asset class" note="How the portfolio divides between the main building blocks.">
      <div className="stack-bar" role="img" aria-label={classes.map((c) => `${c.asset_class} ${pct(c.weight)}`).join(", ")}>
        {classes.map((c) => (
          <span key={c.asset_class} className="stack-bar__segment" style={{ flexGrow: c.weight, background: classColor(c.asset_class) }} />
        ))}
      </div>
      <ul className="key-list">
        {classes.map((c) => (
          <li key={c.asset_class}>
            <span className="swatch" style={{ background: classColor(c.asset_class) }} aria-hidden="true" />
            <span className="key-list__name">{c.asset_class}</span>
            <span className="num">{pct(c.weight)}</span>
          </li>
        ))}
      </ul>
    </Panel>
  );
}

/** Counts the ETFs whose machine-learning volatility forecast is above their trailing one-year volatility. */
function countHigherForecast(holdings: Holding[]): number {
  return holdings.filter((h) => h.ml_vol > h.hist_vol).length;
}

/**
 * How the expected-return and volatility estimates were formed.
 *
 * Black-Litterman starts from the returns that would make a market-weighted
 * reference portfolio optimal (the prior), then moves each estimate part of the
 * way towards the model's own forecast. The confidence setting decides how far.
 */
export function BlackLittermanPanel({ portfolio }: { portfolio: PortfolioResponse }) {
  const rows = byWeight(portfolio.holdings);
  const higher = countHigherForecast(rows);
  return (
    <Panel
      title="Where the estimates come from"
      note={
        <>
          The blended return starts from what the market-weighted reference portfolio implies, then moves towards the model forecast. With the current setting the forecast has a weight of{" "}
          <span className="num">{dec(portfolio.method.view_confidence)}</span> on a scale of 0 to 1.
        </>
      }
    >
      <TableWrap label="Return and volatility estimates by ETF. This table scrolls sideways on narrow screens.">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">ETF</th>
              <th scope="col" className="num-col">
                Market-implied return
              </th>
              <th scope="col" className="num-col">
                Model forecast
              </th>
              <th scope="col" className="num-col">
                Blended return
              </th>
              <th scope="col" className="num-col">
                Model volatility
              </th>
              <th scope="col" className="num-col">
                Trailing volatility
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((h) => (
              <tr key={h.ticker}>
                <th scope="row" className="mono-cell">
                  {h.ticker}
                </th>
                <td className="num-col num">{pct(h.prior_return)}</td>
                <td className="num-col num">{pct(h.ml_view)}</td>
                <td className="num-col num strong">{pct(h.posterior_return)}</td>
                <td className="num-col num">{pct(h.ml_vol)}</td>
                <td className="num-col num">{pct(h.hist_vol)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableWrap>
      <p className="panel__foot">
        All returns are annual and include the risk-free rate. Trailing volatility is measured over the last year. The model forecast of volatility is higher than the trailing figure for{" "}
        <span className="num">{higher}</span> of <span className="num">{rows.length}</span> ETFs.
      </p>
    </Panel>
  );
}
