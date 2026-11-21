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
 * "Core mix" is the strategic allocation before the risk overlay and "Final
 * weight" is what is held after it; the two differ only when the overlay has
 * moved part of the portfolio into short-term Treasuries. "Risk share" is each
 * holding's contribution to total portfolio variance. A 10% holding in a
 * volatile asset can carry far more than 10% of the risk, which is why risk
 * share, not weight, is the figure to watch when judging diversification.
 */
export function HoldingsPanel({ portfolio }: { portfolio: PortfolioResponse }) {
  const [showUnused, setShowUnused] = useState(false);
  const all = byWeight(portfolio.holdings);
  const used = all.filter((h) => h.weight >= NEGLIGIBLE_WEIGHT);
  const unused = all.length - used.length;
  const rows = showUnused ? all : used;
  const { max_weight: cap } = portfolio.method;
  const barScale = Math.max(cap, ...all.map((h) => h.weight));
  const overlayApplied = portfolio.overlay.applied;
  const aboveCap = all.some((h) => h.weight > cap + NEGLIGIBLE_WEIGHT);

  return (
    <Panel
      title="Holdings"
      note={
        `${hkd(portfolio.amount)} spread across ${used.length} of ${all.length} ETFs. The core mix holds no more than ${pct(cap, 0)} in any ETF` +
        (aboveCap ? `; the risk overlay takes ${portfolio.overlay.into} above that, because it only ever holds risk back.` : ".")
      }
    >
      <TableWrap label="Holdings. This table scrolls sideways on narrow screens.">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Ticker</th>
              <th scope="col">Name</th>
              <th scope="col">Class</th>
              {overlayApplied && (
                <th scope="col" className="num-col">
                  Core mix
                </th>
              )}
              <th scope="col" className="num-col">
                {overlayApplied ? "Final weight" : "Weight"}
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
                {overlayApplied && <td className="num-col num muted-cell">{pct(h.core_weight)}</td>}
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

/** Average size of the model's tilt, ignoring its sign, as an annual fraction. */
function meanAbsoluteTilt(holdings: Holding[]): number {
  return holdings.reduce((sum, h) => sum + Math.abs(h.ml_alpha), 0) / Math.max(1, holdings.length);
}

/**
 * One plain sentence on how skilled the return model has been and what that does to its forecasts.
 *
 * The information coefficient (IC) is the average rank correlation between the
 * model's monthly forecasts and what the ETFs then returned: 0 means no better
 * than chance and 1 means a perfect ranking. Harbour turns each forecast into a
 * tilt of IC x volatility x how far the forecast stands out from the other ETFs,
 * so a model with little skill can only nudge the returns.
 */
function skillSentence(ic: number, tilt: number): string {
  if (ic <= 0) {
    return "The return model has shown no skill at ranking the ETFs, so Harbour gives its forecasts no tilt and the blended returns equal the market-implied ones.";
  }
  return (
    `The return model ranks the ETFs with a skill of ${dec(ic, 2)} (the average rank correlation between its forecasts and what the ETFs then returned; ` +
    `0 is chance and 1 is perfect), so Harbour cuts each forecast to a tilt of skill × volatility × score, ${pct(tilt, 1)} a year on average.`
  );
}

/**
 * How the expected-return and volatility estimates were formed.
 *
 * Black-Litterman starts from the returns that would make a market-weighted
 * reference portfolio optimal (the prior), adds the model's skill-scaled tilt to
 * form a view, then moves each estimate part of the way towards that view. The
 * confidence setting decides how far.
 */
export function BlackLittermanPanel({ portfolio }: { portfolio: PortfolioResponse }) {
  const rows = byWeight(portfolio.holdings);
  const higher = countHigherForecast(rows);
  const { view_skill_ic: ic, view_confidence: confidence } = portfolio.method;
  return (
    <Panel
      title="Where the estimates come from"
      note={
        <>
          The blended return starts from what the market-weighted reference portfolio implies, adds the model&apos;s tilt, and then gives that view a weight of{" "}
          <span className="num">{pct(confidence, 0)}</span>.
        </>
      }
    >
      <p className="caption">{skillSentence(ic, meanAbsoluteTilt(rows))}</p>
      <TableWrap label="Return and volatility estimates by ETF. This table scrolls sideways on narrow screens.">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">ETF</th>
              <th scope="col" className="num-col">
                Market-implied return
              </th>
              <th scope="col" className="num-col">
                Model tilt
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
                <td className="num-col num">{pct(h.ml_alpha, 2, true)}</td>
                <td className="num-col num strong">{pct(h.posterior_return)}</td>
                <td className="num-col num">{pct(h.ml_vol)}</td>
                <td className="num-col num">{pct(h.hist_vol)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableWrap>
      <p className="panel__foot">
        All returns are annual and include the risk-free rate; the tilt is the part the model adds to the market-implied return. Trailing volatility is measured over the
        last year. The model forecast of volatility is higher than the trailing figure for <span className="num">{higher}</span> of <span className="num">{rows.length}</span>{" "}
        ETFs.
      </p>
    </Panel>
  );
}
