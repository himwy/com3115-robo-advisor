import type { PortfolioResponse } from "../../api/types";
import { Panel, Stat, StatRow } from "../../components/Primitives";
import { pct } from "../../lib/format";

/**
 * What the machine-learning risk overlay did, in plain words and in numbers.
 *
 * Harbour builds a strategic core mix from slow, stable risk estimates. The
 * overlay then asks the machine-learning volatility forecast whether that mix is
 * still inside the client's volatility budget. If the forecast says it is not,
 * only part of the core is kept and the rest is held in short-term Treasuries.
 * It only ever reduces risk: it never borrows to reach the budget.
 */
export function OverlayPanel({ portfolio }: { portfolio: PortfolioResponse }) {
  const { overlay, target_vol: budget } = portfolio;
  const sleeve = portfolio.holdings.find((h) => h.ticker === overlay.into);
  return (
    <Panel title="Risk overlay" note="A check, made with the model's volatility forecast, that the portfolio stays within your risk budget.">
      <p className="caption">{overlay.explanation}</p>
      <StatRow>
        <Stat label="Forecast volatility of the core mix" value={pct(overlay.core_forecast_vol)} hint="before the overlay, a year" />
        <Stat label="Your volatility budget" value={pct(budget, 0)} hint="from your risk level, a year" />
        <Stat label="Share of the core kept" value={pct(overlay.scale, 0)} hint={overlay.applied ? "the rest is held back" : "nothing held back"} />
        <Stat label={`Moved into ${overlay.into}`} value={pct(1 - overlay.scale, 0)} hint={sleeve?.name ?? "short-term Treasuries"} />
      </StatRow>
      <p className="panel__foot">
        The core mix is the long-run allocation, built from slow-moving risk estimates so that it does not change every month. The overlay is the part that reacts to the
        volatility forecast, so the Holdings table below shows both the core mix and the final weights.
      </p>
    </Panel>
  );
}
