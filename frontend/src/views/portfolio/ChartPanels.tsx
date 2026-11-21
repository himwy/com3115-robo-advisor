import type { PortfolioResponse } from "../../api/types";
import { LineChart } from "../../charts/LineChart";
import type { ChartBand, ChartSeries } from "../../charts/LineChart";
import { FrontierChart } from "../../charts/FrontierChart";
import { Panel } from "../../components/Primitives";
import { hkd, hkdCompact, pct } from "../../lib/format";
import { INK } from "../../lib/palette";

/**
 * Risk against return for every portfolio the optimiser considered.
 *
 * Modern Portfolio Theory says that for each level of risk there is a best
 * achievable return, and that these best portfolios trace a curve. Holding a
 * single ETF usually lands below it, which is the case for diversifying.
 */
export function FrontierPanel({ portfolio }: { portfolio: PortfolioResponse }) {
  const names = Object.fromEntries(portfolio.holdings.map((h) => [h.ticker, h.name]));
  return (
    <Panel
      title="Efficient frontier"
      note={`Each point on the line is the highest expected return found for that level of volatility, with no ETF above ${pct(portfolio.method.max_weight, 0)}. Hover over a point to read it.`}
    >
      <FrontierChart
        frontier={portfolio.frontier}
        assets={portfolio.asset_points}
        profiles={portfolio.profile_points}
        current={{ volatility: portfolio.volatility, expectedReturn: portfolio.expected_return, level: portfolio.level }}
        names={names}
      />
    </Panel>
  );
}

const PERCENTILE_LABELS = ["95th percentile", "75th percentile", "Median", "25th percentile", "5th percentile"];

/**
 * Where the portfolio value could land over ten years.
 *
 * Thousands of random paths are simulated from the portfolio's expected return
 * and volatility; the bands show the spread of those paths, not a promise.
 */
export function ProjectionPanel({ portfolio }: { portfolio: PortfolioResponse }) {
  const { projection, amount } = portfolio;
  const last = projection.years.length - 1;
  const horizon = projection.years[last];

  const lines = [projection.p95, projection.p75, projection.p50, projection.p25, projection.p5];
  const series: ChartSeries[] = lines.map((values, i) => ({
    key: PERCENTILE_LABELS[i],
    label: PERCENTILE_LABELS[i],
    color: INK,
    values,
    hidden: i !== 2,
    strokeWidth: 2,
  }));
  const bands: ChartBand[] = [
    { key: "outer", lower: projection.p5, upper: projection.p95, color: INK, opacity: 0.1 },
    { key: "inner", lower: projection.p25, upper: projection.p75, color: INK, opacity: 0.2 },
  ];

  return (
    <Panel title={`${horizon}-year projection`} note="A simulation, not a forecast. Hover over the chart to read each year.">
      <p className="caption">
        In 9 of 10 simulated outcomes, the value after {horizon} years is between{" "}
        <span className="num">{hkd(projection.p5[last])}</span> and <span className="num">{hkd(projection.p95[last])}</span>. The middle
        outcome is <span className="num">{hkd(projection.p50[last])}</span>, from a start of{" "}
        <span className="num">{hkd(amount)}</span>.
      </p>
      <LineChart
        x={projection.years}
        xKind="number"
        series={series}
        bands={bands}
        yFormat={hkdCompact}
        xFormat={(years) => (years === 0 ? "Today" : `After ${years} ${years === 1 ? "year" : "years"}`)}
        yBounds={{ min: 0 }}
        height={340}
        label={`Projected value of ${hkd(amount)} over ${horizon} years, showing the 5th to 95th percentile range and the median`}
      />
      <div className="legend">
        <span className="legend__item">
          <span className="swatch swatch--band-outer" aria-hidden="true" />
          5th to 95th percentile
        </span>
        <span className="legend__item">
          <span className="swatch swatch--band-inner" aria-hidden="true" />
          25th to 75th percentile
        </span>
        <span className="legend__item">
          <svg width="18" height="10" aria-hidden="true">
            <line x1="0" x2="18" y1="5" y2="5" stroke={INK} strokeWidth="2" />
          </svg>
          Median
        </span>
        <span className="legend__item legend__item--muted">Horizontal axis: years from today</span>
      </div>
      <p className="panel__foot">
        Each path uses the expected return and volatility shown above, held constant. The simulation ignores fees, taxes, changes in your circumstances and
        market falls larger than the model assumes, so real outcomes can fall outside the bands.
      </p>
    </Panel>
  );
}
