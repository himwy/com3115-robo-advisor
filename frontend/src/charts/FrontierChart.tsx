import { useState } from "react";
import type { PointerEvent } from "react";
import type { AssetPoint, FrontierPoint, ProfilePoint } from "../api/types";
import { INK, ASSET_DOT, TEXT } from "../lib/palette";
import { dec, pct } from "../lib/format";
import { Axes, ChartTip, leftMargin } from "./ChartParts";
import { linearScale, linearTicks, niceDomain } from "./scale";
import type { Tick } from "./scale";
import { useElementWidth } from "./useElementWidth";

interface FrontierChartProps {
  frontier: FrontierPoint[];
  assets: AssetPoint[];
  profiles: ProfilePoint[];
  /** The recommended portfolio. */
  current: { volatility: number; expectedReturn: number; level: number };
  /** Full ETF names by ticker, for the hover readout. */
  names: Record<string, string>;
}

type Marker =
  | { kind: "asset"; x: number; y: number; title: string; detail: string }
  | { kind: "profile"; x: number; y: number; title: string; detail: string; level: number }
  | { kind: "current"; x: number; y: number; title: string; detail: string };

const MARGIN = { top: 26, right: 18, bottom: 44 };
const HIT_RADIUS_PX = 18;

function buildMarkers(props: FrontierChartProps): Marker[] {
  const { assets, profiles, current, names } = props;
  const assetMarkers: Marker[] = assets.map((a) => ({
    kind: "asset",
    x: a.volatility,
    y: a.return,
    title: a.ticker,
    detail: names[a.ticker] ?? "",
  }));
  const profileMarkers: Marker[] = profiles.map((p) => ({
    kind: "profile",
    x: p.volatility,
    y: p.return,
    title: `Profile ${p.level}: ${p.name}`,
    detail: "Best portfolio found for this level of risk",
    level: p.level,
  }));
  const currentMarker: Marker = {
    kind: "current",
    x: current.volatility,
    y: current.expectedReturn,
    title: "This portfolio",
    detail: `Profile ${current.level}`,
  };
  return [...assetMarkers, ...profileMarkers, currentMarker];
}

/**
 * The efficient frontier: for each level of risk, the highest expected return the optimiser could find.
 *
 * Single ETFs sit below or inside the curve because mixing them diversifies risk.
 * The five profile portfolios and the recommended portfolio are marked on it.
 */
export function FrontierChart(props: FrontierChartProps) {
  const { frontier, assets, profiles, current } = props;
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const [active, setActive] = useState<Marker | null>(null);

  const markers = buildMarkers(props);
  const allX = [...frontier.map((p) => p.volatility), ...markers.map((m) => m.x)];
  const allY = [...frontier.map((p) => p.return), ...markers.map((m) => m.y)];
  const height = width > 0 && width < 520 ? 300 : 400;

  const xDomain = niceDomain(0, Math.max(...allX), 6);
  const yDomain = niceDomain(Math.min(...allY), Math.max(...allY), 5);
  const yTicks: Tick[] = linearTicks(yDomain[0], yDomain[1], 5).map((value) => ({ value, label: pct(value, 0) }));
  const xTicks: Tick[] = linearTicks(xDomain[0], xDomain[1], 6).map((value) => ({ value, label: pct(value, 0) }));
  const left = leftMargin(yTicks);
  const innerWidth = Math.max(0, width - left - MARGIN.right);
  const innerHeight = height - MARGIN.top - MARGIN.bottom;
  const xs = linearScale(xDomain, [0, innerWidth]);
  const ys = linearScale(yDomain, [innerHeight, 0]);

  const isActive = (m: Marker) => active !== null && active.kind === m.kind && active.title === m.title;

  const frontierPath = frontier
    .map((p, i) => `${i === 0 ? "M" : "L"}${xs(p.volatility).toFixed(1)} ${ys(p.return).toFixed(1)}`)
    .join("");

  function onPointerMove(event: PointerEvent<SVGRectElement>): void {
    const box = event.currentTarget.getBoundingClientRect();
    const px = event.clientX - box.left;
    const py = event.clientY - box.top;
    let best: Marker | null = null;
    let bestDistance = HIT_RADIUS_PX;
    for (const marker of markers) {
      const distance = Math.hypot(xs(marker.x) - px, ys(marker.y) - py);
      if (distance <= bestDistance) {
        best = marker;
        bestDistance = distance;
      }
    }
    setActive(best);
  }

  const summary =
    `Efficient frontier from ${pct(Math.min(...frontier.map((p) => p.volatility)))} to ` +
    `${pct(Math.max(...frontier.map((p) => p.volatility)))} volatility, with ${assets.length} single ETFs, ` +
    `${profiles.length} risk profiles and the recommended portfolio marked.`;

  return (
    <figure className="figure">
      <div ref={ref} className="chart" role="img" aria-label={summary}>
        {width > 0 && (
          <svg width={width} height={height} aria-hidden="true">
            <g transform={`translate(${left} ${MARGIN.top})`}>
              <Axes
                innerWidth={innerWidth}
                innerHeight={innerHeight}
                xScale={xs}
                yScale={ys}
                xTicks={xTicks}
                yTicks={yTicks}
                xTitle="Volatility (annual)"
                yTitle="Expected return (annual)"
              />
              <path d={frontierPath} fill="none" stroke={INK} strokeWidth={2} strokeLinejoin="round" />
              {markers
                .filter((m) => m.kind === "asset")
                .map((m) => (
                  <circle key={m.title} cx={xs(m.x)} cy={ys(m.y)} r={isActive(m) ? 5 : 3.5} fill={ASSET_DOT} />
                ))}
              {markers
                .filter((m): m is Extract<Marker, { kind: "profile" }> => m.kind === "profile")
                .map((m) => (
                  <g key={m.title} transform={`translate(${xs(m.x)} ${ys(m.y)})`}>
                    <circle r={isActive(m) ? 6.5 : 5} fill="#FFFFFF" stroke={TEXT} strokeWidth={1.5} />
                    <text className="marker-label" x={8} y={-8}>
                      {m.level}
                    </text>
                  </g>
                ))}
              <g transform={`translate(${xs(current.volatility)} ${ys(current.expectedReturn)})`}>
                <circle r={9} fill="none" stroke={INK} strokeWidth={1} />
                <circle r={5.5} fill={INK} />
              </g>
              <rect
                className="hit-area"
                width={innerWidth}
                height={innerHeight}
                fill="transparent"
                onPointerMove={onPointerMove}
                onPointerDown={onPointerMove}
                onPointerLeave={() => setActive(null)}
                onPointerCancel={() => setActive(null)}
              />
            </g>
          </svg>
        )}
        {active && (
          <ChartTip x={left + xs(active.x)} y={MARGIN.top + ys(active.y) - 12} containerWidth={width}>
            <div className="chart-tip__head">{active.title}</div>
            {active.detail && <div className="chart-tip__sub">{active.detail}</div>}
            <div className="chart-tip__row">
              <span className="chart-tip__label">Volatility</span>
              <span className="chart-tip__value">{pct(active.x)}</span>
            </div>
            <div className="chart-tip__row">
              <span className="chart-tip__label">Expected return</span>
              <span className="chart-tip__value">{pct(active.y)}</span>
            </div>
            {active.kind === "asset" && (
              <div className="chart-tip__row">
                <span className="chart-tip__label">Return per unit of risk</span>
                <span className="chart-tip__value">{dec(active.y / active.x)}</span>
              </div>
            )}
          </ChartTip>
        )}
      </div>
      <figcaption className="legend">
        <span className="legend__item">
          <svg width="18" height="10" aria-hidden="true">
            <line x1="0" x2="18" y1="5" y2="5" stroke={INK} strokeWidth="2" />
          </svg>
          Efficient frontier
        </span>
        <span className="legend__item">
          <svg width="10" height="10" aria-hidden="true">
            <circle cx="5" cy="5" r="3.5" fill={ASSET_DOT} />
          </svg>
          Single ETFs
        </span>
        <span className="legend__item">
          <svg width="12" height="12" aria-hidden="true">
            <circle cx="6" cy="6" r="4.5" fill="#FFFFFF" stroke={TEXT} strokeWidth="1.5" />
          </svg>
          Risk profiles 1 to 5
        </span>
        <span className="legend__item">
          <svg width="14" height="14" aria-hidden="true">
            <circle cx="7" cy="7" r="6" fill="none" stroke={INK} />
            <circle cx="7" cy="7" r="3.5" fill={INK} />
          </svg>
          This portfolio
        </span>
      </figcaption>
    </figure>
  );
}
