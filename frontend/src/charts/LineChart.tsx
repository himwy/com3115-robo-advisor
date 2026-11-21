import { useState } from "react";
import type { KeyboardEvent, PointerEvent } from "react";
import { Axes, ChartTip, leftMargin } from "./ChartParts";
import { linearScale, linearTicks, logScale, logTicks, nearestIndex, niceDomain, timeTicks } from "./scale";
import type { Scale, Tick } from "./scale";
import { useElementWidth } from "./useElementWidth";

export interface ChartSeries {
  key: string;
  label: string;
  color: string;
  values: number[];
  /** SVG stroke-dasharray, used to tell apart series that share a colour family. */
  dash?: string;
  strokeWidth?: number;
  /** Shade the area between the line and `to` with the series colour at low opacity (flat, no gradient). */
  fill?: { to: number; opacity: number };
  /** Kept for the hover readout and the axis range but not drawn, e.g. the outer edges of a fan. */
  hidden?: boolean;
}

/** A shaded region between two series, such as the 5th to 95th percentile of simulated outcomes. */
export interface ChartBand {
  key: string;
  lower: number[];
  upper: number[];
  color: string;
  opacity: number;
}

interface LineChartProps {
  x: number[];
  /** "time" places x as milliseconds since the epoch on a calendar axis; "number" uses the values as they are. */
  xKind: "time" | "number";
  series: ChartSeries[];
  bands?: ChartBand[];
  yScale?: "linear" | "log";
  yFormat: (value: number) => string;
  xFormat: (value: number) => string;
  /** Pin one end of the y axis, for example `{ max: 0 }` for a drawdown chart. */
  yBounds?: { min?: number; max?: number };
  height?: number;
  /** A short description for assistive technology. */
  label: string;
}

const MARGIN = { top: 12, right: 16, bottom: 30 };
const COMPACT_WIDTH = 520;

function usable(value: number, log: boolean): boolean {
  return Number.isFinite(value) && (!log || value > 0);
}

/** Smallest and largest plottable value across every series and band. */
function extent(series: ChartSeries[], bands: ChartBand[], log: boolean): [number, number] {
  let low = Infinity;
  let high = -Infinity;
  const arrays = [...series.map((s) => s.values), ...bands.flatMap((b) => [b.lower, b.upper])];
  for (const values of arrays) {
    for (const value of values) {
      if (!usable(value, log)) continue;
      if (value < low) low = value;
      if (value > high) high = value;
    }
  }
  return low <= high ? [low, high] : [0, 1];
}

function yAxis(
  series: ChartSeries[],
  bands: ChartBand[],
  kind: "linear" | "log",
  bounds: { min?: number; max?: number },
  height: number,
  format: (value: number) => string,
): { domain: [number, number]; ticks: Tick[] } {
  const [low, high] = extent(series, bands, kind === "log");
  let domain: [number, number];
  if (kind === "log") {
    domain = [bounds.min ?? low * 0.97, bounds.max ?? high * 1.03];
  } else {
    const nice = niceDomain(low, high, height > 260 ? 5 : 4);
    domain = [bounds.min ?? nice[0], bounds.max ?? nice[1]];
  }
  const values = kind === "log" ? logTicks(domain[0], domain[1]) : linearTicks(domain[0], domain[1], height > 260 ? 5 : 4);
  return { domain, ticks: values.map((value) => ({ value, label: format(value) })) };
}

/** An SVG path through the points, lifting the pen over gaps and unplottable values. */
function linePath(x: number[], values: number[], xs: Scale, ys: Scale, log: boolean): string {
  let path = "";
  let penDown = false;
  for (let i = 0; i < x.length; i += 1) {
    const value = values[i];
    if (value === undefined || !usable(value, log)) {
      penDown = false;
      continue;
    }
    path += `${penDown ? "L" : "M"}${xs(x[i]).toFixed(1)} ${ys(value).toFixed(1)}`;
    penDown = true;
  }
  return path;
}

function areaPath(x: number[], values: number[], xs: Scale, ys: Scale, baseline: number): string {
  const line = linePath(x, values, xs, ys, false);
  if (line === "") return "";
  const y0 = ys(baseline).toFixed(1);
  return `${line}L${xs(x[x.length - 1]).toFixed(1)} ${y0}L${xs(x[0]).toFixed(1)} ${y0}Z`;
}

function bandPath(x: number[], band: ChartBand, xs: Scale, ys: Scale): string {
  const top = x.map((xv, i) => `${i === 0 ? "M" : "L"}${xs(xv).toFixed(1)} ${ys(band.upper[i]).toFixed(1)}`).join("");
  const bottom = x
    .map((xv, i) => `L${xs(xv).toFixed(1)} ${ys(band.lower[i]).toFixed(1)}`)
    .reverse()
    .join("");
  return `${top}${bottom}Z`;
}

/**
 * A responsive line chart with optional filled areas and bands.
 *
 * It serves every time-series view: growth of HK$1 (linear or log), drawdowns,
 * rebased prices, predicted against actual volatility, and the projection fan.
 * Hovering, touching or using the arrow keys shows the values of every series
 * at the nearest point on one flat readout.
 */
export function LineChart({
  x,
  xKind,
  series,
  bands = [],
  yScale = "linear",
  yFormat,
  xFormat,
  yBounds = {},
  height = 320,
  label,
}: LineChartProps) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const [active, setActive] = useState<number | null>(null);
  if (x.length < 2) return <p className="muted">There is not enough data to draw this chart.</p>;

  const log = yScale === "log";
  const chartHeight = width > 0 && width < COMPACT_WIDTH ? Math.round(height * 0.75) : height;

  const axis = yAxis(series, bands, yScale, yBounds, chartHeight, yFormat);
  const left = leftMargin(axis.ticks);
  const innerWidth = Math.max(0, width - left - MARGIN.right);
  const innerHeight = chartHeight - MARGIN.top - MARGIN.bottom;

  const xs = linearScale([x[0], x[x.length - 1]], [0, innerWidth]);
  const ys = (log ? logScale : linearScale)(axis.domain, [innerHeight, 0]);
  const xTicks: Tick[] =
    xKind === "time"
      ? timeTicks(x[0], x[x.length - 1], Math.max(2, Math.floor(innerWidth / 70)))
      : x.map((value) => ({ value, label: String(value) }));

  const rows =
    active === null
      ? []
      : series
          .map((s) => ({ s, value: s.values[active] }))
          .filter((row) => usable(row.value, log))
          .sort((a, b) => b.value - a.value);

  function onPointerMove(event: PointerEvent<SVGRectElement>): void {
    const box = event.currentTarget.getBoundingClientRect();
    setActive(nearestIndex(x, xs.invert(event.clientX - box.left)));
  }

  function onKeyDown(event: KeyboardEvent<HTMLDivElement>): void {
    const last = x.length - 1;
    const moves: Record<string, number> = { ArrowLeft: (active ?? last) - 1, ArrowRight: (active ?? 0) + 1, Home: 0, End: last };
    const next = moves[event.key];
    if (next !== undefined) {
      event.preventDefault();
      setActive(Math.min(last, Math.max(0, next)));
    } else if (event.key === "Escape") {
      setActive(null);
    }
  }

  const readout =
    active === null ? "" : `${xFormat(x[active])}. ${rows.map((row) => `${row.s.label} ${yFormat(row.value)}`).join(", ")}.`;

  return (
    <div
      ref={ref}
      className="chart"
      tabIndex={0}
      role="group"
      aria-label={`${label}. Use the left and right arrow keys to read values.`}
      onKeyDown={onKeyDown}
      onBlur={() => setActive(null)}
    >
      {width > 0 && (
        <svg width={width} height={chartHeight} aria-hidden="true">
          <g transform={`translate(${left} ${MARGIN.top})`}>
            <Axes innerWidth={innerWidth} innerHeight={innerHeight} xScale={xs} yScale={ys} xTicks={xTicks} yTicks={axis.ticks} />
            {bands.map((band) => (
              <path key={band.key} d={bandPath(x, band, xs, ys)} fill={band.color} fillOpacity={band.opacity} />
            ))}
            {series.map((s) =>
              s.fill ? (
                <path key={`${s.key}-fill`} d={areaPath(x, s.values, xs, ys, s.fill.to)} fill={s.color} fillOpacity={s.fill.opacity} />
              ) : null,
            )}
            {series
              .filter((s) => !s.hidden)
              .map((s) => (
                <path
                  key={s.key}
                  d={linePath(x, s.values, xs, ys, log)}
                  fill="none"
                  stroke={s.color}
                  strokeWidth={s.strokeWidth ?? 1.5}
                  strokeDasharray={s.dash}
                  strokeLinejoin="round"
                />
              ))}
            {active !== null && (
              <g>
                <line className="cursor-line" x1={xs(x[active])} x2={xs(x[active])} y1={0} y2={innerHeight} />
                {rows
                  .filter((row) => !row.s.hidden)
                  .map((row) => (
                    <circle key={row.s.key} cx={xs(x[active])} cy={ys(row.value)} r={3.5} fill={row.s.color} className="cursor-dot" />
                  ))}
              </g>
            )}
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
      {active !== null && rows.length > 0 && (
        <ChartTip x={left + xs(x[active])} y={MARGIN.top + 4} containerWidth={width}>
          <div className="chart-tip__head">{xFormat(x[active])}</div>
          {rows.map((row) => (
            <div key={row.s.key} className="chart-tip__row">
              <svg width="14" height="8" aria-hidden="true">
                <line x1="0" x2="14" y1="4" y2="4" stroke={row.s.color} strokeWidth="2" strokeDasharray={row.s.dash} />
              </svg>
              <span className="chart-tip__label">{row.s.label}</span>
              <span className="chart-tip__value">{yFormat(row.value)}</span>
            </div>
          ))}
        </ChartTip>
      )}
      <p className="sr-only" aria-live="polite">
        {readout}
      </p>
    </div>
  );
}
