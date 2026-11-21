import type { ReactNode } from "react";
import type { Scale, Tick } from "./scale";

/** Tick labels are set in the monospace face at this size; used to estimate the room the y axis needs. */
const TICK_FONT_PX = 11;
const MONO_CHAR_PX = TICK_FONT_PX * 0.6;

/** Width of the left margin needed to fit the longest y tick label. */
export function leftMargin(yTicks: Tick[]): number {
  const longest = yTicks.reduce((max, tick) => Math.max(max, tick.label.length), 0);
  return Math.ceil(longest * MONO_CHAR_PX) + 14;
}

interface AxesProps {
  innerWidth: number;
  innerHeight: number;
  xScale: Scale;
  yScale: Scale;
  xTicks: Tick[];
  yTicks: Tick[];
  xTitle?: string;
  yTitle?: string;
}

/**
 * Hairline left and bottom axes with short tick marks and monospace labels.
 * There is deliberately no grid: values are read from the hover readout.
 * Draw it inside a group already translated to the plot origin.
 */
export function Axes({ innerWidth, innerHeight, xScale, yScale, xTicks, yTicks, xTitle, yTitle }: AxesProps) {
  return (
    <g className="axes">
      <line className="axis-line" x1={0} y1={0} x2={0} y2={innerHeight} />
      <line className="axis-line" x1={0} y1={innerHeight} x2={innerWidth} y2={innerHeight} />
      {yTicks.map((tick) => (
        <g key={`y${tick.value}`} transform={`translate(0 ${yScale(tick.value)})`}>
          <line className="axis-line" x1={-4} x2={0} />
          <text className="tick-label" x={-8} dy="0.32em" textAnchor="end">
            {tick.label}
          </text>
        </g>
      ))}
      {xTicks.map((tick) => (
        <g key={`x${tick.value}`} transform={`translate(${xScale(tick.value)} ${innerHeight})`}>
          <line className="axis-line" y1={0} y2={4} />
          <text className="tick-label" y={18} textAnchor="middle">
            {tick.label}
          </text>
        </g>
      ))}
      {xTitle && (
        <text className="axis-title" x={innerWidth} y={innerHeight + 34} textAnchor="end">
          {xTitle}
        </text>
      )}
      {yTitle && (
        <text className="axis-title" x={0} y={-10} textAnchor="start">
          {yTitle}
        </text>
      )}
    </g>
  );
}

interface TipProps {
  /** Pointer position in pixels, relative to the chart container. */
  x: number;
  y: number;
  /** Container width, used to flip the box to the left of the pointer near the right edge. */
  containerWidth: number;
  children: ReactNode;
}

/** A flat, bordered readout that follows the pointer. It never intercepts pointer events. */
export function ChartTip({ x, y, containerWidth, children }: TipProps) {
  const flip = x > containerWidth * 0.58;
  return (
    <div
      className="chart-tip"
      style={{ left: x, top: Math.max(0, y), transform: `translate(${flip ? "calc(-100% - 14px)" : "14px"}, 0)` }}
    >
      {children}
    </div>
  );
}
