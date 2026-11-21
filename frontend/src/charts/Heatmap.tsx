import { useState } from "react";
import { correlationColor } from "../lib/palette";
import { dec } from "../lib/format";
import { useElementWidth } from "./useElementWidth";

interface HeatmapProps {
  tickers: string[];
  matrix: number[][];
}

const LABEL_WIDTH = 46;
const HEADER_HEIGHT = 26;
const MIN_CELL_WIDTH = 36;

/**
 * Correlation matrix as a grid of cells.
 *
 * A correlation near +1 means two ETFs usually move together, so holding both
 * adds little diversification; values near zero or below are what a portfolio
 * wants. Red marks negative, blue positive; the number is printed in each cell.
 * On narrow screens the grid keeps a readable cell size and scrolls inside its own box.
 */
export function Heatmap({ tickers, matrix }: HeatmapProps) {
  const [ref, width] = useElementWidth<HTMLDivElement>();
  const [hover, setHover] = useState<{ row: number; col: number } | null>(null);
  const count = tickers.length;
  const cellWidth = Math.max(MIN_CELL_WIDTH, Math.floor((width - LABEL_WIDTH) / Math.max(1, count)));
  const cellHeight = Math.min(40, Math.max(28, Math.round(cellWidth * 0.62)));
  const gridWidth = LABEL_WIDTH + cellWidth * count;
  const gridHeight = HEADER_HEIGHT + cellHeight * count;

  const readout =
    hover === null
      ? "Hover over a cell to compare two ETFs."
      : `${tickers[hover.row]} and ${tickers[hover.col]}: correlation ${dec(matrix[hover.row][hover.col])}`;

  return (
    <div>
      <p className="heatmap__readout num" aria-live="polite">
        {readout}
      </p>
      <div ref={ref} className="heatmap scroll-x">
        {width > 0 && (
          <svg width={gridWidth} height={gridHeight} role="img" aria-label="Correlation matrix of the fourteen ETFs">
            {tickers.map((ticker, i) => (
              <text
                key={`col-${ticker}`}
                className={`tick-label${hover?.col === i ? " is-strong" : ""}`}
                x={LABEL_WIDTH + cellWidth * i + cellWidth / 2}
                y={HEADER_HEIGHT - 9}
                textAnchor="middle"
              >
                {ticker}
              </text>
            ))}
            {tickers.map((ticker, row) => (
              <g key={`row-${ticker}`} transform={`translate(0 ${HEADER_HEIGHT + cellHeight * row})`}>
                <text
                  className={`tick-label${hover?.row === row ? " is-strong" : ""}`}
                  x={LABEL_WIDTH - 8}
                  y={cellHeight / 2}
                  dy="0.32em"
                  textAnchor="end"
                >
                  {ticker}
                </text>
                {matrix[row].map((value, col) => (
                  <g
                    key={`${ticker}-${tickers[col]}`}
                    transform={`translate(${LABEL_WIDTH + cellWidth * col} 0)`}
                    onPointerEnter={() => setHover({ row, col })}
                    onPointerLeave={() => setHover(null)}
                  >
                    <rect
                      width={cellWidth - 2}
                      height={cellHeight - 2}
                      rx={2}
                      fill={correlationColor(value)}
                      stroke={hover?.row === row && hover.col === col ? "#111111" : "none"}
                    />
                    <text className="cell-label" x={(cellWidth - 2) / 2} y={(cellHeight - 2) / 2} dy="0.34em" textAnchor="middle">
                      {dec(value)}
                    </text>
                  </g>
                ))}
              </g>
            ))}
          </svg>
        )}
      </div>
      <p className="legend legend--scale">
        <span className="legend__item">
          <span className="swatch" style={{ background: correlationColor(-1) }} />
          −1 moves opposite
        </span>
        <span className="legend__item">
          <span className="swatch swatch--outlined" style={{ background: correlationColor(0) }} />
          0 unrelated
        </span>
        <span className="legend__item">
          <span className="swatch" style={{ background: correlationColor(1) }} />
          +1 moves together
        </span>
      </p>
    </div>
  );
}
