import { useEffect, useRef, useState } from "react";
import { ApiError, api, clearPortfolioCache, isAbort } from "../api/client";
import type { DataMeta, MarketAsset, MarketResponse } from "../api/types";
import { Heatmap } from "../charts/Heatmap";
import { LineChart } from "../charts/LineChart";
import { Chip } from "../components/Controls";
import { Notice, RemoteView } from "../components/Feedback";
import { PageHead, Panel, Stat, StatRow, TableWrap, Tag } from "../components/Primitives";
import { useRemote } from "../hooks/useRemote";
import { dec, pct, price, toTime, tone, utcStamp } from "../lib/format";
import { assetLineStyle } from "../lib/palette";

const DEFAULT_ASSETS = ["SPY", "EWH", "AGG", "GLD"];

/**
 * A look at the data the advice is built from: where it came from, how fresh it
 * is, how each ETF has moved, and how closely the ETFs move together.
 */
export function MarketView() {
  const remote = useRemote(api.market, []);
  return (
    <>
      <PageHead
        eyebrow="Data"
        title="Market"
        lead="Daily prices for the 14 ETFs and three US market series, downloaded from Yahoo Finance. Prices can be delayed and are not checked against a second source."
      />
      <RemoteView remote={remote} label="market data">
        {(data) => <MarketBody data={data} onRefreshed={remote.reload} />}
      </RemoteView>
    </>
  );
}

type RefreshState =
  | { phase: "idle" }
  | { phase: "running"; seconds: number }
  | { phase: "done"; previous: string; latest: string }
  | { phase: "failed"; message: string };

/** Runs POST /api/refresh, counting seconds while it works, and keeps the old data if it fails. */
function useRefresh(current: DataMeta, onRefreshed: () => void): [RefreshState, () => void] {
  const [state, setState] = useState<RefreshState>({ phase: "idle" });
  const controller = useRef<AbortController | null>(null);

  useEffect(() => () => controller.current?.abort(), []);

  useEffect(() => {
    if (state.phase !== "running") return undefined;
    const timer = window.setInterval(() => {
      setState((s) => (s.phase === "running" ? { phase: "running", seconds: s.seconds + 1 } : s));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [state.phase]);

  async function start(): Promise<void> {
    controller.current?.abort();
    controller.current = new AbortController();
    setState({ phase: "running", seconds: 0 });
    try {
      const outcome = await api.refresh(controller.current.signal);
      if (outcome.ok) {
        clearPortfolioCache();
        onRefreshed();
        setState({ phase: "done", previous: current.last_date, latest: outcome.meta.last_date });
      } else {
        setState({ phase: "failed", message: outcome.error });
      }
    } catch (failure) {
      if (isAbort(failure)) return;
      setState({ phase: "failed", message: failure instanceof ApiError ? failure.message : "The refresh could not be completed." });
    }
  }

  return [state, () => void start()];
}

function MarketBody({ data, onRefreshed }: { data: MarketResponse; onRefreshed: () => void }) {
  return (
    <div className="stack">
      <DataPanel data={data} onRefreshed={onRefreshed} />
      <AssetsPanel assets={data.assets} />
      <PricesPanel data={data} />
      <Panel
        title="How the ETFs move together"
        note="Correlation of daily returns over the last 252 trading days. A portfolio gains most from holdings that do not move in step."
      >
        <Heatmap tickers={data.correlation.tickers} matrix={data.correlation.matrix} />
      </Panel>
    </div>
  );
}

function DataPanel({ data, onRefreshed }: { data: MarketResponse; onRefreshed: () => void }) {
  const [refresh, start] = useRefresh(data.meta, onRefreshed);
  const running = refresh.phase === "running";
  return (
    <Panel
      title="Data status"
      actions={
        <button type="button" className="btn btn--secondary" onClick={start} disabled={running}>
          {running ? "Refreshing" : "Refresh market data"}
        </button>
      }
    >
      <dl className="definition-list definition-list--inline">
        <div>
          <dt>Latest prices</dt>
          <dd className="num">{data.asof}</dd>
        </div>
        <div>
          <dt>Source</dt>
          <dd>{data.meta.source}</dd>
        </div>
        <div>
          <dt>Downloaded</dt>
          <dd className="num">{utcStamp(data.meta.fetched_at_utc)}</dd>
        </div>
        <div>
          <dt>History</dt>
          <dd className="num">
            {data.meta.first_date} to {data.meta.last_date}
          </dd>
        </div>
      </dl>
      <RefreshMessage state={refresh} keeping={data.meta.last_date} />
      <StatRow>
        <Stat label="Risk-free rate" value={pct(data.macro.risk_free, 2)} hint="3-month US Treasury bill" />
        <Stat label="US 10-year yield" value={pct(data.macro.ten_year, 2)} hint="Treasury note" />
        <Stat label="VIX" value={dec(data.macro.vix, 1)} hint="expected stock-market swings" />
      </StatRow>
    </Panel>
  );
}

function RefreshMessage({ state, keeping }: { state: RefreshState; keeping: string }) {
  if (state.phase === "idle") return null;
  if (state.phase === "running") {
    return (
      <p className="status" role="status">
        Downloading prices from Yahoo Finance. This can take up to a minute. <span className="num">{state.seconds}s</span>
      </p>
    );
  }
  if (state.phase === "done") {
    return (
      <Notice tone="success" title="Market data refreshed">
        <p>
          Latest prices are now <span className="num">{state.latest}</span>
          {state.latest === state.previous ? ", the same date as before: no newer prices were available." : `, up from ${state.previous}.`} Portfolios will be recalculated
          on the new data.
        </p>
      </Notice>
    );
  }
  return (
    <Notice tone="danger" title="Refresh failed">
      <p>
        {state.message} Harbour is still using the data as of <span className="num">{keeping}</span>.
      </p>
    </Notice>
  );
}

function AssetsPanel({ assets }: { assets: MarketAsset[] }) {
  return (
    <Panel title="ETFs" note="Returns use adjusted closing prices, which include dividends. Volatility and drawdown are measured on daily data over the last year.">
      <TableWrap label="ETF prices and recent performance. This table scrolls sideways on narrow screens.">
        <table className="table">
          <thead>
            <tr>
              <th scope="col">Ticker</th>
              <th scope="col">Name</th>
              <th scope="col">Class</th>
              <th scope="col" className="num-col">
                Last price
              </th>
              <th scope="col" className="num-col">
                1 month
              </th>
              <th scope="col" className="num-col">
                1 year
              </th>
              <th scope="col" className="num-col">
                1-year volatility
              </th>
              <th scope="col" className="num-col">
                1-year max drawdown
              </th>
            </tr>
          </thead>
          <tbody>
            {assets.map((a) => (
              <tr key={a.ticker}>
                <th scope="row" className="mono-cell">
                  {a.ticker}
                </th>
                <td>{a.name}</td>
                <td>
                  <Tag>{a.asset_class}</Tag>
                </td>
                <td className="num-col num">{price(a.last_price)}</td>
                <td className={`num-col num ${tone(a.ret_1m)}`}>{pct(a.ret_1m, 1, true)}</td>
                <td className={`num-col num ${tone(a.ret_1y)}`}>{pct(a.ret_1y, 1, true)}</td>
                <td className="num-col num">{pct(a.vol_1y)}</td>
                <td className="num-col num">{pct(a.max_drawdown_1y)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </TableWrap>
    </Panel>
  );
}

/** Prices rebased to 100 so that ETFs with very different price levels can be compared on one axis. */
function PricesPanel({ data }: { data: MarketResponse }) {
  const tickers = data.assets.map((a) => a.ticker).filter((t) => data.history.series[t]);
  const [selected, setSelected] = useState<string[]>(() => DEFAULT_ASSETS.filter((t) => tickers.includes(t)));
  const x = data.history.dates.map(toTime);
  const series = tickers
    .map((ticker, index) => ({ ticker, style: assetLineStyle(index) }))
    .filter(({ ticker }) => selected.includes(ticker))
    .map(({ ticker, style }) => ({
      key: ticker,
      label: ticker,
      color: style.color,
      dash: style.dash,
      values: data.history.series[ticker],
    }));

  return (
    <Panel title="Five-year price history" note="Each line starts at 100, so the chart shows growth, not price level. Adjusted prices include dividends and exclude fees and taxes.">
      <div className="chip-group__row">
        {tickers.map((ticker, index) => (
          <Chip
            key={ticker}
            label={ticker}
            checked={selected.includes(ticker)}
            swatch={assetLineStyle(index)}
            onChange={(on) => setSelected((current) => (on ? [...current, ticker] : current.filter((t) => t !== ticker)))}
          />
        ))}
      </div>
      {series.length === 0 ? (
        <p className="status">Select at least one ETF to draw the chart.</p>
      ) : (
        <LineChart
          x={x}
          xKind="time"
          series={series}
          yFormat={(v) => String(Number(v.toPrecision(4)))}
          xFormat={(t) => new Date(t).toISOString().slice(0, 10)}
          height={340}
          label="Price history of the selected ETFs, rebased to 100 five years ago"
        />
      )}
    </Panel>
  );
}
