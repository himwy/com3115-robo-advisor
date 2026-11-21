import { useMemo, useState } from "react";
import { api } from "../api/client";
import type { BacktestResponse, Strategy, StrategyGroup } from "../api/types";
import { LineChart } from "../charts/LineChart";
import type { ChartSeries } from "../charts/LineChart";
import { Chip, Segmented } from "../components/Controls";
import { RemoteView } from "../components/Feedback";
import { PageHead, Panel } from "../components/Primitives";
import { useRemote } from "../hooks/useRemote";
import { multipleTick, pct, toTime } from "../lib/format";
import { LOSS_LINE, strategyStyle } from "../lib/palette";
import { GROUP_LABELS, MetricsPanel, ModelChoicePanel, RiskTargetPanel, StrategyPanel } from "./backtest/BacktestTables";
import { DesignStoryPanel, IngredientsPanel, SkillPanel } from "./backtest/DesignPanels";

const DEFAULT_SELECTION = ["robo_3", "sixty_forty", "equal_weight"];
const GROUPS: StrategyGroup[] = ["robo", "benchmark", "ablation"];

/**
 * The walk-forward backtest.
 *
 * Walk-forward means that at every month-end the portfolio is rebuilt using
 * only data that existed on that day, then held for a month. That is the
 * closest a historical test gets to what an investor could actually have done.
 */
export function BacktestView() {
  const remote = useRemote(api.backtest, []);
  return (
    <>
      <PageHead
        eyebrow="Evidence"
        title="Backtest"
        lead="How each method would have behaved month by month, using only information available at the time. Past performance and backtests do not predict future results."
      />
      <RemoteView remote={remote} label="the backtest">
        {(data) => <BacktestBody data={data} />}
      </RemoteView>
    </>
  );
}

function BacktestBody({ data }: { data: BacktestResponse }) {
  const [selected, setSelected] = useState<string[]>(() =>
    DEFAULT_SELECTION.filter((key) => data.strategies.some((s) => s.key === key)),
  );
  const [log, setLog] = useState(false);
  const [focusKey, setFocusKey] = useState("robo_3");
  const x = useMemo(() => data.dates.map(toTime), [data.dates]);

  const chosen = GROUPS.flatMap((group) => data.strategies.filter((s) => s.group === group && selected.includes(s.key)));
  const focus = chosen.find((s) => s.key === focusKey) ?? chosen.find((s) => s.group === "robo") ?? chosen[0];

  function toggle(key: string, on: boolean): void {
    setSelected((current) => (on ? [...current, key] : current.filter((k) => k !== key)));
  }

  return (
    <div className="stack">
      <Panel
        title="Growth of HK$1"
        note={`${data.start} to ${data.end}, checked monthly, after ${data.cost_bps} basis points of cost on every unit traded. Harbour trades only when a holding is more than ${Math.round(data.rebalance_band * 100)} percentage points from its target; the benchmarks trade fully every month.`}
        actions={
          <Segmented
            name="axis-scale"
            legend="Vertical scale"
            value={log ? "log" : "linear"}
            options={[
              { value: "linear", label: "Linear" },
              { value: "log", label: "Log" },
            ]}
            onChange={(value) => setLog(value === "log")}
          />
        }
      >
        <StrategyChips strategies={data.strategies} selected={selected} onToggle={toggle} />
        {chosen.length === 0 ? (
          <p className="status">Select at least one strategy to draw the chart.</p>
        ) : (
          <LineChart
            x={x}
            xKind="time"
            series={chosen.map(growthSeries)}
            yScale={log ? "log" : "linear"}
            yFormat={multipleTick}
            xFormat={(t) => new Date(t).toISOString().slice(0, 10)}
            height={360}
            label="Growth of HK$1 for the selected strategies"
          />
        )}
        <p className="panel__foot">
          {log
            ? "On a log scale equal vertical distances are equal percentage changes, so steady growth looks like a straight line."
            : "On a linear scale a rise from 2x to 3x looks the same as 1x to 2x, though it is a smaller percentage gain."}
        </p>
      </Panel>

      <Panel
        title="Drawdowns"
        note="How far each strategy sat below its previous peak. Deeper and longer is harder to hold through."
        actions={
          chosen.length > 1 && focus ? (
            <label className="inline-select">
              <span className="field-label">Highlight</span>
              <select className="select select--small" value={focus.key} onChange={(event) => setFocusKey(event.target.value)}>
                {chosen.map((s) => (
                  <option key={s.key} value={s.key}>
                    {s.label}
                  </option>
                ))}
              </select>
            </label>
          ) : undefined
        }
      >
        {focus ? (
          <>
            <LineChart
              x={x}
              xKind="time"
              series={drawdownSeries(chosen, focus)}
              yFormat={(v) => pct(v, 0)}
              xFormat={(t) => new Date(t).toISOString().slice(0, 10)}
              yBounds={{ max: 0 }}
              height={260}
              label={`Drawdown of ${focus.label} compared with the other selected strategies`}
            />
            <p className="panel__foot">
              Worst fall for {focus.label}: <span className="num">{pct(focus.metrics.max_drawdown)}</span>.
            </p>
          </>
        ) : (
          <p className="status">Select at least one strategy to draw the chart.</p>
        )}
      </Panel>

      <MetricsPanel strategies={data.strategies} />
      <StrategyPanel strategies={data.strategies} />
      <RiskTargetPanel data={data} />
      <DesignStoryPanel data={data} />
      <IngredientsPanel data={data} />
      <SkillPanel path={data.view_skill} />
      <ModelChoicePanel choices={data.model_selection} />
    </div>
  );
}

interface StrategyChipsProps {
  strategies: Strategy[];
  selected: string[];
  onToggle: (key: string, on: boolean) => void;
}

/** Toggles for every strategy, grouped as Harbour profiles, benchmarks and ablations. */
function StrategyChips({ strategies, selected, onToggle }: StrategyChipsProps) {
  return (
    <div className="chip-groups">
      {GROUPS.map((group) => {
        const members = strategies.filter((s) => s.group === group);
        if (members.length === 0) return null;
        return (
          <div key={group} className="chip-group" role="group" aria-label={GROUP_LABELS[group]}>
            <span className="chip-group__label">{GROUP_LABELS[group]}</span>
            <div className="chip-group__row">
              {members.map((s) => (
                <Chip key={s.key} label={s.label} checked={selected.includes(s.key)} swatch={strategyStyle(s.key)} onChange={(on) => onToggle(s.key, on)} />
              ))}
            </div>
          </div>
        );
      })}
    </div>
  );
}

function growthSeries(strategy: Strategy): ChartSeries {
  const style = strategyStyle(strategy.key);
  return {
    key: strategy.key,
    label: strategy.label,
    color: style.color,
    dash: style.dash,
    strokeWidth: strategy.key === "robo_3" ? 2.25 : 1.5,
    values: strategy.equity,
  };
}

/** The highlighted strategy as a muted-red area; the others as plain lines in their usual colours. */
function drawdownSeries(chosen: Strategy[], focus: Strategy): ChartSeries[] {
  const others = chosen.filter((s) => s.key !== focus.key).map((s) => ({ ...growthSeries(s), values: s.drawdown, strokeWidth: 1.25 }));
  const highlighted: ChartSeries = {
    key: focus.key,
    label: focus.label,
    color: LOSS_LINE,
    values: focus.drawdown,
    strokeWidth: 1.5,
    fill: { to: 0, opacity: 0.12 },
  };
  return [...others, highlighted];
}
