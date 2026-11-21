import { useState } from "react";
import type { FormEvent } from "react";
import { fetchPortfolio } from "../api/client";
import type { PortfolioResponse } from "../api/types";
import { Notice, RemoteView } from "../components/Feedback";
import { Segmented } from "../components/Controls";
import { PageHead, Panel, Stat, StatRow } from "../components/Primitives";
import { activeLevel } from "../hooks/useProfileState";
import type { ProfileStore } from "../hooks/useProfileState";
import { useRemote } from "../hooks/useRemote";
import { dec, groupDigits, hkd, parseAmount, pct, utcStamp } from "../lib/format";
import { navigateTo } from "../nav";
import { BlackLittermanPanel, ClassAllocationPanel, HoldingsPanel } from "./portfolio/HoldingsPanels";
import { FrontierPanel, ProjectionPanel } from "./portfolio/ChartPanels";
import { OverlayPanel } from "./portfolio/OverlayPanel";

const DEFAULT_AMOUNT = 100_000;
/** The weight on the model's return forecasts that Harbour recommends; it mirrors `VIEW_CONFIDENCE` in the backend configuration. */
const DEFAULT_CONFIDENCE = 0.25;
const MAX_AMOUNT = 1_000_000_000;

const LEVELS = [
  { value: 1, label: "1 Conservative" },
  { value: 2, label: "2 Mod. conservative" },
  { value: 3, label: "3 Balanced" },
  { value: 4, label: "4 Growth" },
  { value: 5, label: "5 Aggressive" },
];

const CONFIDENCES = [
  { value: 0, label: "0%" },
  { value: 0.25, label: "25%" },
  { value: 0.5, label: "50%" },
  { value: 1, label: "100%" },
];

/**
 * The recommended portfolio for a risk level.
 *
 * The level and the amount are inputs; the optimiser answers with weights,
 * expected risk and return, and a simulated ten-year range. The weight given to
 * the model's return forecasts is a sensitivity control: it shows how much the
 * answer depends on the forecasts, and any value other than the recommended one
 * is labelled as a non-standard run.
 */
export function PortfolioView({ store }: { store: ProfileStore }) {
  const suitable = store.state.demoLevel === null ? (store.state.result?.level ?? null) : null;
  const [level, setLevel] = useState(activeLevel(store.state) ?? 3);
  const [amount, setAmount] = useState(DEFAULT_AMOUNT);
  const [confidence, setConfidence] = useState(DEFAULT_CONFIDENCE);

  // A level taken from the questionnaire is linked to that assessment in the audit log; a level picked by hand is not.
  const profileId = store.state.demoLevel === null ? (store.state.result?.profile_id ?? null) : null;

  const remote = useRemote(
    (signal) => fetchPortfolio({ level, amount, target_vol: null, view_confidence: confidence, profile_id: profileId }, signal),
    [level, amount, confidence, profileId],
  );

  return (
    <>
      <PageHead
        eyebrow="Step 2"
        title="Portfolio"
        lead="A long-only mix of 14 ETFs, sized to match the volatility of your risk level. Change the inputs and the figures update."
      />
      <LevelNotice level={level} suitable={suitable} hasSelection={activeLevel(store.state) !== null} onReset={() => suitable !== null && setLevel(suitable)} />
      <Inputs
        level={level}
        onLevel={setLevel}
        amount={amount}
        onAmount={setAmount}
        confidence={confidence}
        onConfidence={setConfidence}
      />
      {confidence !== DEFAULT_CONFIDENCE && (
        <Notice tone="neutral">
          <p>This is not Harbour&apos;s recommendation; it is recorded as a non-standard run.</p>
        </Notice>
      )}
      <RemoteView remote={remote} label="the portfolio">
        {(portfolio) => <PortfolioBody portfolio={portfolio} />}
      </RemoteView>
    </>
  );
}

interface LevelNoticeProps {
  level: number;
  /** The level from a completed questionnaire, or null if there is none (or a demonstration level is in use). */
  suitable: number | null;
  hasSelection: boolean;
  onReset: () => void;
}

/** Says where the level on screen comes from, and warns when it is above the level the questionnaire allows. */
function LevelNotice({ level, suitable, hasSelection, onReset }: LevelNoticeProps) {
  if (suitable !== null && level > suitable) {
    return (
      <Notice tone="caution" title="Above your suitable level">
        <p>
          Your questionnaire result is level <span className="num">{suitable}</span>. You are viewing level <span className="num">{level}</span> for comparison only.{" "}
          <button type="button" className="link-button" onClick={onReset}>
            Go back to level {suitable}
          </button>
        </p>
      </Notice>
    );
  }
  if (!hasSelection) {
    return (
      <Notice tone="info" title="No risk profile yet">
        <p>
          This view opens on level 3 as an example.{" "}
          <button type="button" className="link-button" onClick={() => navigateTo("profile")}>
            Answer the questionnaire
          </button>{" "}
          to find the level that suits you.
        </p>
      </Notice>
    );
  }
  return null;
}

interface InputsProps {
  level: number;
  onLevel: (level: number) => void;
  amount: number;
  onAmount: (amount: number) => void;
  confidence: number;
  onConfidence: (confidence: number) => void;
}

function Inputs({ level, onLevel, amount, onAmount, confidence, onConfidence }: InputsProps) {
  const [text, setText] = useState(groupDigits(amount));
  const [problem, setProblem] = useState<string | null>(null);

  /** Applies the typed amount if it is a sensible number; otherwise says why not and keeps the last good one. */
  function commit(): void {
    const parsed = parseAmount(text);
    if (parsed === null || parsed <= 0 || parsed > MAX_AMOUNT) {
      setProblem(`Enter an amount between HK$1 and ${hkd(MAX_AMOUNT)}.`);
      return;
    }
    setProblem(null);
    setText(groupDigits(parsed));
    if (Math.round(parsed) !== amount) onAmount(Math.round(parsed));
  }

  function submit(event: FormEvent): void {
    event.preventDefault();
    commit();
  }

  return (
    <Panel>
      <div className="inputs">
        <Segmented name="risk-level" legend="Risk level" showLegend value={level} options={LEVELS} onChange={onLevel} />
        <form className="field" onSubmit={submit} noValidate>
          <label className="field-label" htmlFor="amount">
            Amount to invest
          </label>
          <div className="amount-input">
            <span className="amount-input__unit num" aria-hidden="true">
              HK$
            </span>
            <input
              id="amount"
              className="input num"
              inputMode="numeric"
              autoComplete="off"
              value={text}
              onChange={(event) => setText(event.target.value)}
              onBlur={commit}
              aria-invalid={problem !== null}
              aria-describedby={problem ? "amount-problem" : undefined}
            />
          </div>
          {problem && (
            <p id="amount-problem" className="field-error">
              {problem}
            </p>
          )}
        </form>
        <div className="field">
          <Segmented
            name="view-confidence"
            legend={`Sensitivity: weight given to the model's return forecasts (the recommendation uses ${pct(DEFAULT_CONFIDENCE, 0)})`}
            showLegend
            value={confidence}
            options={CONFIDENCES}
            onChange={onConfidence}
          />
          <p className="field-help">0% ignores the forecasts and relies on market-implied returns; 100% relies on them in full. Use it to see how much the answer depends on the forecasts.</p>
        </div>
      </div>
    </Panel>
  );
}

function PortfolioBody({ portfolio }: { portfolio: PortfolioResponse }) {
  return (
    <div className="stack">
      <Panel
        title={`${portfolio.profile_name} portfolio`}
        note={
          <>
            Prices as of <span className="num">{portfolio.asof}</span>. Target volatility <span className="num">{pct(portfolio.target_vol, 0)}</span> a year.
          </>
        }
      >
        <StatRow>
          <Stat label="Expected return" value={pct(portfolio.expected_return)} hint="a year, a model estimate" />
          <Stat label="Volatility" value={pct(portfolio.volatility)} hint="a year, the usual size of swings" />
          <Stat label="Sharpe ratio" value={dec(portfolio.sharpe)} hint="return above cash per unit of risk" />
          <Stat label="Risk-free rate" value={pct(portfolio.risk_free)} hint="3-month US Treasury bill" />
        </StatRow>
      </Panel>

      <OverlayPanel portfolio={portfolio} />
      <HoldingsPanel portfolio={portfolio} />
      <ClassAllocationPanel byClass={portfolio.by_class} />
      <FrontierPanel portfolio={portfolio} />
      <BlackLittermanPanel portfolio={portfolio} />
      <ProjectionPanel portfolio={portfolio} />

      <Panel title="Method notes">
        <dl className="definition-list">
          <div>
            <dt>Risk model</dt>
            <dd>{portfolio.method.covariance}</dd>
          </div>
          <div>
            <dt>Expected returns</dt>
            <dd>{portfolio.method.expected_returns}</dd>
          </div>
          <div>
            <dt>Weight on the return forecasts</dt>
            <dd className="num">{pct(portfolio.method.view_confidence, 0)}</dd>
          </div>
          <div>
            <dt>Skill of the return forecasts (IC)</dt>
            <dd className="num">{dec(portfolio.method.view_skill_ic, 3)}</dd>
          </div>
          <div>
            <dt>Uncertainty of market-implied returns (tau)</dt>
            <dd className="num">{dec(portfolio.method.tau)}</dd>
          </div>
          <div>
            <dt>Risk aversion</dt>
            <dd className="num">{dec(portfolio.method.risk_aversion, 1)}</dd>
          </div>
          <div>
            <dt>Largest allowed holding</dt>
            <dd className="num">{pct(portfolio.method.max_weight, 0)}</dd>
          </div>
          <div>
            <dt>Rebalancing band</dt>
            <dd>
              A held portfolio is traded back to target only when some ETF is more than{" "}
              <span className="num">{Math.round(portfolio.method.rebalance_band * 100)}</span> percentage points away from it. A new recommendation is not banded.
            </dd>
          </div>
          <div>
            <dt>Currency</dt>
            <dd>Amounts are shown in HK dollars. The ETFs are priced in US dollars, and the HK dollar peg is assumed to hold.</dd>
          </div>
        </dl>
        <p className="audit num">
          Recorded for audit: {portfolio.advice_id} at {utcStamp(portfolio.timestamp_utc)}, model version {portfolio.method.model_version}
        </p>
      </Panel>
    </div>
  );
}
