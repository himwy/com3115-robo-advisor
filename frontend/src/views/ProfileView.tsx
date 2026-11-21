import { useState } from "react";
import type { FormEvent } from "react";
import { ApiError, api } from "../api/client";
import type { Answers, Dimension, ProfileResult, QuestionnaireResponse, Question, RiskProfile } from "../api/types";
import { Notice, RemoteView } from "../components/Feedback";
import { PageHead, Panel, Tag, ThinBar } from "../components/Primitives";
import type { ProfileStore } from "../hooks/useProfileState";
import { useRemote } from "../hooks/useRemote";
import { dec, pct } from "../lib/format";
import { navigateTo } from "../nav";

const DIMENSION_COPY: Record<Dimension, { title: string; note: string }> = {
  capacity: {
    title: "Your finances",
    note: "Capacity for loss: how large a fall you could absorb without hardship.",
  },
  willingness: {
    title: "Your attitude to risk",
    note: "Willingness: how you expect to feel, and act, when markets fall.",
  },
};

interface Group {
  dimension: Dimension;
  questions: { question: Question; number: number }[];
}

/** Groups questions by dimension, keeping the order they arrive in and numbering them 1 to n across groups. */
function groupQuestions(questions: Question[]): Group[] {
  const groups: Group[] = [];
  let number = 0;
  for (const dimension of [...new Set(questions.map((q) => q.dimension))]) {
    const members = questions.filter((q) => q.dimension === dimension);
    groups.push({ dimension, questions: members.map((question) => ({ question, number: (number += 1) })) });
  }
  return groups;
}

/** Keeps only answers that match a current question and one of its options. */
function validAnswers(questions: Question[], answers: Answers): Answers {
  const kept: Answers = {};
  for (const q of questions) {
    const value = answers[q.id];
    if (value !== undefined && q.options.some((o) => o.value === value)) kept[q.id] = value;
  }
  return kept;
}

/**
 * The suitability questionnaire and its result.
 *
 * Suitability has two halves. Capacity is what a person can afford to lose;
 * willingness is what they are prepared to accept. The lower of the two sets
 * the risk level, because a portfolio must be both affordable and tolerable.
 */
export function ProfileView({ store }: { store: ProfileStore }) {
  const questionnaire = useRemote(api.questionnaire, []);
  return (
    <>
      <PageHead
        eyebrow="Step 1"
        title="Risk profile"
        lead="Nine questions set the highest level of risk that suits your situation. The lower of two scores applies: your capacity to absorb losses and your willingness to accept them."
      />
      <RemoteView remote={questionnaire} label="the questionnaire">
        {(data) => <ProfileBody data={data} store={store} />}
      </RemoteView>
    </>
  );
}

function ProfileBody({ data, store }: { data: QuestionnaireResponse; store: ProfileStore }) {
  const [editing, setEditing] = useState(store.state.result === null);
  const result = store.state.result;

  return (
    <>
      {store.state.demoLevel !== null && (
        <DemoNotice profiles={data.profiles} level={store.state.demoLevel} onClear={() => store.setDemoLevel(null)} />
      )}
      {result && !editing ? (
        <ResultPanel result={result} onEdit={() => setEditing(true)} />
      ) : (
        <QuestionForm
          questions={data.questions}
          store={store}
          onScored={() => {
            setEditing(false);
            window.scrollTo({ top: 0 });
          }}
        />
      )}
      <DemoPicker profiles={data.profiles} store={store} />
    </>
  );
}

interface QuestionFormProps {
  questions: Question[];
  store: ProfileStore;
  onScored: () => void;
}

function QuestionForm({ questions, store, onScored }: QuestionFormProps) {
  const [answers, setAnswers] = useState<Answers>(() => validAnswers(questions, store.state.answers));
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const answered = Object.keys(answers).length;
  const complete = answered === questions.length;

  function choose(id: string, value: number): void {
    const next = { ...answers, [id]: value };
    setAnswers(next);
    store.setAnswers(next);
  }

  async function submit(event: FormEvent): Promise<void> {
    event.preventDefault();
    if (!complete || submitting) return;
    setSubmitting(true);
    setError(null);
    try {
      const result = await api.profile({ answers });
      store.setResult(result, answers);
      onScored();
    } catch (failure) {
      setError(failure instanceof ApiError ? failure.message : "The answers could not be scored. Please try again.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form onSubmit={submit} noValidate>
      {groupQuestions(questions).map((group) => (
        <section key={group.dimension} className="question-group">
          <h2 className="group-title">{DIMENSION_COPY[group.dimension].title}</h2>
          <p className="group-note">{DIMENSION_COPY[group.dimension].note}</p>
          {group.questions.map(({ question, number }) => (
            <QuestionField key={question.id} question={question} number={number} value={answers[question.id]} onChoose={choose} />
          ))}
        </section>
      ))}
      <div className="form-footer">
        <button type="submit" className="btn btn--primary" disabled={!complete || submitting}>
          {submitting ? "Scoring" : "See my risk profile"}
        </button>
        <p className="num form-footer__count" role="status">
          {answered} of {questions.length} answered
        </p>
      </div>
      {error && (
        <Notice tone="danger" title="The answers could not be scored">
          {error}
        </Notice>
      )}
    </form>
  );
}

interface QuestionFieldProps {
  question: Question;
  number: number;
  value: number | undefined;
  onChoose: (id: string, value: number) => void;
}

function QuestionField({ question, number, value, onChoose }: QuestionFieldProps) {
  const helpId = `${question.id}-help`;
  return (
    <fieldset className="question" aria-describedby={question.help ? helpId : undefined}>
      <legend className="question__legend">
        <span className="question__number num">{number}</span>
        {question.text}
      </legend>
      {question.help && (
        <p id={helpId} className="question__help">
          {question.help}
        </p>
      )}
      <div className="options">
        {question.options.map((option) => (
          <label key={option.value} className="option">
            <input
              type="radio"
              className="sr-only"
              name={question.id}
              value={option.value}
              checked={value === option.value}
              onChange={() => onChoose(question.id, option.value)}
            />
            <span className="option__mark" aria-hidden="true" />
            <span className="option__label">{option.label}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

interface ScoreRowProps {
  label: string;
  score: number;
  level: number;
  sets: boolean;
}

/** One dimension's score on a 0 to 100 track, with ticks where each risk level begins. */
function ScoreRow({ label, score, level, sets }: ScoreRowProps) {
  return (
    <div className="score-row">
      <div className="score-row__head">
        <span className="score-row__label">{label}</span>
        <span className="num score-row__value">
          {dec(score, 0)} of 100, level {level}
        </span>
        {sets && <Tag tone="blue">Sets your limit</Tag>}
      </div>
      <div className="score-bar">
        <ThinBar value={score / 100} tone={sets ? "ink" : "muted"} />
        {[20, 40, 60, 80].map((tick) => (
          <span key={tick} className="score-bar__tick" style={{ left: `${tick}%` }} />
        ))}
      </div>
    </div>
  );
}

function ResultPanel({ result, onEdit }: { result: ProfileResult; onEdit: () => void }) {
  const { profile, capacity, willingness, binding } = result;
  return (
    <div className="result">
      <Panel>
        <p className="eyebrow">Your risk profile</p>
        <h2 className="result__name">{profile.name}</h2>
        <p className="result__meta num">
          Level {profile.level} of 5, target volatility {pct(profile.target_vol, 0)} a year
        </p>
        <p className="result__text">{profile.description}</p>
        {profile.typical_mix && <p className="result__mix">Typical mix: {profile.typical_mix}</p>}

        <div className="scores">
          <ScoreRow label="Capacity for loss" score={capacity.score} level={capacity.level} sets={binding === "capacity" || binding === "both"} />
          <ScoreRow
            label="Willingness to take risk"
            score={willingness.score}
            level={willingness.level}
            sets={binding === "willingness" || binding === "both"}
          />
        </div>
        {binding === "rule" && (
          <p className="result__rule">A rule below, not the two scores, set the final level.</p>
        )}
      </Panel>

      {result.caps_applied.length > 0 && (
        <Notice tone="danger" title="Limits applied to your profile">
          <ul className="plain-list">
            {result.caps_applied.map((cap) => (
              <li key={cap}>{cap}</li>
            ))}
          </ul>
        </Notice>
      )}
      {result.warnings.length > 0 && (
        <Notice tone="caution" title="Points to check">
          <ul className="plain-list">
            {result.warnings.map((warning) => (
              <li key={warning}>{warning}</li>
            ))}
          </ul>
        </Notice>
      )}

      <Panel title="How this was worked out">
        <ul className="plain-list plain-list--spaced">
          {result.reasons.map((reason) => (
            <li key={reason}>{reason}</li>
          ))}
        </ul>
      </Panel>

      <div className="actions">
        <button type="button" className="btn btn--primary" onClick={() => navigateTo("portfolio")}>
          View portfolio
        </button>
        <button type="button" className="btn btn--secondary" onClick={onEdit}>
          Change my answers
        </button>
      </div>
      <p className="fine-print">
        This result is a screening tool for a classroom prototype. It is not a regulated suitability assessment.
      </p>
    </div>
  );
}

function DemoNotice({ profiles, level, onClear }: { profiles: RiskProfile[]; level: number; onClear: () => void }) {
  const name = profiles.find((p) => p.level === level)?.name ?? `level ${level}`;
  return (
    <Notice tone="info" title="Demonstration profile in use">
      <p>
        The portfolio view is using {name}, chosen without the questionnaire. This is not a suitability assessment.{" "}
        <button type="button" className="link-button" onClick={onClear}>
          Stop using it
        </button>
      </p>
    </Notice>
  );
}

function DemoPicker({ profiles, store }: { profiles: RiskProfile[]; store: ProfileStore }) {
  const [level, setLevel] = useState(store.state.demoLevel ?? 3);
  return (
    <details className="demo">
      <summary>Skip and pick a profile</summary>
      <div className="demo__body">
        <p className="demo__text">For demonstrations only. A level chosen here is not checked against your circumstances.</p>
        <div className="demo__row">
          <label className="sr-only" htmlFor="demo-level">
            Demonstration profile
          </label>
          <select id="demo-level" className="select" value={level} onChange={(event) => setLevel(Number(event.target.value))}>
            {profiles.map((p) => (
              <option key={p.level} value={p.level}>
                {p.level}. {p.name} ({pct(p.target_vol, 0)} volatility)
              </option>
            ))}
          </select>
          <button
            type="button"
            className="btn btn--secondary"
            onClick={() => {
              store.setDemoLevel(level);
              navigateTo("portfolio");
            }}
          >
            Use this profile
          </button>
        </div>
      </div>
    </details>
  );
}
