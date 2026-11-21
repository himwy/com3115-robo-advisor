import { useCallback, useEffect, useState } from "react";
import type { Answers, ProfileResult } from "../api/types";
import { readStored, writeStored } from "../lib/storage";

/**
 * What the browser remembers between visits: the questionnaire answers, the
 * scored result, and a level picked from the demonstration selector.
 */
export interface ProfileState {
  answers: Answers;
  result: ProfileResult | null;
  /** A level chosen without answering the questionnaire. It is not a suitability assessment. */
  demoLevel: number | null;
}

const STORAGE_KEY = "harbour.profile.v1";
const EMPTY: ProfileState = { answers: {}, result: null, demoLevel: null };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Stored data is untrusted: it may be from an older version or edited by hand. */
function isProfileState(value: unknown): value is ProfileState {
  if (!isRecord(value) || !isRecord(value.answers)) return false;
  const answersOk = Object.values(value.answers).every((v) => typeof v === "number");
  const resultOk = value.result === null || (isRecord(value.result) && typeof value.result.level === "number" && isRecord(value.result.profile));
  const demoOk = value.demoLevel === null || typeof value.demoLevel === "number";
  return answersOk && resultOk && demoOk;
}

/** The risk level the portfolio view should open on, or null when nothing has been chosen yet. */
export function activeLevel(state: ProfileState): number | null {
  return state.demoLevel ?? state.result?.level ?? null;
}

export interface ProfileStore {
  state: ProfileState;
  setAnswers: (answers: Answers) => void;
  /** Saves a scored result and drops any demonstration level. */
  setResult: (result: ProfileResult, answers: Answers) => void;
  setDemoLevel: (level: number | null) => void;
  reset: () => void;
}

export function useProfileState(): ProfileStore {
  const [state, setState] = useState<ProfileState>(() => readStored(STORAGE_KEY, EMPTY, isProfileState));

  useEffect(() => {
    writeStored(STORAGE_KEY, state);
  }, [state]);

  const setAnswers = useCallback((answers: Answers) => setState((prev) => ({ ...prev, answers })), []);
  const setResult = useCallback(
    (result: ProfileResult, answers: Answers) => setState({ answers, result, demoLevel: null }),
    [],
  );
  const setDemoLevel = useCallback((demoLevel: number | null) => setState((prev) => ({ ...prev, demoLevel })), []);
  const reset = useCallback(() => setState(EMPTY), []);

  return { state, setAnswers, setResult, setDemoLevel, reset };
}
