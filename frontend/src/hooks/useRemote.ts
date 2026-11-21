import { useCallback, useEffect, useRef, useState } from "react";
import type { DependencyList } from "react";
import { ApiError, isAbort } from "../api/client";

export interface Remote<T> {
  /** The latest successful result. It is kept while a newer request is loading, so the page does not blank out. */
  data: T | null;
  loading: boolean;
  error: string | null;
  reload: () => void;
}

/**
 * Runs an API call when the view mounts and again whenever `deps` change or `reload` is called.
 *
 * A request that is still running when the inputs change (or the view is left)
 * is cancelled, so a slow answer can never overwrite a newer one.
 */
export function useRemote<T>(load: (signal: AbortSignal) => Promise<T>, deps: DependencyList): Remote<T> {
  const [data, setData] = useState<T | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const loadRef = useRef(load);
  loadRef.current = load;

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError(null);
    loadRef
      .current(controller.signal)
      .then((result) => {
        setData(result);
        setLoading(false);
      })
      .catch((failure: unknown) => {
        if (isAbort(failure)) return;
        setError(failure instanceof ApiError ? failure.message : "Something went wrong. Please try again.");
        setLoading(false);
      });
    return () => controller.abort();
    // The caller lists the inputs that should trigger a new request.
  }, [...deps, attempt]);

  const reload = useCallback(() => setAttempt((n) => n + 1), []);
  return { data, loading, error, reload };
}
