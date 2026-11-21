import type { ReactNode } from "react";
import type { Remote } from "../hooks/useRemote";

/** Quiet loading text; there are no spinners or skeleton shimmer. */
export function Loading({ label }: { label: string }) {
  return (
    <p className="status" role="status">
      Loading {label}
    </p>
  );
}

interface ErrorBoxProps {
  message: string;
  onRetry?: () => void;
}

/** A bordered box that says what failed, in plain words, with a way to try again. */
export function ErrorBox({ message, onRetry }: ErrorBoxProps) {
  return (
    <div className="error-box" role="alert">
      <p>{message}</p>
      {onRetry && (
        <button type="button" className="btn btn--secondary" onClick={onRetry}>
          Try again
        </button>
      )}
    </div>
  );
}

type NoticeTone = "neutral" | "info" | "success" | "caution" | "danger";

interface NoticeProps {
  tone?: NoticeTone;
  title?: string;
  children: ReactNode;
}

/** A pale, flat message box: red for hard limits, yellow for things to check, green for done, blue for context. */
export function Notice({ tone = "neutral", title, children }: NoticeProps) {
  return (
    <div className={`notice notice--${tone}`}>
      {title && <p className="notice__title">{title}</p>}
      <div className="notice__body">{children}</div>
    </div>
  );
}

interface RemoteViewProps<T> {
  remote: Remote<T>;
  /** What is being loaded, in lower case: "the backtest". */
  label: string;
  children: (data: T) => ReactNode;
}

/**
 * Renders the three states of an API call. While a newer request is running the
 * previous result stays on screen, slightly faded, so the page does not jump.
 */
export function RemoteView<T>({ remote, label, children }: RemoteViewProps<T>) {
  if (remote.data === null) {
    if (remote.error) return <ErrorBox message={remote.error} onRetry={remote.reload} />;
    return <Loading label={label} />;
  }
  return (
    <div className={remote.loading ? "remote is-updating" : "remote"} aria-busy={remote.loading}>
      {remote.error && <ErrorBox message={`${remote.error} The figures below are from the last successful request.`} onRetry={remote.reload} />}
      {children(remote.data)}
    </div>
  );
}
