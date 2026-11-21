/**
 * A small typed client for the Harbour API.
 *
 * Every call goes through `request`, which turns the three ways a call can go
 * wrong (the service is unreachable, it answers with an error status, or the
 * answer is not JSON) into one `ApiError` carrying a message that is safe to
 * show to a person. Portfolio responses are kept in memory for the session so
 * that moving between views does not create a new audit record each time.
 */

import type {
  BacktestResponse,
  MarketResponse,
  ModelResponse,
  PortfolioRequest,
  PortfolioResponse,
  ProfileRequest,
  ProfileResult,
  QuestionnaireResponse,
  RefreshResponse,
} from "./types";

/** An API failure with the HTTP status (0 when the service could not be reached). */
export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

const DEFAULT_TIMEOUT_MS = 60_000;
/** Refreshing downloads 14 ETFs and three market series, so it is allowed to run longer. */
const REFRESH_TIMEOUT_MS = 240_000;

interface RequestOptions {
  method?: "GET" | "POST";
  body?: unknown;
  signal?: AbortSignal;
  timeoutMs?: number;
}

/** Reads the `detail` field FastAPI uses for errors; it is a string, or a list for validation errors. */
function describeDetail(detail: unknown): string | null {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => (item && typeof item === "object" && "msg" in item ? String(item.msg) : null))
      .filter((m): m is string => m !== null);
    return messages.length > 0 ? messages.join("; ") : null;
  }
  return null;
}

async function readError(response: Response): Promise<string> {
  try {
    const payload: unknown = await response.json();
    if (payload && typeof payload === "object" && "detail" in payload) {
      const text = describeDetail(payload.detail);
      if (text) return text;
    }
  } catch {
    // The body was not JSON; fall through to the generic message.
  }
  return `The service answered with status ${response.status}.`;
}

/** Combines the caller's abort signal with a timeout so that a stalled call always ends. */
function withTimeout(signal: AbortSignal | undefined, timeoutMs: number): AbortSignal {
  const timeout = AbortSignal.timeout(timeoutMs);
  return signal ? AbortSignal.any([signal, timeout]) : timeout;
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = "GET", body, signal, timeoutMs = DEFAULT_TIMEOUT_MS } = options;
  let response: Response;
  try {
    response = await fetch(path, {
      method,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
      signal: withTimeout(signal, timeoutMs),
    });
  } catch (error) {
    if (signal?.aborted) throw error;
    if (error instanceof DOMException && error.name === "TimeoutError") {
      throw new ApiError("The service took too long to respond. Try again in a moment.", 0);
    }
    throw new ApiError(
      "The Harbour service could not be reached. Check that the backend is running on port 8000.",
      0,
    );
  }
  if (!response.ok) throw new ApiError(await readError(response), response.status);
  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiError("The service returned a response that could not be read.", response.status);
  }
}

/** True when an error only means the caller cancelled the request (for example by leaving a view). */
export function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}

export const api = {
  questionnaire: (signal?: AbortSignal) => request<QuestionnaireResponse>("/api/questionnaire", { signal }),

  profile: (body: ProfileRequest, signal?: AbortSignal) =>
    request<ProfileResult>("/api/profile", { method: "POST", body, signal }),

  backtest: (signal?: AbortSignal) => request<BacktestResponse>("/api/backtest", { signal }),

  market: (signal?: AbortSignal) => request<MarketResponse>("/api/market", { signal }),

  model: (signal?: AbortSignal) => request<ModelResponse>("/api/model", { signal }),

  refresh: (signal?: AbortSignal) =>
    request<RefreshResponse>("/api/refresh", { method: "POST", signal, timeoutMs: REFRESH_TIMEOUT_MS }),
};

/* ---------- Portfolio, with a session cache ---------- */

const portfolioCache = new Map<string, PortfolioResponse>();

function cacheKey(body: PortfolioRequest): string {
  return JSON.stringify([body.level, body.amount, body.target_vol, body.view_confidence]);
}

/**
 * Asks for a portfolio. The service writes an audit record for every call, so an
 * identical request made again in the same session reuses the earlier answer.
 */
export async function fetchPortfolio(body: PortfolioRequest, signal?: AbortSignal): Promise<PortfolioResponse> {
  const key = cacheKey(body);
  const cached = portfolioCache.get(key);
  if (cached) return cached;
  const fresh = await request<PortfolioResponse>("/api/portfolio", { method: "POST", body, signal });
  const stamped = { ...fresh, timestamp_utc: fresh.timestamp_utc ?? new Date().toISOString() };
  portfolioCache.set(key, stamped);
  return stamped;
}

/** Forget cached portfolios, for example after the market data has been refreshed. */
export function clearPortfolioCache(): void {
  portfolioCache.clear();
}
