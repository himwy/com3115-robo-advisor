/**
 * Guarded access to localStorage.
 *
 * Browsers can refuse storage (private windows, blocked site data) or hold
 * values written by an older version of the page. Every read and write is
 * therefore wrapped, and a read that fails or does not pass `isValid` simply
 * returns the fallback so the page still works without storage.
 */

export function readStored<T>(key: string, fallback: T, isValid: (value: unknown) => value is T): T {
  try {
    const raw = window.localStorage.getItem(key);
    if (raw === null) return fallback;
    const parsed: unknown = JSON.parse(raw);
    return isValid(parsed) ? parsed : fallback;
  } catch {
    return fallback;
  }
}

export function writeStored(key: string, value: unknown): void {
  try {
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Storage is unavailable or full. The page keeps working without persistence.
  }
}

export function removeStored(key: string): void {
  try {
    window.localStorage.removeItem(key);
  } catch {
    // Nothing to remove if storage is unavailable.
  }
}
