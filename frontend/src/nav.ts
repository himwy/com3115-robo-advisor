/** The six views and the URL-hash routing between them (no router library is needed for this). */

export const VIEWS = [
  { id: "profile", label: "Profile" },
  { id: "portfolio", label: "Portfolio" },
  { id: "backtest", label: "Backtest" },
  { id: "market", label: "Market" },
  { id: "model", label: "Model" },
  { id: "disclosures", label: "Disclosures" },
] as const;

export type ViewId = (typeof VIEWS)[number]["id"];

export function viewFromHash(hash: string): ViewId {
  const id = hash.replace(/^#\/?/, "");
  return VIEWS.find((view) => view.id === id)?.id ?? "profile";
}

export function hrefFor(view: ViewId): string {
  return `#/${view}`;
}

export function navigateTo(view: ViewId): void {
  window.location.hash = hrefFor(view);
}
