/**
 * Plain names for the model keys the backend uses. A key that is not listed
 * here is shown as it arrives, so a new model never breaks the page.
 */
const MODEL_NAMES: Record<string, string> = {
  naive: "Last month (naive)",
  ewma: "EWMA (RiskMetrics)",
  har: "HAR regression",
  ridge: "Ridge regression",
  random_forest: "Random forest",
  hgb: "Gradient boosting",
  hist_mean: "Historical mean",
};

export function modelName(key: string): string {
  return MODEL_NAMES[key] ?? key;
}
