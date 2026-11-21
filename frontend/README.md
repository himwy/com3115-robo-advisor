# Harbour dashboard

The browser front end for the Harbour robo-advisor (COM3115 educational prototype).
Vite, React 19 and TypeScript in strict mode. There is no UI library and no chart library: the charts are hand-built SVG.

## Run it

```
npm install
npm run dev        # http://localhost:5173, forwards /api to http://127.0.0.1:8000
npm run build      # type-checks, then writes frontend/dist
npm run typecheck
```

Start the API first (`uvicorn robo.api:app --port 8000` from the repository root). If `frontend/dist` exists the API serves it at `/`, so one process runs the whole demo.

## Layout of `src`

| Folder | What it holds |
|---|---|
| `api/` | `types.ts` mirrors every payload in the API section of `SPEC.md`; `client.ts` is the typed client with one error type for unreachable, error-status and unreadable responses |
| `views/` | One file per page: Profile, Portfolio, Backtest, Market, Model, Disclosures. Larger pages keep their panels in a sub-folder |
| `charts/` | `LineChart` (growth, drawdown, prices, forecasts and the projection fan), `FrontierChart`, `Heatmap`, plus scale and tick helpers |
| `components/` | Panel, stat, tag, table wrapper, segmented control, chart toggle, loading text and error box |
| `hooks/` | `useRemote` (load, cancel, retry) and `useProfileState` (answers and result kept in `localStorage`, every access guarded) |
| `lib/` | Number formatting, chart colours, guarded storage |
| `styles/` | Design tokens and plain CSS, one file per concern |

## Design

Warm monochrome with hairline borders and an 8px radius. Newsreader for headings, Geist for interface text, Geist Mono with tabular figures for every number. All three are installed as npm packages and self-hosted. Colour is used only where it means something: ink blue for Harbour portfolios, grey for benchmarks, muted red for losses and limits, pale yellow for points to check.

Charts have no grid and no animation. Values are read from a flat hover readout, which also works from the keyboard (arrow keys on a focused chart). Motion is limited to a short fade on view change and is switched off under `prefers-reduced-motion`.

## Notes on behaviour

- Portfolio responses are cached for the browser session, because the API writes an audit record for every call and re-visiting a view should not create another record.
- The sentences on the Backtest page (the three design versions, the ablations and the skill of the return forecasts) are computed from the numbers returned by the API, so they stay correct when the backtest is re-run.
- The weight on the return forecasts is a sensitivity control. Any value other than the recommended 25% is labelled as a non-standard run, and the server records it as one.
- A portfolio request carries the `profile_id` of the saved questionnaire result, so the audit log can link the advice to the assessment it followed.
- The page works without `localStorage`; it only loses the saved answers.

## Checks

`backend/tests/test_e2e.py` reads every API payload as the interfaces in `src/api/types.ts` (so a renamed or dropped field fails a test), and, with `HARBOUR_E2E=1`, drives the built app in Chromium through the questionnaire and every view and fails on any console error. `scripts/screenshots.py` takes the pictures in `docs/screenshots/`.
