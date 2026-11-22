# Harbour live demo: 10 minutes, four presenters

This script is for the Milestone 4 live demonstration. It gives the roles, a minute-by-minute run sheet, what to click, what to say, and the numbers that appear on screen. It ends with a fallback plan, a pre-demo checklist and 20 likely examiner questions.

All numbers below were checked against the committed data snapshot (last date 2026-11-20), `data/cache/backtest.json`, `data/cache/model_eval.json` and a live call of the advisor. If the data is refreshed before the demo, every number on screen changes and this script is out of date.

## 1. Roles and run sheet

| Presenter | Role | Speaks for |
|---|---|---|
| P1 | Product and regulation | Opening, Profile page, Disclosures page, audit log |
| P2 | Data and machine learning | Market page, Model page |
| P3 | Portfolio and backtest | Portfolio page, Backtest page |
| P4 | UI and engineering | Drives the mouse for everyone, then the engineering close |

P4 holds the mouse and keyboard for the whole demo. Each speaker says the cue word ("next") and P4 clicks. This avoids passing a laptop and keeps every segment on time.

| Time | Segment | Speaker | Screen |
|---|---|---|---|
| 0:00 to 0:45 | Opening and honest headline | P1 | Profile page, empty questionnaire |
| 0:45 to 1:45 | Questionnaire and result | P1 | Profile page, then the Balanced result |
| 1:45 to 2:30 | The data: what is in the market | P2 | Market page |
| 2:30 to 4:15 | What machine learning can and cannot forecast | P2 | Model page |
| 4:15 to 6:15 | The portfolio and the risk overlay | P3 | Portfolio page |
| 6:15 to 7:30 | The backtest, honestly | P3 | Backtest page |
| 7:30 to 8:30 | Regulation, suitability and the audit log | P1 | Disclosures page, then the audit tab |
| 8:30 to 10:00 | Engineering, tests, and close | P4 | Phone-width view, terminal with tests |

Hard stops: if a segment runs over, the next speaker starts at the scheduled time and the overrunning speaker cuts the last sentence. The two segments to protect are 4:15 to 6:15 (the portfolio) and 6:15 to 7:30 (the backtest).

## 2. Numbers card

Keep this on a card or a second screen. These are the figures that appear in the demo.

| Where | Figure |
|---|---|
| Profile result | Balanced, level 3 of 5, target volatility 10% a year. Capacity 75 of 100 (level 4). Willingness 50 of 100 (level 3), tagged "Sets your limit" |
| Market | Last data date 2026-11-20. VIX 35.9 (the fear gauge is high). 3-month T-bill 4.1%. 10-year Treasury 4.9% |
| Model, volatility | Ridge selected. QLIKE 0.0583 against 0.0762 for last-month (24% lower, Diebold-Mariano t 4.6). EWMA 0.0631. Pooled R-squared 0.54. 2,450 out-of-sample asset-months, March 2012 to September 2026 |
| Model, returns | Gradient boosting selected. IC 0.081 (t 2.6). Hit rate 54.2%. R-squared against the historical mean -0.8% |
| Portfolio, Balanced, HK$100,000 | Expected return 5.7%, volatility 10.0%, Sharpe 0.16, risk-free 4.1% |
| Overlay | Model forecasts 14.8% volatility for the core mix against a 10.0% budget. 67% of the core kept. 33.1% moved into SHY |
| Holdings (final weight) | SHY 53.3% (HK$53,298), SPY 19.9% (HK$19,898), EFA 10.9%, EEM 5.0%, IWM 4.8%, VNQ 4.2%, TLT 1.9%. Seven ETFs held, seven with no allocation |
| Core mix before overlay | SHY 30.2%, SPY 29.7%, EFA 16.3%, EEM 7.4%, IWM 7.2%, VNQ 6.2%, TLT 2.9% |
| Frontier note | Portfolio sits 0.7 percentage points below the strategic frontier |
| Projection | 9 in 10 outcomes between HK$98,353 and HK$278,253 after 10 years. Median HK$165,505 |
| Sensitivity | Views at 0%: 13 ETFs held, expected return 5.64%. Views at 100%: 6 ETFs, expected return 6.22%, shows "This is not Harbour's recommendation" |
| Backtest, Balanced | CAGR 5.25%, volatility 9.15%, Sharpe 0.42, max drawdown -21.5%, one-way turnover 22.2% a month |
| Backtest, 60/40 | CAGR 9.31%, volatility 10.20%, Sharpe 0.76, max drawdown -21.6% |
| Backtest, equal weight | CAGR 5.27%, Sharpe 0.46, max drawdown -19.8% |
| Backtest, no return views | CAGR 5.97%, Sharpe 0.50, max drawdown -19.2%, turnover 5.3% |
| Overlay value | Balanced max drawdown -31.5% without the overlay, -21.5% with it. 20 Feb to 23 Mar 2020: -31.4% against -21.4% |
| Risk targeting | Realised volatility 0.88 to 0.99 of target for all five profiles, never above |
| Design progression | Sharpe 0.22 (v1), 0.34 (v2), 0.42 (v3). The v2 to v3 gain is in the first 24 months with no views: 7.6% a year against -2.7% for v2. After March 2014: 4.9% against 5.7% |
| Tests | 600 tests: 593 run by default and 7 browser tests with `HARBOUR_E2E=1` (20 pass in the e2e file) |

## 3. Segment by segment

Words in quotation marks are what to say. Text in square brackets is an action for P4.

### 0:00 to 0:45. Opening (P1)

[Screen: Harbour, Profile page, questionnaire not yet answered.]

"Good morning. We built Harbour, a robo-advisor for Hong Kong retail investors. A client answers nine questions. Harbour turns the answers into a risk level, builds a portfolio of 14 ETFs that fits that level, and uses machine learning to watch risk.

"Before we show it, our honest headline. The risk targeting works: every profile stays inside its volatility budget. But in our 2012 to 2026 backtest, Harbour Balanced has a Sharpe ratio of 0.42, and a plain 60/40 portfolio has 0.76. We will show you that gap, why it exists, and what we learned from it. Everything you see runs on a committed data snapshot, so it does not depend on the network."

### 0:45 to 1:45. Questionnaire and result (P1, P4 clicks)

"The form has two halves: your finances, which is your capacity for loss, and your attitude to risk, which is your willingness. The lower of the two sets the level. We will answer as a typical 38-year-old salaried client."

[P4 clicks one option per question, in this order. Pace: about four seconds each.]

| Question | Click |
|---|---|
| 1 What is your age? | 30 to 44 |
| 2 How long invested? | 10 to under 20 years |
| 3 Income | I have a stable salary from one employer |
| 4 Emergency fund | 6 to under 12 months |
| 5 Share of savings | Over 10% up to 25% |
| 6 Objective | A balance between income and growth |
| 7 Reaction to a 20% fall | Hold, but I would be worried and check it often |
| 8 Largest acceptable one-year loss | Up to HKD 10,000 (10%) |
| 9 Most advanced investment held | Funds or ETFs |

[Click "See my risk profile".]

"Result: Balanced, level 3, target volatility 10% a year. Capacity for loss scores 75, level 4. Willingness scores 50, level 3, and the screen marks it as the one that sets the limit. The client could afford more risk, but a portfolio they would abandon in a fall does not serve them. That is why the lower score wins.

"The page explains the result in plain English and names the answers that held the score down. There are also hard rules. A horizon under two years caps the profile at Conservative, no emergency fund caps it at Moderately Conservative, no experience caps it at Balanced. Two warnings flag inconsistent answers and vulnerable clients. Next, the portfolio." [P1 says "next"; P4 clicks "View portfolio".]

If time is short, skip the explanation of the hard rules. They are on the Disclosures page.

### 1:45 to 2:30. The data (P2)

[P4 clicks Market in the top bar.]

"We used 14 liquid ETFs from 2006 to 20 November 2026: US, developed, emerging and Hong Kong equities, real estate, five kinds of bonds, gold and commodities, plus three market series. The top panel shows the VIX at 35.9. That is high, and it matters later.

"The exploratory analysis, in notebook 01, found four things that shaped the design. Returns have fat tails: SPY has 38 daily moves beyond four standard deviations, against 0.3 expected for a normal distribution. Volatility is persistent but returns are almost unpredictable. Diversification weakens in a crisis: average equity correlation goes from 0.80 to 0.91 in 2008 and 0.92 in early 2020. And in 2022 stocks and Treasuries fell together, so the old hedge failed. Those facts tell us to forecast risk with machine learning and to be modest about forecasting returns."

[P4 scrolls to the correlation heatmap for about five seconds. Do not click Refresh market data.]

### 2:30 to 4:15. The model page (P2)

[P4 clicks Model.]

"We tested six volatility models and three return models strictly out of sample. Each is trained on an expanding window and refit every year, and only on rows whose outcome was known at that date. That is the leakage rule, and we test it.

"Volatility first. Over 2,450 asset-months, ridge regression has the lowest QLIKE loss, 0.0583, against 0.0762 for 'next month looks like last month'. That is 24% lower, and the Diebold-Mariano test gives t of 4.6. Volatility is genuinely predictable." [Point at the "Better than naive?" column.]

"One caution: against the simple EWMA baseline the gain is 8% and not significant at the 5% level. We say that on the page and again later.

"Returns are different." [Scroll to Return forecasts.] "The selected model, gradient boosting, ranks the ETFs a little better than chance: a rank correlation of 0.081, t of 2.6. But its R-squared against the historical average is negative, minus 0.8%. It cannot forecast the size of returns. So we do not use its forecasts at face value. We size them by their measured skill, and I will hand over to my teammate to show where that goes."

[P2 says "next"; P4 clicks Portfolio.]

### 4:15 to 6:15. The portfolio (P3)

[Screen: Portfolio page. The first load can take 10 to 15 seconds if the server was just started. It should already be warm.]

"This is the Balanced portfolio for HK$100,000. Expected return 5.7% a year, volatility 10.0%, which is the client's budget, and a Sharpe ratio of 0.16 after a 4.1% risk-free rate.

"Look at the Risk overlay panel. Today the model forecasts 14.8% volatility for the core mix, well above the 10% budget, because the VIX is 35.9. So Harbour keeps 67% of the core and moves 33.1% of the portfolio into SHY, short-term Treasuries." [Point at the sentence.] "That is why SHY is 53% of the holdings: about 20 points are the core's own SHY holding, scaled down with the rest of the core, and 33 points are the overlay. The overlay only ever lowers risk. It never borrows to raise it."

[Scroll to Holdings.]

"The core mix is built from a Ledoit-Wolf covariance, which shrinks noisy correlations, and Black-Litterman expected returns. No ETF is above 35% in the core. The Final weight column shows seven holdings: SPY 19.9%, EFA 10.9%, EEM 5.0%, IWM 4.8%, VNQ 4.2%, TLT 1.9%, and SHY. The risk share column shows SPY carries 46% of the risk with 20% of the money."

[Scroll to the Efficient frontier.]

"The portfolio sits 0.7 percentage points below the strategic frontier. That is expected, and the page says why: the frontier is the long-run view, and the portfolio's volatility is the model's forecast, with part of it held in Treasuries."

[Scroll to Where the estimates come from.]

"This table is where the machine-learning views enter. Start from the returns implied by a global reference portfolio. Add a tilt equal to the model's skill, 0.08, times the asset's volatility, times how strongly the model ranks it. The tilt averages 0.8% a year, so it nudges and never dominates."

[Scroll to the sensitivity control at the top. Click 0%, wait, then click 100%.]

"This control is a sensitivity analysis, not a recommendation. At 0% the portfolio spreads over 13 ETFs. At 25%, which is our recommendation, it holds 7. At 100% it holds 6 and the page prints: 'This is not Harbour's recommendation; it is recorded as a non-standard run.' Small changes in forecasts flip an optimiser between corners. That is the main reason our backtest turnover is high, and we come back to it. Back to 25%." [Click 25%.]

"Last, a ten-year Monte Carlo band: in 9 of 10 simulated outcomes the portfolio ends between HK$98,000 and HK$278,000. A simulation, not a forecast."

### 6:15 to 7:30. The backtest (P3)

[P4 clicks Backtest. The chart shows Harbour Balanced, 60/40 and equal weight.]

"The backtest runs monthly from March 2012 to October 2026, 175 rebalances. At each date it uses only data available that day, charges 10 basis points per unit traded, and trades only when a holding is more than 5 points from target. The machine-learning models are re-picked every year from earlier results only, so there is no model-selection look-ahead."

"Here is the result. Harbour Balanced has grown HK$1 to about HK$2.11. 60/40 reached HK$3.65 and equal weight HK$2.11. Balanced: Sharpe 0.42, CAGR 5.25%. 60/40: Sharpe 0.76, CAGR 9.31%. We do not hide that. This window is a long US-equity bull market and 60/40 is 60% SPY. The gap is about minus 0.4 with a bootstrap interval from minus 0.61 to minus 0.18, so it is real for this sample."

[Scroll to Risk targeting.]

"What Harbour does deliver is its risk promise. Realised volatility is 0.88 to 0.99 of the budget for all five profiles, never above. And the overlay cut Balanced's worst drawdown from minus 31.5% to minus 21.5%."

[Scroll to How the design changed, then What each ingredient adds.]

"The design went through three versions. Sharpe 0.22, then 0.34, then 0.42. We want to be exact about why. The v3 gain over v2 comes from the first 24 months, when v3 holds no views: 7.6% a year against minus 2.7%. After March 2014, with views active, v3 is slightly worse than v2: 4.9% against 5.7%. The version without views has the highest Sharpe of any Harbour variant, 0.50. And the machine-learning volatility overlay ties a simple EWMA overlay, 0.42 each. So machine learning forecasts volatility better than naive, and it did not beat a simple baseline once it became a portfolio. Differences like these are within noise: the standard error of a Sharpe ratio over 14 years is about 0.27. We froze the design after v3 and report what came out."

### 7:30 to 8:30. Regulation, suitability and the audit log (P1)

[P4 clicks Disclosures.]

"Hong Kong regulation is 20% of this project, so here is how Harbour sits against it. A launched service that gives named-ETF portfolios from a client's profile is advising on securities: SFC Type 4. Rebalancing with discretion adds Type 9, and placing orders adds Type 1. Harbour is a coursework prototype: no accounts, no money, no trades, not marketed. It says so on this page, which has 12 sections written from our regulatory analysis."

[Scroll to "How answers and recommendations are recorded" and "Identity and anti-money-laundering checks".]

"Three points. First, suitability: the questionnaire follows the SFC's robo-advice rules in its design, and the page lists what it does not do, such as collecting income amounts or limiting retakes. Second, KYC and AML: Harbour performs no identity or source-of-funds checks, because it has no accounts, and a real launch would need the AMLO and SFC AML Guideline programme. Third, personal data and records: every profile and every recommendation is written to an append-only audit log."

[P4 opens a second browser tab at http://127.0.0.1:8000/api/audit.]

"Here is the log from this demo: a profile event with the answers and a profile ID, and advice events linked to it. The 100% sensitivity run is marked as not the default method. We are open about its limits: it is not tamper-evident and this endpoint has no login. A real system would fix both."

### 8:30 to 10:00. Engineering and close (P4)

[P4 switches to the browser window resized to 390 pixels wide, or opens docs/screenshots/08-portfolio-phone-390.png if resizing is awkward.]

"The front end is React and TypeScript with hand-built charts and no chart library, about 98 kilobytes of JavaScript gzipped. It works at phone width, here 390 pixels, with no sideways scroll on any view."

[P4 switches to the pre-opened terminal and runs: `python -m pytest backend/tests/test_construction.py`. It prints 128 passed in about 3 seconds.]

"The backend is one FastAPI process serving the app and the API. There are 600 tests: 593 run by default and 7 drive a real browser. They include leakage tests: if you replace every price after date T with noise, the forecasts at T do not change. A contract test reads every API payload as its TypeScript type, so the two sides cannot drift apart. One function builds the portfolio for both the app and the backtest, so the backtest tests exactly what the app recommends."

[P4 shows docs/ARCHITECTURE.md rendered, or the diagram in the repository README, for 10 seconds.]

P1 or P3 closes: "To sum up. We built a working robo-advisor with a risk-targeted ETF portfolio, an ML volatility overlay and a walk-forward backtest. It keeps its risk budgets, and it does not beat 60/40 in this sample. We report that plainly, because a credible robo-advisor starts with honest evidence. Thank you. We are happy to take questions."

## 4. Pre-demo checklist

Do these 15 to 20 minutes before the session, and again at the 5-minute mark.

1. **Start the server one minute early.** In PowerShell: `.\scripts\demo.ps1`. In bash: `scripts/demo.sh`. The model fit starts in the background at launch and takes about 10 to 15 seconds. A portfolio request sent before it finishes waits for it (measured 18.6 s in one run), so do not let the first request happen in front of the examiners.
2. **Confirm the server is up.** Open http://127.0.0.1:8000/api/health. Expect `{"status":"ok","version":"3.0.0","data_last_date":"2026-11-20"}`.
3. **Do one practice run, then clear the audit log.** Practise the questionnaire to portfolio. Then delete the log file, so the audit tab shows only the live run: PowerShell `Remove-Item data\cache\advice_log.jsonl -ErrorAction SilentlyContinue`, bash `rm -f data/cache/advice_log.jsonl`. The server creates the file again on the next write.
4. **Clear the saved profile in the browser.** The app remembers answers in local storage. Use a fresh browser window (private window is fine) so the questionnaire starts empty.
5. **Do not press "Refresh market data" on the Market page** unless you mean to. It downloads new prices from Yahoo, replaces `data/prices.csv`, and every number in this script changes. It also refits the models for about 15 seconds. The app needs no network for anything else.
6. **Browser setup.** Chrome at 100% zoom, full screen, window about 1440 pixels wide. Close other tabs. Turn off notifications. Open the second tab on `/api/audit` but do not load it until the audit segment.
7. **Terminal.** A second window at the repository root with the virtual environment active, ready to run `python -m pytest backend/tests/test_construction.py`. Run it once beforehand to confirm it passes.
8. **Fallback material open.** Have `docs/screenshots/` open in a file viewer and the three notebooks open in Jupyter or VS Code with outputs visible (they are saved with outputs).
9. **Print this page's numbers card** or keep it on a phone.
10. **Dry-run the timing** with a stopwatch. If the run is over 10 minutes, cut the hard-rules sentence in the questionnaire segment and the Monte Carlo sentence in the portfolio segment.

## 5. Fallback plan

| Failure | What to do |
|---|---|
| Server does not start (port 8000 busy) | `demo.ps1` and `demo.sh` print "Port 8000 is already in use". Stop the old process (PowerShell: `Get-NetTCPConnection -LocalPort 8000` shows its process id, then `Stop-Process -Id <id>`), then start again |
| First portfolio call is slow | Say: "The first call fits the models, about 15 seconds. Every later call takes a fraction of a second." Talk through the Model page findings while it loads |
| Portfolio or Backtest page shows an error | Reload the page once. If it fails again, open the matching screenshot: `docs/screenshots/03-portfolio.png` or `04-backtest.png`. They are full-page captures of the same data, so every number in this script matches |
| App will not run at all | Switch to screenshots in order: `01-profile-questionnaire.png`, `02-profile-result.png`, `03-portfolio.png`, `04-backtest.png`, `05-market.png`, `06-model.png`, `07-disclosures.png`, `08-portfolio-phone-390.png`. Keep the same script; say "this is a capture of the running app" |
| Examiner wants evidence behind a claim | Open the notebook: `analysis/01_data_and_eda.ipynb` for the data, `02_ml_forecasting.ipynb` for models and leakage, `03_portfolio_and_backtest.ipynb` for the backtest and ablations. Each starts with "Key findings". Figures are in `docs/figures/` |
| Network down or Wi-Fi drops | Nothing in the demo needs the network. Everything runs from the committed snapshot. Never click Refresh market data |
| Projector resolution problem | Browser zoom 90% or 110%. At narrow widths the layout stays usable down to 390 pixels |
| Browser tab crashes | Reload. The saved profile is kept in local storage, so the portfolio page still knows the level. Otherwise use "Skip and pick a profile" on the Profile page and choose Balanced |
| Someone asks to see the code | Open `backend/robo/construction.py`. The function `harbour_construction` is about 30 lines and is the one the app and the backtest share |

## 6. Twenty likely examiner questions

**1. Why Black-Litterman rather than plain Markowitz?**
Plain Markowitz maximises estimation error. In 200 bootstrap resamples of five years of monthly returns, two classic max-Sharpe portfolios differed by 63% of the portfolio on average, promised a Sharpe ratio of 1.06 and delivered 0.42 on months they had not seen. Harbour's core differed by 17% and delivered 0.51 against 0.54 promised. Black-Litterman starts from the returns implied by a reference portfolio, so the starting point is sensible, and it moves toward our forecasts only as far as the confidence allows. It also gives a clean place to blend a weak machine-learning signal without letting it take over.

**2. Why scale the views by skill?**
Our first version used the return forecasts at face value. Their out-of-sample R-squared against the historical mean is negative, yet they moved expected returns by 5.4% a year, 2.8 times the size of the prior. That pushed the optimiser to corner solutions and 31% monthly turnover. Grinold and Kahn's rule, alpha = IC x volatility x score, sizes the tilt by demonstrated skill. With an IC of about 0.08 the average tilt is 0.85% a year. The rule was fixed before we saw any v3 result, and before 24 months of track record there are no views at all.

**3. Why does Harbour underperform 60/40?**
Mainly the sample. 2012 to 2026 is a long US-equity bull market, and 60/40 here is 60% SPY. SPY earned 14.2% a year in this window against 3.6% in the six years before it. Harbour is diversified over 14 ETFs, capped at 35% each, and holds back risk when the model forecasts it will exceed the budget. It was de-risked in 19% of months. The Sharpe gap is about minus 0.4 (90% interval minus 0.61 to minus 0.18), so we do not claim it is noise. Drawdowns are similar: minus 21.5% for Balanced and minus 21.6% for 60/40.

**4. What does machine learning actually add?**
Three honest answers. Volatility forecasts: ridge cuts the naive QLIKE by 24% (t 4.6). The overlay that uses them cuts Balanced's worst drawdown from minus 31.5% to minus 21.5%. But a simple EWMA overlay does the same (Sharpe 0.42 and drawdown minus 21.1%), so the model's edge over a good baseline did not reach the portfolio. Return forecasts have a small, statistically visible ranking skill (IC 0.081, t 2.6), but the version without return views has the higher Sharpe, 0.50 against 0.42. So machine learning clearly beats naive forecasting, and ties the best simple baseline in portfolio terms.

**5. How do you know there is no look-ahead leakage?**
By construction and by test. Every feature is a trailing statistic, and one code path builds features for training and serving. A model that predicts month T is trained only on rows whose target month had ended by T. Tests rebuild the data cut at T and check forecasts are unchanged, and replace all prices after T with noise and check forecasts at or before T are unchanged. `snapshot_at` refuses a date that is not a month-end trading day. We also injected a look-ahead bug on purpose, and several tests failed. One remaining optimism: signals use the close and the trade is assumed at that same close, worth a few basis points.

**6. What is nested model selection and why is it needed?**
The selection rule (lowest QLIKE for volatility, highest IC for returns) uses results from the whole period. A backtest using that choice would use later knowledge at earlier dates. Nested selection re-applies the same rule at each annual refit using only results dated before that refit, and uses theory-based defaults (HAR and the historical mean) for the first 24 months. The path goes har and hist_mean, then ewma and hgb, then ridge and hgb from 2017. Honest selection costs 0.0011 in QLIKE compared with choosing with hindsight.

**7. Why an overlay into SHY?**
SHY is the cash-like ETF with the lowest forecast volatility (2.0% today) and is very liquid. Scaling risk down when forecast volatility is high follows the volatility-managed portfolio idea of Moreira and Muir. The budget acts as a ceiling: the overlay can lower risk and can never borrow to raise it, which would be wrong for a retail product. We solve the scale exactly, because SHY is not riskless and the shortcut formula would leave the portfolio over budget in 89% of overlay months in our v2 test. SHY can exceed 35% only through the overlay, since that weight is de-risking, not concentration.

**8. Why a 35% cap?**
It is a concentration limit that forces at least three holdings in any core mix. It was set at the start and not tuned on backtest results. It also limits the damage from the optimiser's corner solutions: even with the cap, the v2 design held GLD 35%, TLT 35% and EEM 28% at the end of 2012, three assets making 98% of the portfolio, which is what led us to size the views by skill. A launched service would also test concentration against a client's wider holdings.

**9. Which Hong Kong licences would a real Harbour need?**
Type 4, advising on securities: a tool that makes specific recommendations from a client's profile counts as advising (SFC Licensing Handbook 1.4.10). Type 9, asset management: if it rebalances without per-trade consent. Type 1, dealing in securities: if it places orders. That means a licensed corporation with at least two responsible officers per activity, capital requirements, and notification to the SFC of the robo-advisory service. The SFC Guidelines on Online Distribution and Advisory Platforms, Chapter 4, set the robo-advice rules: client information, questionnaire design, algorithm governance, testing, rebalancing. The prototype is not licensed and says so. Details are in `docs/REGULATORY.md` sections 1 and 2.

**10. How do KYC and AML apply?**
There are two meanings. Suitability KYC, knowing the client's finances and risk tolerance, is what our questionnaire does. AML KYC is customer due diligence under the Anti-Money Laundering Ordinance (Cap. 615) and the SFC AML Guideline: identity verification, screening, ongoing monitoring, suspicious transaction reports and five-year records. Harbour has no accounts or money flows, so it does none of this, and the Disclosures page says so. A launch would reuse the SFC-accepted non-face-to-face onboarding routes. See `docs/REGULATORY.md` section 4.

**11. What about personal data and the audit log?**
The log holds questionnaire answers and recommendations under a random profile ID, with no names or contact details, so it is unlikely to identify anyone in the prototype. At launch, once records tie to client accounts, the answers become financial personal data under the Personal Data (Privacy) Ordinance (Cap. 486): we would need a stated purpose, retention rules, access controls and an access-request process. SFC suitability records need to be kept for at least two years, AML records for five. Current limits: the log is not tamper-evident and `/api/audit` has no login. Section 5.2 of the regulatory analysis covers it.

**12. What would you change for production?**
In order: a licensed data vendor instead of Yahoo, whose terms allow personal use only; SFC licensing, a compliance function and independent model validation; a login and a tamper-evident audit store; closing the questionnaire gaps (income and asset amounts, a knowledge test, a retake limit, a "cannot accept any loss" screen); execution and custody through a licensed broker; a decision on Part IV for the overseas ETFs, probably HK-listed or SFC-authorised funds; real fee and cost modelling; monitoring for model drift with a kill switch; and several worker processes with a shared cache.

**13. Why does the live portfolio hold 53% in SHY? Is that a sensible recommendation?**
It follows from the rules and the data. The VIX is 35.9, and the model forecasts SPY volatility of 24.8% against 14.4% trailing. Forecast volatility of the Balanced core is 14.8% against a 10% budget, so 33.1% moves to Treasuries. Expected return is 5.7%, above the 4.1% risk-free rate, and the page explains every step. In the backtest the overlay de-risked in 19% of months, and it cut the March 2020 crash loss from 31.4% to 21.4%. A client who disagrees can see why and choose a different level.

**14. Is the backtest overfitted?**
There is some risk and we say so. The history is one 14.6-year sample, we ran 16 strategies, and three design versions were each a response to the previous backtest. We fixed the v3 rule before seeing its result, froze the design afterwards, and did not tune the band, confidence or profile targets. The standard error of an annual Sharpe ratio over this sample is about 0.27, so only the gap to 60/40 and the overlay's drawdown protection are statistically resolvable. The v1 to v2 to v3 steps and ML against EWMA are within noise.

**15. Why QLIKE, and why is ridge selected when random forest has the best RMSE?**
QLIKE is the standard loss for volatility forecasts. It penalises under-prediction more than over-prediction, which is the costly side for a risk budget, and it ranks models reliably even when realised volatility is a noisy proxy. We fixed the rule before looking at results. Random forest has marginally the best RMSE and R-squared (0.544 against 0.543), but a higher QLIKE (0.0619 against 0.0583). We also report a Diebold-Mariano test and the within-asset R-squared (median 0.21 against minus 0.13 for naive), which is a stricter test than the pooled 0.54.

**16. Why not deep learning?**
The data does not justify it. A monthly panel of 14 assets gives 2,450 out-of-sample observations, and returns are close to unpredictable. Among our candidates the simplest sophisticated model, ridge, wins on QLIKE, and boosted trees and random forests do not beat it. More complexity would add variance without evidence of gain, and would be harder to explain to a client or a regulator.

**17. What is the IC, and why does it matter?**
The information coefficient is the rank correlation between a forecast and the realised outcome across assets in the same month, averaged over months. Zero is chance. Our return model averages 0.081 with t of 2.6, which is small but distinguishable from zero. It matters because the skill-scaling rule uses it directly: alpha is proportional to IC, so no skill means no tilt.

**18. Is the "views" control a compliance problem?**
Yes, which is why it is labelled a sensitivity analysis, the recommendation is fixed at 25%, and any other value shows "This is not Harbour's recommendation" and is logged as a non-standard run with `method_default` false. A real firm must supervise its algorithm (SFC Guidelines, Chapter 4), so a client-adjustable model weight would be removed or restricted in a launch. It is listed as residual risk 5 in the regulatory analysis.

**19. Can people game the questionnaire?**
Today, yes. There is no retake limit, and the SFC's 2022 review of online platforms found a client who changed a risk questionnaire eight times in an hour and ended with a higher risk class. Every call is logged with its answers, so abuse would be visible afterwards, but we do not block or flag it. The lower-score-binds rule, hard caps and the inconsistency warning help. A limit on retakes and item-level contradiction checks are in our list of gaps.

**20. Why USD ETFs for Hong Kong investors, and what if Yahoo is unavailable?**
The Hong Kong dollar is pegged to the US dollar in a 7.75 to 7.85 band, so currency risk is small for a coursework prototype, and US-listed ETFs have the long, liquid histories the models need (from 2006). We do not model currency risk and say so. Offering named overseas ETFs to the public could engage Part IV of the SFO, which a launch would address with legal advice. If Yahoo is unavailable the app runs from the committed snapshot and a failed refresh keeps the old data and shows a notice. Yahoo's terms allow personal use only, so a launch needs a licensed vendor.
