# Harbour: a robo-advisor and portfolio-optimisation dashboard

**COM3115 Financial Technology, Hang Seng University of Hong Kong**
**Final group project, Track 2: AI and Machine Learning in FinTech**
**Milestone 4: final technical report**
November 2026

| Team member | Student ID |
|---|---|
| [Name, student ID] | |
| [Name, student ID] | |
| [Name, student ID] | |
| [Name, student ID] | |

Repository: [GitHub repository link]. Live demo: run `scripts/demo.ps1` (Windows) or `scripts/demo.sh` and open http://127.0.0.1:8000. Companion documents: [REGULATORY.md](REGULATORY.md) (full regulatory analysis), the three executed notebooks in `analysis/`, and `SPEC.md` (the interface contract).

---

## Abstract

Harbour is a robo-advisor for Hong Kong retail investors. A nine-question suitability questionnaire sets one of five risk profiles. The portfolio is built from 14 liquid ETFs. A Ledoit-Wolf strategic core with Black-Litterman returns sets the mix. A machine-learning volatility overlay moves money into short-term Treasuries when forecast risk exceeds the client's budget. The volatility model (ridge regression) cuts the QLIKE loss 24% below a naive forecast (Diebold-Mariano t = 4.6). Return forecasts are weak (rank IC 0.08, out-of-sample R-squared -0.8%), so they only tilt the portfolio, sized by their demonstrated skill. A walk-forward backtest from 2012 to 2026, net of 10 bps costs, shows the risk budgets kept (realised volatility 0.88 to 0.99 times target). The overlay cuts the Balanced maximum drawdown from -31.5% to -21.5%. Balanced earns a Sharpe ratio of 0.42 against 0.76 for 60/40, and the return views add nothing. We report the result as it came out and map the design to SFC requirements.

---

## 1. Problem statement and target audience

### 1.1 The problem

A Hong Kong resident who wants to invest savings has many products to choose from and little help in choosing among them. Two failures are common. The first is a portfolio that does not match the person. A saver with a short horizon and no emergency fund holds an equity fund because it did well last year. The second is a portfolio that matches on paper but not in a crisis. The person said "hold" in a questionnaire and then sold after a 20% fall.

The data in this project shows how large the stakes are. The S&P 500 ETF (SPY) lost 55.2% from peak to trough in 2007-09 and needed 3.4 years to recover. Hong Kong equities (EWH) lost 63.6% at their worst. In 2022 stocks and bonds fell together, and a 60/40 portfolio lost 15.6% over the calendar year (notebook 01). A portfolio that suits one client would be a bad choice for another.

We call this the **suitability gap**: the distance between the risk a client holds and the risk that is appropriate for that client. Closing it needs three things. It needs an honest measure of the client's capacity for loss and willingness to take risk. It needs a portfolio whose risk is controlled, not only hoped for. And it needs a record that lets someone check later why this client was given this portfolio.

### 1.2 Target audience

Harbour is designed for adult retail investors in Hong Kong who:

- earn a salary in Hong Kong dollars and want to invest for five years or more;
- have little or no experience of investing beyond bank deposits or a fund;
- cannot pay for a human adviser for a small portfolio;
- want a diversified, low-cost portfolio of listed ETFs, not stock picking.

The users are the clients. The second audience is the compliance reviewer, who needs the questionnaire, the rules and the audit log to be readable. Harbour is an educational prototype. It does not hold money, place orders or give licensed advice. Section 10 sets out what a real launch would need.

### 1.3 Why robo-advice

An automated adviser fits this problem for four reasons.

1. **Consistency.** The same answers always give the same profile. A human adviser's judgement varies from person to person and day to day.
2. **Cost.** Software serves a small account at the same marginal cost as a large one.
3. **Transparency.** Every step is code that can be read, tested and replayed. The scoring rules are deterministic, and each advice record logs the model version and data date.
4. **Discipline.** A machine does not chase last year's winners, and it can apply a volatility ceiling every month without being tempted to override it.

The SFC already treats robo-advice as a recognised service with its own chapter in the Guidelines on Online Distribution and Advisory Platforms [R1]. That gives a prototype a clear standard to design against.

Automation also has costs. A model can be wrong in ways a person would notice, and a fully automated tool cannot ask a follow-up question. We designed Harbour to say what it does not know. Section 12 lists the limits.

---

## 2. System overview and architecture

### 2.1 Components

| Component | Location | Role |
|---|---|---|
| Configuration | `backend/robo/config.py` | The 14-ETF universe, constants, paths. One place for every setting. |
| Data layer | `backend/robo/data.py` | Downloads adjusted prices from Yahoo Finance, saves a CSV snapshot, loads returns and the risk-free rate. |
| Risk profiling | `backend/robo/risk_profile.py` | Nine questions, scoring, hard caps, warnings. Pure Python, no state. |
| Optimiser | `backend/robo/optimizer.py` | Ledoit-Wolf covariance, SLSQP optimisers, efficient frontier, reverse optimisation, Black-Litterman. |
| Forecasting | `backend/robo/forecast.py` | Monthly panel, six volatility models, three return models, walk-forward evaluation, nested selection. |
| Construction | `backend/robo/construction.py` | The single source of truth for Harbour weights: skill-scaled views, core, risk overlay, rebalancing band. |
| Backtest | `backend/robo/backtest.py` | Walk-forward simulation of 16 strategies, 12 metrics each. |
| Advisor | `backend/robo/advisor.py` | Builds the live recommendation payload; writes audit records. |
| API | `backend/robo/api.py` | FastAPI app, ten endpoints, serves the built front end. |
| Front end | `frontend/` | React 19, TypeScript, Vite. Six views. Hand-built SVG charts. |
| Analysis | `analysis/` | Three executed notebooks that check themselves against the app's data. |
| Tests and tools | `backend/tests/`, `scripts/` | 600 tests, browser tests, screenshot and demo scripts. |

The advisor and the backtest both call `construction.harbour_construction`. This matters: the backtest tests the code the app runs. We did not build one portfolio for the demo and another for the evidence.

### 2.2 Data flow

```mermaid
flowchart LR
    Y["Yahoo Finance<br/>14 ETFs + IRX, TNX, VIX"] --> D["data.py<br/>CSV snapshot"]
    D --> F["forecast.py<br/>panel, models,<br/>walk-forward"]
    D --> B["backtest.py<br/>16 strategies"]
    F --> ME["model_eval.json"]
    F --> B
    B --> BJ["backtest.json"]
    Q["Questionnaire<br/>risk_profile.py"] --> A["advisor.py"]
    D --> A
    F --> A
    C["construction.py<br/>core + overlay + band"] --> A
    C --> B
    O["optimizer.py<br/>LW, SLSQP, BL"] --> C
    A --> L["audit log<br/>advice_log.jsonl"]
    A --> API["api.py<br/>FastAPI"]
    ME --> API
    BJ --> API
    API --> UI["React front end<br/>six views"]
```

In words:

1. `data.py` downloads daily adjusted closes for 14 ETFs and three market series, and saves them as a snapshot in `data/`. Tests, notebooks and the demo all read the snapshot, so every number is reproducible without a network.
2. `forecast.py` turns the snapshot into a monthly panel and evaluates the models walk-forward. `python -m robo.forecast` writes `model_eval.json`.
3. `backtest.py` replays the strategies month by month and writes `backtest.json`.
4. At request time, `advisor.py` fits the models once per data date, builds the covariance matrices, calls `construction.py`, writes an audit record and returns the payload.
5. The front end reads the payloads and draws everything, including the charts.

### 2.3 Technology stack

| Layer | Choice |
|---|---|
| Language and runtime | Python 3.12.10 |
| Numerics and ML | pandas 3.1.1, NumPy 2.5.5, scikit-learn 1.9.1 (Ledoit-Wolf, ridge, random forest, gradient boosting), SciPy 1.18.1 (SLSQP optimiser) |
| Data source | yfinance 1.8.0 (Yahoo Finance) |
| API | FastAPI 0.165.0, Uvicorn 0.54.0, Pydantic 2.14.4 |
| Front end | React 19.3.1, TypeScript 7.0.2 in strict mode, Vite 8.3.8, hand-built SVG charts (no chart library), self-hosted fonts |
| Tests | pytest 9.2.0, httpx, Playwright for browser tests |
| Analysis | Jupyter notebooks built and executed by `analysis/build_notebooks.py` |

We chose a Python back end because the course brief asks for one and because the whole numerical stack (pandas, scikit-learn, SciPy) is there. We chose SLSQP because the problems are small (14 variables, one nonlinear constraint) and have analytic gradients. We drew the charts by hand in SVG so that we control every label, tooltip and keyboard interaction, and so that the bundle stays small (about 319 kB of JavaScript before compression).

---

## 3. Data and exploratory analysis

Everything in this section comes from notebook 01 (`analysis/01_data_and_eda.ipynb`), which is executed and keeps its outputs.

### 3.1 The data

- **Universe.** 14 USD-denominated ETFs: five equity funds (SPY, IWM, EFA, EEM, EWH), listed real estate (VNQ), five bond funds (AGG, IEF, TLT, LQD, TIP), short-term Treasuries as a cash proxy (SHY), gold (GLD) and broad commodities (DBC).
- **Market series.** The 13-week T-bill yield (IRX, the risk-free rate), the 10-year yield (TNX) and the VIX.
- **Period.** 1 March 2006 to 20 November 2026: 5,216 trading days. The start date is set by DBC, the youngest fund, which began trading in February 2006.
- **Prices.** Daily adjusted closes from Yahoo Finance, which treat dividends as reinvested and remove splits. An adjusted series is a total-return index. This matters most for bond funds, which pay out most of their return as income. At an assumed 3% yearly distribution, a bond fund held for 20.7 years grows 1.85 times more with distributions reinvested than its raw price suggests.
- **Currency.** All funds are in USD. The Hong Kong dollar is pegged to the US dollar in a 7.75 to 7.85 band, so USD returns are close to HKD returns for our client. We model no currency risk, and say so in the Disclosures page and in section 12.

| ETF | Class | Annualised return | Volatility | Max drawdown |
|---|---|---|---|---|
| SPY | Equity | 10.4% | 19.3% | -55.2% |
| IWM | Equity | 7.6% | 24.4% | -58.6% |
| EFA | Equity | 5.1% | 21.3% | -61.0% |
| EEM | Equity | 4.4% | 28.0% | -66.4% |
| EWH | Equity | 5.7% | 24.0% | -63.6% |
| VNQ | Real estate | 6.0% | 28.9% | -73.1% |
| AGG | Bonds | 3.0% | 5.3% | -18.4% |
| IEF | Bonds | 3.2% | 6.8% | -23.9% |
| TLT | Bonds | 2.7% | 14.8% | -48.4% |
| LQD | Bonds | 3.9% | 8.6% | -25.0% |
| TIP | Bonds | 3.2% | 6.2% | -14.5% |
| SHY | Cash-like | 2.0% | 1.5% | -5.7% |
| GLD | Commodities | 8.8% | 18.5% | -45.6% |
| DBC | Commodities | 2.3% | 19.3% | -76.4% |

*Full sample, 2006-2026, from adjusted closes. Volatility is the standard deviation of daily returns times the square root of 252.*

### 3.2 Quality checks

The data is complete and consistent. There are no missing prices in 5,216 days for 14 ETFs. The only calendar gaps longer than a long weekend are two genuine US market closures (2 January 2007 and Hurricane Sandy in October 2012). The longest run of an unchanged price is four days and belongs to SHY, whose price barely moves. Zero-return days are common only for SHY (8.7% of days). No unadjusted split is hiding in the series: every ETF's largest one-day move falls on a stress day, when the VIX stood between 27 and 83 (median 55). Examples are 18 March 2009 for IEF, when the Federal Reserve announced Treasury purchases, and 13 March 2023 for SHY, after the US regional-bank failures.

### 3.3 Fat tails

![SPY daily returns against a normal curve, and QQ plots](figures/eda_return_distribution.png)

Daily returns are not bell-shaped. SPY has 38 daily moves beyond 4 standard deviations, where a normal distribution allows 0.3. The Jarque-Bera test rejects normality for all 14 ETFs, and the median excess kurtosis is 11.0. On monthly data normality is still rejected for 12 of 14. Three design decisions follow. We report tail measures (maximum drawdown, value-at-risk, CVaR) next to volatility. We cap any single ETF at 35% of the strategic core. And we treat the volatility budget as a ceiling that the portfolio de-risks to respect, not as an average to hit.

### 3.4 Volatility clusters, returns do not

![Autocorrelation of SPY returns, squared returns and absolute returns](figures/eda_volatility_clustering.png)

SPY's lag-1 autocorrelation is -0.10 for returns and 0.25 for squared returns. The squared-return autocorrelation is still 0.06 at lag 40, and the Ljung-Box test finds clustering in 14 of 14 assets. On monthly data pooled over the 14 ETFs, this month's log volatility explains 47% of next month's (persistence 0.69, a half-life of about 1.8 months). This month's return explains 0.2% of next month's return (R-squared 0.002).

This is the empirical basis of the machine-learning design. Volatility is where a model can find a signal. Returns are close to a coin toss. The project therefore forecasts volatility with machine learning, and treats return forecasts with great caution.

![SPY realised volatility and the VIX](figures/eda_vix_vs_realised.png)

The VIX is a strong state variable. Across 5,174 days it correlates 0.70 with SPY's realised volatility over the following 21 trading days. It sits on average 3.6 volatility points above that realised value, which is the volatility risk premium. It cannot be used as a raw forecast, but it is a natural input to a supervised model that can learn the bias. SPY's trailing one-year volatility has ranged from 7% to 46%, so a fixed covariance matrix would overstate risk in calm periods and understate it in a storm.

### 3.5 Correlations in a crisis

![Correlation matrices: full sample and three crisis windows](figures/eda_correlation_crisis.png)

Diversification weakens exactly when it is needed. The average correlation between the five equity ETFs is 0.80 over the full sample, 0.91 in the 2008-09 crisis and 0.92 in February to April 2020. Property joins them (SPY with VNQ 0.93 in the 2020 window). Government bonds protected in both crises: SPY's correlation with IEF was -0.39 and -0.55. They did not protect in 2022, when it was +0.19.

### 3.6 The 2022 stock-bond regime change

![Rolling correlation of SPY with IEF and AGG](figures/eda_stock_bond_correlation.png)

A 60/40 portfolio rests on a low or negative stock-bond correlation. From 2006 to 2021 the average rolling SPY-IEF correlation was -0.39. From January 2022 it averaged +0.09 and was positive on 57% of days. In calendar 2022 SPY lost 18.2% and AGG lost 13.0%, so a daily-rebalanced 60/40 lost 15.6%, only 2.6 points less than equities alone. A robo-advisor calibrated only on 2008-2021 would have assumed a hedge that was missing when it was needed.

Harbour responds in two ways. It re-estimates correlations from the last three years at every rebalance. And its risk overlay watches volatility, which rose for bonds as well in 2022, not an assumed hedge. We also say plainly in section 7 that the overlay did not help in 2022.

### 3.7 Hong Kong equities

EWH correlates 0.70 with SPY and 0.83 with emerging-market equities, and has a beta of 0.87 to SPY. In the 2020 window its correlation with SPY was 0.87. It earned 5.7% a year against 10.4% for SPY, with a larger maximum drawdown. It is a risk asset that moves with global equities, so it adds little crisis protection. The optimiser sees this in the data and does not favour EWH on diversification grounds.

### 3.8 From evidence to design

| What the data shows | Where it appears in Harbour |
|---|---|
| Returns are close to unpredictable; volatility is persistent (R-squared 0.2% against 47%) | Machine learning forecasts volatility; return forecasts enter only as small, skill-scaled tilts |
| Volatility varies widely; the VIX is strong but biased | VIX and several volatility windows are model features |
| Fat tails | Drawdown and CVaR reported; 35% cap; the budget is a ceiling |
| Correlations rise in a crisis and the stock-bond hedge changed sign | Ledoit-Wolf shrinkage on a three-year window; overlay into short-term Treasuries |
| Drawdowns are deep and slow to recover | The questionnaire tests capacity and willingness to bear a loss; the app shows drawdown figures |

---

## 4. Risk profiling

The questionnaire lives in `backend/robo/risk_profile.py`. It is a suitability form written for Hong Kong, with HKD amounts. Its core idea is the one used in suitability practice: two different things limit how much risk is appropriate, and they must be measured separately.

- **Capacity for loss** is financial. It is how large a fall the person can absorb without damage to their life.
- **Willingness to take risk** is psychological. It is how the person expects to feel and act when markets fall.

### 4.1 The nine questions

| Dimension | Question id | What it asks |
|---|---|---|
| Capacity | `age` | Age band, from under 30 to 65 or over |
| Capacity | `horizon` | How long the money stays invested, from under 2 years to 20 years or more |
| Capacity | `income` | Income stability, from no regular income to a stable salary plus a second source |
| Capacity | `emergency_fund` | Months of living costs held in cash, from none to 12 or more |
| Capacity | `share_of_assets` | Share of total savings this investment represents, from over 75% to 10% or less |
| Willingness | `objective` | What the client wants: from protecting capital to the highest possible growth |
| Willingness | `drawdown_reaction` | Reaction to a 20% fall in a HKD 100,000 portfolio in one month |
| Willingness | `loss_tolerance` | Largest one-year loss accepted on HKD 100,000, from none to more than 20% |
| Willingness | `experience` | Most advanced investment held, from none to derivatives |

Every question has four or five options scored 0 to 4 points. Each has a help text that explains why it is asked.

### 4.2 Scoring rules

1. **Scale.** Each dimension's points are scaled to 0 to 100. Capacity has five questions (20 points available), willingness four (16 points).
2. **Levels.** Each 20-point band is one level. A score of 0 to 19.9 is level 1, and 80 or more is level 5.
3. **The lower level binds.** The final level is the lower of the capacity level and the willingness level. A person should not be given more risk than their finances or their nerves can carry. The result says which dimension bound, or "both" when they tie.
4. **Hard caps.** Three rules cap the level whatever the scores say. A horizon under two years caps the profile at level 1. No emergency fund caps it at level 2. No investment experience caps it at level 3. A cap is listed in the result only when it actually lowers the level, and then the binding dimension is reported as "rule".
5. **Warnings.** Two flags call for a conversation with an adviser instead of changing the score. One fires when the capacity and willingness levels differ by two or more. The other fires for a client aged 65 or over who expects to need the money within five years or has no investment experience.
6. **Reasons.** The result lists, in plain English, the two scores, the dimension that bound, and the one or two answers that held the score down most.

| Level | Profile | Volatility budget | Typical mix |
|---|---|---|---|
| 1 | Conservative | 4% | Mostly short-term bonds and cash-like ETFs, about 15% in equities |
| 2 | Moderately Conservative | 7% | Mostly investment-grade bonds, about 30% in equities and some gold |
| 3 | Balanced | 10% | Roughly half equities and half bonds, with some gold and real estate |
| 4 | Growth | 13% | About 70% in equities, the rest in bonds, gold and real estate |
| 5 | Aggressive | 16% | Almost all equities across the US, other developed markets and emerging markets |

*The "typical mix" is the description shown to the client. The actual mix comes from the optimiser and changes with the market (section 6).*

**A worked example.** A client aged 30 to 44, with a 10 to 20 year horizon, a stable salary, 6 to 12 months of savings and an investment that is 25% to 50% of their assets scores 70 on capacity (level 4, Growth). The same client wants "long-term growth", would "hold, but be worried" after a 20% fall, could accept a 10% loss, and has held funds or ETFs. That scores 56.2 on willingness (level 3, Balanced). The final level is 3, bound by willingness. The reasons say: "Your finances could carry more risk, but a portfolio you would abandon in a fall does not serve you." The scoring code returns exactly these values, and unit tests pin the rules.

### 4.3 Design choices and testing

The `min()` rule and the hard caps err on the side of caution, which is the direction the SFC expects when information is thin [R2 Q19]. Scoring is deterministic and has no state, so the same answers always give the same result. The 60 unit tests cover every question, the rule boundaries, the caps, the warnings and error handling. A test pins the option labels the rules refer to, so reordering the options fails loudly instead of silently changing the rules. Section 10 compares the questionnaire with the regulatory text and lists its gaps.

---

## 5. Machine learning

Machine learning does two jobs in Harbour. It forecasts the volatility of each ETF for the next month, where the data says there is a signal. It also forecasts relative returns, where the signal is thin, and so plays a small role. The code is in `backend/robo/forecast.py`, and notebook 02 reports every number below.

### 5.1 The panel, targets and features

The panel has one row per month-end and ETF. Features are known at the close of month *t*. Targets are realised over the next calendar month. The panel holds 3,290 rows (14 ETFs times 235 months) and has no missing values.

- **Volatility target.** `rv_next` is the standard deviation of daily log returns in month *t+1* times the square root of 252. Models predict its logarithm and the forecast is mapped back with the exponential. Volatility is positive and right-skewed. Taking logs cuts the skewness from 3.5 to -0.9 and treats errors as proportional.
- **Return target.** `ret_next` is the next month's simple return minus the T-bill return over the same days (an excess return).
- **Volatility features.** Log realised volatility over 5, 21, 63 and 252 days; 21-day downside semi-volatility; the 1-month return and its absolute value; the log VIX and its 1-month change; asset-class dummies.
- **Return features.** Momentum over 1, 3, 6 and 12-1 months; 1-month and 3-month realised volatility; the VIX; the term spread TNX minus IRX; the 12-month drawdown; asset-class dummies.

### 5.2 The leakage rule

A forecast made at month-end *T* is trained only on rows labelled before *T*. The newest such row has a target month that ends on *T*, so every training target was known when the forecast was made. Rows whose target month is unfinished are dropped. Four tests enforce this, and the first is also shown as a visible proof in notebook 02:

- Features at *T* are unchanged when all prices after *T* are replaced by random numbers (largest absolute difference 0.0).
- Rebuilding the panel from data cut at *T* leaves every candidate's forecast at *T* unchanged.
- Every training block ends before its test block.
- Every training target had ended by the first test month.

**No train/serve skew.** One function builds features for the training panel and for the live forecast. The live recommendation therefore uses the same code that was evaluated.

### 5.3 Walk-forward evaluation and the selection rule

![The expanding-window walk-forward scheme](figures/ml_walk_forward_scheme.png)

Models are refitted once a year on an expanding window. The first forecast comes after 60 months of history (March 2012). There are 15 refits and 2,450 out-of-sample asset-months, from 31 March 2012 to 30 September 2026.

We fixed the selection rule before looking at any result. The selected volatility model has the lowest QLIKE loss. The selected return model has the highest mean rank IC. QLIKE, `rv/p - log(rv/p) - 1`, punishes under-forecasting risk more than over-forecasting it, and it ranks forecasts correctly even though realised volatility is a noisy measurement (Patton, 2011). A portfolio only needs the order of assets to be right, so IC (the monthly Spearman correlation between forecast and outcome across the 14 ETFs) suits returns. Hyper-parameters were fixed in advance and deliberately conservative: ridge alpha 10 for volatility and 300 for returns, a random forest of 300 trees with depth 8, and shallow boosted trees. None was tuned on the evaluation period.

### 5.4 Volatility results

| Model | RMSE | MAE | Pooled R^2 | QLIKE | DM t vs naive |
|---|---|---|---|---|---|
| Last month (naive) | 0.0690 | 0.0367 | 0.386 | 0.0762 | n/a |
| EWMA (RiskMetrics 0.94) | 0.0629 | 0.0334 | 0.490 | 0.0631 | 6.6 |
| HAR (OLS on 1w, 1m, 3m vol) | 0.0617 | 0.0322 | 0.509 | 0.0659 | 3.4 |
| Ridge regression (selected) | 0.0595 | 0.0312 | 0.543 | 0.0583 | 4.6 |
| Random forest | 0.0595 | 0.0306 | 0.544 | 0.0619 | 5.9 |
| Gradient boosting (HGB) | 0.0607 | 0.0323 | 0.525 | 0.0650 | 3.8 |

*Out-of-sample, 2,450 asset-months. RMSE and MAE are on the volatility scale. R-squared is pooled over the 14 ETFs. DM t is the Diebold-Mariano (1995) statistic of the QLIKE gain over the naive forecast.*

![Volatility model comparison](figures/ml_vol_model_comparison.png)

Every model beats the naive forecast, and the Diebold-Mariano tests say the gains are not luck. The ridge model has the lowest QLIKE (0.0583), 24% below naive (0.0762) and 8% below EWMA (0.0631). The random forest has the lowest RMSE, but QLIKE decides. The margin over simple baselines is modest. Against EWMA the Diebold-Mariano t is 1.6, which is not significant at 5%. EWMA is a one-parameter rule and captures much of the signal. We kept it as a challenger in the backtest for that reason.

Three further points.

1. **Pooled R-squared flatters.** Bonds are always calmer than equities, so a model that knew only the asset class would score well. Within each asset the median R-squared is 0.21 for the selected model against -0.13 for naive, and the model beats naive for 14 of 14 ETFs (range 0.06 for EWH to 0.56 for SHY).
2. **Calibration is good.** A Mincer-Zarnowitz regression of realised on forecast volatility has a slope of 0.98 for the selected model and 0.92 for naive. A forecast of 20% is followed by about 20% on average, so the overlay can use forecasts at face value.
3. **Errors grow in a crisis.** In months that start with a VIX above 25 (12% of the sample) the mean absolute error is 6.5 volatility points, against 2.3 when the VIX is below 15. The model still cuts the naive error by 11% in stressed months. The weak spot is the onset of a crisis: the largest miss is March 2020, when SPY's realised volatility was 90% and the forecast made a month earlier was 25%. After the shock the forecast catches up within a month.

![Permutation importance of the volatility model's features](figures/ml_feature_importance.png)

| Feature | QLIKE rise when shuffled |
|---|---|
| Realised vol, 3 months | 0.120 |
| Realised vol, 1 month | 0.018 |
| Asset class | 0.013 |
| Realised vol, 1 year | 0.009 |
| Realised vol, 1 week | 0.006 |
| VIX change, 1 month | 0.004 |

*Permutation importance of the selected model, on the last three test blocks.*

Three-month realised volatility does most of the work, seven times the next feature. The VIX level scores about zero, because three months of realised volatility already carry the same information. The monthly change in the VIX still scores 0.004. Correlated features share credit, so single scores understate their importance.

### 5.5 Return results

| Model | OOS R^2 vs historical mean | Mean rank IC | IC t-statistic | Hit rate |
|---|---|---|---|---|
| Historical mean | 0.00% | 0.020 | 0.70 | 53.9% |
| Ridge regression | 0.05% | 0.006 | 0.18 | 52.5% |
| Gradient boosting (HGB) (selected) | -0.81% | 0.081 | 2.63 | 54.2% |

![Mean rank IC of the three return models, with intervals](figures/ml_return_ic.png)

Returns are barely predictable. The selected gradient-boosting model ranks assets with a mean rank IC of 0.081 (t = 2.6). It is small but distinguishable from zero. Its out-of-sample R-squared against the historical mean is -0.8%, so in squared error its size estimates are worse than a plain average (Campbell and Thompson, 2008). Its hit rate is 54.2% against 53.9% for the baseline.

Four reasons explain why monthly returns are so hard to predict. Noise swamps signal: for SPY, the best case, ten years of data are needed before the average excess return is distinguishable from zero, and for the median ETF 45 years. Markets compete signals away, and the rolling 36-month IC ranged from -0.08 to 0.18. The 14 ETFs move together, so there are far fewer independent observations than 14 times 175. And a ranking is not a magnitude.

Development transparency. Our first return models used the raw excess return as the target. Only the historical mean won, with IC 0.020. We then switched, on a priori grounds, to a volatility-scaled target, because pooled assets differ widely in scale. We tried no other variant. The IC of 0.081 is therefore one of three candidates after one design change, and we treat it as modest evidence at best.

### 5.6 Nested selection: removing look-ahead from the backtest

Applying the selection rule to the whole 2012-2026 period and then backtesting the winner would let the future choose the forecaster. The backtest instead repeats the choice at every annual refit using only out-of-sample results dated before it. Until 24 months of such results exist, theory-based defaults apply: HAR (Corsi, 2009) for volatility and the historical mean for returns.

| Refit (March) | Volatility model | Return model | IC track record at that date |
|---|---|---|---|
| 2012 | har | hist_mean | 0.000 |
| 2013 | har | hist_mean | 0.000 |
| 2014 | ewma | hgb | 0.056 |
| 2015 | ewma | hgb | 0.088 |
| 2016 | ewma | hgb | 0.133 |
| 2017 | ridge | hgb | 0.077 |
| 2018 | ridge | hgb | 0.088 |
| 2019 | ridge | hgb | 0.103 |
| 2020 | ridge | hgb | 0.085 |
| 2021 | ridge | hgb | 0.104 |
| 2022 | ridge | hgb | 0.105 |
| 2023 | ridge | hgb | 0.083 |
| 2024 | ridge | hgb | 0.077 |
| 2025 | ridge | hgb | 0.063 |
| 2026 | ridge | hgb | 0.082 |

![The model in force at each annual refit](figures/ml_nested_selection.png)

Honest selection costs little. The nested volatility forecasts have a QLIKE of 0.0594 against 0.0583 for the model picked with hindsight, a gap of 0.0011. The IC of the nested return forecasts is 0.052 against 0.081 for the hindsight pick, because the first two years run on the historical mean.

### 5.7 From forecast to view: sizing the tilt by skill

The raw return forecasts averaged 5.4% a year away from the market-implied returns in the backtest, 2.8 times the size of the prior they were meant to adjust, although the model has no out-of-sample edge in squared error. Harbour's first two designs fed them to Black-Litterman at face value, and the result was poor (section 8). The final design keeps what the model has shown it can do, a modest ranking, and sets the size of the tilt by its demonstrated IC. Section 6.5 gives the rule. With an IC near 0.08 the average tilt falls to 0.85% a year.

![Size of raw views, skill-scaled tilt and prior over time](figures/ml_view_tilt_size.png)

**Why this is justified.** Volatility forecasting has a clear, significant edge and drives the risk overlay. Return forecasting has a thin edge and drives only a small tilt, sized by evidence, and absent for the first 24 months. The architecture puts each model where its evidence supports it. The backtest then tests whether even the small tilt pays. It does not (section 7).

---

## 6. Portfolio construction

### 6.1 The textbook problem and its instability

Markowitz (1952) chooses weights from expected returns and a covariance matrix. For a client with volatility budget $\sigma^*$ Harbour solves

$$
\max_{w}\ \mu^\top w \quad \text{subject to} \quad \sqrt{w^\top \Sigma w} \le \sigma^*,\quad \mathbf{1}^\top w = 1,\quad 0 \le w_i \le 0.35 .
$$

The solution quality depends on the quality of $\mu$ and $\Sigma$, not on the optimiser. Michaud (1989) called the method an "error maximiser": it puts the most weight on the assets whose estimated return is most overstated. We measured this with a bootstrap of 200 resamples of 60 months each.

![Weight ranges and promised against delivered Sharpe ratio, 200 bootstrap resamples](figures/portfolio_estimation_error.png)

Classic maximum-Sharpe portfolios built from sample inputs have an average weight standard deviation of 10.8% per ETF, 14 different ETFs as the largest holding, and differ from each other by 63% of their value on average. They promise a Sharpe ratio of 1.06 on the months they were fitted to and deliver 0.42 on months they did not see. The Harbour core (no return views, because those need daily features) has a weight standard deviation of 2.2%, one different top holding, and differs by 17%. It promises 0.54 and delivers 0.51. Shrinking the covariance alone barely helps (61% against 63%), so the sample-mean input is the main culprit. This experiment justifies the next three choices.

![Efficient frontiers from three sets of inputs](figures/portfolio_efficient_frontiers.png)

The same assets give very different frontiers under different inputs. With sample inputs the best 10%-volatility portfolio promises 11.2% a year, holds an effective 3.8 ETFs, and is driven by the last five years' winners (GLD averaged 15.1% a year and DBC 12.6%). With Harbour's inputs it promises 6.4%.

### 6.2 Ledoit-Wolf covariance

The sample covariance of 14 assets from three years of data is noisy. Ledoit and Wolf (2004) shrink it towards a calm target:

$$
\hat{\Sigma} = (1-\hat\rho)\,S + \hat\rho\,\frac{\operatorname{tr}(S)}{p}\, I ,
$$

where $S$ is the sample covariance, $p=14$ and the shrinkage intensity $\hat\rho$ is estimated from the data. The strategic core uses this matrix on 756 trading days (three years). It moves slowly, so the core does not churn.

### 6.3 Reverse optimisation: the equilibrium prior

Instead of historical average returns, Harbour starts from the returns that make a reference portfolio optimal. The reference portfolio is a global multi-asset mix: about 51% equities and real estate, 38% bonds, 6% cash-like and 5% commodities. With risk aversion $\delta = 2.5$ (He and Litterman, 1999),

$$
\pi = \delta\, \hat\Sigma\, w_{\text{ref}} .
$$

With no views the portfolio is simply a scaled version of the market.

### 6.4 Black-Litterman with Idzorek confidence

Black and Litterman (1992) blend the prior with views $q$ (one absolute view per asset). The uncertainty of each view follows Idzorek (2005), from a confidence $c \in [0,1]$:

$$
\Omega = \operatorname{diag}\!\Big(\tfrac{1-c}{c}\,\tau\,\hat\Sigma_{ii}\Big), \qquad
\mu_{BL} = \pi + \tau\hat\Sigma\,(\tau\hat\Sigma + \Omega)^{-1}\,(q - \pi) .
$$

This equals the standard form $[(\tau\hat\Sigma)^{-1}+\Omega^{-1}]^{-1}[(\tau\hat\Sigma)^{-1}\pi+\Omega^{-1}q]$, and a test checks the two against each other. Here $\tau = 0.05$ and $c = 0.25$. At $c=0$ the views are ignored and $\mu_{BL}=\pi$. At $c=1$ (capped at 0.999) the posterior lands within 0.2% of the views.

### 6.5 Grinold-Kahn skill scaling

The views $q$ are not the raw forecasts. For each ETF the model's monthly forecast $\hat r_i$ is turned into a standardised score and then into a tilt (Grinold and Kahn, 2000):

$$
s_i = \frac{12\,\hat r_i}{\hat\sigma_i}, \qquad
z_i = \operatorname{clip}\!\Big(\frac{s_i-\bar s}{\operatorname{sd}(s)},\,-3,\,3\Big), \qquad
\alpha_i = \max(IC,0)\;\hat\sigma_i\; z_i, \qquad q = \pi + \alpha .
$$

$\hat\sigma_i$ is the ML volatility forecast and $IC$ is the demonstrated rank IC of the return model in force, measured only from out-of-sample forecasts dated before the decision. An IC of 0.08 means that a one-standard-deviation signal moves an asset's expected return by 8% of its volatility. With zero or negative skill there is no tilt. In the backtest the IC is zero for the first 24 months, so there are no views at all in 2012-13.

### 6.6 The strategic core

The core is the highest-return portfolio within the client's volatility budget, under the Ledoit-Wolf covariance, with a 35% cap per ETF (the problem in 6.1 with $\mu=\mu_{BL}$ and $\Sigma = \hat\Sigma$). SLSQP solves it from an equal-weight start with analytic gradients. If the solver fails, the code falls back to the minimum-variance portfolio and never returns NaN.

### 6.7 The ML risk overlay with an exact quadratic scale

The core is built on the slow covariance. The ML volatility forecast then checks it. Let $\Sigma_{ML} = D R D$, where $D$ holds the ML volatility forecasts and $R$ is the Ledoit-Wolf correlation matrix. If the core's forecast volatility $\sqrt{w^\top \Sigma_{ML}\, w}$ is within the budget, nothing changes. Otherwise the portfolio is $k\,w + (1-k)\,e_{\text{SHY}}$, where $e_{\text{SHY}}$ puts all weight in short-term Treasuries, and $k$ is the largest value at which the blend's forecast volatility equals the budget exactly. With $d = w - e_{\text{SHY}}$, $a = e^\top\Sigma_{ML} e$, $b = e^\top\Sigma_{ML} d$ and $c_2 = d^\top\Sigma_{ML} d$, the condition is a quadratic in $k$:

$$
a + 2bk + c_2 k^2 = \sigma^{*2}
\quad\Longrightarrow\quad
k = \frac{-b + \sqrt{b^2 - c_2\,(a - \sigma^{*2})}}{c_2} .
$$

The textbook shortcut $k=\sigma^*/\sigma_{\text{core}}$ treats SHY as riskless. SHY has small but non-zero risk and moves with the core's bonds. In the backtest the shortcut overshot the budget in 89% of overlay months, by 0.03 to 0.11 points of volatility on average and up to 0.5 points for the Conservative profile. The exact solution makes the budget a true ceiling. The overlay never borrows to reach the budget. SHY may pass the 35% cap only through the overlay, because that weight is de-risking, not a concentrated bet. The idea is volatility-managed investing (Moreira and Muir, 2017).

### 6.8 The rebalancing band

Trading costs money. Harbour monitors monthly and trades to the new target only if some asset is more than five percentage points away from its target, measured against the drifted holdings:

$$
\text{trade} \iff \max_i \big|\,w^*_i - w^{\text{drift}}_i\,\big| > 0.05 .
$$

Otherwise it keeps the drifted holdings, with no trade and no cost. Transaction-cost theory says the best policy has a no-trade region around the target (Constantinides, 1986), and a five-point threshold is a common practitioner rule (Masters, 2003). The band applies to rebalancing, not to a fresh recommendation.

### 6.9 The live Balanced example

On 20 November 2026 the VIX was 35.9 and the risk-free rate 4.12%. The Balanced profile (budget 10%) produced this recommendation (model version 3.0.0, ridge for volatility, hgb for returns, view skill IC 0.0806):

| Step | Result |
|---|---|
| Strategic core (Ledoit-Wolf, skill-scaled views, 35% cap) | SPY 29.7%, SHY 30.2%, EFA 16.3%, EEM 7.4%, IWM 7.2%, VNQ 6.2%, TLT 2.9% |
| ML forecast volatility of the core | 14.8%, against a 10% budget |
| Overlay scale $k$ | 0.669: keep 66.9% of the core, move 33.1% of the portfolio into SHY |
| Final weights | SHY 53.3%, SPY 19.9%, EFA 10.9%, EEM 5.0%, IWM 4.8%, VNQ 4.2%, TLT 1.9%; the other seven ETFs 0% |
| By class | Cash-like 53.3%, equity 40.6%, real estate 4.2%, bonds 1.9% |
| Forecast volatility, expected return, Sharpe | 10.0%, 5.74%, 0.16 |

SHY's 53.3% is the core's 30.2% times 0.669 plus the 33.1% moved by the overlay. The ML model forecasts 24.8% volatility for SPY against 14.4% trailing one-year volatility, which reflects the VIX at 35.9. The ML tilts $\alpha$ are small: EEM +1.09%, SPY +1.08% and IWM +1.05% a year, with GLD at -2.29% the most negative. The other four profiles also meet their budgets exactly, with scales of 0.710, 0.667, 0.673 and 0.676 for profiles 1, 2, 4 and 5.

![The five profile portfolios on 20 November 2026 and the overlay trigger](figures/portfolio_profiles_today.png)

This will look striking in a demo, and it is the overlay doing its job. At a VIX of 35.9 the model forecasts that the core would run well above 10%.

---

## 7. Backtest methodology and results

### 7.1 Method

The backtest is in `backend/robo/backtest.py`. Notebook 03 re-runs it from the data snapshot and asserts that every metric of every strategy equals `backtest.json`.

- **Period.** 30 March 2012 to 30 October 2026. 175 monthly rebalances, on the last trading day of each month that has an ML forecast (30 March 2012 to 30 September 2026). The last holding period ends on the last trading day of October 2026. Data from 2 to 20 November 2026 is not in the test.
- **No look-ahead.** One function, `snapshot_at(date, ...)`, assembles everything a strategy may see at a rebalance date. It cuts prices and macro data at the date, reads the ML forecast by the date's calendar month-end label, and refuses any date that is not a month-end trading day. Forecasts come from models refitted on finished rows only, with the choice of model made by nested selection (section 5.6), and the IC that sizes the views comes only from earlier results.
- **Costs.** 10 bps per unit of value bought or sold: $\text{cost} = 0.001 \sum_i |w^*_i - w^{\text{drift}}_i|$. Turnover is one-way, so a full rebalance costs twice the turnover times 10 bps. The first purchase is not charged and is not counted (it is the same for every strategy). All figures are net of costs.
- **Drift and band.** Between rebalances, weights drift with prices. Harbour strategies apply the 5-point band against the drifted holdings. Benchmarks and the no-band ablation trade fully every month.
- **Risk-free rate.** The 13-week T-bill yield.
- **Strategies.** Four benchmarks (equal weight, 60/40, classic Markowitz on five years of sample inputs, minimum variance), five Harbour profiles and seven Balanced ablations: 16 in all. Every optimised strategy shares the long-only 35% cap.
- **Metrics.** CAGR is geometric. Volatility is the daily standard deviation times $\sqrt{252}$. Sharpe is the mean daily excess return over its standard deviation times $\sqrt{252}$. Sortino uses the downside deviation of daily excess returns. Calmar is CAGR over the absolute maximum drawdown. VaR and CVaR at 95% are historical, daily, and shown as loss fractions. Turnover is the mean one-way turnover per rebalance date, counted as zero in months without a trade.
- **Reproducibility.** The file is deterministic. Two runs give identical JSON apart from the timestamp. There were 0 optimiser fallbacks.

Tests check the controls. We injected three bugs on purpose (a look-ahead leak, free trading, and turnover not halved). Each was caught by 3 to 7 tests.

### 7.2 Results for all strategies

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Calmar | VaR 95% (1 day) | CVaR 95% (1 day) | One-way turnover per month | Total return |
|---|---|---|---|---|---|---|---|---|---|---|
| Equal weight (1/N) | 5.27% | 8.17% | 0.46 | 0.64 | -19.8% | 0.27 | 0.77% | 1.19% | 1.1% | 111% |
| 60/40 (SPY/AGG) | 9.31% | 10.20% | 0.76 | 1.06 | -21.6% | 0.43 | 0.96% | 1.52% | 0.7% | 265% |
| Classic Markowitz (sample inputs, max Sharpe) | 6.97% | 8.01% | 0.67 | 0.94 | -17.3% | 0.40 | 0.74% | 1.26% | 6.8% | 167% |
| Minimum variance (Ledoit-Wolf) | 2.32% | 3.39% | 0.19 | 0.26 | -12.8% | 0.18 | 0.31% | 0.51% | 1.4% | 40% |
| Harbour 1 Conservative | 2.96% | 3.94% | 0.33 | 0.45 | -12.6% | 0.24 | 0.37% | 0.60% | 9.8% | 53% |
| Harbour 2 Moderately Conservative | 4.64% | 6.40% | 0.47 | 0.65 | -15.9% | 0.29 | 0.61% | 0.97% | 17.2% | 93% |
| Harbour 3 Balanced | 5.25% | 9.15% | 0.42 | 0.57 | -21.5% | 0.24 | 0.87% | 1.39% | 22.2% | 111% |
| Harbour 4 Growth | 5.59% | 11.82% | 0.38 | 0.51 | -27.8% | 0.20 | 1.12% | 1.79% | 19.8% | 121% |
| Harbour 5 Aggressive | 5.52% | 14.12% | 0.33 | 0.45 | -35.0% | 0.16 | 1.38% | 2.10% | 17.8% | 119% |

![Growth of 1 and drawdown for Harbour Balanced and four benchmarks](figures/bt_growth_drawdown.png)

How to read the table.

- **60/40 wins on return.** It earned 9.31% a year against 5.25% for Harbour Balanced, with almost the same worst drawdown (-21.6% against -21.5%). Its Sharpe ratio is 0.76 against 0.42. Equal weight (0.46) ties Harbour in statistical terms.
- **The test window favours 60/40.** SPY returned 14.2% a year over 2012-2026 against 3.6% a year over the six years before it in the same data. A 60/40 portfolio is mostly SPY. Harbour is spread over 14 ETFs and caps any one at 35% of the core, so it cannot be as concentrated in the winner.
- **Return does not rise with risk.** Growth earned 5.59% and Aggressive 5.52%, and Aggressive had a worst drawdown of -35.0%. The 35% cap and the overlay limit how much equity risk a profile can take, and in this sample extra risk was not paid.
- **Costs matter.** Balanced trades 22.2% of the portfolio a month on average, against 0.7% to 1.1% for the simple benchmarks.

### 7.3 Risk targeting

A risk profile is a promise about volatility. The test compares the volatility each profile realised, net of costs, with its budget. The budget is a ceiling, so a portfolio may undershoot.

| Profile | Volatility budget | Realised volatility | Ratio | Max drawdown | Worst month |
|---|---|---|---|---|---|
| 1 Conservative | 4.0% | 3.94% | 0.99 | -12.6% | -4.1% |
| 2 Moderately Conservative | 7.0% | 6.40% | 0.91 | -15.9% | -5.2% |
| 3 Balanced | 10.0% | 9.15% | 0.92 | -21.5% | -6.9% |
| 4 Growth | 13.0% | 11.82% | 0.91 | -27.8% | -10.1% |
| 5 Aggressive | 16.0% | 14.12% | 0.88 | -35.0% | -12.7% |

![Realised volatility against budget for the five profiles](figures/bt_risk_targeting.png)

Every profile realised less volatility than its budget (ratios 0.88 to 0.99), and realised volatility rises with the profile. Conservative sits almost exactly on its budget. The higher profiles undershoot, Aggressive most. Three design choices explain this: the 35% cap limits how much risk the core can reach, the overlay moves to short-term Treasuries and never borrows, and months with de-risking pull the average down. Version 1 broke the promise: its Conservative profile realised 1.20 times its budget and Moderately Conservative 1.10 times. A ceiling that is respected is the right behaviour for a suitability promise. The cost is that a client who expects to sit at the budget is in fact at about 92% of it. The worst drawdown, from -12.6% to -35.0%, is what a client lives through, and the app shows it next to the volatility.

### 7.4 What each ingredient adds

Seven variants change one thing at a time on the Balanced profile.

| Balanced variant | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Turnover per month | Months traded | Months de-risked |
|---|---|---|---|---|---|---|---|---|
| Harbour v3 Balanced (the product) | 5.25% | 9.15% | 0.42 | 0.57 | -21.5% | 22.2% | 79% | 19% |
| v1: ML covariance, raw views, no overlay, no band | 3.46% | 10.08% | 0.22 | 0.30 | -28.6% | 38.9% | 100% | - |
| v2: raw views at face value | 4.56% | 9.26% | 0.34 | 0.47 | -23.1% | 31.1% | 83% | 21% |
| No overlay (core only) | 5.63% | 10.82% | 0.40 | 0.54 | -31.5% | 21.6% | 79% | - |
| EWMA overlay instead of ML overlay | 5.24% | 8.99% | 0.42 | 0.58 | -21.1% | 22.3% | 79% | 23% |
| No return views (confidence 0) | 5.97% | 9.06% | 0.50 | 0.68 | -19.2% | 5.3% | 30% | 20% |
| No band (trade every month) | 5.22% | 9.17% | 0.42 | 0.56 | -21.5% | 22.9% | 100% | 19% |
| Views at 100% confidence | 4.32% | 9.33% | 0.32 | 0.43 | -25.9% | 40.8% | 87% | 19% |

![Ablation results: Sharpe ratio and maximum drawdown](figures/bt_ablation.png)

**The risk overlay works as a risk control.** Compared with no overlay, it cuts realised volatility from 10.82% to 9.15% (budget 10%), the worst drawdown from -31.5% to -21.5%, and the loss in the 2020 crash window (19 February to 23 March) from -31.4% to -21.4%. CAGR falls by 0.38 points (5.63% to 5.25%) and the Sharpe ratio rises slightly (0.40 to 0.42). It de-risks in 19% of months, and the largest move was 74% of the core in March 2020. It did nothing in 2022, when stocks and bonds fell together: -14.8% with the overlay and -14.7% without. It protects against volatility spikes, not against a slow, correlated repricing.

![The overlay scale over time against the VIX](figures/bt_overlay_vs_vix.png)

**The ML overlay ties a simple EWMA overlay.** Sharpe 0.42 against 0.42, CAGR 5.25% against 5.24%, worst drawdown -21.5% against -21.1%. The two scale series correlate at 0.94. The ML model's better QLIKE (section 5.4), which is not significant against EWMA, did not become a portfolio edge. This is a no-gain finding. The ML model is no worse than a one-parameter filter, and not proven better.

**The return views do not pay.** Before costs, CAGR is 6.10% with no views, 5.81% with skill-scaled views and 5.34% at 100% confidence. Return falls as trust in the views rises. After costs the Sharpe ratios are 0.50, 0.42 and 0.32, and turnover is 5.3%, 22.2% and 40.8%. The best Harbour variant in this sample is the one with the views switched off. Even a tilt that averages under one point a year flips the optimiser's corner solution, and a core that changes by 23% a month costs 0.56 points a year against 0.14 without views.

**The band is small with views on and large with views off.** With views on, the targets move by more than five points in most months, so the band saves a trade in only 21% of months (turnover 22.2% against 22.9%). With views off it trades in 30% of months and turnover is 5.3%. A band works when the targets are stable.

![Turnover and the cost of trading for each design](figures/bt_turnover_costs.png)

**Costs do not explain the ranking.** With free trading the Sharpe ratio is 0.48 for v3 and 0.51 without views. At 50 bps, a stress case for a small account, it is 0.19 and 0.44. A Hong Kong retail client faces platform, custody and currency-conversion charges that are not in the backtest. They would push every strategy down and favour the low-turnover variants.

### 7.5 How much to trust these numbers

The standard error of an annual Sharpe ratio over 14.6 years is about 0.27. Many gaps are therefore within noise. We bootstrapped the differences in blocks of six months, which keeps the dependence between neighbouring months.

| Comparison (Balanced against...) | Sharpe difference | 90% interval | Reading |
|---|---|---|---|
| 60/40 | -0.39 | -0.61 to -0.18 | A real shortfall in this sample |
| Equal weight | -0.02 | -0.23 to +0.19 | A tie |
| Same design without views | -0.09 | -0.20 to +0.03 | Not resolvable |
| v2 (raw views) | +0.08 | -0.23 to +0.42 | Not resolvable |
| EWMA overlay | -0.01 | -0.03 to +0.02 | A tie |

Only the large differences are resolvable: the gap to 60/40 and the drawdown protection of the overlay. We do not claim that v3 beats v2 or that the ML overlay beats EWMA.

### 7.6 Honest interpretation

- **What is supported.** Realised volatility stays inside the budget for all five profiles. The overlay measurably cuts drawdowns in volatility spikes. Shrinkage and an equilibrium prior control estimation error (section 6.1). The design process diagnosed real problems and fixed them (section 8).
- **What is not supported.** Harbour does not beat 60/40 or equal weight on Sharpe in this sample. The ML return views do not add value. The ML volatility model does not beat EWMA at portfolio level.
- **Overfitting.** Harbour was designed while looking at this backtest. Sixteen strategies were evaluated on one history, and the v2 and v3 designs were responses to earlier results. That is the situation in which a backtest overstates what to expect (Bailey, Borwein, Lopez de Prado and Zhu, 2014). Three things limit the damage. The v3 rule is a textbook formula written into the specification before its result existed, and nothing else was tuned afterwards. The ML models were evaluated out of sample with a stated rule and nested selection. And we report the disappointing parts. The best-looking variant (no views) was found by looking at the results, and we do not present it as an out-of-sample expectation.
- **Simplifications.** Trades execute at the close used for the signal, which is slightly optimistic. There are no taxes, platform fees or bid-ask spread beyond the 10 bps, and no currency conversion.

---

## 8. Challenges and how we solved them

### 8.1 The design story: v1, v2, v3

The final design was not one clean idea. We ran the backtest, read what it said, and fixed the diagnosed problem, three times.

| Version | Idea | What the backtest showed (Balanced) |
|---|---|---|
| v1 | Re-optimise every month with the ML covariance in both the prior and the volatility constraint; raw ML views; full rebalancing | Sharpe 0.22, CAGR 3.46%, turnover 38.9% a month, cost drag 0.97 points a year, worst drawdown -28.6%. Conservative realised 1.20 times its budget. |
| v2 | Give each estimate the job it is good at: slow Ledoit-Wolf core, ML volatility overlay, 5-point band | Sharpe 0.34, CAGR 4.56%, turnover 31.1%, drawdown -23.1%, risk inside budget. Raw views still churned the core. |
| v3 (frozen) | Size the views by demonstrated skill, alpha = IC x volatility x score; no views until a 24-month track record | Sharpe 0.42, CAGR 5.25%, turnover 22.2%, cost drag 0.56 points, drawdown -21.5% |

![Monthly target weights of v1, v2, v3 and the no-views variant](figures/bt_design_target_weights.png)

**Diagnosis 1: corner-solution instability (v1).** "Maximise return within a volatility ceiling, with a 35% cap" has corner solutions. Whichever few assets look best in this month's estimates get the cap, and the rest get nothing. A new covariance forecast each month moves the corner. Trading between corners cost 0.97 points a year. This is Michaud's error maximisation in the time dimension. The fix was to give the slow, shrunk covariance the job of setting the mix and the ML forecast the job of controlling risk.

**Diagnosis 2: views at face value from a model with no out-of-sample edge (v2).** Turnover stayed at 31% because the raw views averaged 5.4% a year from the prior, 2.8 times its size. The worst case was 2012-13, when the default return model is the historical mean: extrapolating past winners put the portfolio into whatever had just gone up. At the end of 2012 the v2 target was TLT 35%, GLD 35% and EEM 28%. In 2013 v2 returned -17.1% against +9.1% for the variant without views. The fix was Grinold and Kahn's rule, with no views until the model has a track record.

**Diagnosis 3: the v3 result needs a careful reading.** Over the full sample v3 beats v2 on every measure. But the gain comes entirely from the 24 view-free months of 2012-13. In those months v3 holds no views and returned +16.3% against -5.5% for v2 and -7.7% for v1.

![Where v3's gain over v2 comes from](figures/bt_design_subperiods.png)

From March 2014, when the skill-scaled views are active, v3 has a Sharpe ratio of 0.34, v2 has 0.44 and the same portfolio without return views has 0.43. The skill-scaled views fixed the failure they were designed for (oversized views). They did not add value. We report this as it is. The design is frozen, so we did not try to fix it by tuning.

### 8.2 Other challenges

| Challenge | What happened | How we solved it |
|---|---|---|
| **Selection look-ahead** | Choosing the best model over 2012-2026 and then backtesting it lets the future pick the forecaster. | Nested selection at each annual refit, with theory-based defaults for the first 24 months. Cost: 0.0011 of QLIKE. |
| **Train/serve skew** | Features built one way for training and another for the live forecast would silently break the evaluation. | One feature path feeds both the panel and the live forecast. Tests change or delete the future and check that nothing moves. |
| **Date labels** | Panel dates are calendar month-ends, which can fall on a weekend. An exact lookup on a trading day raised a KeyError. | Forecasts are looked up by the calendar month-end label of the rebalance day, and `snapshot_at` refuses mid-month dates. |
| **Overfitting to one history** | Three designs and 16 strategies on one 14.6-year history. | The v3 rule was fixed in the specification before its result existed, and the design was then frozen. The limits are in section 7.6. |
| **SHY overlay scaling** | The shortcut k = target / core volatility treats SHY as riskless and overshot the budget in 89% of overlay months. | Solve the quadratic exactly (section 6.7). The budget is now a literal ceiling. |
| **Cold start** | The first live request waits for one model fit (about 10 to 12 s alone). A request that arrived during the start-up fit took 18.6 s. | A background thread warms the models at start-up, and one lock makes sure the fit happens once. Later requests take about 0.15 to 0.20 s. |
| **Network and data** | The data source is an unofficial interface that can change or fail, and connections dropped during the build. | A committed CSV snapshot makes every test, notebook and demo reproducible offline. A failed refresh keeps the old data and says so. |
| **A stale server** | During integration an old server process held port 8000 and served the previous version of the API. | We spotted it because `/api/health` reported the old model version, and stopped the process. The browser tests now start the server on a free port with a temporary audit log. |
| **Questionnaire and audit gaps** | We found gaps against the regulatory text. | They are listed, not hidden: section 10 and the Disclosures page state them. |

---

## 9. User interface and integration

The front end has six views. The API serves it, so one process runs the whole demo. Screenshots are in `docs/screenshots/`, rebuilt by `scripts/screenshots.py`.

### 9.1 The views

**Profile.** The nine questions with help text. The result shows the level, both scores, which dimension bound, any hard cap and any warning, and the plain-English reasons. Answers persist in the browser, with every storage access guarded.

![Profile questionnaire](screenshots/01-profile-questionnaire.png)

![Profile result](screenshots/02-profile-result.png)

**Portfolio.** The recommendation for the chosen profile and amount: holdings with core weight and final weight, prior return, ML tilt and blended return; the risk overlay panel (forecast volatility against the budget and the share of the core kept); risk contributions; the efficient frontier with the portfolio and the five profile points; and a 10-year Monte Carlo projection (5,000 seeded paths, lognormal monthly steps). A frontier caption is computed from the data. The frontier is the strategic Ledoit-Wolf view, so a portfolio that holds part of the core in SHY can sit below it, and the page explains why.

![Portfolio view](screenshots/03-portfolio.png)

**Sensitivity control.** The weight given to the model's return forecasts can be set to 0, 25, 50 or 100%. The label says the recommendation uses 25%. Any other value shows "This is not Harbour's recommendation; it is recorded as a non-standard run." We made this a sensitivity analysis, not a recommendation dial, because section 10 notes that a client-set model weight cuts across firm-level supervision of the algorithm [R1 paras 4.8, 4.9].

**Backtest.** The full results table, the growth and drawdown chart, risk targeting, a "how each strategy is built" table, the design story (v1 to v2 to v3) with sentences computed from the metrics, the split at the first month with views, the ablations with a statement of which variant has the highest Sharpe, and the IC path as a chart. The page states the unfavourable results from the data.

![Backtest view](screenshots/04-backtest.png)

**Market.** Prices, one-month and one-year returns, volatility, drawdown, a rebased history chart and the correlation matrix. A failed refresh keeps the old data and says so.

![Market view](screenshots/05-market.png)

**Model.** The evaluation tables, permutation importance, a sample forecast chart and a plain-language reading of the results, with the Diebold-Mariano column explained.

![Model view](screenshots/06-model.png)

**Disclosures.** Thirteen sections written from the regulatory analysis: licensing, suitability and what the questionnaire does not do, the audit log, KYC and AML checks not performed, fully automated operation, rebalancing, model limits, past performance, data source and licence limits, and a contact line.

![Disclosures view](screenshots/07-disclosures.png)

![Portfolio view at 390 px width](screenshots/08-portfolio-phone-390.png)

The layout works at 390 px with no sideways page scroll. The design follows a minimalist brief: warm monochrome, serif headings, hairline borders, no gradients and no icon library. Fonts are self-hosted.

### 9.2 API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Status, model version (3.0.0), last data date |
| GET | `/api/universe` | The 14 ETFs with class and description |
| GET | `/api/questionnaire` | Questions, options and the five profiles |
| POST | `/api/profile` | Scores the answers; returns the result and a `profile_id`; writes a profile audit record |
| POST | `/api/portfolio` | Builds the recommendation for a level or custom target; writes an advice audit record |
| GET | `/api/backtest` | Contents of `backtest.json` |
| GET | `/api/model` | Contents of `model_eval.json` |
| GET | `/api/market` | Market overview |
| POST | `/api/refresh` | Re-downloads the snapshot; keeps the old one if the download fails |
| GET | `/api/audit` | Audit records, newest first |

Inputs are validated (422 for bad input, 503 if data is missing). If an audit record cannot be written, no profile or advice is issued.

### 9.3 Audit log

Every successful profile call appends a record with a random `profile_id`, a timestamp, the questionnaire answers and the result (level, scores, binding dimension, caps, warnings). Every successful portfolio call appends an advice record with an `advice_id`, the `profile_id` (or null), the level, target volatility, amount, view confidence, a `method_default` flag (false if the caller changed the view confidence or target), the weights, the overlay scale, the model version and the data date. Fixed seeds, the logged version and the logged data date let a reviewer reproduce any past advice. The log is an append-only file. It is not tamper-evident, and `/api/audit` has no authentication. That is acceptable for a local prototype only, and the Disclosures page says so.

### 9.4 Testing

| Area | Tests |
|---|---|
| Risk profile | 60 |
| Optimiser | 58 |
| Forecasting | 26 |
| Nested selection | 24 |
| Construction | 128 |
| Backtest | 84 |
| Advisor | 117 |
| API | 83 |
| End-to-end (13 contract, 7 browser) | 20 |
| **Total** | **600** |

The last full run gave 593 passed and 7 skipped. The 7 skipped are the browser tests, which run only with `HARBOUR_E2E=1`, and all 20 tests in `test_e2e.py` pass with it. The browser tests start the real server on a free port with a temporary audit log. In Chromium they answer the questionnaire, open every view, check the overlay and the sensitivity notice, check deep links and the 390 px layout, and fail on any console error, uncaught exception or HTTP status of 400 or more. The contract tests read every API payload as its TypeScript interface. The front end builds with zero TypeScript errors in strict mode. The tests block the network and use temporary files, so the suite never touches the real audit log.

---

## 10. Regulatory implications and compliance strategy

This section summarises [REGULATORY.md](REGULATORY.md), a student analysis of public regulatory texts prepared on 21 November 2026. It is not legal advice. References in the form [R1 para 4.6] point to the numbered list at the end of this report, which is the list in that document. "Analysis" marks our own inference, which the cited text does not state. "Not verified" marks a point we could not confirm from a primary text.

### 10.1 Position in one paragraph

A launched Harbour would be a regulated business. A tool that makes specific recommendations from a client's own risk profile is advising on securities, Type 4 [R8 para 1.4.10]. Automatic rebalancing under delegated discretion would, in our analysis, be asset management, Type 9, which the SFC ties to properly delegated discretionary authority [R8 para 1.4.24]; the SFC treats auto-rebalancing as a recommendation that triggers suitability [R2 Q11]. Placing orders would, in our analysis, engage dealing in securities, Type 1 [R2 Q1]. That means a licensed corporation with at least two responsible officers per activity [R8 paras 3.2.3 to 3.2.5]. The prototype holds no accounts, executes no trades and is not marketed to the public, so it is not plainly "carrying on a business". The Disclosures page says it is unlicensed and gives no advice.

### 10.2 Licensing and the offer of overseas ETFs

A corporation needs a licence if it carries on a business in a regulated activity in Hong Kong (s.114 SFO), or actively markets such services to the public (s.115) [R8 para 1.2.1]. The SFC's factors for active marketing include a marketing plan, "push" promotion, and services in Chinese and in Hong Kong dollars [R9]. Capital depends on the activity and on whether the firm holds client assets [R8 para 3.2.18], and intermediaries must notify the SFC of robo-advisory services [R8 para 9.14.1]. Analysis: a robo-adviser that charges an advisory fee is a distinct service and should plan on its own Type 4, and Type 9 if discretionary [R8 para 1.3.4]. We did not read the s.114 and s.115 offence provisions or penalties (not verified).

Harbour's universe is 14 US-listed ETFs. Part IV of the SFO restricts offers of unauthorised collective investment schemes, and the Guidelines give overseas exchange-traded ETFs as an example [R1 para 3.9(b)]. A recommendation to a client in a one-to-one advisory relationship, after KYC, is unlikely to be an invitation to the public, but the SFC still expects access controls and encourages professional advice [R2 Q3, Q13]. Analysis: a launch would show named ETFs only after the questionnaire. The prototype's Market view shows them to any visitor, which is acceptable for a classroom demonstration.

### 10.3 The SFC online-platform Guidelines

The Guidelines on Online Distribution and Advisory Platforms (July 2019) are issued under s.399 SFO. They are not law, but a breach may be admitted in evidence and may bear on fitness and properness [R1 paras 1.6, 1.7]. Six core principles apply [R1 paras 2.2 to 2.7]: proper design, clear information for clients, risk management and testing, governance, annual review, and record keeping (audit trails of profiling, product selection, suitability, advice and rebalancing for at least 2 years). Chapter 4 covers robo-advice directly [R1 paras 4.2 to 4.15]. It requires an explanation of how the algorithm works and its limits, a questionnaire that obtains enough information and reconciles inconsistent answers, supervised and documented algorithm design, testing before and after changes with sample review by a qualified person, and disclosure of rebalancing thresholds, costs and risks.

The SFC's 2022 review of online platforms found three issues that bear on Harbour [R13]. Blanket "no recommendation" statements "may be seen as an attempt to restrict clients' rights, exclude the obligations of the LCs, or misdescribe the actual services provided to clients" [R13 para 10]. Some firms could not detect abnormal frequent changes to the risk questionnaire: one investor revised it eight times within an hour and ended with a higher risk class [R13 para 12]. And some firms did not verify identity properly online [R13 para 8].

### 10.4 Suitability, KYC and Harbour's questionnaire

The Code of Conduct requires licensed persons to seek information on a client's financial situation, investment experience and objectives, and to make recommendations that are suitable in all the circumstances (GP4, paras 5.1, 5.2) [R3]. Persons who use computer models to produce recommendations are subject to these duties [R4 Q8]. Generating a model portfolio after a client completes a profiling tool triggers suitability [R2 Q15]. The SFC's examples of what to collect are annual income, liquid assets or net worth, products held, purpose, knowledge, horizon and risk tolerance [R4 Q2].

Against this, our analysis found the following.

*Strengths.* The `min()` rule errs on the cautious side. Hard caps override scores. Two warnings flag inconsistent or vulnerable cases. Plain-English reasons explain each result. These fit the SFC's non-mechanical, conservative approach [R4 Q5B][R2 Q19].

*Gaps.*
1. It uses bands and relative measures. It does not collect amounts of income, liquid assets or net worth, and has no test of investment knowledge [R4 Q2].
2. It has no free-text context field [R1 para 4.5 note].
3. Contradiction checks work at dimension level, not between individual answers [R1 para 4.6].
4. A user who says "I cannot accept any loss" is neither screened out nor capped: with the highest answers elsewhere, the scoring code gives Growth (level 4) with no warning. Singapore's MAS expects controls, with knock-out questions as its example, to screen out clients who cannot afford to lose principal [R32 para 31(c), fn 14], and Hong Kong's Guidelines allow filtering a client out when inconsistencies cannot be reconciled [R1 para 5.9 note (iv)].
5. Nothing limits or detects repeated retakes, the pattern the SFC criticised [R13 para 12]. The audit log records each profile call, so detection is possible but not built.
6. There is no concentration test against wider holdings beyond the share-of-assets question [R2 Q21], and no periodic profile review, because the prototype has no accounts.

**Complex products.** The SFC says shares or physical ETFs traded on a US exchange may generally be treated as non-complex [R2 Q27], and the United States is on the specified-jurisdiction list [R7]. Analysis: thirteen of Harbour's ETFs hold securities or physical gold (we did not check each prospectus). DBC is a commodity futures basket. The SFC's complex-product examples include futures-based ETFs [R6], so DBC is at risk of being classed as complex. We found no SFC statement on DBC specifically. A launch should drop DBC or treat it as complex, and record each ETF's classification.

### 10.5 AML/CFT

The SFC's AML/CFT Guideline (7th edition, June 2023) binds licensed corporations, so it would apply to a licensed Harbour and not to the prototype [R11 paras 1.1, 1.4]. It would require a risk-based approach with a compliance officer and a money laundering reporting officer; customer due diligence before a relationship starts, with extra measures for customers not physically present; ongoing monitoring; sanctions screening; suspicious transaction reports through the JFIU's STREAMS 2 platform; and records kept for at least five years after the relationship ends [R11 chs 2 to 8][R17]. The SFC accepts several non-face-to-face onboarding routes [R10][R19]. The prototype has no accounts, money flows or identity data, so these duties are not engaged, and the Disclosures page says it does not check identity or source of funds. Retention periods differ (2 years for exchange-traded suitability records, five years for AML records), so a launch needs one retention schedule that also respects privacy law.

### 10.6 Personal data (PDPO)

The Personal Data (Privacy) Ordinance (Cap. 486) places a statutory duty on data users to comply with six data protection principles [R20]. At launch the questionnaire answers would become financial personal data tied to a client, which calls for a collection statement, purpose limits, a retention rule, access controls and a process for access and correction requests. In the prototype the audit log holds answers and a random profile identifier but no name or contact detail. The PCPD website and e-Legislation could not be opened, so the principles were read from a Government reproduction of Schedule 1, and the current status of section 33 (transfers outside Hong Kong) is not verified [R20][R21]. The PCPD's AI guidance is a governance template, not a statutory duty [R23].

### 10.7 AI governance

Hong Kong's rules are light for a non-generative model. The SFC's circular on language models is written for generative systems and notes that traditional AI has been used by financial institutions for decades [R14 para 3]. Harbour has no language model, so it is outside that circular. The HKMA's AI guidance is for banks [R26]. For Harbour the operative standards are Chapter 4 of the Guidelines and the Government's policy statement of 28 October 2024, which asks for risk-based governance, human oversight, monitoring for model drift, disclosure of AI use and contingency plans [R24 para 12]. Our analysis: the client-facing decision, the risk profile, is deterministic and explainable. Machine learning affects only volatility and return estimates, and the views enter only at confidence 0.25. Fixed seeds, a logged model version and a logged data date serve the audit-trail rule [R1 para 2.7]. Harbour has no live drift monitoring, which a live service needs [R1 para 4.9(h)]. A user-set view confidence cuts across the duty to supervise the algorithm [R1 paras 4.8, 4.9], which is why the sensitivity control is labelled as non-standard.

### 10.8 Market data licensing

Yahoo's Terms of Service bar automated collection without its express prior permission, and bar commercial reuse unless stated otherwise [R28]. The yfinance README says the library is for research and educational purposes [R30]. Whether the Developer API Terms reach yfinance's unofficial endpoints is not verified [R29]. We use yfinance for coursework only and keep to a one-off snapshot. The repository commits Yahoo-derived price files, so it should stay private. A commercial launch needs a licensed vendor, and the SFC expects due diligence on third-party data providers [R2 Q5][R1 para 4.9(f)].

### 10.9 Cross-border comparison

The US SEC staff guidance (February 2017) and the MAS guidelines on digital advisory services (October 2018) expect the same core as the SFC: explain the algorithm, capture enough information, flag inconsistencies, test and supervise the code, and keep records [R31][R32]. Singapore is the only one of the three that names knock-out questions. The SEC's expectation that a firm using modern portfolio theory describe its assumptions and limits applies directly to Harbour, and the Disclosures page does so. We did not check for foreign updates after the cited documents (not verified).

### 10.10 Compliance strategy

| Requirement | What the prototype does | What a real launch adds |
|---|---|---|
| Licensing (Types 4, 9, 1) | Not licensed, and says so. Does not trade, hold money or market the service. | Licensed corporation, two or more responsible officers per activity, capital, SFC notification. |
| Overseas ETFs (Part IV) | The portfolio is built for one user from their answers. | Gate named ETFs behind KYC. Legal opinion on Part IV. |
| KYC and questionnaire | Nine questions, documented deterministic scoring, `min()` rule, hard caps, warnings. | Amounts of income and assets, a knowledge test, a context field, a knock-out screen, independent testing. |
| Retakes and inconsistent answers | Warning at two levels' difference. Every profile call logged. | Daily limit on updates, a warning after frequent changes, item-level contradiction checks. |
| Complex products | Plain, unlevered ETFs only, except DBC (futures basket). | Per-ETF classification record. Drop DBC or treat it as complex. |
| Algorithm disclosure and governance | Disclosures page. Fixed seeds, walk-forward evaluation, unit tests, model version. | Governance committee, documented test plan, independent validation, change control, kill switch, annual review, firm-controlled view confidence. |
| Rebalancing | No trading. The backtest uses a 5-point band with monthly monitoring. | Rebalancing policy, costs, major-event handling, opt-out warnings, client agreement. |
| Records | Append-only log of profile and advice events. | Add disclosures shown, rationale text, client identifier, code version. Tamper-evident storage. Retention of at least 2 years, longer where AML applies. |
| Disclaimer wording | "Not licensed, no advice", which describes a prototype. | Remove blanket "not advice" clauses. Describe the service as it is [R1 para 5.3][R13 para 10]. |
| Third-party data | Yahoo through yfinance, disclosed as unchecked. | Licensed vendor, due diligence, second-source reconciliation. |
| AML/CFT, privacy, complaints | Not engaged: no accounts, money or names. | AML programme, privacy statement and retention schedule, complaint procedure and FDRC participation. |

**Sequence.** Now: keep the Disclosures wording accurate and close the cheap gaps (a context field, a retake limit, item-level checks, a knock-out screen). Before any pilot with real people: take legal advice on the perimeter, settle the DBC question and replace Yahoo with a licensed source. Before launch: obtain the licences, appoint responsible officers, set up AML and complaints functions and notify the SFC. In operation: annual review, drift monitoring and a regulatory watch.

### 10.11 Open questions

Questions for counsel: the scope of "carrying on a business" for a free educational tool, the Part IV position for a public ETF universe, the licence set if Harbour adds auto-rebalancing without custody, and whether the Type 1 incidental exemption could apply to a fee-charging robo-adviser. The audit log is append-only by convention and omits the disclosures shown, the rationale text and a client identifier. The full analysis, with 32 sources, is in [REGULATORY.md](REGULATORY.md).

---

## 11. Future scalability

The prototype runs as one process on one machine with a file for its log. Scaling it means changing the parts that assume that, and leaving the numerical core alone. The core already has the property a larger system needs: the same function builds the live recommendation and the backtest.

| Area | Prototype | At scale |
|---|---|---|
| Data | One-off Yahoo snapshot in CSV | A licensed market-data vendor with commercial terms, a second source for reconciliation, a database with point-in-time history, and corporate-action handling. This also removes the legal weakness in section 10.8. |
| Audit log | Append-only JSONL file, one process | A transactional database with write-once retention, tamper evidence (hash chaining or object-lock storage), a client identifier, the disclosures shown and the rationale text stored per advice. |
| Models | Fitted in memory on first request, cached per process | A model registry with versioned artefacts, training data hashes and metrics. Scheduled retraining on the annual refit cycle, with a champion-challenger check and a documented approval before promotion. |
| Monitoring | None | Drift monitoring on forecast error (QLIKE against EWMA, rolling IC), data-quality alerts, thresholds that trigger review and a switch that suspends advice [R1 para 4.9(h)]. |
| Users | No accounts | Multi-user authentication, role-based access (client, reviewer, administrator), session controls, and authentication on the audit endpoint. |
| Deployment | One Uvicorn process, a demo script | Containers and a CI pipeline that runs the 600 tests and the notebooks. Several stateless API replicas behind a load balancer. The only shared state would be the database and the model registry. |
| Performance | 0.15 to 0.20 s per portfolio after a 10 to 12 s fit | Fit once per data date in a worker, publish the state, and serve from cache. Because the optimisation has 14 variables, an API replica handles a request in a fraction of a second. |
| Execution | No orders | A broker integration, an order and rebalancing engine that applies the band against actual holdings, a pre-trade suitability check, and reconciliation. This brings in Types 1 and 9 (section 10.1). |
| Products | 14 USD ETFs listed in the US | HKD share classes and Hong Kong-listed ETFs, which would remove most of the currency simplification and the offer-restriction question. The universe would need a per-ETF classification record. |
| Compliance | Disclosures page | The launch items in section 10.10: governance committee, independent validation, annual review, complaint handling, retention schedule. |

**A pre-registered out-of-sample test of the views.** The backtest is one history that we looked at while designing. The only way to settle whether the return views and the ML volatility model add value is to test them on data we have not seen. We propose to freeze model version 3.0.0 and the code in the repository at this report's date and to evaluate it from the November 2026 month-end onwards. The rules are written down now, before any data arrives.

1. **Record.** At each month-end, store the forecasts (volatility and return, for all 14 ETFs), the IC track record, the Balanced target and the overlay scale, with the code version and data hash, in a file that is not edited afterwards.
2. **Tests, evaluated after 24 monthly forecasts.** (a) QLIKE of the ridge volatility forecast against EWMA, with a Diebold-Mariano test, against the null of no difference. (b) The mean rank IC of the return model and its t-statistic, against the null of zero. (c) Whether realised volatility of the paper-traded Balanced portfolio stays at or below its 10% budget. (d) The gap in Sharpe ratio between Balanced and the no-views variant, reported with its interval but not used as a pass or fail test.
3. **Why not Sharpe alone.** The standard error of an annual Sharpe ratio over two years is about 0.7, against 0.27 over 14.6 years. Sharpe gaps of the size in section 7 cannot be resolved in two years. The IC and QLIKE tests use 14 assets each month and have more power.
4. **Decision rule.** If the IC t-statistic is below 2 and the QLIKE gain over EWMA is not significant, we report that and recommend setting the view confidence to zero and keeping EWMA as the overlay driver. We do not retune the design on the new data and then call it out of sample.

---

## 12. Limitations

1. **One favourable history.** The test window is a long US-equity bull market that favours 60/40. The result for Harbour against 60/40 would differ in another decade.
2. **A short, noisy sample.** 14.6 years and 175 rebalances give a Sharpe standard error of about 0.27. Most of the differences between our designs are within noise (section 7.5).
3. **Design chosen on the evaluation history.** Three designs and 16 strategies were judged on one history. The no-views variant (Sharpe 0.50) was identified by looking at the results. It is not an out-of-sample expectation.
4. **Weak return forecasts.** The return model has IC 0.081 and a negative R-squared against the historical mean. The skill-scaled views did not add value. The ML volatility model ties EWMA at portfolio level.
5. **The live portfolio can look extreme.** At a VIX of 35.9 the Balanced recommendation holds 53% in SHY. This is the overlay working as designed, but a client may find it surprising, and the page has to explain it.
6. **Universe and data.** 14 ETFs chosen in 2026 (survivorship bias, small for broad index funds). One data source with unclear commercial terms. A USD universe with no currency model, relying on the HKD peg.
7. **Simplifications in the backtest.** Execution at the signal close, no taxes, no platform fees, no spread beyond 10 bps.
8. **Questionnaire and audit gaps.** The six gaps in section 10.4. The audit log is not tamper-evident and its endpoint has no authentication. The questionnaire has not been validated by an independent party.
9. **Prototype status.** No licence, no KYC or AML, no accounts, no execution, and no live drift monitoring. The Disclosures page says so.
10. **Cold start.** The first live request can wait about 10 to 20 seconds for the model fit.

---

## 13. Conclusion

Harbour is a working, tested, end-to-end robo-advisor. It scores a suitability questionnaire, builds a diversified ETF portfolio for the client's risk budget, explains it, and records what it did. Its machine learning is used where the evidence supports it. The volatility model beats a naive forecast with a Diebold-Mariano t of 4.6, and it keeps the portfolio inside the client's budget: realised volatility is 0.88 to 0.99 times target for all five profiles, and the Balanced drawdown falls from -31.5% to -21.5%. The return model has a thin edge (IC 0.081), so it only tilts the portfolio, in proportion to the skill it has shown.

The backtest does not show a winning strategy. Balanced earns a Sharpe ratio of 0.42 against 0.76 for 60/40, the return views add nothing, and the ML overlay ties a simple EWMA. We reported this instead of tuning it away. What the project demonstrates is a design process that diagnosed three real problems (corner-solution instability, oversized views, selection look-ahead), fixed them with documented methods, froze the design, and told the client what it found. The regulatory analysis maps each requirement to what the prototype does and to what a licensed launch would add, and the future-work plan puts the unresolved question, whether the views earn their place, to a pre-registered test on new data.

---

## References

### Academic and industry

- Bailey, D. H., Borwein, J. M., Lopez de Prado, M. and Zhu, Q. J. (2014). Pseudo-mathematics and financial charlatanism: the effects of backtest overfitting on out-of-sample performance. *Notices of the American Mathematical Society*, 61(5), 458-471.
- Black, F. and Litterman, R. (1992). Global portfolio optimization. *Financial Analysts Journal*, 48(5), 28-43.
- Campbell, J. Y. and Thompson, S. B. (2008). Predicting excess stock returns out of sample: can anything beat the historical average? *Review of Financial Studies*, 21(4), 1509-1531.
- Constantinides, G. M. (1986). Capital market equilibrium with transaction costs. *Journal of Political Economy*, 94(4), 842-862.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174-196.
- DeMiguel, V., Garlappi, L. and Uppal, R. (2009). Optimal versus naive diversification: how inefficient is the 1/N portfolio strategy? *Review of Financial Studies*, 22(5), 1915-1953.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics*, 13(3), 253-263.
- Grinold, R. C. and Kahn, R. N. (2000). *Active Portfolio Management*, 2nd ed. McGraw-Hill.
- He, G. and Litterman, R. (1999). The intuition behind Black-Litterman model portfolios. Goldman Sachs Investment Management Research.
- Idzorek, T. M. (2005). A step-by-step guide to the Black-Litterman model: incorporating user-specified confidence levels. Ibbotson Associates.
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365-411.
- Markowitz, H. (1952). Portfolio selection. *Journal of Finance*, 7(1), 77-91.
- Masters, S. J. (2003). Rebalancing. *Journal of Portfolio Management*, 29(3), 52-57.
- Michaud, R. O. (1989). The Markowitz optimization enigma: is "optimized" optimal? *Financial Analysts Journal*, 45(1), 31-42.
- Mincer, J. and Zarnowitz, V. (1969). The evaluation of economic forecasts. In *Economic Forecasts and Expectations*, NBER.
- Moreira, A. and Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*, 72(4), 1611-1644.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246-256.
- J.P. Morgan and Reuters (1996). *RiskMetrics Technical Document*, 4th ed. J.P. Morgan.

### Regulatory and legal (numbered as in REGULATORY.md)

- [R1] Guidelines on Online Distribution and Advisory Platforms. Securities and Futures Commission (SFC). July 2019, effective 6 July 2019. https://www.sfc.hk/-/media/EN/assets/components/codes/files-current/web/guidelines/guidelines-on-online-distribution-and-advisory-platforms/guidelines-on-online-distribution-and-advisory-platforms.pdf Accessed 21 November 2026.
- [R2] Frequently Asked Questions on the Guidelines on Online Distribution and Advisory Platforms and Paragraph 5.5 of the Code of Conduct. SFC. Posted 28 March 2018, items updated to 30 October 2026. https://www.sfc.hk/en/faqs/intermediaries/supervision/Guidelines-on-Online-Distribution-and-Advisory-Platforms/Guidelines-on-Online-Distribution-and-Advisory-Platforms Accessed 21 November 2026.
- [R3] Code of Conduct for Persons Licensed by or Registered with the Securities and Futures Commission. SFC. 33rd edition, January 2026. https://www.sfc.hk/-/media/EN/assets/components/codes/files-current/web/codes/code-of-conduct-for-persons-licensed-by-or-registered-with-the-securities-and-futures-commission/Code_of_conduct-Dec-2025_Eng-Final-with-Bookmark_Jan-2026.pdf Accessed 21 November 2026.
- [R4] Frequently Asked Questions on Compliance with Suitability Obligations by Licensed or Registered Persons. SFC. Posted 6 December 2012, page last updated 23 July 2026. https://www.sfc.hk/en/faqs/intermediaries/supervision/Compliance-with-Suitability-Obligations/Compliance-with-Suitability-Obligations Accessed 21 November 2026.
- [R5] Frequently Asked Questions on Triggering of Suitability Obligations. SFC. Last update 27 December 2018. https://www.sfc.hk/en/faqs/intermediaries/supervision/Triggering-of-Suitability-Obligations/Triggering-of-Suitability-Obligations Accessed 21 November 2026.
- [R6] Non-complex and complex products. SFC. Last update 30 October 2026. https://www.sfc.hk/en/Rules-and-standards/Suitability-requirement/Non-complex-and-complex-products Accessed 21 November 2026.
- [R7] List of specified jurisdictions. SFC. Last update 30 April 2024. https://www.sfc.hk/en/Rules-and-standards/Suitability-requirement/Non-complex-and-complex-products/List-of-specified-jurisdictions Accessed 21 November 2026.
- [R8] Licensing Handbook. SFC. July 2025 (15 July 2025). https://www.sfc.hk/-/media/EN/assets/components/codes/files-current/web/licensing-handbook/LIC-Handbook-2025-Eng.pdf Accessed 21 November 2026.
- [R9] "Actively markets" under section 115 of the SFO (FAQ). SFC. Last update 17 March 2003. https://www.sfc.hk/en/faqs/intermediaries/licensing/Actively-markets-under-section-115-of-the-SFO Accessed 21 November 2026.
- [R10] Acceptable account opening approaches. SFC. Last update 30 May 2025. https://www.sfc.hk/en/Rules-and-standards/Account-opening/Acceptable-account-opening-approaches Accessed 21 November 2026.
- [R11] Guideline on Anti-Money Laundering and Counter-Financing of Terrorism (For Licensed Corporations and SFC-licensed Virtual Asset Service Providers). SFC. 7th edition, June 2023 (1 June 2023). https://www.sfc.hk/-/media/EN/assets/components/codes/files-current/web/guidelines/guideline-on-anti-money-laundering-and-counter-financing-of-terrorism-for-licensed-corporations/AML-Guideline-for-LCs-and-SFC-licensed-VASPs_Eng_1-Jun-2023.pdf Accessed 21 November 2026.
- [R12] Codes and Guidelines listing pages (used to confirm current versions). SFC. https://www.sfc.hk/en/Rules-and-standards/Codes-and-guidelines/Guidelines and https://www.sfc.hk/en/Rules-and-standards/Codes-and-guidelines/Codes Accessed 21 November 2026.
- [R13] Circular to licensed corporations: Review of online brokerage, distribution and advisory services (ref. SFO/IS/031/2022), with enclosed Report on the review of licensed corporations providing online brokerage, distribution and advisory services. SFC. Circular 31 August 2022, report dated August 2022. Circular https://apps.sfc.hk/edistributionWeb/api/circular/openFile?lang=EN&refNo=22EC52 and report https://apps.sfc.hk/edistributionWeb/api/circular/openAppendix?lang=EN&refNo=22EC52&appendix=0 Accessed 21 November 2026.
- [R14] Circular to licensed corporations: Use of generative AI language models (ref. SFO/IS/036/2024). SFC. 12 November 2024. https://apps.sfc.hk/edistributionWeb/api/circular/openFile?lang=EN&refNo=24EC55 Accessed 21 November 2026.
- [R15] Joint Circular on the Expansion of Generative Artificial Intelligence Sandbox (HKMA ref. B1/15C, SFO/IS/009/2026). HKMA, SFC, Insurance Authority and MPFA. 5 March 2026. https://apps.sfc.hk/edistributionWeb/api/circular/openFile?lang=EN&refNo=26EC11 Accessed 21 November 2026.
- [R16] Circular to licensed corporations, SFC-licensed virtual asset service providers and associated entities: Enhanced cybersecurity measures to address evolving risks arising from artificial intelligence-enabled cyberattacks. SFC. 2 June 2026. https://apps.sfc.hk/edistributionWeb/api/circular/openFile?lang=EN&refNo=26EC32 Accessed 21 November 2026.
- [R17] Circular to licensed corporations: Anti-Money Laundering / Counter-Financing of Terrorism, Transition to the new suspicious transaction reporting platform (ref. SFO/IS/002/2026). SFC. 26 January 2026. https://apps.sfc.hk/edistributionWeb/api/circular/openFile?lang=EN&refNo=26EC2 Accessed 21 November 2026.
- [R18] Circular to licensed corporations: Expected controls for account opening and maintaining relationships with clients. SFC. 22 May 2026. https://apps.sfc.hk/edistributionWeb/api/circular/openFile?lang=EN&refNo=26EC29 Accessed 21 November 2026.
- [R19] Circular to intermediaries: Updates to acceptable account opening approaches. SFC. 30 May 2025. https://apps.sfc.hk/edistributionWeb/api/circular/openFile?lang=EN&refNo=25EC31 Accessed 21 November 2026.
- [R20] Personal Data (Privacy) Ordinance, Cap. 486: note including the Data Protection Principles (Schedule 1). Education Bureau, HKSAR Government. Undated. https://www.edb.gov.hk/attachment/en/sch-admin/admin/about-sch/personal-data-ordinace-cap486-note/privacy.pdf Accessed 21 November 2026.
- [R21] LCQ19: Implementation of section 33 of the Personal Data (Privacy) Ordinance. HKSAR Government press release. 29 April 2015. https://www.info.gov.hk/gia/general/201504/29/P201504280758.htm Accessed 21 November 2026.
- [R22] LCQ10: Protecting personal data when developing and using artificial intelligence. HKSAR Government press release. 10 May 2023. https://www.info.gov.hk/gia/general/202305/10/P2023051000271.htm Accessed 21 November 2026.
- [R23] Briefing by the Privacy Commissioner for Personal Data on Protection of Personal Data Privacy in the Age of Artificial Intelligence. Legislative Council Panel on Constitutional Affairs, LC Paper No. CB(2)893/2025(05), paper dated May 2025 (the meeting date, 19 May 2025, is taken from the file name). https://www.legco.gov.hk/yr2025/english/panels/ca/papers/ca20250519cb2-893-5-e.pdf Accessed 21 November 2026.
- [R24] Policy Statement on Responsible Application of Artificial Intelligence in the Financial Market. Financial Services and the Treasury Bureau. 28 October 2024. https://gia.info.gov.hk/general/202410/28/P2024102800154_475819_1_1730087238713.pdf Accessed 21 November 2026.
- [R25] Responsible Adoption of Artificial Intelligence (circular, ref. B1/15C). HKMA. 15 October 2026. https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20261015-4-EN/20261015-4-EN.pdf Accessed 21 November 2026.
- [R26] Annex A, Supervisory Guidance for Responsible Adoption of Artificial Intelligence. HKMA. 15 October 2026. https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20261015-2-EN/20261015-2-EN.pdf Accessed 21 November 2026.
- [R27] Consumer Protection in respect of Use of Generative Artificial Intelligence (circular). HKMA. 19 August 2024. https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20241107-1-EN/20241107-1-EN.pdf Accessed 21 November 2026.
- [R28] Yahoo Terms of Service. Yahoo. Last updated 1 November 2026. https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html Accessed 21 November 2026.
- [R29] Yahoo Developer API Terms of Use. Yahoo. Undated. https://legal.yahoo.com/us/en/yahoo/terms/product-atos/apiforydn/index.html Accessed 21 November 2026.
- [R30] yfinance README ("Legal Stuff"). Open-source project. Undated. https://github.com/ranaroussi/yfinance Accessed 21 November 2026.
- [R31] IM Guidance Update No. 2017-02, Robo-Advisers. US Securities and Exchange Commission, Division of Investment Management. February 2017. https://www.sec.gov/investment/im-guidance-2017-02.pdf Accessed 21 November 2026.
- [R32] Guidelines on Provision of Digital Advisory Services [CMG-G02]. Monetary Authority of Singapore. Issued 8 October 2018. https://www.mas.gov.sg/-/media/mas/regulations-and-financial-stability/regulations-guidance-and-licensing/securities-futures-and-fund-management/guidelines-on-provision-of-digital-advisory-services--cmgg02.pdf Accessed 21 November 2026.

---

## Appendix A: rubric mapping

| MILO (weight) | What an "Excellent" report must show | Where the evidence is |
|---|---|---|
| (a) Foundational concepts (25%) | Application architecture that reflects a deep understanding of AI and FinTech principles | Sections 2 (architecture, data flow, stack), 4 (suitability theory: capacity against willingness), 6 (Markowitz, Ledoit-Wolf, Black-Litterman, Grinold-Kahn, volatility management, rebalancing bands), 11 (scale). Notebook 03 for the frontier and estimation-error experiments. |
| (b) Technical development (30%) | Flawless back-end logic, clean UI and front-end integration, documented code | Sections 2, 6, 9. Backend modules with docstrings; 600 tests including browser tests (9.4); a typed API contract checked against the front end; six views and the demo scripts (9.1); `SPEC.md` as the interface contract; a front end that builds with zero TypeScript errors. |
| (c) Regulatory landscape (20%) | Deep analysis of SFC rules and KYC/AML in the report, and a clear compliance strategy | Section 10 and [REGULATORY.md](REGULATORY.md): licensing (Types 4, 9, 1), Part IV, the Online Distribution Guidelines, suitability and KYC, AML/CFT, PDPO, AI governance, data licensing, US and Singapore comparison, the requirement-by-requirement compliance table and sequence, and the Disclosures page (9.1). |
| (d) Data analytics and AI (25%) | Strong data processing (EDA) and highly accurate ML with strong justification | Section 3 and notebook 01 (quality checks, fat tails, clustering, crisis correlations, the 2022 regime change). Section 5 and notebook 02 (leak-free panel, walk-forward, nested selection, six volatility and three return models, QLIKE, Diebold-Mariano, permutation importance, IC, why returns are hard to predict). Section 7 (the backtest, ablations, bootstrap intervals, honest interpretation). Section 8 (the design story). |
