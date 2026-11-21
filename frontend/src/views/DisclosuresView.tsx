import type { ReactNode } from "react";
import { Notice } from "../components/Feedback";
import { PageHead } from "../components/Primitives";

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="prose__section">
      <h2 className="prose__title">{title}</h2>
      {children}
    </section>
  );
}

/**
 * The important-information page.
 *
 * It states what Harbour is and is not, how the recommendation is produced and
 * on what assumptions, where the model is weak, and what is stored about a
 * visitor. The statements are deliberately general; they describe how the
 * prototype works, not a licensed service.
 */
export function DisclosuresView() {
  return (
    <>
      <PageHead eyebrow="Read first" title="Important information" lead="What Harbour is, how it works, and where it can be wrong." />

      <Notice tone="caution" title="In short">
        <ul className="plain-list">
          <li>Harbour is an educational prototype. It is not investment advice.</li>
          <li>It is not licensed or registered with the Securities and Futures Commission (SFC).</li>
          <li>Past performance and backtests do not predict future results. You can lose money.</li>
        </ul>
      </Notice>

      <article className="prose">
        <Section title="What Harbour is">
          <p>
            Harbour is a teaching project built for COM3115 Financial Technology at Hang Seng University of Hong Kong. It shows how a robo-advisor can turn a suitability
            questionnaire into a diversified portfolio of exchange-traded funds (ETFs), and how that method behaves in a historical test.
          </p>
          <p>
            Nothing on this site is investment advice, a recommendation, or an offer or invitation to buy or sell any security. Harbour is not licensed or registered with the
            Securities and Futures Commission of Hong Kong and does not carry on any regulated activity. A real service that gave advice of this kind to the public in Hong Kong would need
            to be licensed, and would have to meet the SFC's requirements on suitability, disclosure, conflicts of interest and record keeping.
          </p>
        </Section>

        <Section title="Past performance and simulations">
          <p>
            The backtest shows how each method would have performed on past data. Past performance is not a reliable guide to future results. A backtest is a simulation: it ignores
            most real-world frictions, the ETFs were chosen because they have long histories, and the method was designed with knowledge of how markets behaved.
          </p>
          <p>
            The ten-year projection is a simulation based on an expected return and volatility held constant. It is not a forecast, and real outcomes can be outside the range shown.
            The value of investments can fall as well as rise, and you may get back less than you put in.
          </p>
        </Section>

        <Section title="How the portfolio is built">
          <ol className="steps">
            <li>
              <strong>Risk profile.</strong> The questionnaire scores your capacity for loss and your willingness to take risk. The lower of the two sets your level. Some answers
              set a hard limit regardless of the scores: a very short horizon, no emergency fund, or no investment experience.
            </li>
            <li>
              <strong>Risk target.</strong> Each of the five levels has a target volatility, the usual size of yearly swings, shown on the Profile page.
            </li>
            <li>
              <strong>Risk estimates.</strong> A machine-learning model forecasts the volatility of each ETF. It is combined with how the ETFs have moved together over the past three
              years, using a statistical method (Ledoit-Wolf shrinkage) that makes those relationships less sensitive to noise.
            </li>
            <li>
              <strong>Return estimates.</strong> Black-Litterman starts from the returns implied by a global reference mix of assets, then moves part of the way towards a machine-learning
              forecast. You choose how far on the Portfolio page. At zero the forecast is ignored.
            </li>
            <li>
              <strong>Optimisation.</strong> The optimiser looks for the highest expected return that stays within the target volatility. Holdings are long only, there is no borrowing,
              and no single ETF may exceed the limit shown on the Portfolio page.
            </li>
          </ol>
          <h3 className="prose__subtitle">Key assumptions</h3>
          <ul className="plain-list plain-list--spaced">
            <li>Expected returns are estimates. They can be wrong by a large margin, and small changes in them can change the weights.</li>
            <li>Volatility and correlations are estimated from history. In a market crisis, ETFs that normally diversify each other often fall together.</li>
            <li>The ETFs are priced in US dollars. The Hong Kong dollar peg is assumed to hold, so no currency cost or hedge is modelled.</li>
            <li>Management fees inside the ETFs are reflected in their prices. Dealing commissions, bid-offer spreads, stamp duty and taxes are not modelled, except for the single transaction-cost assumption in the backtest.</li>
            <li>The risk-free rate is the yield on the 3-month US Treasury bill.</li>
          </ul>
        </Section>

        <Section title="Rebalancing">
          <p>
            Harbour does not place trades. The backtest assumes the portfolio is reset to its target weights at the end of every month, at the cost stated on the Backtest page. In practice
            weights drift as prices move. Rebalancing too often costs more than it helps, and a real service would set a rebalancing policy and tell clients what it is. Review your portfolio
            whenever your circumstances change.
          </p>
        </Section>

        <Section title="Limits of the models">
          <ul className="plain-list plain-list--spaced">
            <li>Volatility forecasts are more accurate than a simple rule on average, but they are often wrong, especially when a shock arrives with no warning.</li>
            <li>Return forecasts have little predictive power. The Model page reports this openly, which is why they are given only a small weight by default.</li>
            <li>The models are fitted on data from 2006 onwards and may not hold in a different market regime.</li>
            <li>Results are reproducible because random seeds are fixed. That says nothing about whether they are right.</li>
            <li>The questionnaire is a simplified screen. It does not check your identity, source of funds, debts, existing holdings or tax position, which a licensed adviser would.</li>
          </ul>
        </Section>

        <Section title="Market data">
          <p>
            Prices and rates are downloaded from Yahoo Finance. They can be delayed, incomplete or wrong, and Harbour does not check them against a second source. Prices are adjusted
            closing prices, so returns include dividends. Data is refreshed only when you press the refresh button on the Market page.
          </p>
        </Section>

        <Section title="How your answers are stored">
          <p>
            Your questionnaire answers and result are kept in your browser's local storage so that the page can reopen where you left it. They stay on this device. Clearing the
            site data for this page removes them.
          </p>
          <p>
            Each time a portfolio is calculated, the Harbour service writes a record to a local audit log: a reference number, the time, the risk level, the amount, the weights, the model
            version and the date of the market data. Harbour does not ask for your name or contact details and does not record them. The log exists so that any result shown can be
            reconstructed later, as a regulated firm is expected to be able to do for the advice it gives. Nothing is shared with third parties.
          </p>
        </Section>
      </article>
    </>
  );
}
