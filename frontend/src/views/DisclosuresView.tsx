import type { ReactNode } from "react";
import { Notice } from "../components/Feedback";
import { PageHead } from "../components/Primitives";

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="prose__section">
      <h2 className="prose__title">{title}</h2>
      <div className="prose__body">{children}</div>
    </section>
  );
}

/**
 * The important-information page.
 *
 * It follows the project's regulatory analysis (docs/REGULATORY.md): what a real
 * service would need, how suitability is decided, what is recorded, what is not
 * checked, how much a person is involved, where the data comes from, and where
 * the method is weak. It describes what the prototype does today; it does not
 * claim any regulatory status the prototype does not have.
 */
export function DisclosuresView() {
  return (
    <>
      <PageHead eyebrow="Read first" title="Important information" lead="What Harbour is, what a real service would need, and where the method can be wrong." />

      <Notice tone="caution" title="In short">
        <ul className="plain-list">
          <li>Harbour is a coursework prototype. It is not licensed by the Securities and Futures Commission (SFC), it holds no money and it places no orders.</li>
          <li>It does not check who you are. Identity, source-of-funds and sanctions checks are not performed.</li>
          <li>It is fully automated: no person reviews your answers or your portfolio.</li>
          <li>Past performance and backtests do not predict future results. You can lose money.</li>
        </ul>
      </Notice>

      <article className="prose">
        <Section title="What Harbour is">
          <p>
            Harbour is a teaching project built by the COM3115 project team for COM3115 Financial Technology at Hang Seng University of Hong Kong. It shows how a robo-advisor
            can turn a suitability questionnaire into a diversified portfolio of exchange-traded funds (ETFs), and how that method behaves in a historical test.
          </p>
          <p>
            It has no accounts, holds no client money or assets, places no orders and is not marketed to the public. What it shows is a demonstration of a method, not a
            recommendation for you to act on.
          </p>
        </Section>

        <Section title="What a licensed service would need">
          <p>
            A real service that did what Harbour does would be a regulated business in Hong Kong. Under the Securities and Futures Ordinance, a tool that makes specific
            recommendations from a client&apos;s own risk profile counts as advising on securities (Type 4). Rebalancing automatically under delegated discretion would, in the
            project team&apos;s analysis, be asset management (Type 9). Placing orders would, in the project team&apos;s analysis, be dealing in securities (Type 1). Each activity needs a licensed corporation with at
            least two responsible officers.
          </p>
          <p>
            The SFC&apos;s Guidelines on Online Distribution and Advisory Platforms add rules for robo-advice: how the algorithm is explained and supervised, how questionnaires are
            designed, how rebalancing is disclosed and what records are kept. Showing named US-listed ETFs to the general public could also engage the offer restrictions in Part IV
            of the Ordinance, so a launch would need legal advice first. The full analysis is in the project&apos;s regulatory report.
          </p>
        </Section>

        <Section title="How your risk profile is set">
          <p>
            Nine questions measure two things. <strong>Capacity for loss</strong> is how large a fall you could absorb without hardship: your age, horizon, income, emergency
            fund and the share of your assets being invested. <strong>Willingness</strong> is how you expect to feel and act when markets fall: your objective, your reaction to a
            fall, the loss you could accept and your experience.
          </p>
          <ul className="plain-list plain-list--spaced">
            <li>Each is scored from 0 to 100 and turned into a level from 1 to 5. The lower of the two levels applies, because a portfolio has to be both affordable and tolerable.</li>
            <li>
              Some answers set a hard limit whatever the scores say. A horizon under two years limits you to Conservative, no emergency fund to Moderately Conservative, and no
              investment experience to Balanced.
            </li>
            <li>
              If your capacity and willingness levels are two or more apart, the result carries a warning that your answers may be inconsistent and would need an adviser&apos;s
              follow-up. A second warning appears for clients aged 65 or over with a horizon under five years or no investment experience, who may be vulnerable.
            </li>
          </ul>
          <h3 className="prose__subtitle">What the questionnaire does not do</h3>
          <ul className="plain-list plain-list--spaced">
            <li>It uses bands, not amounts. It does not ask for your income or net worth, and it has no test of investment knowledge or box for extra context.</li>
            <li>It compares the two scores, not individual answers, so answers that pull in opposite directions can go unflagged.</li>
            <li>
              Someone who says they cannot accept any loss is neither refused nor capped. That answer lowers the willingness score, but the profile still follows the other
              answers and can be well above Conservative.
            </li>
            <li>
              The Portfolio page lets you view a level above your questionnaire result. It shows a caution and the view is for comparison only, but nothing blocks it. The
              &quot;skip and pick a profile&quot; route uses a level that is not assessed at all.
            </li>
            <li>
              Nothing limits how often it can be retaken. The SFC&apos;s 2022 review of online platforms found a client who changed a risk questionnaire eight times in an hour and
              ended with a higher risk class. Every attempt here is recorded, so retakes can be seen afterwards, but none is blocked.
            </li>
          </ul>
        </Section>

        <Section title="How answers and recommendations are recorded">
          <p>
            Each time the questionnaire is scored, the Harbour service adds a record to an audit log on the server: a random profile reference, the time, your answers, both scores,
            your level, which score set it, any limits applied and any warnings. Each time a portfolio is calculated it adds a second record: a reference number, the profile
            reference if the level came from the questionnaire, the time, the level, the target volatility, the amount, the weight given to the return forecasts, whether the
            standard method was used, the final weights, the overlay scale, the model version and the date of the market data. Random seeds are fixed, so those fields are enough to
            reproduce any past result.
          </p>
          <p>
            No name or contact detail is asked for or recorded. Your browser also keeps a copy of your answers in its local storage so that the page reopens where you left it;
            clearing the site data removes it. Nothing is shared with third parties.
          </p>
          <p>
            The log is a plain file that is added to, not a tamper-evident store. It does not record the disclosures shown, the explanation text or a client identifier. The
            server&apos;s audit address has no login, so on a shared server anyone who can reach it can read recent records, answers included. A
            licensed firm would also have to keep audit trails of profiling, product selection and advice for at least two years, and, once it holds real client data, follow the
            six data protection principles of the Personal Data (Privacy) Ordinance: a collection statement, a retention rule, security, and rights to see and correct the data.
          </p>
        </Section>

        <Section title="Identity and anti-money-laundering checks">
          <p>
            This prototype does not verify who you are, where any money comes from or whether you appear on a sanctions list. Know-your-client (KYC) identity checks and
            anti-money-laundering (AML) checks are not performed, because there are no accounts, no money and no orders.
          </p>
          <p>
            A licensed firm would have to verify each client&apos;s identity before a business relationship starts, apply additional measures when the client is not physically
            present, screen clients against terrorist and sanctions lists, monitor the relationship, report suspicious transactions and keep its records for at least five years after
            the relationship ends.
          </p>
        </Section>

        <Section title="How much a person is involved">
          <p>
            Harbour is fully automated. No person reviews your answers, your profile or your portfolio before you see them. A licensed firm has to supervise its algorithm: document
            its design and every change, test it before use and after changes, have a suitably qualified person review samples of its output regularly, and be able to suspend advice
            if something goes wrong. It also has to tell clients how much human involvement there is.
          </p>
          <p>
            The Portfolio page lets you change the weight given to the model&apos;s return forecasts, so you can see how much the answer depends on them. A licensed firm should set
            and document that weight itself. Harbour recommends 25%, and any other value is recorded as a non-standard run.
          </p>
        </Section>

        <Section title="How the portfolio is built">
          <ol className="steps">
            <li>
              <strong>Risk target.</strong> Your risk level has a target volatility, the usual size of yearly swings, shown on the Profile page.
            </li>
            <li>
              <strong>Strategic core.</strong> Risk is estimated from the past three years of daily returns, using a statistical method (Ledoit-Wolf shrinkage) that makes the
              relationships between ETFs less sensitive to noise. Black-Litterman starts from the returns implied by a global reference mix of assets and adds a tilt from a
              machine-learning return forecast. The tilt is scaled by how well the model has ranked the ETFs in testing, and the result is given a weight of 25%. The optimiser then
              looks for the highest expected return within your target volatility. Holdings are long only, there is no borrowing, and no ETF in the core may exceed 35%.
            </li>
            <li>
              <strong>Risk overlay.</strong> A machine-learning model forecasts each ETF&apos;s volatility. If it forecasts that the core will be riskier than your target, only part of
              the core is kept and the rest is held in short-term Treasuries (the ETF SHY). The overlay only reduces risk. It never borrows to add it.
            </li>
          </ol>
          <h3 className="prose__subtitle">Key assumptions</h3>
          <ul className="plain-list plain-list--spaced">
            <li>Expected returns are estimates. They can be wrong by a large margin, and small changes in them can change the weights.</li>
            <li>Volatility and correlations are estimated from history. In a market crisis, ETFs that normally diversify each other often fall together.</li>
            <li>The ETFs are priced in US dollars. The Hong Kong dollar peg is assumed to hold, so no currency cost or hedge is modelled.</li>
            <li>
              Management fees inside the ETFs are reflected in their prices. Dealing commissions, bid-offer spreads, stamp duty and taxes are not modelled, except for the single
              transaction-cost assumption in the backtest.
            </li>
            <li>The risk-free rate is the yield on the 3-month US Treasury bill.</li>
          </ul>
        </Section>

        <Section title="Rebalancing">
          <p>
            Harbour does not place trades. The backtest checks the portfolio each month and trades back to target only if some ETF has drifted more than five percentage points from
            it, at the cost stated on the Backtest page. A licensed firm would have to tell clients at the outset that rebalancing happens and may cost money, state the threshold or
            frequency, and have a policy for major market events.
          </p>
        </Section>

        <Section title="Where the method can be wrong">
          <ul className="plain-list plain-list--spaced">
            <li>
              Return forecasts have little predictive power. The Model page reports this openly, which is why Harbour scales them by their measured skill and limits their weight to 25%.
            </li>
            <li>Volatility forecasts beat a simple rule on average, but they are often wrong, especially when a shock arrives with no warning, and the overlay can react too late.</li>
            <li>The models are fitted on data from 2006 onwards and may not hold in a different market regime.</li>
            <li>Fixed random seeds make results reproducible. That says nothing about whether they are right.</li>
            <li>
              DBC holds commodity futures. The SFC may treat futures-based funds as complex products, which carry extra warnings and suitability duties. Harbour has not settled
              that question, and a launch would drop DBC or treat it as complex.
            </li>
          </ul>
        </Section>

        <Section title="Past performance, backtests and projections">
          <p>
            The backtest shows how each method would have behaved on past data, using only information available at the time. It is a simulation. The ETFs were chosen because they
            have long histories, and the design went through three versions after earlier backtests were read, which the Backtest page sets out. The Backtest page also shows where
            Harbour does worse than simple alternatives, as well as where it does better. Past performance is not a reliable guide to future results.
          </p>
          <p>
            The ten-year projection is a simulation that holds an expected return and volatility constant. It is not a forecast, and real outcomes can be outside the range shown.
            The value of investments can fall as well as rise, and you may get back less than you put in.
          </p>
        </Section>

        <Section title="Market data and its licence limits">
          <p>
            Prices and rates come from Yahoo Finance through the open-source yfinance library, as a snapshot that is refreshed only when you press the refresh button on the Market
            page. The library&apos;s authors say it is for research and educational use and that Yahoo&apos;s data is for personal use only. Yahoo&apos;s own terms bar automated
            collection without its permission and bar commercial reuse. Harbour therefore uses the data for coursework only, and it should not be republished or used commercially.
            A real service would need a licensed data vendor.
          </p>
          <p>
            Prices can be delayed, incomplete or wrong, and Harbour does not check them against a second source. They are adjusted closing prices, so returns include dividends.
          </p>
        </Section>

        <Section title="Contact and complaints">
          <p>
            Questions or corrections about this prototype go to the COM3115 project team at Hang Seng University of Hong Kong, through the course instructor. Harbour has no
            complaints procedure, because it is not a firm and has no clients. A licensed firm must handle complaints in a timely way, publish a contact on its platform and, where a
            complaint is not remedied promptly, tell the client about further steps, including referring the dispute to the Financial Dispute Resolution Centre.
          </p>
        </Section>
      </article>
    </>
  );
}
