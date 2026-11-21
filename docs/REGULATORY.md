# Regulatory analysis: Harbour robo-advisor in Hong Kong

COM3115 Financial Technology, Track 2 (AI and Machine Learning in FinTech). Hang Seng University of Hong Kong.
Prepared 21 November 2026. This is a student analysis of public regulatory texts. It is not legal advice.

How to read this document. Numbers in square brackets, such as [1], point to the reference list at the end. A paragraph number after a reference, such as [1 para 4.6], is the number printed in that document. "Analysis" marks my own inference, which the cited text does not state. "Not verified" marks a point I could not confirm from a primary text. Every cited document was opened and read on 21 November 2026, with two limits. The PCPD website and e-Legislation returned script-only pages, so the Personal Data (Privacy) Ordinance principles were read from a Government reproduction of Schedule 1 [20], and the PCPD's AI guidance from the Commissioner's own briefing paper to the Legislative Council [23].

## Executive summary

- **A launched Harbour would be a regulated business.** A tool that makes specific recommendations from a client's own risk profile is advising on securities, Type 4 [8 para 1.4.10]. Automatic rebalancing under delegated discretion is asset management, Type 9 [8 para 1.4.24][2 Q11]. Placing orders would, in my analysis, engage dealing in securities, Type 1 [2 Q1]. That means a licensed corporation with at least two responsible officers per activity [8 paras 3.2.3 to 3.2.5].
- **The SFC already has a robo-advice rulebook.** Chapter 4 of the Guidelines on Online Distribution and Advisory Platforms covers client information, questionnaires, algorithm governance, testing and rebalancing [1]. Harbour's design follows much of it. Sections 2, 3 and 9 list the gaps.
- **Six design issues matter most.** (a) Showing named US-listed ETFs to the general public could engage the offer restrictions in Part IV of the SFO [1 para 3.9(b)][2 Q3, Q13]. (b) DBC is a futures-based fund and may count as a complex product [6]. (c) A "not investment advice" disclaimer does not decide how the SFC classes a tool, because whether a recommendation exists is a question of fact [1 para 5.3], and the SFC's 2022 review criticised blanket no-recommendation statements [13 para 10]. (d) That review also found a client who changed a risk questionnaire eight times in an hour and ended with a higher risk class [13 para 12]. Harbour has no limit on retakes. (e) The audit log records profile and advice events but not the disclosures shown, the rationale text or a client identifier [1 para 2.7]. (f) Letting the user raise the weight of the machine-learning views cuts across the firm's duty to supervise its algorithm [1 para 4.8].
- **AML/CFT and the privacy ordinance bite on launch.** Identity checks, screening, monitoring, suspicious transaction reports and five-year records come with a licence [11]. The six data protection principles apply once real client data is collected [20].
- **Hong Kong's AI rules are light for a non-generative model.** The SFC's AI circular is written for generative language models and notes that traditional AI has been used by financial institutions for decades [14 para 3]. The HKMA's AI guidance is for banks [26]. For Harbour the operative standards are the SFC's robo-advice chapter and the Government's policy statement [1][24].
- **Market data is the most immediate legal weakness.** Yahoo's terms bar automated collection without its permission, and commercial reuse [28]. A launch needs a licensed vendor.

## 1. Activity mapping and licensing under the SFO (Cap. 571)

### 1.1 What each Harbour function engages

| Harbour function | Regulated activity (Schedule 5 SFO) | Basis |
|---|---|---|
| Questionnaire, then a named ETF portfolio for that client | Type 4, advising on securities | A tool that makes specific recommendations from an investment profile set by the user, such as risk aversion, age or projected cash flow, counts as advising on securities. A tool that only filters public data transparently does not [8 para 1.4.10]. Robo-advice triggers the suitability requirement [1 para 5.5]. The SFC lists as triggering cases generating a specific model portfolio after a client completes a profiling tool [2 Q15] and shortlisting products from a client's circumstances [5 Q1]. |
| Automatic rebalancing without per-trade consent (possible future feature) | Type 9, asset management | The SFC expects a Type 9 firm to hold properly delegated discretionary authority [8 para 1.4.24]. Auto-rebalancing is generally a recommendation that triggers suitability, unless it only restores a model portfolio the client agreed to [2 Q11]. A discretionary manager works to an assessed, documented mandate or model portfolio, reviewed regularly, for example annually or after significant market movements [5 Q3]. |
| Order routing and execution (possible future feature) | Likely Type 1, dealing in securities (analysis). Type 7 only if the service is "automated trading services" | A Type 1 licence would likely be needed for a fund distribution platform [2 Q1]. Order routing and regular-subscription facilities for authorised funds generally are not Type 7, but the firm must check the definition, submit a questionnaire and notify the SFC [8 paras 1.4.12 to 1.4.14]. |
| Holding client money or assets (possible future feature) | No separate activity, but it changes capital | A Type 4 or Type 9 licensee under a condition not to hold client assets needs HK$100,000 liquid capital. Otherwise HK$5 million paid-up and HK$3 million liquid capital apply [8 para 3.2.18]. |
| Backtest, Monte Carlo and market pages | Not regulated alone. They become marketing material if they promote the service | Generic factual market information needs no licence [8 para 1.4.9]. Model portfolios built on objective criteria and not linked to client information are listed as not triggering suitability [2 Q15]. Advertisements must not be false, biased, misleading or deceptive [1 para 3.10(c)]. |

Scope note. The SFC says the Guidelines do not apply to websites that give advice on allocation among general asset classes without advice on specific products [2 Q2]. Harbour names specific ETFs, so it is inside them. Whether an asset-class-only version would escape licensing is not verified.

### 1.2 When the licensing duty arises

A corporation needs a licence if it carries on a business in a regulated activity in Hong Kong (s.114), or actively markets such services to the public, from Hong Kong or abroad (s.115) [8 para 1.2.1]. Internet activity that targets Hong Kong investors can be active marketing. The SFC's factors include a marketing plan, "push" promotion rather than passive availability, and services written in Chinese and denominated in Hong Kong dollars [9]. An operator with no Hong Kong operations can still be caught if it holds itself out as doing business here or actively markets here [2 Q1]. Sole proprietorships and partnerships cannot be licensed [8 para 1.2.4].

Analysis. The prototype is a coursework demonstration. It is not marketed to the public, holds no accounts and executes no trades, so it is not plainly "carrying on a business". A licence is generally not required for sharing general investment knowledge, but a website that digresses into recommending specific stocks may need one [8 para 1.4.15]. Harbour's personalised named-ETF output would be on the wrong side of that line if opened to the public. I have not read the s.114 offence provisions or penalties (not verified). This conclusion is for the course context only, and any public deployment needs counsel first.

### 1.3 Licensing consequences for a real launch

- **People.** At least two responsible officers per regulated activity, at least one available at all times and at least one an executive director [8 paras 3.2.3 to 3.2.5]. Senior management bears primary responsibility for conduct [8 para 3.2.9][3 GP9]. Leading the development and maintenance of an algorithmic portfolio management system can count as relevant experience for a robo-advisory licence application [8 para 4.4.9].
- **Capital.** Set by activity and by whether client assets are held (table above). If several types are sought, the highest amount applies [8 para 3.2.17].
- **Notification and sandbox.** Intermediaries must notify the SFC of robo-advisory services and are advised to discuss them with the SFC first [8 para 9.14.1]. Innovative fintech firms may use the SFC Regulatory Sandbox, with licensing conditions and closer supervision [8 para 1.4.2].
- **Incidental exemption.** A Type 1 licensee need not hold Type 4 or Type 9 licences if those activities are wholly incidental to dealing. It may not apply where there is a distinct service, for example a fee charged on assets under management [8 para 1.3.4]. Analysis: a robo-adviser charging an advisory fee is that distinct-service case and should plan on Type 4, and Type 9 if discretionary, in its own right.

### 1.4 Offering overseas ETFs: Part IV of the SFO

Harbour's universe is fourteen US-listed ETFs [config.py]. The Guidelines flag that Part IV of the SFO restricts offers of unauthorised collective investment schemes, giving overseas exchange-traded ETFs as an example, even where an intermediary licensed for Type 1, 4 or 6 makes the offer [1 para 3.9(b)]. The FAQs give a workable path. Whether information about overseas ETFs breaches Part IV depends on whether it is an invitation to the public. A recommendation to a client in a one-to-one advisory relationship, after KYC and having regard to the client's circumstances, is unlikely to be one, and the same holds for a tailor-made portfolio generated for a particular client [2 Q3, Q13]. Platforms must still use access controls so that the public cannot view or invest in materials in breach of Part IV [1 para 2.2 note (i)], and the SFC encourages operators to take professional advice [2 Q3, Q13].

Design implication (analysis). Named ETFs should appear only after the questionnaire is complete. The prototype's `/api/universe` endpoint and Market view show the ETFs and prices to any visitor, which is acceptable for a classroom demonstration. A launch would gate ETF-specific content behind KYC and take advice on Part IV.

## 2. SFC Guidelines on Online Distribution and Advisory Platforms

### 2.1 Status

The Guidelines are issued under section 399 of the SFO and dated July 2019. The SFC's list shows an effective date of 6 July 2019 (after a three-month extension) and no later version at 21 November 2026 [1 para 1.1][12]. I found no 2026 SFC consultation to amend them (search only, not verified). They do not have the force of law, but breach may be admitted in evidence in SFO proceedings and may bear on fitness and properness [1 paras 1.6, 1.7]. They cover licensed or registered persons providing order execution, distribution or advisory services through online platforms, including discretionary advice and robo-advice [1 para 1.2, fn 1]. Chapter 4 addresses client-facing robo-advice, from full automation to adviser-assisted models [1 para 4.1].

### 2.2 The six core principles [1 paras 2.2 to 2.7]

- **CP1 Proper design.** Thorough analysis that considers alternatives, managed conflicts (commission is not the primary basis for recommending a product), a properly designed risk-profiling method, robust systems, and access controls that keep the public away from materials that would breach Part IV.
- **CP2 Information for clients.** Plain language. Disclose how clients and products are categorised, the objective criteria behind selected product lists, the scope and limits of the service, fees and benefits, and a contact for enquiries and complaints.
- **CP3 Risk management.** Test the platform and every change before deployment. Report material interruptions to the SFC promptly. Keep a written, periodically tested contingency plan. Follow SFC cybersecurity guidance.
- **CP4 Governance and resources.** At least one responsible or executive officer for the platform, a formal governance process with input from dealing, IT, risk and compliance, clear reporting lines and written policies.
- **CP5 Review and monitoring.** A review at least annually of design, profiling, suitability assessment and the reasonableness of the algorithm's output, with sample checking by a suitably qualified person.
- **CP6 Record keeping.** Keep documentation on design, testing, changes and software versions, including algorithms, for at least 2 years after the platform ceases to operate. Keep audit trails of profiling, product selection, suitability assessment, warnings, advice and rebalancing for at least 2 years. Suitability records must be kept at least 2 years for exchange-traded products and 7 years for non-exchange-traded ones.

### 2.3 Robo-advice requirements (Chapter 4)

| Requirement | Para | What it demands |
|---|---|---|
| Explain the service | 4.2 to 4.4 | Describe how the algorithm operates, its limits, how rebalancing works and its risks, and the degree of human involvement. Describe the service accurately. Pop-ups or tooltips are given as a way to make it comprehensible [1]. A high-level description is enough, provided clients can judge whether to use the service [2 Q14]. A goals-based tool should say so and not call itself comprehensive financial planning [2 Q9]. |
| Questionnaire design | 4.5, 4.7 | Obtain enough information for suitable advice. Let clients add explanatory context where appropriate. Pay particular attention to the questions and the scoring [1]. |
| Inconsistent answers | 4.6 | Identify and seek to reconcile them, for example by a pop-up and a chance to change the input, and flag them internally for review [1]. |
| Algorithm design | 4.8 | Supervise design, development, deployment and operation. Use all relevant client information and objective criteria, without bias and without steering clients to products that pay the firm more. Document the rationale, intended outcome, objectives and scope, including every modification [1]. |
| Testing and supervision | 4.9 | A documented test plan. Security against unauthorised access. Testing before deployment and after changes. Regular and random sample review by a suitably qualified person. Due diligence on outsourced providers. Rectify errors immediately and be able to suspend advice [1]. The firm judges who is suitably qualified [2 Q10]. |
| Resources and training | 4.10 to 4.12 | Staff who understand the algorithms, training for tool users, adequate infrastructure [1]. |
| Rebalancing | 4.13 to 4.15 | Tell clients at the outset that rebalancing occurs and may cost money. Disclose thresholds or frequency, and risks such as rebalancing irrespective of market conditions. Have a policy for major market events. Tell clients promptly of changes that may materially affect portfolios. Warn clients who opt out that the portfolio could become unsuitable, and obtain their confirmation of the changed service [1]. |

### 2.4 Chapters 5 and 6 in brief

Chapter 5 restates the suitability requirement for online platforms. It asks for a holistic mechanism that includes concentration risk, periodic review of the risk-profiling method and of each client's profile, a way for clients to update their information at any time, a mechanism to decide whether a client with insufficient information may proceed, and a mechanism to reconcile inconsistent answers, with filtering the client out as an option if they cannot be reconciled [1 paras 5.7 to 5.9]. Chapter 6 adds duties for complex products (3.4).

### 2.5 What the SFC found when it reviewed online platforms (2022)

In August 2022 the SFC reported a review of licensed corporations offering online brokerage, distribution and advisory services. Three of the 50 surveyed offered robo-advice on funds or ETFs [13 report Part II]. Three findings bear directly on Harbour.

- **Disclaimers.** Some firms, whose practices included offering predefined model portfolios that may amount to recommendations, added statements to client agreements and risk disclosures that no solicitation or recommendation was provided, or that material was for general reference only [13 report Part III]. The circular said that asking clients for a "blanket acknowledgement" of this kind "may be seen as an attempt to restrict clients' rights, exclude the obligations of the LCs, or misdescribe the actual services provided to clients" [13 para 10]. Paragraph 6.5 of the Code of Conduct bars clauses that misdescribe the actual services [3 para 6.5].
- **Risk-profile gaming.** Some firms could not detect inconsistent answers or abnormal frequent updates of the risk questionnaire. One investor revised it eight times within one hour, gave inconsistent information each time, and ended with a higher risk class and higher-risk products [13 para 12, report para 20]. The SFC expects firms to detect abnormal frequent changes. Its examples of good practice are a daily limit on updates and a warning message suggesting a call to customer service after frequent updates [13 report Part IV].
- **Onboarding and cybersecurity.** Some firms did not verify identity properly online, and some lacked adequate controls on two-factor authentication, monitoring for unauthorised access, client notification and session timeout [13 paras 8, 17].

## 3. Suitability and KYC under the Code of Conduct

### 3.1 The duties

The Code of Conduct (33rd edition, January 2026, the current edition on the SFC list [12]) requires licensed persons to seek information on clients' financial situation, investment experience and objectives (GP4). It requires all reasonable steps to establish a client's true and full identity and those circumstances, with a procedure that satisfactorily ensures identity where account opening is not face to face (para 5.1). When making a recommendation, the person must ensure it is suitable and reasonable in all the circumstances, having regard to information it is or should be aware of through due diligence (para 5.2). Advice must rest on thorough analysis that takes alternatives into account (para 3.4), and the person must act in clients' best interests (para 3.10). A written client agreement in Chinese or English is needed before services start (para 6.1). Complaints are handled promptly, with the client told of the right to refer a dispute to the Financial Dispute Resolution Centre (paras 12.3, 12A). Material breaches are reported to the SFC immediately (para 12.5) [3].

### 3.2 How the questionnaire must be designed

- **Computer models are in scope.** Persons who use computer models to generate recommendations from specific client information are subject to the suitability obligations. The models must use all relevant client information and objective criteria to match the client against suitable products, and operate without bias [4 Q8].
- **What to collect.** The SFC's examples are annual income, liquid assets or net worth, the types of products held and for how long, and the purpose of investing. Firms should also collect investment knowledge, horizon and risk tolerance including risk of capital loss [4 Q2][2 Q18]. The SFC does not limit the factors or data, including big data, used to profile clients, if the firm is reasonably satisfied that clients and products are properly assessed [2 Q18].
- **Scoring.** Questions, answer options and scoring must reflect the client's circumstances and avoid skewing results towards high risk tolerance. A firm must not ask clients to answer so as to match the risk of a product it wants to recommend [4 Q3].
- **Not mechanical.** Matching a product's risk rating to a client's tolerance mechanically may be insufficient. Suitability is a dynamic process that weighs all circumstances, including concentration risk and the effect on the whole portfolio [4 Q5, Q5B][1 para 5.7].
- **Concentration.** Online platforms should have tools to assess concentration from KYC data and holdings, may set thresholds on the share of net worth in high-risk products, and must be ready to justify them. Self-declared proportions must be checked for inconsistencies [2 Q21, Q22].
- **Reliance.** A firm that has made reasonable efforts may rely on client answers unless it is or should be aware they are inaccurate or out of date, and should document and update them [4 Q2].

### 3.3 Inconsistent, incomplete or vulnerable cases

- **Inconsistent answers.** Alert the client and seek to reconcile before assessing, with a chance to change earlier answers [2 Q19][4 Q2]. If they cannot be reconciled, consider filtering the client out [1 para 5.9 note (iv)]. Watch for abnormal frequent updates [13 para 12].
- **Incomplete information.** Seek clarification. If the client still gives little, explain the limits of any recommendation and the assumptions made. If a client refuses to disclose finances, rely only on the assets held with the firm and avoid assumptions. The less the firm knows, the more conservative the assessment should be [2 Q19].
- **Elderly or unsophisticated clients.** Take extra care, particularly with long maturities or heavy early-exit charges [4 Q5]. Management's sample reviews should be risk-based and cover these clients [4 Q10].
- **Unsuitable orders and records.** Suitability must be assured before a recommendation or, at the latest, before execution, and an order judged unsuitable should not be executed even if the client insists [2 Q24, Q25]. Keep the rationale and give a copy on request, with plain, balanced explanations of why a product suits the client and its risks, time to consider and no high-pressure techniques [4 Q6A, Q7].

### 3.4 Complex products and Harbour's universe

A complex product is one whose terms, features and risks a retail investor is not reasonably likely to understand because of its structure. The factors include whether it is a derivative, whether a secondary market exists at public prices, whether adequate information is available, and whether the investor can lose more than the amount invested [1 para 6.1]. For complex products the firm must ensure each transaction is suitable, give enough information on the key features and risks, and show prominent warnings near the point of sale or advice [3 para 5.5][1 paras 6.3, 6.7, 6.8]. No exemption applies for individual professional investors [1 para 6.11].

For overseas products the platform decides complexity itself, and many overseas ETFs may be complex. A product may generally be treated as non-complex if it is of the same type as an SFC non-complex example and trades on an exchange in a specified jurisdiction. The SFC says shares or physical ETFs traded on a US exchange may generally be treated as non-complex [2 Q27]. The United States is on the specified-jurisdiction list, last updated 30 April 2024 [7]. The SFC's examples of complex products include futures-based and synthetic ETFs authorised by the SFC and traded on the SEHK [6]. From 1 November 2026, subject to transition arrangements, Key Facts Statements of SFC-authorised funds state whether the fund is complex [6].

Analysis. From the project's own descriptions, thirteen of Harbour's ETFs hold securities or physical gold, the "physical ETF" category in [2 Q27] (I did not check each fund against its prospectus). DBC is described in `config.py` as a broad commodity futures basket. By analogy with the SFC's list it is at risk of being classed as complex, and I found no SFC statement on DBC specifically. A launch should drop DBC or treat it as complex and apply the information, warning and suitability duties, recording each ETF's classification with reasons.

### 3.5 Harbour's questionnaire against these rules (analysis)

Strengths. The `min()` binding rule lets the lower of capacity and willingness set the profile, which errs on the cautious side. Hard caps override scores: a horizon under two years caps the profile at Conservative, no emergency fund at Moderately Conservative, and no investment experience at Balanced. One warning fires when capacity and willingness differ by two or more levels, and another for clients aged 65 or over with a horizon under five years or no experience. Plain-English reasons explain each result. These fit the SFC's non-mechanical, conservative approach [4 Q5B][2 Q19].

Gaps against the text above:

1. It uses bands and relative measures (months of expenses, share of assets, loss tolerance in HKD and percent). It does not collect amounts of income, liquid assets or net worth, which the SFC gives as examples [4 Q2], and has no test of investment knowledge.
2. It has no free-text field for context [1 para 4.5 note].
3. Contradiction checks work at dimension level, not between individual answers [1 para 4.6]. "Protect my capital" and "invest more while prices are lower" can coexist unflagged.
4. A user who says "I cannot accept any loss" still gets a Conservative profile. Singapore's MAS expects a knock-out question for such clients [32 para 31(c), fn 14], and Hong Kong's Guidelines allow filtering out [1 para 5.9 note (iv)].
5. Nothing limits or detects repeated retakes, the pattern the SFC criticised [13 para 12]. The audit log records each profile call, so detection is possible but not built.
6. There is no concentration test against wider holdings beyond the share-of-assets question [2 Q21], and no periodic profile review [1 paras 5.7, 5.9 note (ii)], because the prototype has no client accounts.

## 4. AML/CFT: the AMLO (Cap. 615) and the SFC Guideline

### 4.1 Legal basis and who is covered

The SFC Guideline on Anti-Money Laundering and Counter-Financing of Terrorism for Licensed Corporations and SFC-licensed Virtual Asset Service Providers (7th edition, June 2023, the current version on the SFC list [12]) is published under sections 7 and 53ZTK of the Anti-Money Laundering and Counter-Terrorist Financing Ordinance (Cap. 615) and section 399 of the SFO. Compliance is enforced through the AMLO and the SFO, and failure may bring disciplinary or other action [11 paras 1.1, 1.4]. It binds licensed corporations, so it would apply to a licensed Harbour and not to the prototype.

### 4.2 What it would require

| Topic | Requirement | Source |
|---|---|---|
| Risk-based approach and systems | A risk-based approach to money laundering and terrorist financing risk, and AML/CFT systems that include a compliance officer and a money laundering reporting officer. | [11 chs 2, 3] |
| When CDD applies | Before establishing a business relationship. Before an occasional transaction of HK$120,000 or more, or a wire transfer of HK$8,000 or more. When money laundering or terrorist financing is suspected. When doubts arise about earlier identification data. | [11 para 4.1.9] |
| Customer not physically present | Equally effective identification and ongoing monitoring, plus at least one additional measure: further verification with other documents, supplementary verification measures, or a first payment through an account in the customer's name at an authorised institution or equivalent. No additional measure is needed if identity was verified through a reliable, independent digital identification system recognised by the regulator. | [11 paras 4.10.1 to 4.10.3] |
| Account-opening routes | The SFC accepts certified documents, recognised e-certificates, a mail approach with a cheque of at least HK$10,000, online onboarding through a designated Hong Kong bank account with an initial deposit of at least HK$10,000, remote onboarding of overseas individuals, and iAM Smart and iAM Smart+ authentication. | [10][19] |
| Ongoing monitoring | Review CDD records from time to time, scrutinise transactions for consistency with knowledge of the customer, and examine complex, unusually large or unusual transactions without apparent purpose, recording findings in writing. High-risk customers are reviewed at least annually. | [11 paras 5.1 to 5.3] |
| Terrorist and sanctions screening | Screen customers and beneficial owners at the start of the relationship and against new designations as soon as practicable, whatever the customer's risk rating. | [11 paras 6.16, 6.17, fn 89] |
| Suspicious transaction reports | Where a person knows or suspects that property is the proceeds of crime or terrorist property, file with the JFIU as soon as it is reasonable to do so. Failure to report carries a maximum of three months' imprisonment and a HK$50,000 fine. Since 2 February 2026 the JFIU's STREAMS 2 platform has been the only filing channel. | [11 para 7.1][17] |
| Record keeping | CDD and transaction records kept throughout the relationship and for at least five years after it ends. For occasional transactions above the thresholds, at least five years after the transaction. | [11 paras 8.6, 8.7] |

### 4.3 Implications for Harbour

1. The prototype has no accounts, money flows or identity data, so these duties are not engaged. The Disclosures page says it does not check identity or source of funds.
2. At launch, onboarding would reuse the SFC-accepted non-face-to-face routes [10]. The SFC's 2022 review found firms that did not verify identity properly online, including some without an independent assessment of the facial recognition tools used for overseas clients [13 para 8]. In May 2026 the SFC told licensed corporations to be vigilant against red flags such as accounts used only to hold funds, frequent changes of bank account and bank accounts shared by unrelated clients, and said it has zero tolerance for questionable or forged documents [18]. Whether iAM Smart counts as a "recognised" system for the paragraph 4.10.3 exemption is not verified. The SFC does accept it as an account-opening route [19].
3. Ongoing monitoring would have to cover both money movement and changes in client profile. The same profile data that drives suitability would feed the monitoring risk rating, so the data design should serve both.
4. Retention periods differ: 2 years for exchange-traded suitability records [1 para 2.7], five years after the relationship for AML records [11 para 8.6]. One retention schedule is needed, and it must respect the privacy principle that data is not kept longer than necessary (section 5).

## 5. Personal data: the PDPO (Cap. 486)

### 5.1 Principles that apply

The Ordinance places a statutory duty on data users to comply with six data protection principles in Schedule 1. Non-compliance with a principle may lead to a complaint to the Privacy Commissioner, and a data subject who suffers damage may claim compensation [20]. I read the principles in the Education Bureau's reproduction of Schedule 1. It omits the data-processor provisions (DPP 2(3) and 4(2)), which a Government statement confirms exist [21]. Because I could not open the PCPD or e-Legislation text, the wording below is not verified against the current statute.

| Principle | Content | Application to Harbour |
|---|---|---|
| DPP1 Collection | Collect only for a lawful purpose directly related to a function of the user, and only data that is adequate but not excessive. Use lawful and fair means. Tell the person whether supply is obligatory or voluntary, the purpose, the classes of transferees, and access and correction rights [20]. | State a purpose for each questionnaire item. Give a Personal Information Collection Statement at the start. Collect no more than suitability and AML require. |
| DPP2 Accuracy and retention | Take practicable steps to ensure accuracy. Do not keep data longer than necessary. Use contractual or other means so that processors do not keep data longer than needed [20][21]. | A retention schedule that reconciles SFC and AML minimums with later deletion. |
| DPP3 Use | No new purpose without prescribed consent. The Government treats overseas transfers as caught through this principle [20][21]. | No use of client data for marketing or model training without consent. Section 35C requires notice and consent steps before using personal data for direct marketing [22]. |
| DPP4 Security | Protect against unauthorised or accidental access, processing, erasure, loss or use, with contractual safeguards for processors [20][21]. | Encryption, access control and vendor contracts. This fits CP3 on cybersecurity [1 para 2.4]. |
| DPP5 and DPP6 | Openness about policies and the kind of data held. Rights to request access to, and correction of, one's data [20]. | A published privacy policy, and a process to retrieve and correct a client's profile and advice records. |

If a processor handles data outside Hong Kong, the acts of a person authorised by the data user are treated as the data user's own (section 65(2)) [21]. Section 33, which would regulate transfers outside Hong Kong, was not in operation according to a Government statement of April 2015 [21]. I could not find its current status (not verified), so a launch using overseas cloud services should rely on DPP3, DPP4 and section 65(2) and check with counsel.

### 5.2 Questionnaire answers and the audit log

Personal data means data relating to a living individual from which identity can practicably be ascertained [20]. Per SPEC.md, the audit log in `data/cache/advice_log.jsonl` holds two kinds of record. A profile record holds a random profile identifier, a timestamp, the questionnaire answers and the result (level, scores, binding dimension, caps and warnings). An advice record holds an advice identifier, the profile identifier if any, a timestamp, the level, target volatility, amount, view confidence, whether the method was left at the firm default, the weights, overlay scale, model version and data date. Neither holds a name or contact detail, and the browser keeps its own copy of the answers in local storage. In the prototype this is unlikely to identify anyone. At launch, once records are tied to client accounts, the answers (age band, income stability, emergency-fund level, share of assets) become financial personal data and the audit log becomes part of the client record. That calls for a stated purpose, a retention rule, access controls and access-request handling.

### 5.3 PCPD guidance on AI

The Commissioner's briefing to the Legislative Council describes two pieces of guidance [23 paras 9 to 12]:

- Guidance on the Ethical Development and Use of Artificial Intelligence (August 2021): three data stewardship values (respectful, beneficial, fair) and seven ethical principles (accountability, human oversight, transparency and interpretability, data privacy, fairness, beneficial AI, and reliability, robustness and security).
- Artificial Intelligence: Model Personal Data Protection Framework (June 2024): recommendations on AI strategy and governance (including a governance committee and training), risk assessment and human oversight, management of AI systems (including testing, validation, security and monitoring), and communication with stakeholders.

The PCPD's compliance checks on 28 organisations (August 2023 to February 2024), including finance and insurance firms, found no contravention of the Ordinance. A second round on 60 organisations (February to May 2025) also examined use of the Model Framework [23 paras 25, 26]. The SFC's circular on language models tells licensed corporations to have due regard for the Model Framework [14 para 23].

Analysis. Harbour's machine learning is trained on market prices, not personal data, and the risk profile comes from transparent rule-based scoring. The PCPD's AI materials would apply mainly if client data later fed a model. They are recommendations, not statutory duties, but a sensible template for the governance in section 6.

## 6. AI governance in Hong Kong finance

### 6.1 What applies to a non-generative model

| Instrument | Addressee | Applies to Harbour? |
|---|---|---|
| Guidelines on Online Distribution and Advisory Platforms, ch. 4 [1] | Licensed and registered persons giving robo-advice | Yes, if licensed. Robo-advice is defined by algorithms and other technology tools, with no limit to generative AI [1 para 4.1]. |
| FSTB Policy Statement on Responsible Application of AI in the Financial Market, 28 October 2024 [24] | Financial institutions generally. Policy, not a rule | Yes, as a benchmark. It asks for an AI governance strategy, a risk-based approach, human oversight, monitoring for model drift (degraded performance over time), disclosure of the extent of AI use to investors, and contingency plans [24 para 12]. It records that the SFC's existing rules already cover the risks posed by AI [24 fn 12]. |
| SFC circular on generative AI language models, 12 November 2024 [14] | Licensed corporations offering services provided by language models | No, Harbour has no language model. It would apply if an explanatory chatbot were added, and the SFC treats language models used for investment advice as high-risk [14 paras 6, 8]. |
| SFC circular on AI-enabled cyberattacks, 2 June 2026 [16] | Licensed corporations and associated entities | A licensed Harbour would be covered. It asks firms to review cybersecurity measures, keep an up-to-date inventory of technology assets and speed up patching, and puts ultimate responsibility on senior management, including the Manager-in-Charge of IT [16 paras 3, 4, 6]. |
| HKMA Responsible Adoption of AI circular and Supervisory Guidance, 15 October 2026 [25][26]. Earlier: Consumer Protection in respect of Use of Generative AI, 19 August 2024 [27] | Authorized institutions (banks) | No, unless a bank offered Harbour. A useful benchmark. The 2024 circular names robo-advisors in wealth management as a possible customer-facing generative AI use [27]. |
| Joint HKMA, SFC, IA and MPFA circular, 5 March 2026 [15] | Invited regulatees, including licensed corporations, to the GenAI Sandbox++ | No. An invitation focused on generative AI, open for applications until 30 June 2026. |
| PCPD AI Guidance (2021) and Model Framework (2024) [23] | Any organisation handling personal data with AI | Marginal today (5.3). |

### 6.2 What the sources say

**SFC.** The November 2024 circular sets expectations for generative language models under four core principles: senior management responsibilities, AI model risk management, cybersecurity and data risk management, and third-party provider risk management [14]. It says traditional AI has been widely adopted by financial institutions for decades, while language models may amplify existing risks and add new ones [14 para 3]. It expects validation before use and after material changes, ongoing monitoring after events such as a change in market regime, segregation of model development from validation where practicable, disclosure to users that they are dealing with AI, and a human in the loop for high-risk uses [14 paras 13, 17, 18]. Firms planning high-risk uses should notify the SFC under the Information Rules and discuss early [14 para 30]. These expectations are written for language models. For Harbour's machine learning they are a template, not a rule.

**HKMA.** The 2026 Supervisory Guidance rests on three pillars, Accountability, Resilience and Trust, and supersedes the 2019 High-level Principles on AI [26]. It expects a board-approved AI strategy, a named owner and an inventory for each use case, risk assessment proportionate to materiality, independent validation of higher-risk cases, monitoring that includes model and data drift, a kill switch or equivalent for higher-risk cases, and disclosure to customers [26 principles 1 to 4 and 9]. It applies to banks, so for a securities robo-adviser it shows where supervisory thinking is heading and nothing more.

**Analysis for Harbour.**

- The client-facing decision, the risk profile, is deterministic and explainable. Machine learning affects only volatility and return estimates, and the return views enter only through Black-Litterman at a default confidence of 0.25, where 0 ignores them [config.py][SPEC.md]. That is a defensible choice given weak return forecasts, which the Disclosures page admits.
- In a launch the firm should set and document view confidence. The prototype lets the user set it, which cuts across the duty to supervise and test the algorithm and to use objective criteria [1 paras 4.8, 4.9]. The audit log's flag for non-default methods lets a reviewer find such cases but does not remove the conflict.
- Fixed seeds, a logged model version and a logged data date let any past advice be reproduced, which serves the SFC rule on software versions and audit trails [1 para 2.7].
- Harbour has no live drift monitoring. A live service needs thresholds that trigger review and a documented way to suspend advice [1 para 4.9(h)].

## 7. Market data licensing

**What Yahoo's terms say.** The Terms of Service (last updated 1 November 2026) prohibit accessing or collecting data from Yahoo's services by automated means, including robots, spiders, scrapers and data extraction tools, for any purpose without Yahoo's express prior permission. They bar using data to build a database, data feed or other aggregated source that competes with or materially substitutes for the services, and, unless otherwise stated, bar access or reuse for any commercial purpose [28]. The separate Developer API Terms bar selling, sharing or sublicensing Yahoo's APIs, or deriving income from them, without written permission, and bar use beyond reasonable request volume [29]. Those terms cover Yahoo's own developer APIs. Whether they reach the unofficial endpoints that yfinance uses is not verified. The yfinance README says the library is not affiliated with or endorsed by Yahoo, is intended for research and educational purposes, and that the Yahoo finance API is intended for personal use only [30].

**Implications (analysis, except where a source is cited).**

1. Using yfinance for coursework is the use its authors describe. Automated collection without Yahoo's permission is still not clearly allowed on the words of [28], so keep to a one-off snapshot and avoid scheduled scraping.
2. The repository commits Yahoo-derived price files. Republishing them publicly may count as redistribution. Keep the repository private, or publish derived results and a script users run themselves.
3. A commercial launch cannot rest on Yahoo. It needs a licensed vendor whose contract permits commercial use, display to clients, storage and derived data, with service levels and corrections. The SFC expects due skill, care and diligence in selecting and monitoring third-party providers of data used in advice [2 Q5][1 para 4.9(f)].
4. yfinance relies on unofficial interfaces that can change without notice. The contingency plan [1 para 2.4] should cover a provider outage, and prices should be reconciled against a second source.

## 8. Cross-border comparison: United States and Singapore

| Dimension | Hong Kong (SFC) | United States (SEC staff) | Singapore (MAS) |
|---|---|---|---|
| Instrument | Guidelines under s.399 SFO, 2019, not law but admissible in evidence [1] | IM Guidance Update 2017-02, February 2017. Staff suggestions for meeting Advisers Act obligations [31] | Guidelines CMG-G02, issued 8 October 2018 under the SFA and FAA [32] |
| Licensing | Activity-based, Types 1, 4 and 9, with no robo-specific exemption found. The Type 1 incidental exemption is the closest [8 para 1.3.4] | Robo-advisers are typically registered investment advisers with fiduciary duties [31] | Technology-agnostic, no separate regime. A financial adviser may pass on orders, or rebalance a portfolio of collective investment schemes back to its advice, without a further licence, but may not handle client assets. Discretion beyond rebalancing needs a fund management licence [32 paras 10, 12, 14, 16] |
| Algorithm governance | Supervise, document, test. Suitably qualified reviewer. Suspend on error [1 paras 4.8, 4.9] | Written policies on testing code before and after integration, monitoring performance and controlling modifications, reviewed annually, with a chief compliance officer [31] | Board and senior management responsible. Back-test risk profiling with hypothetical inputs. Test for error and bias before launch and after changes [32 paras 28, 31(d)] |
| Questionnaire | Enough information, context field, reconcile inconsistencies, filtering out possible [1 paras 4.5, 4.6, 5.9] | Design the questionnaire to elicit sufficient information. Say if responses are the sole basis of advice [31] | Resolve contradictions. Knock-out questions screen out clients who cannot afford to lose principal [32 para 31(b), (c), fn 14] |
| Disclosure | Algorithm operation, limits, rebalancing, human involvement [1 para 4.2] | Algorithm assumptions and limits, such as those of modern portfolio theory where it is the basis. Conflicts, third-party ownership of the algorithm, presentation design [31] | Written disclosure of assumptions, limitations and risks, circumstances for override or halt, and material adjustments [32 para 39] |
| Remote AML | Additional measures for non-face-to-face customers [11 para 4.10.2] | Not addressed in the guidance | Additional checks against impersonation [32 paras 36, 37] |
| Distinctive | Part IV offer restrictions and the complex-product regime [1][2] | Investment Company Act Rule 3a-4 flagged for review [31] | Fully automated advisers may skip some financial-circumstance questions if strict conditions are met, including knock-out questions, inconsistency controls, a risk statement and advice limited to certain collective investment schemes [32 paras 46 to 48] |

Analysis. All three regimes expect the same core: explain the algorithm plainly, capture enough information, flag inconsistencies, test and supervise the code, and keep records. Hong Kong adds offer restrictions on overseas ETFs and detailed suitability record rules. Singapore is the most specific on testing outcomes and the only one of the three texts that names knock-out questions. The US text is the least prescriptive, as befits staff guidance. The SEC's expectation that a firm using modern portfolio theory describe its assumptions and limits applies directly to Harbour, and the Disclosures page already does so. I found no later version of the MAS guidelines (search only, not verified) and did not check for SEC staff guidance or rules after 2017 (not verified). A Hong Kong launch should meet the strictest of the three: add a MAS-style knock-out screen and independent testing, and SEC-style disclosure of conflicts and algorithm ownership.

## 9. Compliance strategy

### 9.1 Mapping: requirement, prototype, real launch

| Requirement | Source | What the prototype already does | What a real launch adds |
|---|---|---|---|
| Licensing (Types 4, 9, 1) | [8][1] | Not licensed, and says so on the Disclosures page. Does not trade, hold money or market the service. | Licensed corporation, two or more responsible officers per activity, an executive director, Managers-in-Charge, capital, SFC notification, Regulatory Sandbox option. |
| Offer restrictions for overseas ETFs | [1 para 3.9(b)][2 Q3, Q13] | The portfolio is generated for one user from their answers. | Gate named ETFs behind KYC. Legal opinion on Part IV. ETF list under product governance. |
| KYC information | [3 GP4, 5.1][4 Q2] | Nine-question capacity and willingness questionnaire with documented scoring. | Amounts of income and liquid assets, a knowledge test, a context field, update-at-any-time, a written client agreement. |
| Questionnaire design and scoring | [1 paras 4.7, 5.7][4 Q3, Q5B] | `min()` binding rule. Hard caps for horizon, emergency fund and no experience. Plain-English reasons. Unit-tested, deterministic scoring. | Independent testing with hypothetical inputs, skew testing, periodic methodology review. |
| Inconsistent answers | [1 paras 4.6, 5.9][2 Q19] | Warning when capacity and willingness differ by two or more levels. | Prompt to reconcile before assessment, internal flag, filter-out rule, item-level contradiction checks, a knock-out screen for clients who cannot accept any loss. |
| Questionnaire retakes | [13 para 12, report para 20] | Every profile call is logged with its answers, so retakes are visible after the fact. | A daily limit on updates, a warning after frequent changes, review of abnormal patterns. |
| Vulnerable clients | [4 Q5, Q10] | Warning for age 65 or over with a horizon under five years or no experience. | Human review path and risk-based sampling of these cases. |
| Portfolio suitability | [3 para 5.2][2 Q21] | A volatility target per profile. A 35 percent cap per ETF in the strategic core. | Concentration check against wider holdings. Suitability before any order. No execution of orders judged unsuitable. |
| Rationale | [4 Q6A, Q7][2 Q26] | Plain-English reasons and holding-level detail on screen. | Store the rationale text with each advice record and give it to the client on request. |
| Algorithm disclosure | [1 paras 4.2 to 4.4][2 Q14][31] | Disclosures page: build steps, assumptions, limits, model weaknesses, data source. | Add degree of human involvement, rebalancing policy, fees and conflicts. Tooltips. Compliance review of the wording. |
| Disclaimer wording | [1 para 5.3][13 para 10][3 para 6.5] | The Disclosures page says Harbour is not licensed and gives no advice, which describes a prototype. | Remove "not advice" and blanket no-recommendation clauses. Describe the service as it is. |
| Marketing and performance material | [1 para 3.10 and fn 17] | Backtest and projection carry simulation and past-performance warnings. | Marketing review. Whether the SFC has specific rules on hypothetical performance: not verified. |
| Conflicts of interest | [1 para 4.8(b)][3 GP6] | No commission, rebate or affiliated product. Universe chosen by liquidity and history. | Fee disclosure. Written policy that the algorithm never favours higher-paying products. |
| Complex products | [3 para 5.5][1 ch. 6][2 Q27] | Plain unleveraged ETFs only. | Per-ETF classification record. Drop DBC or treat it as complex with warnings. |
| Rebalancing | [1 paras 4.13 to 4.15][2 Q11, Q12] | No trading. The backtest applies a 5-point rebalancing band with monthly monitoring (SPEC.md) and the Disclosures page explains the rebalancing assumption. | Rebalancing policy: frequency or thresholds, costs, major-event handling, opt-out warnings, client agreement. |
| Algorithm governance and testing | [1 paras 4.8 to 4.12, 2.5, 2.6] | Fixed seeds, walk-forward evaluation with a no-look-ahead rule, unit tests, a model version. The view-confidence parameter limits machine-learning influence on weights, and the volatility overlay only ever de-risks. | Governance committee, documented test plan, independent validation, change control, kill switch, annual review, trained staff, firm-controlled view confidence. |
| Records and audit trail | [1 para 2.7][2 Q26][4 Q7] | Append-only log of profile events (answers, scores, caps, warnings) and advice events (inputs, weights, overlay scale, view confidence and default-method flag, model version, data date) per SPEC.md. | Add disclosures shown, rationale text, client identifier and code version. Tamper-evident storage. Retention of at least 2 years, longer where AML applies. |
| Third-party data | [2 Q5][1 para 4.9(f)] | One source (Yahoo through yfinance), disclosed as unchecked. | Licensed vendor, due diligence, second-source reconciliation, incident process. |
| Resilience and cybersecurity | [1 para 2.4][16][13 para 17] | None. | Contingency plan, backups, SFC reporting of material interruptions, cybersecurity controls, asset inventory, patching. |
| AML/CFT | [11][17][18] | Not engaged: no accounts or money. | Risk assessment, CO and MLRO, CDD including non-face-to-face routes, screening, monitoring, STR filing through STREAMS 2, training, five-year records. |
| Personal data | [20][21][22] | No names or contact details. Answers also kept in browser storage. | Collection statement, purpose limits, retention schedule, processor contracts, access and correction process, direct-marketing consent, breach plan. |
| AI governance | [24][26][23][14] | Rule-based profile. Machine learning on market data only. Documented limits. | Inventory and owner per use case, risk classification, drift monitoring, human oversight, disclosure of AI use, SFC notification for high-risk uses. |
| Complaints and disputes | [3 paras 12.3, 12A] | None. | Complaint procedure, contact on the platform, FDRC participation. |
| Market data licence | [28][29] | Yahoo through yfinance for coursework. | Commercial data licence. |

### 9.2 Sequence

1. **Now (prototype).** Keep the Disclosures wording accurate, including how answers are stored once the audit log records them. Fix the cheap gaps: add a free-text context field, state the degree of human involvement, limit retakes with a warning, and add item-level contradiction checks and a knock-out screen.
2. **Before any pilot with real people.** Take legal advice on the perimeter. Settle the DBC classification. Replace Yahoo with a licensed source. Draft the privacy statement and retention schedule.
3. **Before launch.** Obtain the licences, appoint responsible officers, set up AML and complaints functions, approve the algorithm governance framework including independent validation, and notify the SFC.
4. **In operation.** Annual review with sample testing, drift monitoring, rebalancing and incident procedures, and a regulatory watch. The SFC's complex-product page and four online-platform FAQs were both updated on 30 October 2026 [2][6].

## 10. Residual risks and open questions

1. **Perimeter.** The "not investment advice" statement describes the prototype. Whether a recommendation exists is a question of fact [1 para 5.3], and the SFC has criticised blanket no-recommendation statements [13 para 10]. Analysis: a live tool would not escape classification by a disclaimer, so a launch should drop that wording. Penalties for unlicensed activity were not read (not verified).
2. **Part IV.** Whether a public display of named ETFs is an invitation to the public depends on the facts. The SFC leaves it open and encourages operators to take professional advice [2 Q3, Q13].
3. **DBC.** I found no SFC statement on the complex-product status of a US-listed futures-based commodity ETF.
4. **Audit completeness.** The log is append-only by convention, not tamper-evident. It omits the disclosures shown, the rationale text and a client identifier.
5. **Client-adjustable ML weight.** A user-set view confidence conflicts with firm-level supervision of the algorithm, even though deviations are flagged in the log.
6. **Questionnaire.** The gaps in 3.5 must be closed, and the questionnaire independently validated, before use with real clients.
7. **Data licence.** The committed price files and the use of yfinance are not clearly within Yahoo's terms beyond personal, educational use [28][30].
8. **Currency.** Harbour assumes the HKD-USD peg and models no currency risk, as the Disclosures page states. Whether that is enough for suitability is a question for a compliance function.
9. **Sources not read.** The PCPD website and e-Legislation did not load. The PDPO text came from the Education Bureau and Government statements, and the PCPD AI guidance from the Commissioner's paper to the Legislative Council. The current status of section 33 is unknown, and PCPD guidance on cross-border transfers was not read. Press reports mention proposed PDPO amendments, but I read no official text on them (not verified).
10. **Foreign regimes.** I did not check for US or Singapore updates after the documents cited.
11. **Moving target.** From 1 November 2026, Key Facts Statements of SFC-authorised funds state whether the fund is complex [6]. The rules keep moving.

Questions for counsel: (a) the scope of "carrying on a business" for a free educational tool; (b) the Part IV position for a public ETF universe; (c) the licence set if Harbour adds auto-rebalancing but no custody; (d) whether the Type 1 incidental exemption could apply to a fee-charging robo-adviser; (e) the current status of PDPO section 33 and PCPD cross-border guidance.

## References

1. Guidelines on Online Distribution and Advisory Platforms. Securities and Futures Commission (SFC). July 2019, effective 6 July 2019. https://www.sfc.hk/-/media/EN/assets/components/codes/files-current/web/guidelines/guidelines-on-online-distribution-and-advisory-platforms/guidelines-on-online-distribution-and-advisory-platforms.pdf Accessed 21 November 2026.
2. Frequently Asked Questions on the Guidelines on Online Distribution and Advisory Platforms and Paragraph 5.5 of the Code of Conduct. SFC. Posted 28 March 2018, items updated to 30 October 2026. https://www.sfc.hk/en/faqs/intermediaries/supervision/Guidelines-on-Online-Distribution-and-Advisory-Platforms/Guidelines-on-Online-Distribution-and-Advisory-Platforms Accessed 21 November 2026.
3. Code of Conduct for Persons Licensed by or Registered with the Securities and Futures Commission. SFC. 33rd edition, January 2026. https://www.sfc.hk/-/media/EN/assets/components/codes/files-current/web/codes/code-of-conduct-for-persons-licensed-by-or-registered-with-the-securities-and-futures-commission/Code_of_conduct-Dec-2025_Eng-Final-with-Bookmark_Jan-2026.pdf Accessed 21 November 2026.
4. Frequently Asked Questions on Compliance with Suitability Obligations by Licensed or Registered Persons. SFC. Posted 6 December 2012, page last updated 23 July 2026. https://www.sfc.hk/en/faqs/intermediaries/supervision/Compliance-with-Suitability-Obligations/Compliance-with-Suitability-Obligations Accessed 21 November 2026.
5. Frequently Asked Questions on Triggering of Suitability Obligations. SFC. Last update 27 December 2018. https://www.sfc.hk/en/faqs/intermediaries/supervision/Triggering-of-Suitability-Obligations/Triggering-of-Suitability-Obligations Accessed 21 November 2026.
6. Non-complex and complex products. SFC. Last update 30 October 2026. https://www.sfc.hk/en/Rules-and-standards/Suitability-requirement/Non-complex-and-complex-products Accessed 21 November 2026.
7. List of specified jurisdictions. SFC. Last update 30 April 2024. https://www.sfc.hk/en/Rules-and-standards/Suitability-requirement/Non-complex-and-complex-products/List-of-specified-jurisdictions Accessed 21 November 2026.
8. Licensing Handbook. SFC. July 2025 (15 July 2025). https://www.sfc.hk/-/media/EN/assets/components/codes/files-current/web/licensing-handbook/LIC-Handbook-2025-Eng.pdf Accessed 21 November 2026.
9. "Actively markets" under section 115 of the SFO (FAQ). SFC. Last update 17 March 2003. https://www.sfc.hk/en/faqs/intermediaries/licensing/Actively-markets-under-section-115-of-the-SFO Accessed 21 November 2026.
10. Acceptable account opening approaches. SFC. Last update 30 May 2025. https://www.sfc.hk/en/Rules-and-standards/Account-opening/Acceptable-account-opening-approaches Accessed 21 November 2026.
11. Guideline on Anti-Money Laundering and Counter-Financing of Terrorism (For Licensed Corporations and SFC-licensed Virtual Asset Service Providers). SFC. 7th edition, June 2023 (1 June 2023). https://www.sfc.hk/-/media/EN/assets/components/codes/files-current/web/guidelines/guideline-on-anti-money-laundering-and-counter-financing-of-terrorism-for-licensed-corporations/AML-Guideline-for-LCs-and-SFC-licensed-VASPs_Eng_1-Jun-2023.pdf Accessed 21 November 2026.
12. Codes and Guidelines listing pages (used to confirm current versions). SFC. https://www.sfc.hk/en/Rules-and-standards/Codes-and-guidelines/Guidelines and https://www.sfc.hk/en/Rules-and-standards/Codes-and-guidelines/Codes Accessed 21 November 2026.
13. Circular to licensed corporations: Review of online brokerage, distribution and advisory services (ref. SFO/IS/031/2022), with enclosed Report on the review of licensed corporations providing online brokerage, distribution and advisory services. SFC. Circular 31 August 2022, report dated August 2022. Circular https://apps.sfc.hk/edistributionWeb/api/circular/openFile?lang=EN&refNo=22EC52 and report https://apps.sfc.hk/edistributionWeb/api/circular/openAppendix?lang=EN&refNo=22EC52&appendix=0 Accessed 21 November 2026.
14. Circular to licensed corporations: Use of generative AI language models (ref. SFO/IS/036/2024). SFC. 12 November 2024. https://apps.sfc.hk/edistributionWeb/api/circular/openFile?lang=EN&refNo=24EC55 Accessed 21 November 2026.
15. Joint Circular on the Expansion of Generative Artificial Intelligence Sandbox (HKMA ref. B1/15C, SFO/IS/009/2026). HKMA, SFC, Insurance Authority and MPFA. 5 March 2026. https://apps.sfc.hk/edistributionWeb/api/circular/openFile?lang=EN&refNo=26EC11 Accessed 21 November 2026.
16. Circular to licensed corporations, SFC-licensed virtual asset service providers and associated entities: Enhanced cybersecurity measures to address evolving risks arising from artificial intelligence-enabled cyberattacks. SFC. 2 June 2026. https://apps.sfc.hk/edistributionWeb/api/circular/openFile?lang=EN&refNo=26EC32 Accessed 21 November 2026.
17. Circular to licensed corporations: Anti-Money Laundering / Counter-Financing of Terrorism, Transition to the new suspicious transaction reporting platform (ref. SFO/IS/002/2026). SFC. 26 January 2026. https://apps.sfc.hk/edistributionWeb/api/circular/openFile?lang=EN&refNo=26EC2 Accessed 21 November 2026.
18. Circular to licensed corporations: Expected controls for account opening and maintaining relationships with clients. SFC. 22 May 2026. https://apps.sfc.hk/edistributionWeb/api/circular/openFile?lang=EN&refNo=26EC29 Accessed 21 November 2026.
19. Circular to intermediaries: Updates to acceptable account opening approaches. SFC. 30 May 2025. https://apps.sfc.hk/edistributionWeb/api/circular/openFile?lang=EN&refNo=25EC31 Accessed 21 November 2026.
20. Personal Data (Privacy) Ordinance, Cap. 486: note including the Data Protection Principles (Schedule 1). Education Bureau, HKSAR Government. Undated. https://www.edb.gov.hk/attachment/en/sch-admin/admin/about-sch/personal-data-ordinace-cap486-note/privacy.pdf Accessed 21 November 2026.
21. LCQ19: Implementation of section 33 of the Personal Data (Privacy) Ordinance. HKSAR Government press release. 29 April 2015. https://www.info.gov.hk/gia/general/201504/29/P201504280758.htm Accessed 21 November 2026.
22. LCQ10: Protecting personal data when developing and using artificial intelligence. HKSAR Government press release. 10 May 2023. https://www.info.gov.hk/gia/general/202305/10/P2023051000271.htm Accessed 21 November 2026.
23. Briefing by the Privacy Commissioner for Personal Data on Protection of Personal Data Privacy in the Age of Artificial Intelligence. Legislative Council Panel on Constitutional Affairs, LC Paper No. CB(2)893/2025(05), meeting of 19 May 2025. https://www.legco.gov.hk/yr2025/english/panels/ca/papers/ca20250519cb2-893-5-e.pdf Accessed 21 November 2026.
24. Policy Statement on Responsible Application of Artificial Intelligence in the Financial Market. Financial Services and the Treasury Bureau. 28 October 2024. https://gia.info.gov.hk/general/202410/28/P2024102800154_475819_1_1730087238713.pdf Accessed 21 November 2026.
25. Responsible Adoption of Artificial Intelligence (circular, ref. B1/15C). HKMA. 15 October 2026. https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20261015-4-EN/20261015-4-EN.pdf Accessed 21 November 2026.
26. Annex A, Supervisory Guidance for Responsible Adoption of Artificial Intelligence. HKMA. 15 October 2026. https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20261015-2-EN/20261015-2-EN.pdf Accessed 21 November 2026.
27. Consumer Protection in respect of Use of Generative Artificial Intelligence (circular). HKMA. 19 August 2024. https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20241107-1-EN/20241107-1-EN.pdf Accessed 21 November 2026.
28. Yahoo Terms of Service. Yahoo. Last updated 1 November 2026. https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html Accessed 21 November 2026.
29. Yahoo Developer API Terms of Use. Yahoo. Undated. https://legal.yahoo.com/us/en/yahoo/terms/product-atos/apiforydn/index.html Accessed 21 November 2026.
30. yfinance README ("Legal Stuff"). Open-source project. Undated. https://github.com/ranaroussi/yfinance Accessed 21 November 2026.
31. IM Guidance Update No. 2017-02, Robo-Advisers. US Securities and Exchange Commission, Division of Investment Management. February 2017. https://www.sec.gov/investment/im-guidance-2017-02.pdf Accessed 21 November 2026.
32. Guidelines on Provision of Digital Advisory Services [CMG-G02]. Monetary Authority of Singapore. Issued 8 October 2018. https://www.mas.gov.sg/-/media/mas/regulations-and-financial-stability/regulations-guidance-and-licensing/securities-futures-and-fund-management/guidelines-on-provision-of-digital-advisory-services--cmgg02.pdf Accessed 21 November 2026.
