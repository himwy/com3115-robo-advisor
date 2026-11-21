# Regulatory analysis: Harbour robo-advisor in Hong Kong

COM3115 Financial Technology, Track 2 (AI and Machine Learning in FinTech). Hang Seng University of Hong Kong.
Prepared 21 November 2026. This is a student analysis of public regulatory texts. It is not legal advice.

How to read this document. Numbers in square brackets, such as [1], point to the reference list at the end. A paragraph number after a reference, such as [1 para 4.6], is the number printed in that document. "Analysis" marks my own inference, which the cited text does not state. "Not verified" marks a point I could not confirm from a primary text. Sources were read as official publications on 21 November 2026, except where section 10 item 9 says otherwise. The SFC circulars portal was down for maintenance that day, so no SFC circular could be read directly (see 6.2).

## Executive summary

- **A launched Harbour would be a regulated business.** A tool that recommends specific securities from a client's own risk profile is advising on securities, Type 4 [8 para 1.4.10]. Making investment decisions under discretionary authority, which automatic rebalancing would involve, is asset management, Type 9 [8 paras 1.3.4, 1.4.24][2 Q11]. Placing orders would likely engage dealing in securities, Type 1 [2 Q1]. That means a licensed corporation with at least two responsible officers [8 paras 3.2.3 to 3.2.5].
- **The SFC already has a robo-advice rulebook.** Chapter 4 of the Guidelines on Online Distribution and Advisory Platforms covers client information, questionnaires, algorithm governance, testing and rebalancing [1]. Harbour follows much of it. Sections 2, 3 and 9 list the gaps.
- **Five design issues matter most.** (a) Showing named US-listed ETFs to the general public could engage the offer restrictions in Part IV of the SFO [1 para 3.9][2 Q3, Q13]. (b) DBC is a futures-based fund and may count as a complex product [6]. (c) A "not investment advice" disclaimer does not decide how the SFC classes the tool, because whether a recommendation exists is a question of fact [1 para 5.3]. (d) The audit log records outputs but not questionnaire answers or warnings [1 para 2.7]. (e) Letting the client raise the weight of the machine-learning views cuts across the firm's duty to supervise its algorithm [1 para 4.8].
- **AML/CFT and the privacy ordinance bite on launch.** Identity checks, screening, monitoring, suspicious transaction reporting and five-year records come with a licence [11]. The six data protection principles apply once real client data is collected [13].
- **Hong Kong AI guidance is light for a non-generative model.** The SFC's AI circular concerns generative language models [18]. The HKMA's AI guidance is for banks [22]. For Harbour the relevant standards are the SFC's robo-advice chapter and the Government's policy statement [1][17].
- **Market data is the most immediate legal weakness.** Yahoo's terms bar automated collection without permission and commercial reuse [24]. A launch needs a licensed vendor.

## 1. Activity mapping and licensing under the SFO (Cap. 571)

### 1.1 What each Harbour function engages

| Harbour function | Regulated activity (Schedule 5 SFO) | Basis |
|---|---|---|
| Questionnaire then named ETF portfolio for that client | Type 4, advising on securities | The SFC treats a tool that makes specific recommendations from an investment profile entered by the user (for example risk aversion, age or cash flow) as advising on securities. A tool that only filters public data transparently is not [8 para 1.4.10]. Robo-advice triggers the suitability requirement [1 para 5.5], and shortlisting products from a client's circumstances is a scenario the SFC lists as likely to trigger it [5]. |
| Automatic rebalancing without per-trade consent (possible future feature) | Type 9, asset management | Managing discretionary accounts falls under Type 9 unless an exemption applies, and the SFC expects a Type 9 firm to hold delegated discretionary authority [8 paras 1.3.4, 1.4.24]. Auto-rebalancing is generally a recommendation that triggers suitability. If it only restores a model portfolio the client agreed to, suitability can be met by following that portfolio [2 Q11]. A discretionary manager works to a mandate or predefined model portfolio that it has assessed as suitable, documented and reviewed regularly, for example annually or after significant market moves [5 Q3]. |
| Order routing and execution (possible future feature) | Likely Type 1, dealing in securities (analysis). Type 7 only if the service is "automated trading services" | A Type 1 licence would likely be needed for a fund distribution platform [2 Q1]. Order routing and regular-subscription plans for authorised funds generally are not Type 7, but the firm must check the definition and notify the SFC [8 paras 1.4.12 to 1.4.14]. |
| Holding client money or assets (possible future feature) | No separate activity, but it changes licence conditions and capital | Type 4 and Type 9 firms bound by a licensing condition not to hold client assets need only HK$100,000 liquid capital. Otherwise HK$5 million paid-up capital and HK$3 million liquid capital apply [8 para 3.2.18]. |
| Backtest, Monte Carlo and market pages | Not regulated by themselves. They become marketing material if they promote the service | Generic factual market information alone does not need a licence [8 para 1.4.9]. Advertisements must not be false, biased, misleading or deceptive [1 para 3.10(c)]. |

### 1.2 When the licensing duty arises

A corporation needs a licence if it carries on a business in a regulated activity in Hong Kong (s.114). It also needs one if it actively markets such services to the public, from Hong Kong or from abroad (s.115) [8 para 1.2.1]. The SFC treats Internet activity that targets Hong Kong investors as active marketing. Pointers include services written in Chinese and priced in Hong Kong dollars, and "push" promotion as opposed to passive availability [9]. An operator with no Hong Kong operations can still be caught if it holds itself out as doing business here or actively markets here [2 Q1]. Sole proprietorships and partnerships cannot be licensed [8 para 1.2.4].

Analysis. The prototype is a coursework demonstration. It is not marketed to the public, it holds no accounts and it executes no trades, so it is not plainly "carrying on a business". I have not found an SFC text that defines the threshold, and I have not read the s.114 offence provisions or penalties (not verified). The conclusion is for the course context only. Any public deployment should be reviewed by counsel first.

### 1.3 Licensing consequences for a real launch

- **Form and people.** A licensed corporation appoints at least two responsible officers for each regulated activity it applies for. At least one must be available at all times. At least one must be an executive director [8 paras 3.2.3 to 3.2.5]. Senior management, including Managers-in-Charge of Core Functions, carries primary responsibility for conduct and controls [8 paras 3.2.9 to 3.2.12][3 GP9].
- **Experience.** Leading the research, development and maintenance of an algorithmic investment system can count as relevant industry experience for a responsible officer of a robo-advisory firm [8 para 4.4.9].
- **Capital.** Minimum paid-up and liquid capital depend on the activities and on client-asset holding (table above). If several types are sought, the highest requirement applies [8 paras 3.2.17, 3.2.18].
- **Notification.** Intermediaries must notify the SFC that they offer robo-advisory services and are advised to discuss the plan with the SFC before starting [8 para 9.14.1].
- **Sandbox.** Firms using innovative fintech may operate in the SFC Regulatory Sandbox, with licence conditions and closer supervision [8 para 1.4.2].
- **Incidental exemption.** A Type 1 licensee need not hold Type 4 or Type 9 licences if those activities are wholly incidental to its dealing business. The exemption may fail where the service is distinct, for example where discretionary clients pay a fee on assets under management [8 para 1.3.4]. Analysis: a robo-adviser that charges an advisory fee would be the "distinct service" case and should plan on holding Type 4, and Type 9 if discretionary, in its own right.

### 1.4 Offering overseas ETFs: Part IV of the SFO

Harbour's universe is fourteen US-listed ETFs [config.py]. The Guidelines flag that offering unauthorised collective investment schemes, with overseas exchange-traded ETFs given as an example, to the Hong Kong public is restricted by Part IV of the SFO, even where the offer is made by an intermediary licensed for Type 1, 4 or 6 [1 para 3.9(b)]. The SFC FAQs give a workable path. Whether information about overseas ETFs breaches Part IV depends on whether it is an invitation to the public. A recommendation made to a client in a one-to-one advisory relationship, after KYC and taking the client's circumstances into account, is unlikely to be an invitation to the public. The same holds for a tailor-made model portfolio [2 Q3, Q13]. The Guidelines also require access controls so that the public cannot view or invest in product material in breach of Part IV [1 para 2.2 note (i)], and the FAQs encourage operators to take professional advice [2 Q3, Q13].

Design implication (analysis). Named ETFs should appear only after the questionnaire is complete and the client is in the advisory relationship. The prototype's `/api/universe` endpoint and Market view list the ETFs and prices to any visitor. That is acceptable for a classroom demonstration. A launch would gate ETF-specific content behind KYC and would take advice on Part IV.

## 2. SFC Guidelines on Online Distribution and Advisory Platforms

### 2.1 Status

The Guidelines were issued under section 399 of the SFO, took effect on 6 July 2019 and are listed by the SFC as the current version at 21 November 2026 [1 para 1.1][12]. They do not have the force of law. Breach can be admitted in evidence in SFO proceedings and may count against a person's fitness and properness [1 paras 1.6, 1.7]. They apply to licensed or registered persons providing order execution, distribution or advisory services through online platforms, including discretionary and robo-advice [1 para 1.2, fn 1]. Chapter 4 is addressed to client-facing robo-advice. It describes full automation, adviser-assisted and guided models [1 para 4.1].

### 2.2 The six core principles

Paragraph numbers below are from [1].

- **CP1 Proper design.** Advice rests on thorough analysis that considers alternatives. Conflicts are managed and commission is not the primary basis for recommendations. The risk-profiling method is properly designed. Systems are robust [para 2.2].
- **CP2 Information for clients.** Plain language. Disclose how clients are categorised, the scope and limits of the service, and a contact for enquiries and complaints [para 2.3].
- **CP3 Risk management.** Test the platform and each change before deployment. Report material interruptions to the SFC promptly. Keep a written, tested contingency plan. Address cybersecurity [para 2.4].
- **CP4 Governance and resources.** At least one responsible officer for the platform, formal governance with dealing, IT, risk and compliance input, and written policies [para 2.5].
- **CP5 Review and monitoring.** Review at least annually the design, client profiling, suitability assessment and the reasonableness of the algorithm's output, with sample checking by a suitably qualified person [para 2.6].
- **CP6 Record keeping.** Document design, testing, changes and software versions (including algorithms) for at least 2 years after the platform ceases to operate. Keep audit trails of profiling, suitability assessment, warnings, advice and rebalancing for at least 2 years. Suitability records must be kept at least 2 years for exchange-traded products and 7 years for non-exchange-traded ones [para 2.7].

### 2.3 Robo-advice requirements (Chapter 4)

| Requirement | Para | What it demands |
|---|---|---|
| Explain the service | 4.2 to 4.4 | Describe how the algorithm works, its limits, how rebalancing works and its risks. Explain the degree of human involvement. Describe the service accurately. Use pop-ups or tooltips [1]. A high-level description is enough: technical detail is not expected, but clients must be able to judge whether to use the service [2 Q14]. A goals-based tool should say so and not call itself comprehensive financial planning [2 Q9]. |
| Questionnaire design | 4.5 to 4.7 | Obtain enough information for suitable advice. Let clients add explanatory context where appropriate. Pay particular attention to the questions and the scoring [1]. |
| Inconsistent answers | 4.6 | Identify and seek to reconcile them, for example by a pop-up and a chance to change the input, and flag them internally for follow-up [1]. |
| Algorithm design | 4.8 | Manage and supervise design, development, deployment and operation. Use all relevant client information and objective, unbiased criteria. Document the rationale, intended outcome, objectives and scope, including every modification [1]. |
| Testing and supervision | 4.9 | Documented test plan. Protect the algorithms from unauthorised access. Test before deployment and after changes. Regular and random sample review by a suitably qualified person. Rectify errors at once and be able to suspend advice [1]. The firm judges who is suitably qualified, and the algorithm's designer may work with the investment manager and compliance officer [2 Q10]. |
| Resources and training | 4.10 to 4.12 | Staff who understand the algorithms, training for tool users, adequate infrastructure [1]. |
| Rebalancing | 4.13 to 4.15 | Tell clients at the outset that rebalancing occurs and may cost money. Disclose thresholds or frequency and risks such as rebalancing whatever the market conditions. Have a policy for major market events. Tell clients promptly of changes that materially affect portfolios. Warn clients who opt out that the portfolio may become unsuitable and obtain their agreement to the changed scope of service [1]. |

### 2.4 Chapter 5 and Chapter 6 in brief

Chapter 5 restates the suitability requirement for online platforms. It requires a holistic assessment that includes concentration risk, a way for the client to update profile information at any time, a mechanism to decide whether a client with insufficient information may proceed, and a mechanism to reconcile inconsistent answers. Where inconsistencies cannot be reconciled, it may be appropriate to filter the client out of the platform [1 paras 5.8, 5.9]. Chapter 6 adds product-complexity duties, covered in 3.4.

## 3. Suitability and KYC under the Code of Conduct

### 3.1 The duties

The Code of Conduct (33rd edition, January 2026, the current edition on the SFC list [12]) sets these duties:

- General Principle 4: seek from clients information about their financial situation, investment experience and investment objectives [3 GP4].
- Paragraph 5.1: take all reasonable steps to establish the client's true and full identity and their financial situation, investment experience and objectives. Where account opening is not face to face, the procedure must satisfactorily ensure the client's identity [3 para 5.1].
- Paragraph 5.2: when making a recommendation, ensure it is suitable for the client in all the circumstances, having regard to information the firm is or should be aware of through due diligence [3 para 5.2].
- Paragraph 3.4: advice must rest on thorough analysis and take available alternatives into account. Paragraph 3.10: act in the client's best interests [3].
- Paragraph 6.1: a written client agreement before services start, in Chinese or English at the client's choice, with risks drawn to the client's attention [3 para 6.1].
- Paragraph 12.3: complaints handled promptly, with the client told of the right to refer to the Financial Dispute Resolution Centre. Paragraph 12A: firms must comply with the FDRS. Paragraph 12.5: report material breaches to the SFC immediately [3].

### 3.2 How the questionnaire must be designed

- **What to collect.** The SFC's examples: annual income, liquid assets or net worth for financial situation, the types of products held and the period for experience, the purpose of investing for objectives. Firms should also collect investment knowledge, horizon and risk tolerance including risk of loss of capital [4 Q2][2 Q18]. The SFC does not limit the factors or data used to profile clients, and big-data inputs are allowed provided the firm is reasonably satisfied that clients and products are assessed properly [2 Q18].
- **Scoring design.** Questions, answer options and scoring must reflect the client's circumstances accurately and must not skew results towards high risk tolerance. A firm must not steer a client's answers to match the risk of a product it wants to recommend [4 Q3].
- **Not mechanical.** Mechanically matching a product's risk rating to a client's risk tolerance may be insufficient. The SFC describes suitability assessment as a dynamic process, not a mechanical risk-matching exercise. The firm should consider all relevant circumstances, including concentration risk and the effect on the whole portfolio [4 Q5, Q5B][1 para 5.7].
- **Concentration.** Online platforms should have tools to assess concentration using KYC data and holdings, and may set thresholds for the share of net worth or portfolio in high-risk products. They must be ready to justify any threshold. Where clients self-declare these proportions, the firm must check for inconsistencies [2 Q21, Q22].
- **Reliance on answers.** A firm that has made reasonable efforts may rely on client information unless it is aware or should be aware that it is inaccurate or out of date [4 Q2][2 Q19]. Client information should be documented and updated as appropriate [4 Q2].

### 3.3 Inconsistent, incomplete or vulnerable cases

- **Inconsistent answers.** Alert the client and seek clarification before the assessment. Give the client a chance to change earlier answers [2 Q19][4 Q2]. Reconcile or, failing that, consider filtering the client out [1 para 5.9 note (iv)].
- **Incomplete information.** Seek clarification. If the client still gives limited information, explain the limits of any recommendation and the assumptions made. Where a client refuses to disclose financial position, rely only on the client's assets under management with the firm and avoid assumptions. The less the firm knows about the client, the more conservative the assessment should be [2 Q19].
- **Elderly or unsophisticated clients.** Exercise extra care, especially for products with long maturities or heavy early-exit charges [4 Q5]. Sample reviews by senior management should be risk-based and cover these clients [4 Q10].
- **Unsuitable orders.** If the platform assesses a transaction as unsuitable, it should not execute it even if the client insists. Suitability must be assured before the recommendation or at the latest before execution, not after the trade [2 Q24, Q25].
- **Records and explanations.** Keep records of the rationale for recommendations and give a copy on request. Provide plain-language, balanced explanations of why a product suits the client and of its risks. Allow time to consider and use no high-pressure techniques [4 Q6A, Q7].

### 3.4 Complex products and Harbour's universe

A complex product is one whose terms, features and risks a retail investor is not reasonably likely to understand because of its structure. Factors include whether it is a derivative, whether there is a public secondary market, whether it can lose more than the amount invested and whether features alter its risk [1 para 6.1]. For complex products the firm must ensure each transaction is suitable, provide minimum information and give prominent warnings [3 para 5.5][1 paras 6.3 to 6.8]. No exemption applies to individual professional investors [1 para 6.11].

For overseas products the platform decides complexity itself, and many overseas ETFs may be complex. A product may generally be treated as non-complex if it is of the same type as an SFC non-complex example and trades on an exchange in a specified jurisdiction. The SFC says shares or physical ETFs traded on a US exchange may generally be treated as non-complex [2 Q27]. The United States is on the specified-jurisdiction list (last updated 30 April 2024) [7]. The SFC's examples of complex products include futures-based ETFs and synthetic ETFs authorised by the SFC and traded on the SEHK [6].

Analysis. From the project's own descriptions, thirteen of Harbour's ETFs hold securities or physical gold, the "physical ETF" category the FAQ discusses (I did not check each fund's structure). DBC is described in `config.py` as a broad commodity futures basket. By analogy with the SFC's list it is at risk of being classed as complex. I found no SFC statement on DBC specifically. A launch should either drop DBC or treat it as complex and apply the warnings, information and suitability duties above. The classification should be recorded per ETF with reasons.

### 3.5 Harbour's questionnaire against these rules (analysis)

Strengths. The min() rule means the lower of capacity and willingness binds, which errs on the cautious side. Hard caps override scores: a horizon under two years caps the profile at Conservative, no emergency fund caps it at Moderately Conservative, and no experience caps it at Balanced. Plain-English reasons explain each result. These match the SFC's non-mechanical, conservative approach [4 Q5B][2 Q19].

Gaps against the text above:

1. The questionnaire uses categorical proxies and does not collect amounts of income, liquid assets or net worth, which the SFC gives as examples [4 Q2]. It has no separate test of investment knowledge.
2. It has no free-text field for context [1 para 4.5 note].
3. Contradiction checks work at dimension level only, not between individual answers [1 para 4.6].
4. There is no "knock-out" route for clients who cannot bear any loss. Singapore's MAS expects one [28 para 31(c)] and Hong Kong's Guidelines allow filtering out [1 para 5.9 note (iv)].
5. There is no concentration test against a client's wider holdings beyond the share_of_assets question [2 Q21].
6. There is no periodic review or update of a client's profile [1 paras 5.7, 5.9 note (ii)], because the prototype has no client accounts.

## 4. AML/CFT: the AMLO (Cap. 615) and the SFC Guideline

### 4.1 Legal basis and who is covered

The SFC Guideline on Anti-Money Laundering and Counter-Financing of Terrorism for Licensed Corporations and SFC-licensed Virtual Asset Service Providers (7th edition, June 2023, the current version on the SFC list [12]) is published under sections 7 and 53ZTK of the AMLO and section 399 of the SFO. Compliance is enforced through the AMLO and the SFO, and failure can bring disciplinary or other action [11 paras 1.1, 1.4]. It binds licensed corporations, so it would apply to a licensed Harbour and not to the prototype.

### 4.2 What it would require

| Topic | Requirement | Source |
|---|---|---|
| Risk-based approach and systems | Follow a risk-based approach to ML/TF risk. Maintain AML/CFT systems that include a compliance officer and a money laundering reporting officer. | [11 chs 2 and 3, App A] |
| When CDD applies | Before establishing a business relationship. Before an occasional transaction of HK$120,000 or more, or a wire transfer of HK$8,000 or more. When ML/TF is suspected. When doubts arise about earlier identification data. | [11 para 4.1.9] |
| CDD content | Identify and verify the customer using reliable independent sources. Identify beneficial owners. Obtain the purpose and intended nature of the relationship unless obvious. | [11 paras 4.1 to 4.6] |
| Customer not physically present | Apply equally effective identification and monitoring. Take at least one additional measure: further verification with other documents, supplementary verification, or ensuring the first payment comes from an account in the customer's name at an authorised institution or equivalent. No additional measure is needed if identity was verified through a recognised digital identification system. | [11 paras 4.10.1 to 4.10.3] |
| Account-opening routes | The SFC accepts certified documents, recognised e-certificates, a mail approach with a HK$10,000 cheque, online onboarding through a designated Hong Kong bank account with an initial deposit of at least HK$10,000, remote onboarding of overseas individuals from eligible jurisdictions, and authentication through iAM Smart. | [10] |
| Ongoing monitoring | Keep CDD records up to date. Scrutinise transactions for consistency with knowledge of the customer. Identify complex, unusually large or unusual transactions without apparent purpose and record findings in writing. High-risk customers are reviewed at least annually. | [11 paras 5.1 to 5.3] |
| Terrorist and sanctions screening | Screen customers and beneficial owners against the database of terrorist suspects and designated persons at onboarding, and against new designations as soon as practicable. Screening is done whatever the customer's risk rating. | [11 paras 6.16, 6.17 and fn 89] |
| Suspicious transaction reports | Where there is knowledge or suspicion of proceeds of crime or terrorist property, file with the JFIU as soon as reasonably practicable. The duty applies even if no transaction took place. Telling the customer is the offence of tipping-off. Failure to report carries up to three months' imprisonment and a HK$50,000 fine. | [11 paras 7.1 to 7.6] |
| Record keeping | Keep CDD and transaction records throughout the relationship and for at least five years after it ends. For occasional transactions above the thresholds, at least five years after the transaction. | [11 ch 8] |

### 4.3 Implications for Harbour

1. The prototype has no accounts, money flows or identity data, so these duties are not engaged. The Disclosures page says so.
2. At launch, onboarding would reuse the SFC-accepted non-face-to-face routes in [10]. Identity verified through a recognised digital identification system removes the extra measures [11 para 4.10.3], and the SFC accepts iAM Smart authentication for account opening [10]. Whether iAM Smart counts as such a recognised system for the AML paragraph is not verified.
3. Ongoing monitoring would have to cover both money movement and changes in client profile. The same profile data that drives suitability would feed the monitoring risk rating, so the data design should support both.
4. Retention periods differ across regimes (2 years for exchange-traded suitability records, five years after the relationship for AML records). A single retention schedule is needed, which must also respect the privacy principle that data is not kept longer than necessary (section 5).

## 5. Personal data: the PDPO (Cap. 486)

### 5.1 Principles that apply

The Ordinance imposes six data protection principles, in Schedule 1, on data users. A contravention can lead to a complaint to the Privacy Commissioner and to compensation claims [13]. I read the principles in the Education Bureau's reproduction of Schedule 1. That copy does not show the data-processor provisions (DPP 2(3) and 4(2)), which a Government statement confirms exist [14]. I could not open the PCPD or e-Legislation text of Schedule 1, so the wording below is not verified against the current statute.

| Principle | Content | Application to Harbour |
|---|---|---|
| DPP1 Collection | Collect only for a lawful purpose directly related to a function of the user, where necessary, and no more than is adequate for that purpose. Use lawful and fair means. Tell the person whether supply is voluntary, the purpose, the classes of transferees, and access and correction rights [13]. | Each questionnaire item needs a stated purpose. A Personal Information Collection Statement is needed at the start. Do not collect more than suitability and AML require. |
| DPP2 Accuracy and retention | Take practicable steps to ensure accuracy and do not keep data longer than necessary. Use contractual or other means so that processors do not keep data longer than needed [13][14]. | A retention schedule that reconciles SFC and AML minimums with deletion afterwards. |
| DPP3 Use | Do not use data for a new purpose without prescribed consent. Overseas transfers are caught through this principle [13][14]. | Do not use client data for marketing or for training models without consent. Section 35C of the Ordinance requires notice and consent before using personal data for direct marketing [15]. |
| DPP4 Security | Protect against unauthorised or accidental access, processing, erasure or use. Contractual safeguards for processors [13][14]. | Encryption, access control and vendor contracts for hosting and data providers. Fits CP3 on cybersecurity [1 para 2.4]. |
| DPP5 Openness | People can ascertain the data user's policies, the kind of data held and the main purposes [13]. | A published privacy policy. |
| DPP6 Access and correction | People may request access and correction [13]. | A process to retrieve and correct a client's profile and advice records. |

If a processor handles data outside Hong Kong, the acts of a person authorised by the data user are treated as the data user's own (section 65(2)) [14]. Section 33, which would regulate transfers outside Hong Kong, was not in operation according to a Government statement of April 2015 [14]. I could not find its current status (not verified), so a launch using overseas cloud services should rely on DPP3, DPP4 and section 65(2) and check the position with counsel.

### 5.2 Questionnaire answers and the audit log

Personal data means data relating to a living individual from which identity can practicably be ascertained [13]. The audit record in `advisor.py` holds an advice reference, timestamp, level, target volatility, amount, view confidence, weights, model version and data date. It holds no name or contact detail, and the questionnaire answers stay in the browser's local storage (as the Disclosures page states). In the prototype it is therefore unlikely to identify anyone. At launch, once records are tied to client accounts, income stability, age band, emergency-fund level and share of assets become financial personal data, and the audit log becomes part of the client record. That raises the need for a stated purpose, a retention rule, access controls and access-request handling.

### 5.3 PCPD guidance on AI

The Privacy Commissioner describes the Ordinance as principle-based and applicable to any technical means of handling personal data, including AI. The PCPD's own guidance has two parts [16]:

- Guidance on the Ethical Development and Use of Artificial Intelligence (August 2021): three data stewardship values (respectful, beneficial, fair) and seven ethical principles (accountability, human oversight, transparency and interpretability, data privacy, fairness, beneficial AI, and reliability, robustness and security).
- Artificial Intelligence: Model Personal Data Protection Framework (June 2024): recommendations on AI strategy and governance (including a governance committee and training), risk assessment and human oversight, testing, validation, security and monitoring of AI systems, and communication with stakeholders.

The PCPD's compliance checks on 28 organisations (August 2023 to February 2024), including finance and insurance firms, found no contravention. A 2025 round covering 60 organisations also tested use of the Model Framework [16].

Analysis. Harbour's machine learning is trained on market prices, not personal data, and the risk profile comes from transparent rule-based scoring. The PCPD's AI materials would apply mainly if client data later fed a model. They are recommendations, not statutory duties, but they are a sensible template for the governance in section 6.

## 6. AI governance in Hong Kong finance

### 6.1 What applies to a non-generative model

| Instrument | Addressee | Applies to Harbour? |
|---|---|---|
| Guidelines on Online Distribution and Advisory Platforms, ch. 4 [1] | Licensed and registered persons giving robo-advice | Yes, if licensed. Robo-advice is defined by use of algorithms and other technology tools, with no limit to generative AI [1 para 4.1]. |
| FSTB Policy Statement on Responsible Application of AI in the Financial Market, 28 October 2024 [17] | Financial institutions generally. It is policy, not a rule. | Yes as a benchmark. It asks for an AI governance strategy, a risk-based approach and human oversight. It asks for ongoing monitoring for model drift (degraded model performance over time), for investors to be told how far AI is deployed, and for contingency plans [17 para 12]. It states that the SFC's existing rules already cover the risks posed by AI [17 fn 12]. |
| SFC circular on use of generative AI language models, November 2024 [18][19] | Licensed corporations using generative language models | No. Harbour has no language model. It would apply if an explanatory chatbot were added. |
| HKMA Responsible Adoption of AI circular and Supervisory Guidance, 15 October 2026 [21][22]. Earlier: Consumer Protection in respect of Use of Generative AI, 19 August 2024 [23] | Authorized institutions (banks) | No, unless a bank offered Harbour. Useful benchmark. |
| Joint HKMA, SFC, IA and MPFA circular, 5 March 2026 [20] | Invited regulatees including licensed corporations to apply for the GenAI Sandbox++ | No. It was an invitation focused on generative AI, and applications closed on 30 June 2026. |
| PCPD AI Guidance (2021) and Model Framework (2024) [16] | Any organisation handling personal data with AI | Marginal today (section 5.3). |

### 6.2 What the sources say

**SFC.** The November 2024 circular sets the SFC's expectations for generative AI language models under four core principles: senior management responsibilities, AI model risk management, cybersecurity and data risk management, and third-party provider risk management [18][19]. I confirmed its existence, month and structure in two SFC reports. The circular itself could not be read because the circulars portal was offline, so nothing beyond that summary is verified.

**HKMA.** The 2026 Supervisory Guidance rests on three pillars: Accountability, Resilience and Trust. It supersedes the 2019 High-level Principles on AI [22]. It expects a named owner and an inventory for each AI use case, risk assessment proportionate to materiality, independent validation of higher-risk cases, ongoing monitoring including model and data drift, a kill switch for higher-risk cases, auditable records of model versions and configurations, explainability, fairness, and telling consumers when AI is used [22 paras 1 to 9, fns 6, 7]. It applies to banks. For a securities robo-adviser it shows where supervisory thinking is heading, nothing more.

**Analysis for Harbour.**

- The client-facing decision, the risk profile, is deterministic and explainable. Machine learning affects only volatility and return estimates, and the return views are limited by the Black-Litterman confidence parameter (default 0.25, where 0 ignores the views) [config.py][SPEC.md]. That is a defensible choice given weak return forecasts, which the Disclosures page admits.
- In a launch, view confidence should be set and documented by the firm. The prototype lets the user set it, which cuts across the duty to supervise and test the algorithm and to advise on objective criteria [1 paras 4.8(b), 4.9].
- Fixed seeds, a logged model version and a logged data date let any past advice be reproduced. That is what the SFC audit-trail rule [1 para 2.7] and the HKMA records expectation [22 fn 7] aim at.
- Harbour has no live monitoring for model drift. A live service needs thresholds that trigger review and a documented ability to suspend advice [1 para 4.9(h)].

## 7. Market data licensing

**What Yahoo's terms say.** The Terms of Service (last updated 1 November 2026) prohibit accessing or collecting data from Yahoo's services by automated means, including robots, scrapers and data-extraction tools, without Yahoo's express prior permission. They also bar using any data to build a database, archive, data feed or other aggregated source that competes with or substitutes for the services. Unless the terms say otherwise, the services may not be accessed or reused for any commercial purpose [24]. The separate Developer API Terms bar selling, sharing or sublicensing the APIs, or deriving income from them, without Yahoo's written permission, and bar use that exceeds reasonable request volume [25]. The yfinance README says the library is not affiliated with or endorsed by Yahoo, is meant for research and educational use, and that the Yahoo finance API is meant for personal use only [26].

**Implications (analysis, except where a source is cited).**

1. Using yfinance for coursework is the use its authors describe. Automated collection without Yahoo's permission is still not clearly allowed on the words of [24], so keep to a one-off snapshot and avoid scheduled scraping.
2. The repository commits Yahoo-derived price files. Republishing them publicly may count as redistribution. Keep the repository private, or publish derived results and a script users run themselves.
3. A commercial launch cannot rest on Yahoo. It needs a licensed vendor whose contract permits commercial use, display to clients, storage and derived data, with service levels and corrections. The SFC expects due skill, care and diligence in selecting and monitoring third-party providers whose data feeds the platform's advice [2 Q5].
4. yfinance relies on unofficial interfaces that can change without notice. The contingency plan [1 para 2.4] should cover a provider outage, and prices should be reconciled against a second source.

## 8. Cross-border comparison: United States and Singapore

| Dimension | Hong Kong (SFC) | United States (SEC staff) | Singapore (MAS) |
|---|---|---|---|
| Instrument | Guidelines under s.399 SFO, 2019, not law but admissible [1] | IM Guidance Update 2017-02, staff guidance that offers suggestions under the Advisers Act [27] | Guidelines CMG-G02, issued 8 October 2018 under the SFA and FAA [28] |
| Licensing | Activity-based, Types 1, 4 and 9. I found no robo-specific exemption. The Type 1 incidental exemption is the closest [8 para 1.3.4] | Robo-advisers are typically registered investment advisers with a fiduciary duty [27] | Technology-agnostic licensing, no separate regime. Dealing and fund-management exemptions for financial advisers who pass on orders or rebalance portfolios made only of collective investment schemes. No client assets or money handling [28 paras 10 to 20] |
| Algorithm governance | Supervise, document and test. Suitably qualified reviewer. Suspend on error [1 paras 4.8, 4.9] | Written policies on code testing and monitoring, modification control, annual review and a chief compliance officer [27] | Board and senior management accountable. Back-test risk profiling with hypothetical inputs. Controls to suspend advice. Post-transaction sample testing reviewed by an independent qualified human adviser [28 paras 28 to 32] |
| Questionnaire | Enough information, context field, reconcile inconsistencies, filtering out is possible [1 paras 4.5, 5.9] | Consider whether the questionnaire elicits enough, gives clarification, flags inconsistent answers [27] | Resolve contradictions. Knock-out questions screen out clients who cannot afford to lose principal [28 para 31] |
| Disclosure | Algorithm, limits, rebalancing, human involvement [1 para 4.2] | Algorithm assumptions and limits, scope, conflicts, third-party ownership of the algorithm, presentation design [27] | Written disclosure of algorithm assumptions, limits and risks, circumstances for override or halt, and material changes [28 para 39] |
| Remote AML | Additional measures for non-face-to-face customers [11] | Not addressed in the guidance | Additional checks against impersonation [28 paras 36, 37] |
| Distinctive | Overseas-product offer restrictions (Part IV) and complex-product regime [1][2] | Investment Company Act Rule 3a-4 flagged for review [27] | Fully automated advisers may skip some financial-circumstance questions if strict conditions, including knock-out questions and a risk statement, are met, and only for collective investment schemes in substance excluded investment products [28 paras 46 to 48] |

Analysis. All three regimes expect the same core: tell clients plainly how the algorithm works, capture enough information, flag inconsistencies, test and supervise the code, and keep records. Hong Kong adds the offer restrictions on overseas ETFs and detailed suitability record rules. Singapore is the most specific on testing outcomes and offers licensing relief for rebalancing. The US text is the least prescriptive, which is consistent with its status as staff guidance. I have not checked for US staff guidance or SEC rules after the 2017 update, nor for later MAS amendments (the MAS page shows an update on 1 May 2019) (not verified). A Hong Kong launch should meet the strictest of the three: add the MAS-style knock-out screen and independent review, and the SEC-style disclosure of conflicts and algorithm ownership.

## 9. Compliance strategy

### 9.1 Mapping: requirement, prototype, real launch

| Requirement | Source | What the prototype already does | What a real launch adds |
|---|---|---|---|
| Licensing (Types 4, 9, 1) | [8][1] | Not licensed. Says so on the Disclosures page. Does not trade, hold money or market the service. | Licensed corporation, at least two responsible officers per activity, an executive director, Managers-in-Charge, capital, SFC notification of robo-advice, consider the Regulatory Sandbox. |
| Offer restrictions for overseas ETFs | [1 para 3.9][2 Q3, Q13] | Portfolio is generated for one user from their answers. | Gate named ETFs behind KYC. Legal opinion on Part IV. Keep the ETF list under product governance. |
| KYC information | [3 GP4, 5.1][4 Q2] | Nine-question capacity and willingness questionnaire with documented scoring. | Add amounts of income and liquid assets, investment knowledge, a context field and update-at-any-time function. Written client agreement. |
| Questionnaire design and scoring | [1 paras 4.7, 5.7][4 Q3, Q5B] | min() binding rule. Hard caps for horizon, emergency fund, no experience. Reasons in plain English. | Independent testing of scoring with hypothetical inputs. Skew testing. Periodic review of the methodology. |
| Inconsistent answers | [1 paras 4.6, 5.9][2 Q19] | Warning when capacity and willingness differ by two or more levels. | Prompt to reconcile before the assessment, internal flag for follow-up, rule for filtering clients out. |
| Vulnerable clients | [4 Q5, Q10] | Warning for age 65 or over with a horizon under five years or no experience. | Human review path and risk-based sampling of these cases. |
| Portfolio suitability | [3 para 5.2][2 Q21] | Volatility target per profile. Optimiser caps each ETF at 35 percent. | Concentration check against the client's wider holdings. Suitability before any order. No execution of orders judged unsuitable. |
| Rationale | [4 Q6A, Q7] | Plain-English reasons and holding-level detail. | Store the rationale and give it to the client on request. |
| Algorithm disclosure | [1 paras 4.2 to 4.4][2 Q14] | Disclosures page: build steps, assumptions, limits, model weaknesses, data source. | Add degree of human involvement, rebalancing policy, fees and conflicts. Use tooltips. Review wording with compliance. |
| Marketing and performance material | [1 para 3.10 and fn 17] | Backtest and projection carry simulation and past-performance warnings. | Marketing review so that nothing is misleading. Whether the SFC has specific rules on presenting hypothetical performance: not verified. |
| Conflicts of interest | [1 para 4.8(b)][3 GP6] | No commission, rebate or affiliated product. Universe chosen by liquidity and history. | Fee disclosure. Written policy that the algorithm never favours higher-paying products. |
| Complex products | [3 para 5.5][1 ch. 6][2 Q27] | Plain unleveraged ETFs only. | Per-ETF classification record. Drop DBC or treat it as complex with warnings. |
| Rebalancing | [1 paras 4.13 to 4.15][2 Q11, Q12] | No trading. Monthly rebalancing in the backtest is disclosed. | Rebalancing policy: frequency or thresholds, costs, major-event handling, opt-out warnings, client agreement. |
| Algorithm governance and testing | [1 paras 4.8 to 4.12, 2.5, 2.6] | Fixed seeds, walk-forward evaluation with a no-look-ahead rule, unit tests, model version. View-confidence cap limits the machine-learning influence. | Governance committee, documented test plan, independent validation, change control, kill switch, annual review, trained staff. Firm-controlled view confidence. |
| Records and audit trail | [1 para 2.7][2 Q26][4 Q7] | Append-only advice log with advice ID, time, level, volatility target, amount, view confidence, weights, model version and data date. | Add answers, scores, caps and warnings shown, disclosures shown, rationale text, client ID and code version. Tamper-evident storage. Retention of at least 2 years, longer where AML applies. |
| Third-party data | [2 Q5] | One source (Yahoo through yfinance), disclosed as unchecked. | Licensed vendor, due diligence, second-source reconciliation, incident process. |
| Platform resilience and cybersecurity | [1 para 2.4] | None. | Contingency plan, backups, reporting of material interruptions to the SFC, cybersecurity controls. |
| AML/CFT | [11] | Not engaged: no accounts or money. | Risk assessment, CO and MLRO, CDD including non-face-to-face routes, sanctions screening, monitoring, suspicious transaction reporting, training, five-year records. |
| Personal data | [13][14][15] | No names or contact details. Answers stay in browser storage. | Collection statement, purpose limits, retention schedule, processor contracts, access and correction process, direct-marketing consent, breach plan. |
| AI governance | [17][22][16] | Rule-based profile. Machine learning on market data only. Documented limits. | Inventory and owner for each use case, risk classification, drift monitoring, human oversight, disclosure of AI use. |
| Complaints and disputes | [3 paras 12.3, 12A] | None. | Complaint procedure, contact on the platform, FDRS participation. |
| Market data licence | [24][25] | Yahoo through yfinance for coursework. | Commercial data licence. |

### 9.2 Sequence

1. **Now (prototype).** Keep the Disclosures wording accurate. Fix the cheap gaps: record questionnaire answers, scores, caps and warnings in the audit record, state the degree of human involvement, and add a free-text context field.
2. **Before any pilot with real people.** Take legal advice on the perimeter. Settle the DBC classification. Replace Yahoo with a licensed source. Draft the privacy statement and retention schedule.
3. **Before launch.** Obtain the licences, appoint responsible officers, set up AML and complaints functions, approve the algorithm governance framework including independent validation, and notify the SFC.
4. **In operation.** Annual review with sample testing, drift monitoring, rebalancing and incident procedures, and a regulatory watch process (the SFC's complex-product page was last updated on 30 October 2026 [6]).

## 10. Residual risks and open questions

1. **Perimeter.** The "not investment advice" statement on the Disclosures page describes the prototype. Whether a recommendation exists is a question of fact [1 para 5.3], and the Handbook describes what makes a tool advisory [8 para 1.4.10]. Analysis: a live tool would not escape classification by a disclaimer, so a launch should drop that wording. Penalties for unlicensed activity were not read (not verified).
2. **Part IV.** Whether a public display of named ETFs amounts to an invitation to the public depends on the facts. The SFC leaves the question open and encourages operators to take professional advice [2 Q3, Q13].
3. **DBC.** I found no SFC statement on the complex-product status of a US-listed futures-based commodity ETF.
4. **Audit completeness.** The advice log is append-only by convention. It is not tamper-evident and it omits profiling inputs.
5. **Client-adjustable ML weight.** A client-set view confidence conflicts with firm-level supervision of the algorithm.
6. **Questionnaire.** The gaps in 3.5 would need to be closed and the questionnaire independently validated before use with real clients.
7. **Data licence.** The committed price files and the use of yfinance are not clearly within Yahoo's terms for anything beyond personal, educational use [24][26].
8. **Currency.** Harbour assumes the HKD-USD peg and models no currency risk, as the Disclosures page states. Whether that disclosure is enough for suitability is a question for a compliance function.
9. **Sources I could not read.** The SFC AI circular (24EC55) and later SFC circulars were unavailable on the day. The PCPD website and e-Legislation did not load, so the PDPO text came from the Education Bureau and Government statements, and the PCPD AI guidance came from a LegCo paper summary of the PCPD's work. The current status of section 33 is unknown.
10. **Currency of foreign regimes.** I did not check for US or Singapore updates after the documents cited.
11. **Moving target.** The SFC's non-complex and complex products page and four online-platform FAQs (Q28, Q33, Q34, Q36) were updated on 30 October 2026. From 1 November 2026, subject to transition arrangements, Key Facts Statements of SFC-authorised funds state whether the fund is complex [2][6]. The rules keep moving.

Questions for counsel: (a) the scope of "carrying on a business" for a free educational tool; (b) the Part IV position for a public ETF universe; (c) the right licence set if Harbour adds auto-rebalancing but no custody; (d) whether the Type 1 incidental exemption could apply to a fee-charging robo-adviser; (e) the current status of PDPO section 33 and PCPD cross-border guidance.

## References

All accessed 21 November 2026.

1. Guidelines on Online Distribution and Advisory Platforms. Securities and Futures Commission (SFC). July 2019, effective 6 July 2019. https://www.sfc.hk/-/media/EN/assets/components/codes/files-current/web/guidelines/guidelines-on-online-distribution-and-advisory-platforms/guidelines-on-online-distribution-and-advisory-platforms.pdf
2. Frequently Asked Questions on the Guidelines on Online Distribution and Advisory Platforms and Paragraph 5.5 of the Code of Conduct. SFC. Posted 28 March 2018, items updated to 30 October 2026. https://www.sfc.hk/en/faqs/intermediaries/supervision/Guidelines-on-Online-Distribution-and-Advisory-Platforms/Guidelines-on-Online-Distribution-and-Advisory-Platforms
3. Code of Conduct for Persons Licensed by or Registered with the Securities and Futures Commission. SFC. 33rd edition, January 2026. https://www.sfc.hk/-/media/EN/assets/components/codes/files-current/web/codes/code-of-conduct-for-persons-licensed-by-or-registered-with-the-securities-and-futures-commission/Code_of_conduct-Dec-2025_Eng-Final-with-Bookmark_Jan-2026.pdf
4. Frequently Asked Questions on Compliance with Suitability Obligations by Licensed or Registered Persons. SFC. Posted 6 December 2012, footnote 7 updated 23 July 2026. https://www.sfc.hk/en/faqs/intermediaries/supervision/Compliance-with-Suitability-Obligations/Compliance-with-Suitability-Obligations
5. Frequently Asked Questions on Triggering of Suitability Obligations. SFC. Last update 27 December 2018. https://www.sfc.hk/en/faqs/intermediaries/supervision/Triggering-of-Suitability-Obligations/Triggering-of-Suitability-Obligations
6. Non-complex and complex products. SFC. Last update 30 October 2026. https://www.sfc.hk/en/Rules-and-standards/Suitability-requirement/Non-complex-and-complex-products
7. List of specified jurisdictions. SFC. Last update 30 April 2024. https://www.sfc.hk/en/Rules-and-standards/Suitability-requirement/Non-complex-and-complex-products/List-of-specified-jurisdictions
8. Licensing Handbook. SFC. July 2025 (15 July 2025). https://www.sfc.hk/-/media/EN/assets/components/codes/files-current/web/licensing-handbook/LIC-Handbook-2025-Eng.pdf
9. "Actively markets" under section 115 of the SFO (FAQ). SFC. Last update 17 March 2003. https://www.sfc.hk/en/faqs/intermediaries/licensing/Actively-markets-under-section-115-of-the-SFO
10. Acceptable account opening approaches. SFC. Last update 30 May 2025. https://www.sfc.hk/en/Rules-and-standards/Account-opening/Acceptable-account-opening-approaches
11. Guideline on Anti-Money Laundering and Counter-Financing of Terrorism (For Licensed Corporations and SFC-licensed Virtual Asset Service Providers). SFC. 7th edition, June 2023 (1 June 2023). https://www.sfc.hk/-/media/EN/assets/components/codes/files-current/web/guidelines/guideline-on-anti-money-laundering-and-counter-financing-of-terrorism-for-licensed-corporations/AML-Guideline-for-LCs-and-SFC-licensed-VASPs_Eng_1-Jun-2023.pdf
12. Codes and Guidelines listing pages (used to confirm current versions). SFC. https://www.sfc.hk/en/Rules-and-standards/Codes-and-guidelines/Guidelines and https://www.sfc.hk/en/Rules-and-standards/Codes-and-guidelines/Codes
13. Personal Data (Privacy) Ordinance, Cap. 486: note including the Data Protection Principles (Schedule 1). Education Bureau, HKSAR Government. Undated. https://www.edb.gov.hk/attachment/en/sch-admin/admin/about-sch/personal-data-ordinace-cap486-note/privacy.pdf
14. LCQ19: Implementation of section 33 of the Personal Data (Privacy) Ordinance. HKSAR Government press release. 29 April 2015. https://www.info.gov.hk/gia/general/201504/29/P201504280758.htm
15. LCQ10: Protecting personal data when developing and using artificial intelligence. HKSAR Government press release. 10 May 2023. https://www.info.gov.hk/gia/general/202305/10/P2023051000271.htm
16. Briefing by the Privacy Commissioner for Personal Data on Protection of Personal Data Privacy in the Age of Artificial Intelligence. Legislative Council Panel on Constitutional Affairs, LC Paper No. CB(2)893/2025(05), meeting of 19 May 2025. https://www.legco.gov.hk/yr2025/english/panels/ca/papers/ca20250519cb2-893-5-e.pdf
17. Policy Statement on Responsible Application of Artificial Intelligence in the Financial Market. Financial Services and the Treasury Bureau. 28 October 2024. https://gia.info.gov.hk/general/202410/28/P2024102800154_475819_1_1730087238713.pdf
18. SFC Annual Report 2024-25, "Leading financial market transformation through technology and ESG", p. 73. SFC. https://www.sfc.hk/-/media/EN/files/COM/Annual-Report/2024-25/11_Leading-financial-market-transformation-through-technology-and-ESG_EN.pdf
19. SFC Quarterly Report October to December 2024, "Leading market transformation via technology and ESG". SFC. https://www.sfc.hk/-/media/EN/files/COM/QR-Reports/202410-12/4_Leading-market-transformation-via-technology-and-ESG.pdf
20. Joint Circular on the Expansion of Generative Artificial Intelligence Sandbox (SFC circular ref. 26EC11). HKMA, SFC, Insurance Authority and MPFA. 5 March 2026. https://apps.sfc.hk/edistributionWeb/gateway/EN/circular/intermediaries/supervision/doc?refNo=26EC11 (the SFC portal was offline on 21 November 2026; the text was read from a saved copy of the circular)
21. Responsible Adoption of Artificial Intelligence (circular, ref. B1/15C). HKMA. 15 October 2026. https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20261015-4-EN/20261015-4-EN.pdf
22. Annex A, Supervisory Guidance for Responsible Adoption of Artificial Intelligence. HKMA. 15 October 2026. https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20261015-2-EN/20261015-2-EN.pdf
23. Consumer Protection in respect of Use of Generative Artificial Intelligence (circular). HKMA. 19 August 2024. https://brdr.hkma.gov.hk/eng/doc-ldg/docId/getPdf/20241107-1-EN/20241107-1-EN.pdf
24. Yahoo Terms of Service. Yahoo. Last updated 1 November 2026. https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html
25. Yahoo Developer API Terms of Use. Yahoo. https://legal.yahoo.com/us/en/yahoo/terms/product-atos/apiforydn/index.html
26. yfinance README ("Legal Stuff"). Open-source project. https://github.com/ranaroussi/yfinance
27. IM Guidance Update No. 2017-02, Robo-Advisers. US Securities and Exchange Commission, Division of Investment Management. February 2017. https://www.sec.gov/investment/im-guidance-2017-02.pdf
28. Guidelines on Provision of Digital Advisory Services [CMG-G02]. Monetary Authority of Singapore. Issued 8 October 2018. https://www.mas.gov.sg/-/media/mas/regulations-and-financial-stability/regulations-guidance-and-licensing/securities-futures-and-fund-management/guidelines-on-provision-of-digital-advisory-services--cmgg02.pdf
