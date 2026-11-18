# How Do Biotech Stocks Price FDA Decisions?

**An event study of 303 FDA approvals and Complete Response Letters, 2012–2026**

*Draft. Every number below comes from `output/results.md`, which `python run.py` regenerates.*

## Summary

When the FDA rejects a drug application from a small or mid-cap company, the stock loses 24.0% over the next four trading days relative to what the biotech sector did (t = −8.4, n = 105). When it approves one, the stock gains 7.0% (t = 4.5, n = 198). The rejection is more than three times the size of the approval, and the gap is statistically clear (p < 0.001).

Five further results:

1. **The rejection effect is concentrated in companies with no approved drug.** They lose 30.2% on a rejection. Companies that already had an approved novel drug lose 6.1%.
2. **The reason for the rejection matters.** Reading the FDA's letters, a rejection that cites a clinical deficiency costs 32.5%. One that cites only manufacturing problems costs 16.9%. The worst case, a clinical rejection at a company with no approved drug, costs 39.9%.
3. **The size of the loss tracks what the company tells investors.** Rejections the company reported in an SEC filing cost 27.7%. Rejections it held filings for but did not report cost 5.7%.
4. **There is no sign of leakage.** Abnormal returns over the 10 days before a decision are indistinguishable from zero for both outcomes.
5. **The reaction arrives on day +1, not day 0.** The FDA's decision date is usually one trading day ahead of the company's SEC filing, so a study that uses only day 0 would miss most of the move. Re-anchoring each event on the filing itself gives the same answer: −27.8% against −27.7% for the same events.

The sample includes companies that were later acquired or delisted, using CRSP data. Leaving them out, as a free price source forces, understates both effects. The method passes two falsification checks: the same stocks show no abnormal return 60 trading days earlier, and large pharmaceutical companies show no reaction to the same kinds of decision.

## 1. Question

A Complete Response Letter (CRL) is the FDA's formal refusal to approve a drug application in its current form. For a company whose value rests on one drug, the decision is the largest scheduled news event it will ever face. That makes FDA decisions a clean setting for three questions:

- How large is the reaction, and is a rejection larger than an approval?
- Is the news priced before the decision (leakage) or only afterwards?
- Does the price keep drifting after the decision, which would be a tradeable inefficiency?

## 2. Data

All event dates come from FDA records, not from a hand-built list.

| Source | What it provides |
|---|---|
| openFDA Complete Response Letters | 445 letters: the date each was issued and its full text |
| openFDA Drugs@FDA | 2,007 original approvals of new molecular entities and biologics |
| Nasdaq Trader symbol directory, plus a reviewed alias file | sponsor name → ticker |
| Yahoo Finance | daily adjusted prices and volume for stocks still listed |
| CRSP daily stock file (via WRDS) | daily returns, including delisting returns, for 60 stocks that were later acquired or delisted |
| SEC EDGAR | each company's 8-K and 6-K filings with acceptance times; share counts, cash and cash flow from XBRL data |
| Hand-collected press releases | 14 events the FDA datasets miss, mostly gene and cell therapies |

**From FDA records to the final sample:**

| Step | Events | CRLs | Approvals |
|---|---|---|---|
| FDA decisions downloaded | 2,452 | 445 | 2,007 |
| Dated 2012 or later | 1,248 | 439 | 809 |
| Sponsor matched to a US-listed ticker | 642 | 175 | 467 |
| After de-duplication, plus hand-collected events | 640 | 175 | 464 |
| With 120+ days of price history before the event | 623 | 168 | 455 |
| **Small/mid-cap sponsors (main sample)** | **303** | **105** | **198** |

The main sample covers 172 companies. The other 320 priced events belong to 21 large pharmaceutical companies (Pfizer, Merck, Lilly and similar), which are analysed separately as a comparison group. The large-company list was fixed in advance. Restricting the main sample to companies under $10 billion at the event, where SEC data give a market cap, gives +7.3% and −23.4% (Section 5). Only 16 events could not be priced, almost all from before the company was listed.

**Checking the dates.** Eight of the hand-collected events also appear in the FDA data. Five dates match exactly. For three CRLs the company announced one or two days after the date on the FDA's letter. That is why the headline window runs from day 0 to day +3 instead of the usual day 0 to day +1. The choice was made from this date check, before any return was computed on the FDA sample.

**Checking the tickers.** Three kinds of error were found and fixed.

- *Pre-listing events.* Two letters addressed to Evofem before 2018 had been assigned to EVFM, which belonged to a different company until a reverse merger that year. Rules with start dates now cover this and similar cases.
- *Reused tickers.* RDUS was Radius Health, then a steel company. ANAC was Anacor, then a blank-check company. CRSP's permanent security number (PERMNO) is used to take the security that traded under the ticker on the event date. All 78 CRSP matches were checked by company name.
- *Acquired companies.* An FDA letter addressed to Alexion in 2024 concerns AstraZeneca, its owner since 2021. Twelve acquisitions are mapped to the buyer from the closing date, or dropped when the buyer is private or listed only abroad.

## 3. Method

The study follows the standard market-model event study (MacKinlay 1997).

- **Day 0** is the first trading day on or after the FDA decision date.
- **Normal return.** For each event, regress the stock's daily return on the biotech ETF XBI over trading days −250 to −30.
- **Abnormal return (AR)** is the actual return minus the model's prediction.
- **Cumulative abnormal return (CAR)** is the sum of ARs over a window. The headline window is CAR[0,+3]. CAR[−10,−1] measures run-up before the decision and CAR[+4,+20] measures drift after it.

Biotech returns have fat tails and a few micro-caps are far more volatile than the rest, so each mean is tested four ways: a cross-sectional t-test, the Boehmer–Musumeci–Poulsen (BMP) test, which scales each CAR by the stock's own volatility, the Wilcoxon signed-rank test, and a bootstrap confidence interval. A result is treated as reliable only when the tests agree.

A sum of daily returns overstates a crash. Applied Therapeutics fell from $10.21 to $1.69 in four days, which is −84%, but its CAR is −112%. Every headline number is therefore also computed as a buy-and-hold abnormal return (BHAR), which compounds returns and cannot fall below −100%.

## 4. Results

### 4.1 The reaction

![Mean cumulative abnormal return around FDA decisions](../output/fig_car_paths.png)

| Outcome | Window | n | Mean | Median | t | BMP z | 95% CI (bootstrap) |
|---|---|---|---|---|---|---|---|
| Approval | CAR[0,+3] | 198 | +7.0% | +2.0% | 4.46 | 4.93 | +4.1% to +10.2% |
| Approval | CAR[−10,−1] | 198 | +1.1% | −0.2% | 1.36 | 1.96 | −0.4% to +2.7% |
| Approval | CAR[+4,+20] | 196 | −4.2% | −4.2% | −3.52 | −2.55 | −6.6% to −2.0% |
| CRL | CAR[0,+3] | 105 | −24.0% | −17.7% | −8.38 | −7.92 | −29.6% to −18.7% |
| CRL | CAR[−10,−1] | 105 | +1.2% | −0.8% | 0.30 | −0.13 | −5.3% to +9.7% |
| CRL | CAR[+4,+20] | 105 | +0.2% | +0.3% | 0.10 | 0.30 | −3.8% to +4.3% |

The means are larger than the medians. A typical approval moves the stock about 2% and a typical rejection about 18%, with a long tail of much larger moves. 61% of rejections cost the stock more than 10%, and 24% of them were followed by a positive abnormal return.

![Distribution of CAR by outcome](../output/fig_car_distribution.png)

### 4.2 Rejections are larger than approvals

The mean rejection (−24.0%) is more than three times the mean approval (+7.0%). Flipping the sign of the rejection CARs and comparing the two groups gives a Welch t of 5.22 (p < 0.001) and a Mann–Whitney p < 0.001. The usual explanation is that most applications are expected to be approved, so an approval confirms what the price already assumed while a rejection is a real surprise. This study measures the surprise in each outcome, not the total value of the drug.

### 4.3 Who gets hurt by a rejection

![CAR by outcome and prior approval](../output/fig_car_by_prior_approval.png)

| Outcome | Company | n | Mean CAR[0,+3] | Median | t |
|---|---|---|---|---|---|
| CRL | No prior novel approval | 78 | −30.2% | −26.4% | −8.66 |
| CRL | Has a prior novel approval | 27 | −6.1% | −0.3% | −2.33 |
| Approval | No prior novel approval | 111 | +8.7% | +2.4% | 3.36 |
| Approval | Has a prior novel approval | 87 | +4.8% | +1.9% | 3.67 |

In a regression of the rejection CAR on prior approval and trading volume, with standard errors clustered by company, having a prior approval is worth +23 percentage points (t = 3.68, p < 0.001) and volume adds nothing (t = 0.34).

**Size, measured properly.** Market cap the day before the decision, from SEC share counts, is available for 69 of the 105 rejections. It is missing for companies no longer in the SEC's current ticker list and for those listed as American Depositary Shares. Sorted by it, the loss runs from −33.4% in the smallest third (median market cap $149 million) to −27.7% in the middle ($498 million) and −8.2% in the largest ($2.8 billion). Small companies clearly lose more. But in a regression that also includes prior approval, the FDA's reason and cash runway, neither market cap (t = 0.79) nor runway (t = 0.94) is significant, while prior approval still is (+21 points, p = 0.035, n = 49). Small companies lose more because they are the ones with nothing else to sell. Cash runway, cash divided by the last year's operating cash burn, does not predict the loss.

For approvals, nothing explains the size of the reaction reliably. Companies with no prior approval gain more (+8.7% against +4.8%), but the difference is not significant in the regression (t = −1.61).

### 4.4 Why the FDA said no

The FDA publishes the text of each letter. A letter lists its deficiencies under section headings, so each rejection can be coded by what the FDA asked for: more clinical evidence (a "Clinical" or "Clinical and Statistical" section), or only fixes to manufacturing ("Product Quality", "Facility Inspections"). Of the 101 FDA-sourced rejections, 45 cite a clinical deficiency, 54 cite manufacturing only, and 2 cite neither. Headings decide 88; 12 letters have that section redacted and are coded from phrases in the body, such as "substantial evidence of effectiveness".

| FDA's reason | Company | n | Mean CAR[0,+3] | Median | Share negative |
|---|---|---|---|---|---|
| Clinical | All | 45 | −32.5% | −25.7% | 82% |
| Clinical | No prior approval | 35 | −39.9% | −34.7% | 91% |
| Clinical | Has a prior approval | 10 | −6.4% | +0.0% | 50% |
| Manufacturing only | All | 54 | −16.9% | −13.1% | 72% |
| Manufacturing only | No prior approval | 38 | −21.2% | −19.2% | 76% |
| Manufacturing only | Has a prior approval | 16 | −6.4% | −3.2% | 62% |

A clinical rejection costs 16 percentage points more than a manufacturing one (Welch t = −2.68, p = 0.009; Mann–Whitney p = 0.016). The gap survives controlling for prior approval and trading volume: the clinical-deficiency coefficient is −15 points (t = −2.67, p = 0.009) and prior approval is +19 points (t = 2.90, p = 0.005), with standard errors clustered by company and R² = 0.20.

This fits what each kind of letter means. A manufacturing deficiency can often be fixed and resubmitted within months. A clinical deficiency usually means a new trial, which takes years and money a single-product company may not have. A manufacturing-only rejection is still costly for those companies, at −21.2%.

### 4.5 No leakage, no drift after a rejection, and a drift after approval

CAR[−10,−1] is indistinguishable from zero for both outcomes. The closest call is the approval run-up of +1.1%, where the BMP test gives p = 0.05 and the Wilcoxon test p = 0.85. After a rejection the price does not continue to fall: CAR[+4,+20] is +0.2% (t = 0.10). The market takes the loss within four days and stays there.

After an approval the stock gives back 4.2% over days +4 to +20. With the full CRSP sample this passes every test: t = −3.52 (p < 0.001), BMP z = −2.55 (p = 0.011), Wilcoxon p < 0.001, and the bootstrap interval excludes zero. Ten window-and-group combinations were tested, so a strict Bonferroni threshold is p < 0.005: the t-test and Wilcoxon clear it and BMP does not. Two further cautions. The drift is larger at companies later acquired or delisted (−7.0%, n = 50) than at companies still listed (−3.2%, n = 146). And shorting small biotech stocks after good news is costly and often constrained. The pattern is the study's best candidate for a tradeable inefficiency, and it should be tested on new data before it is called one.

### 4.6 Timing, checked against the company's own SEC filing

Measured from the FDA's date, half the rejections have their biggest move on day +1:

| Day | Approval mean AR | CRL mean AR | Share of CRLs whose biggest move was this day |
|---|---|---|---|
| 0 | +2.5% | −2.4% | 14% |
| +1 | +3.9% | −16.9% | 50% |
| +2 | +0.7% | −2.3% | 13% |
| +3 | −0.1% | −2.4% | 13% |

The SEC stamps every filing with the minute it was accepted. For each event, the company's 8-K and 6-K filings from one day before to ten days after the FDA's date were downloaded, and the first one that discusses the decision was kept. One exists for 57 rejections and 98 approvals.

| | Approvals | CRLs |
|---|---|---|
| Filing found | 98 | 57 |
| Accepted before the open / during market hours / after the close | 29% / 22% / 49% | 56% / 7% / 37% |
| Filing reached the market the same day as the FDA's date | 22% | 4% |
| One trading day later | 55% | 47% |
| Two trading days later | 10% | 35% |
| Three or more | 12% | 14% |

So the FDA's date is the announcement day for only 4% of rejections. Companies mostly receive the letter, then report it before the next open or the one after.

Re-anchoring each event on the first trading day its filing could move the price, with the window fixed in advance at one day either side:

| | n | Mean AR on the filing day | CAR[−1,+1] around the filing | t | Same events, CAR[0,+3] from the FDA date |
|---|---|---|---|---|---|
| Approval | 98 | +3.4% | +5.0% | 2.82 | +6.2% |
| CRL | 57 | −20.1% | −27.8% | −6.84 | −27.7% |

The two ways of dating a rejection agree to within 0.1 points, which supports the four-day window used for the headline numbers. Most of the loss, 20.1 points, falls on the filing day alone. The day before contributes most of the rest, because a press release often precedes the filing.

### 4.7 Rejections the company did not file about

| Rejections | n | Mean CAR[0,+3] | Median | Within ±5% |
|---|---|---|---|---|
| 8-K or 6-K about the letter found | 57 | −27.7% | −25.0% | 19% |
| Filings held, none mentions the letter | 23 | −5.7% | −4.3% | 43% |
| Company no longer in the SEC's ticker list (filings not searched) | 25 | −32.4% | −30.8% | 8% |

The difference between the first two groups is large (Welch t = −4.42, p < 0.001) and should be read carefully. It does not show that staying quiet protects the share price. Companies must file when news is material, so the rejections with no filing are mostly ones that did not matter much: a manufacturing letter for one product at Regeneron, United Therapeutics or Amneal. It does explain why a quarter of all rejections show no negative reaction. A missing filing is also not proof of silence: Biohaven lost 44% on a rejection for which no 8-K naming the letter appears in the window.

### 4.8 What survivorship bias did to the estimates

Before CRSP data were added, 98 events were dropped because Yahoo Finance no longer carries the stock. Adding them back:

| | Still-listed companies (Yahoo) | Later acquired or delisted (CRSP) |
|---|---|---|
| Approvals, mean CAR[0,+3] | +5.6% (n = 146) | +11.0% (n = 52) |
| CRLs, mean CAR[0,+3] | −22.0% (n = 81) | −31.0% (n = 24) |

Companies that later disappeared reacted more strongly in both directions. Neither difference is significant on its own (Welch p = 0.25 and 0.19), so this is not a finding about those companies. But it shows the direction of the bias: a study on free price data alone would have reported +5.6% and −22.0% instead of +7.0% and −24.0%.

## 5. Robustness

Headline CAR[0,+3] under alternative choices (small/mid-cap sample):

| Check | Approval | t | CRL | t |
|---|---|---|---|---|
| Baseline: market model vs XBI | +7.0% | 4.46 | −24.0% | −8.38 |
| Market model vs SPY | +7.3% | 4.52 | −23.7% | −8.21 |
| Market-adjusted (stock minus XBI) | +7.4% | 4.73 | −23.4% | −8.20 |
| Buy-and-hold abnormal return | +7.0% | 4.38 | −23.8% | −9.05 |
| Winsorised at 5% / 95% | +5.6% | 5.88 | −23.4% | −8.95 |
| Drop the 5 largest moves per outcome | +4.5% | 4.50 | −20.4% | −8.17 |
| One event per company | +7.9% | 3.37 | −23.1% | −6.83 |
| Events 2012–2019 | +8.7% | 2.28 | −20.3% | −4.07 |
| Events 2020–2026 | +6.2% | 4.11 | −25.1% | −7.38 |
| FDA-sourced events only | +6.4% | 4.03 | −23.6% | −8.25 |
| Market cap under $10B at the event | +7.3% | 3.35 | −23.4% | −6.38 |
| **Placebo: same stocks, 60 trading days earlier** | **+1.0%** | **1.08** | **+0.7%** | **0.56** |

**Second falsification check.** For the 21 large pharmaceutical companies the same pipeline gives +0.3% for 257 approvals (t = 1.55) and −0.3% for 63 rejections (t = −0.83). The method finds an effect where theory says there should be one and none where there should not.

## 6. Limitations

- **The CRL data are not the full universe.** The FDA has published 445 letters so far, and 78% of the CRLs in the main sample are from 2020 or later. Four known rejections had to be added by hand because they are not in the release.
- **Filings are not the first disclosure.** A press release usually goes out before the 8-K, sometimes a day earlier, and some companies announce without filing at all. The filing time is an upper bound on when the market learned the news, which is why the filing-anchored window includes the day before.
- **Disclosure is a choice.** The gap between filed and unfiled rejections reflects which rejections were material, not an effect of filing.
- **SEC data cover fewer events.** SEC filings were searched only for companies in the SEC's current ticker list, so acquired and delisted companies have no 8-K timing, market cap or cash runway. Market cap is also blank for American Depositary Shares. The regressions that use these variables run on 49 rejections and 93 approvals.
- **Sponsor matching.** 602 sponsor names were not matched to a ticker. Most are private or foreign-listed, but a subsidiary whose parent was missed would be lost. Every match is listed in `data/sponsor_ticker_map.csv`, and every CRSP match in `output/crsp_matches.csv`, for audit.
- **The reason coding is rule-based.** It reads section headings and was checked by eye. It records which sections a letter has, not how serious each deficiency is, and 12 letters with redacted sections are coded from body phrases. Hand-collected rejections have no letter text and are not coded.
- **Prior approval is measured narrowly.** It counts only novel-drug approvals under the same ticker in the Drugs@FDA data, so a company that sells an acquired or generic product is counted as having none.
- **Not a trading strategy.** The main effects are reactions to news that cannot be known in advance. The post-approval drift is the one candidate, and it is untested out of sample.

## 7. Reproducing this

```bash
pip install -r requirements.txt
python -m src.build_events --refresh   # FDA records -> data/events.csv
python -m src.sec_data                 # SEC data (set SEC_USER_AGENT first)
python -m src.announcements            # which 8-K disclosed each decision, and when
python -m src.fundamentals             # market cap and cash runway
python run.py                          # prices, statistics, tables, charts
python tests/test_event_study.py       # checks the maths on simulated data
python tests/test_data_steps.py        # checks the data steps on made-up inputs
```

CRSP data are licensed and not in the repository. `run.py` lists the tickers it needs in `data/crsp_ticker_list.txt`; a CRSP daily stock file for them, saved as `data/crsp_daily.csv`, is picked up automatically. Without it, and without the SEC steps, `run.py` still runs on the smaller still-listed sample and skips the sections that need them.

## References

- MacKinlay, A. C. (1997). Event Studies in Economics and Finance. *Journal of Economic Literature*, 35(1), 13–39.
- Boehmer, E., Musumeci, J., & Poulsen, A. (1991). Event-study methodology under conditions of event-induced variance. *Journal of Financial Economics*, 30(2), 253–272.
- Center for Research in Security Prices. CRSP US Stock Database, daily stock file (CIZ format). Accessed through Wharton Research Data Services.
- U.S. Food and Drug Administration. openFDA: Drugs@FDA and Complete Response Letters datasets. https://open.fda.gov
- U.S. Securities and Exchange Commission. EDGAR submissions and XBRL company-facts APIs. https://data.sec.gov
