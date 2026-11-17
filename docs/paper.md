# How Do Biotech Stocks Price FDA Decisions?

**An event study of 223 FDA approvals and Complete Response Letters, 2012–2026**

*Draft. Every number below comes from `output/results.md`, which `python run.py` regenerates.*

## Summary

When the FDA rejects a drug application from a small or mid-cap company, the stock loses 22.3% over the next four trading days relative to what the biotech sector did (t = −6.8, n = 80). When it approves one, the stock gains 5.6% (t = 3.9, n = 143). The rejection is four times the size of the approval, and the gap is statistically clear (p < 0.001).

Five further results:

1. **The rejection effect is concentrated in companies with no approved drug.** They lose 29.7% on a rejection. Companies that already had an approved novel drug lose 4.9%.
2. **The reason for the rejection matters.** Reading the FDA's letters, a rejection that cites a clinical deficiency costs 32.3%. One that cites only manufacturing problems costs 14.1%. The worst case, a clinical rejection at a company with no approved drug, costs 43.6%.
3. **The size of the loss tracks what the company tells investors.** Rejections the company reported in an SEC filing cost 28.5%. Rejections it did not file about cost 6.1%.
4. **There is no sign of leakage.** Abnormal returns over the 10 days before a decision are near zero for both outcomes.
5. **The reaction arrives on day +1, not day 0.** The FDA's decision date is usually one trading day ahead of the company's SEC filing, so a study that uses only day 0 would miss most of the move. Re-anchoring each event on the filing itself gives the same answer: −28.2% against −28.5% for the same events.

The method passes two falsification checks. The same stocks show no abnormal return 60 trading days earlier, and large pharmaceutical companies, where one drug is a small part of the business, show no reaction to the same kinds of decision.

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
| Yahoo Finance | daily adjusted prices and volume |
| SEC EDGAR | each company's 8-K and 6-K filings with acceptance times; share counts, cash and cash flow from XBRL data |
| Hand-collected press releases | 14 events the FDA datasets miss, mostly gene and cell therapies |

**From FDA records to the final sample:**

| Step | Events | CRLs | Approvals |
|---|---|---|---|
| FDA decisions downloaded | 2,452 | 445 | 2,007 |
| Dated 2012 or later | 1,248 | 439 | 809 |
| Sponsor matched to a US-listed ticker | 651 | 178 | 473 |
| After de-duplication, plus hand-collected events | 649 | 178 | 470 |
| With 120+ days of price history before the event | 540 | 143 | 397 |
| **Small/mid-cap sponsors (main sample)** | **223** | **80** | **143** |

The main sample covers 111 companies. The other 317 priced events belong to 21 large pharmaceutical companies (Pfizer, Merck, Lilly and similar), which are analysed separately as a comparison group. The large-company list was fixed in advance. With market caps from SEC data now available, restricting the main sample to companies under $10 billion at the event gives +7.3% and −23.8% (Section 5).

**Checking the dates.** Eight of the hand-collected events also appear in the FDA data. Five dates match exactly. For three CRLs the company announced one or two days after the date on the FDA's letter. That is why the headline window runs from day 0 to day +3 instead of the usual day 0 to day +1. The choice was made from this date check, before any return was computed on the FDA sample.

**Checking the tickers.** Computing market caps exposed one bad match: two letters addressed to Evofem before 2018 had been assigned to the ticker EVFM, which belonged to a different company until a reverse merger that year. Both events were removed and the rule now has a start date.

## 3. Method

The study follows the standard market-model event study (MacKinlay 1997).

- **Day 0** is the first trading day on or after the FDA decision date.
- **Normal return.** For each event, regress the stock's daily return on the biotech ETF XBI over trading days −250 to −30.
- **Abnormal return (AR)** is the actual return minus the model's prediction.
- **Cumulative abnormal return (CAR)** is the sum of ARs over a window. The headline window is CAR[0,+3]. CAR[−10,−1] measures run-up before the decision and CAR[+4,+20] measures drift after it.

Biotech returns have fat tails and a few micro-caps are far more volatile than the rest, so each mean is tested four ways: a cross-sectional t-test, the Boehmer–Musumeci–Poulsen (BMP) test, which scales each CAR by the stock's own volatility, the Wilcoxon signed-rank test, and a bootstrap confidence interval. A result is treated as reliable only when the tests agree.

## 4. Results

### 4.1 The reaction

![Mean cumulative abnormal return around FDA decisions](../output/fig_car_paths.png)

| Outcome | Window | n | Mean | Median | t | BMP z | 95% CI (bootstrap) |
|---|---|---|---|---|---|---|---|
| Approval | CAR[0,+3] | 143 | +5.6% | +1.8% | 3.94 | 4.77 | +2.9% to +8.4% |
| Approval | CAR[−10,−1] | 143 | +0.8% | −0.2% | 0.86 | 1.33 | −1.0% to +2.7% |
| Approval | CAR[+4,+20] | 143 | −3.3% | −4.3% | −2.77 | −1.76 | −5.7% to −1.0% |
| CRL | CAR[0,+3] | 80 | −22.3% | −13.7% | −6.77 | −6.35 | −28.5% to −16.1% |
| CRL | CAR[−10,−1] | 80 | −1.3% | −0.6% | −0.45 | −1.19 | −6.6% to +4.5% |
| CRL | CAR[+4,+20] | 80 | +0.9% | +0.3% | 0.40 | 0.41 | −3.6% to +5.6% |

The means are much larger than the medians. A typical approval moves the stock about 2% and a typical rejection about 14%, with a long tail of much larger moves. 56% of rejections cost the stock more than 10%, and 26% of them were followed by a positive abnormal return.

![Distribution of CAR by outcome](../output/fig_car_distribution.png)

### 4.2 Rejections are larger than approvals

The mean rejection (−22.3%) is four times the mean approval (+5.6%). Flipping the sign of the rejection CARs and comparing the two groups gives a Welch t of 4.67 (p < 0.001) and a Mann–Whitney p < 0.001. The usual explanation is that most applications are expected to be approved, so an approval confirms what the price already assumed while a rejection is a real surprise. This study measures the surprise in each outcome, not the total value of the drug.

### 4.3 Who gets hurt by a rejection

![CAR by outcome and prior approval](../output/fig_car_by_prior_approval.png)

| Outcome | Company | n | Mean CAR[0,+3] | Median | t |
|---|---|---|---|---|---|
| CRL | No prior novel approval | 56 | −29.7% | −23.3% | −7.09 |
| CRL | Has a prior novel approval | 24 | −4.9% | −0.2% | −1.83 |
| Approval | No prior novel approval | 69 | +5.7% | +1.4% | 2.26 |
| Approval | Has a prior novel approval | 74 | +5.4% | +1.9% | 3.88 |

In a regression of the rejection CAR on prior approval and trading volume, with standard errors clustered by company, having a prior approval is worth +24.7 percentage points (t = 3.38, p = 0.001) and volume adds nothing (t = 0.02).

**Size, measured properly.** Market cap the day before the decision, from SEC share counts, is available for 68 of the 80 rejections. Sorted by it, the loss runs from −33.4% in the smallest third (median market cap $149 million) to −28.9% in the middle ($493 million) and −8.4% in the largest ($2.7 billion). Small companies clearly lose more. But in a regression that also includes prior approval, the FDA's reason and cash runway, neither market cap (t = 0.79) nor runway (t = 0.94) is significant, while prior approval still is (+20.8 points, p = 0.035, n = 49). Small companies lose more because they are the ones with nothing else to sell. Cash runway, cash divided by the last year's operating cash burn, does not predict the loss: a rejection hurts a well-funded single-product company about as much as a poorly funded one.

For approvals nothing explains the reaction reliably. Prior approval is significant in the smaller sample with SEC data (p = 0.008) and exactly zero in the full sample (t = −0.24), so it is not a finding.

### 4.4 Why the FDA said no

The FDA publishes the text of each letter. A letter lists its deficiencies under section headings, so each rejection can be coded by what the FDA asked for: more clinical evidence (a "Clinical" or "Clinical and Statistical" section), or only fixes to manufacturing ("Product Quality", "Facility Inspections"). Of the 77 FDA-sourced rejections, 31 cite a clinical deficiency, 45 cite manufacturing only, and 1 cites neither. Headings decide 69 of the 76; the other 7 letters have that section redacted and are coded from phrases in the body, such as "substantial evidence of effectiveness".

| FDA's reason | Company | n | Mean CAR[0,+3] | Median | Share negative |
|---|---|---|---|---|---|
| Clinical | All | 31 | −32.3% | −25.7% | 81% |
| Clinical | No prior approval | 22 | −43.6% | −44.9% | 95% |
| Clinical | Has a prior approval | 9 | −4.5% | +0.2% | 44% |
| Manufacturing only | All | 45 | −14.1% | −6.8% | 69% |
| Manufacturing only | No prior approval | 30 | −18.5% | −13.6% | 73% |
| Manufacturing only | Has a prior approval | 15 | −5.2% | −1.9% | 60% |

A clinical rejection costs 18 percentage points more than a manufacturing one (Welch t = −2.66, p = 0.011; Mann–Whitney p = 0.014). The gap survives controlling for prior approval and trading volume: the clinical-deficiency coefficient is −18.9 points (t = −2.72, p = 0.009) and prior approval is +20.0 points (t = 2.59, p = 0.012), with standard errors clustered by company and R² = 0.25.

This fits what each kind of letter means. A manufacturing deficiency can often be fixed and resubmitted within months. A clinical deficiency usually means a new trial, which takes years and money a single-product company may not have. A manufacturing-only rejection is still costly for those companies, at −18.5%.

### 4.5 No leakage, and no drift after a rejection

CAR[−10,−1] is indistinguishable from zero for both outcomes on every test. After a rejection the price does not continue to fall: CAR[+4,+20] is +0.9% (t = 0.40). The market takes the loss within four days and stays there.

After an approval the stock gives back 3.3% over days +4 to +20. The t-test (−2.77) and Wilcoxon test (p = 0.002) call this significant, and the BMP test does not at the 5% level (z = −1.76, p = 0.08). With ten group-by-window combinations tested, one borderline result is expected by chance. It is a hypothesis for a larger sample, not a finding.

### 4.6 Timing, checked against the company's own SEC filing

Measured from the FDA's date, two-thirds of the rejection effect lands on day +1:

| Day | Approval mean AR | CRL mean AR | Share of CRLs whose biggest move was this day |
|---|---|---|---|
| 0 | +2.3% | −2.9% | 15% |
| +1 | +2.9% | −14.7% | 46% |
| +2 | +0.5% | −2.1% | 14% |
| +3 | −0.2% | −2.6% | 12% |

The SEC stamps every filing with the minute it was accepted. For each event, the company's 8-K and 6-K filings from one day before to ten days after the FDA's date were downloaded, and the first one that discusses the decision was kept. One exists for 56 of the 80 rejections and 98 of the 143 approvals.

| | Approvals | CRLs |
|---|---|---|
| Filing found | 98 | 56 |
| Accepted before the open / during market hours / after the close | 29% / 22% / 49% | 57% / 7% / 36% |
| Filing reached the market the same day as the FDA's date | 22% | 4% |
| One trading day later | 55% | 48% |
| Two trading days later | 10% | 34% |
| Three or more | 12% | 14% |

So the FDA's date is the announcement day for only 4% of rejections. Companies mostly receive the letter, then report it before the next open or the one after.

Re-anchoring each event on the first trading day its filing could move the price, with the window fixed in advance at one day either side:

| | n | Mean AR on the filing day | CAR[−1,+1] around the filing | t | Same events, CAR[0,+3] from the FDA date |
|---|---|---|---|---|---|
| Approval | 98 | +3.4% | +5.0% | 2.82 | +6.2% |
| CRL | 56 | −20.6% | −28.2% | −6.87 | −28.5% |

The two ways of dating a rejection agree to within 0.3 points, which supports the four-day window used for the headline numbers. Most of the loss, 20.6 points, falls on the filing day alone. The day before contributes most of the rest, because a press release often precedes the filing.

### 4.7 Rejections the company did not file about

| Rejections | n | Mean CAR[0,+3] | Median | Within ±5% |
|---|---|---|---|---|
| 8-K or 6-K about the letter found | 56 | −28.5% | −25.1% | 20% |
| Filings held, none mentions the letter | 22 | −6.1% | −4.4% | 41% |

The difference is large (Welch t = −4.44, p < 0.001) and should be read carefully. It does not show that staying quiet protects the share price. Companies must file when news is material, so the rejections with no filing are mostly ones that did not matter much: a manufacturing letter for one product at Regeneron, United Therapeutics or Amneal. It does explain why a quarter of all rejections show no negative reaction, and it means the −22.3% average blends two different populations. For a rejection investors were told about, the loss is 28.5%.

A missing filing is also not proof of silence. Biohaven lost 44% on a rejection for which no 8-K naming the letter appears in the window; its next earnings filing refers to it only as "the CRL".

## 5. Robustness

Headline CAR[0,+3] under alternative choices (small/mid-cap sample):

| Check | Approval | t | CRL | t |
|---|---|---|---|---|
| Baseline: market model vs XBI | +5.6% | 3.94 | −22.3% | −6.77 |
| Market model vs SPY | +5.6% | 3.80 | −21.8% | −6.60 |
| Market-adjusted (stock minus XBI) | +6.0% | 4.23 | −21.3% | −6.50 |
| Winsorised at 5% / 95% | +5.0% | 4.68 | −21.7% | −7.23 |
| Drop the 5 largest moves per outcome | +3.5% | 3.25 | −17.8% | −6.31 |
| One event per company | +5.2% | 2.33 | −21.3% | −5.35 |
| Events 2012–2019 | +6.7% | 2.20 | −20.0% | −3.04 |
| Events 2020–2026 | +5.1% | 3.25 | −22.7% | −6.12 |
| FDA-sourced events only | +4.8% | 3.48 | −21.4% | −6.61 |
| Market cap under $10B at the event | +7.3% | 3.26 | −23.8% | −6.42 |
| **Placebo: same stocks, 60 trading days earlier** | **+0.7%** | **0.52** | **+1.3%** | **0.80** |

**Second falsification check.** For the 21 large pharmaceutical companies the same pipeline gives +0.3% for 254 approvals (t = 1.50) and −0.3% for 63 rejections (t = −0.83). The method finds an effect where theory says there should be one and none where there should not.

## 6. Limitations

- **Survivorship.** 98 events at 68 tickers were dropped because Yahoo Finance has no prices for the stock, almost always because the company was later acquired or delisted. Acquired companies tend to be the successful ones and delisted ones the failures, so the direction of the bias is unclear. CRSP data, which keeps delisted stocks, would fix this, and the pipeline already reads a CRSP extract if one is supplied.
- **The CRL data are not the full universe.** The FDA has published 445 letters so far, and 85% of the CRLs in the main sample are from 2020 or later. Three known rejections had to be added by hand because they are not in the release.
- **Filings are not the first disclosure.** A press release usually goes out before the 8-K, sometimes a day earlier, and some companies announce without filing at all. The filing time is an upper bound on when the market learned the news, which is why the filing-anchored window includes the day before.
- **Disclosure is a choice.** The gap between filed and unfiled rejections reflects which rejections were material, not an effect of filing.
- **SEC data cover fewer events.** Market cap exists for 187 of 223 events and cash runway for 163. Companies whose US listing is an American Depositary Share have no market cap here, because one ADS stands for several ordinary shares. The regressions that use these variables run on 49 rejections and 91 approvals.
- **Sponsor matching.** 602 sponsor names were not matched to a ticker. Most are private or foreign-listed, but a subsidiary whose parent was missed would be lost, and one wrong match was found and removed. Every match is listed in `data/sponsor_ticker_map.csv` for audit.
- **The reason coding is rule-based.** It reads section headings, checked by eye against every letter in the sample. It records which sections a letter has, not how serious each deficiency is, and 7 letters with redacted sections are coded from body phrases. The three hand-collected rejections have no letter text and are not coded.
- **Prior approval is measured narrowly.** It counts only novel-drug approvals under the same ticker in the Drugs@FDA data, so a company that sells an acquired or generic product is counted as having none.
- **Not a trading strategy.** The effect is the reaction to news that cannot be known in advance. The only pattern that looks tradeable, the post-approval reversal, is not robust.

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

`run.py` works without the three SEC steps. It then skips Sections 4.6 (filing part), 4.7 and the market-cap results.

## References

- MacKinlay, A. C. (1997). Event Studies in Economics and Finance. *Journal of Economic Literature*, 35(1), 13–39.
- Boehmer, E., Musumeci, J., & Poulsen, A. (1991). Event-study methodology under conditions of event-induced variance. *Journal of Financial Economics*, 30(2), 253–272.
- U.S. Food and Drug Administration. openFDA: Drugs@FDA and Complete Response Letters datasets. https://open.fda.gov
- U.S. Securities and Exchange Commission. EDGAR submissions and XBRL company-facts APIs. https://data.sec.gov
