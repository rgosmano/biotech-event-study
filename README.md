# How Do Biotech Stocks Price FDA Decisions?

An event study of abnormal stock returns around 303 FDA approvals and Complete Response Letters (CRLs), 2012–2026, including companies later acquired or delisted (CRSP data).

**Status: work in progress.** I am still writing the paper, so the text, tables and numbers may change.

**Write-up: [docs/paper.pdf](docs/paper.pdf)** (LaTeX source in [paper/](paper/main.tex)). Anonymous workshop version: [docs/workshop.pdf](docs/workshop.pdf). All tables: [output/results.md](output/results.md).

## Findings

| | Approval (n = 198) | CRL (n = 105) |
|---|---|---|
| Mean abnormal return, days 0 to +3 | **+7.0%** (t = 4.5) | **−24.0%** (t = −8.4) |
| Median | +2.0% | −17.7% |
| Run-up, days −10 to −1 | +1.1% (t = 1.4) | +1.2% (t = 0.3) |
| Drift, days +4 to +20 | −4.2% (t = −3.5) | +0.2% (t = 0.1) |

- A rejection moves the stock more than three times as much as an approval.
- The rejection effect is concentrated in companies with no approved drug: −30.2% for them, −6.1% for companies that already had one. Market cap and cash runway add nothing once that is controlled.
- The FDA's reason matters: a clinical deficiency costs −32.5%, a manufacturing-only one −16.9% (p = 0.009). A clinical rejection at a company with no approved drug costs −39.9%.
- Rejections the company reported in an 8-K cost −27.7%. Rejections it held filings for but did not report cost −5.7%.
- There is no sign of leakage before the decision and no drift after a rejection.
- After an approval the stock gives back 4.2% over the next month. It passes every test, including a correction for decisions on nearby dates, and shows up in the 50 approvals added after it was first noticed. A forward test is pre-registered in `drift_test.py`.
- The reaction arrives on day +1. Only 4% of rejection 8-Ks reach the market on the FDA's date. Anchoring on the 8-K instead gives the same loss (−27.8% vs −27.7% for the same events).
- Survivorship bias is real: with free (still-listed) data alone the estimates would be +5.6% and −22.0%.
- Falsification checks pass: no effect 60 trading days earlier, and no effect for large pharma.
- One factor is enough. A low-rank normal-return model on the top-k principal components of ~146 peer stocks never beats the XBI market model out of sample; every extra factor overfits. The first component explains only ~21% of peer-return variance.
- The textbook (Gaussian) per-event test flags 3.7% of no-news dates at a nominal 1%. A null learned from out-of-sample returns fixes this (diffusion model 1.2%, pooled empirical 1.4%, over 5 random splits); the two tie, and neither a per-stock Student t (2.6%) nor EWMA volatility (4.1%) fixes it.
- Within groups of stocks the pooled null hides cancelling errors (14.4% vs 6.5% rejected at 10% for thin- vs fat-tailed stocks); conditioning on volatility and tail shape fixes it, and a nearest-neighbour null does as well as the diffusion model. All of this replicates on 145 large-cap stocks.
- Funding conditions do not matter: the rejection loss is unrelated to the 10-year Treasury yield (t = -0.07), VIX or credit spreads.

![Mean cumulative abnormal return around FDA decisions](output/fig_car_paths.png)

## Running it

```bash
pip install -r requirements.txt
python -m src.build_events --refresh   # FDA records -> data/events.csv
python run.py                          # prices, statistics, tables, charts
python run.py --market SPY             # same study against the S&P 500
python tests/test_event_study.py       # checks the maths on simulated data
python tests/test_data_steps.py        # checks the data steps on made-up inputs
python factor_study.py                 # low-rank factor models (after run.py)
python tests/test_diffusion_null.py    # diffusion null on toy data (needs torch)
python diffusion_study.py              # learned (diffusion) null for the test, ~40 min on CPU (needs torch)
python diffusion_robustness.py         # the same over 5 random splits, plus Student-t and EWMA baselines, ~1 h on CPU
python diffusion_conditional.py        # calibration within volatility and kurtosis groups of stocks, ~1 h on CPU
python diffusion_largecap.py           # the whole null comparison on 145 large-cap stocks vs SPY, ~45 min on CPU
python macro_conditions.py             # reactions vs interest rates, VIX and credit spreads (public FRED data)
python tools/build_paper.py            # paper PDF (needs MiKTeX or TeX Live)
```

Prices download from Yahoo Finance the first time and are cached in `data/prices.csv`. Use `python run.py --retry-missing` to ask again for tickers that returned nothing.

### Optional data that needs your own account

**SEC EDGAR (8-K filing times, market cap, cash runway).** The SEC requires a contact address from automated clients, so you set it yourself and it never enters the repo:

```powershell
$env:SEC_USER_AGENT = "biotech-event-study you@example.com"
python -m src.sec_data
```

Then `python -m src.announcements` and `python -m src.fundamentals` turn the download into `data/announcements.csv` and `data/fundamentals.csv`.

**CRSP (prices for acquired and delisted companies).** `python run.py` writes `data/crsp_ticker_list.txt`, the tickers Yahoo no longer carries. In WRDS, open CRSP → Annual Update → Stock - Version 2 (CIZ) → Daily Stock File, upload that list as ticker codes, choose 2011-01-01 to the latest date, select `PERMNO`, `DlyCalDt`, `Ticker`, `DlyRet`, `DlyPrc`, `DlyVol` and `SecurityNm`, and download as CSV. PERMNO lets the loader skip tickers that were later reused by another company; the matches are written to `output/crsp_matches.csv`. Save it as `data/crsp_daily.csv` and re-run `python run.py`. The file is licensed to you: it is in `.gitignore` and must not be published.

## Layout

| Path | What it is |
|---|---|
| `src/build_events.py` | Downloads FDA records, matches sponsors to tickers, writes `data/events.csv` |
| `src/event_study.py` | Market model, abnormal returns, CARs, significance tests, clustered OLS |
| `run.py` | Runs everything and writes `output/` |
| `src/crl_reasons.py` | Reads each FDA letter and codes the reason: clinical, manufacturing only, other |
| `src/sec_data.py` | Downloads SEC filings and XBRL facts (needs your `SEC_USER_AGENT`) |
| `src/announcements.py` | Finds the 8-K that disclosed each decision and the trading day it hit the market |
| `src/fundamentals.py` | Market cap and cash runway before each decision, from SEC XBRL data |
| `tests/test_event_study.py` | Plants a known effect in simulated data and checks it is recovered |
| `tests/test_data_steps.py` | Checks letter coding, CRSP loading, filing timing and fundamentals on made-up inputs |
| `data/sponsor_aliases.csv` | Hand-reviewed sponsor → ticker rules (subsidiaries, renamed and acquired companies) |
| `data/events_manual.csv` | 22 hand-collected events; 14 are not in the FDA datasets |
| `data/sponsor_ticker_map.csv` | Every sponsor name and how it was matched (generated, for audit) |
| `paper/main.tex` | The paper (LaTeX, working-paper layout in `paper/pennwp.sty`, references in `paper/references.bib`) |
| `paper/workshop.tex` | Anonymous 4-page workshop version on the learned null (`docs/workshop.pdf`), built from the same numbers |
| `src/factor_models.py` | Low-rank (PCA) normal-return model: abnormal returns against the top-k principal components of peer stocks |
| `factor_study.py` | Chooses k out of sample on placebo events, measures test size and power, re-estimates the FDA results |
| `src/diffusion_null.py` | Conditional denoising diffusion model of 4-day standardised abnormal-return paths, used as a learned null distribution |
| `diffusion_study.py` | Calibration (size), power and tails of Gaussian, empirical and diffusion nulls on placebo events from held-out stocks; re-tests the FDA decisions |
| `diffusion_robustness.py` | Repeats the null comparison over 5 random stock splits with intervals, and adds a per-stock Student t and an EWMA-volatility Gaussian as baselines |
| `diffusion_conditional.py` | Calibration of each null within terciles of stock volatility and kurtosis, with a nearest-neighbour empirical null as a conditional baseline |
| `diffusion_largecap.py` | Second test universe: the same calibration study on large-cap US stocks outside pharma and biotech |
| `macro_conditions.py` | Pre-specified test of whether rejection losses grow with the 10-year Treasury yield, plus VIX and credit-spread checks (FRED) |
| `drift_test.py` | Pre-registered test of the post-approval drift on approvals after 2026-11-18; runs once 99 exist |
| `docs/guide.src.html`, `tools/build_guide.py` | Plain-language study guide to the paper; its numbers are filled from the paper's macros on every paper build (`docs/guide.html`) |
| `tools/paper_inputs.py` | Writes every number and table the paper quotes from `output/`, so the text cannot drift from the results |
| `tools/build_paper.py` | Compiles `docs/paper.pdf` and an Overleaf upload, `paper/build/overleaf.zip` |
| `output/` | Tables (`results.md`, CSVs) and charts |

## Method in one table (MacKinlay 1997)

| Step | What it means |
|---|---|
| Day 0 | First trading day on or after the FDA decision date |
| Estimation window | Trading days −250 to −30. Fit `R_stock = α + β·R_XBI + ε` |
| Abnormal return | `AR_t = R_stock,t − (α + β·R_XBI,t)`: the return beyond what the biotech sector explains |
| CAR | Sum of ARs over a window. Headline: [0,+3]. Also [0,+1], [−1,+1], [−10,−1], [+4,+20] |
| Tests | t-test, BMP standardised test, Wilcoxon signed-rank, sign test, bootstrap interval |
| Cross-section | OLS of CAR on prior approval, size and priority review, errors clustered by company |

## What still needs doing

1. **Check the hand-reviewed parts yourself.** One wrong ticker match (Evofem before 2018) was already found this way. Read `data/sponsor_aliases.csv` and spot-check ten rows against the companies' own history. Open ten rows of `output/results_by_event.csv` and confirm the date and the move against a news article or the company's 8-K.
2. **Check `data/delisted_ciks.csv`.** SEC IDs for acquired and delisted companies are matched by name and by filing activity around each decision; all 59 were checked by eye on 2026-11-18. Celgene is still missing (its SEC name carries a state tag, now handled) and needs one more `python -m src.sec_data` run.
3. **Use press-release timestamps.** 8-K acceptance times are now in (`src/announcements.py`), but a press release often precedes the 8-K. Wire-service timestamps would allow a clean one-day window.
4. **Run the pre-registered drift test** (`python drift_test.py`) once 99 confirmed approvals after 2026-11-18 exist, around 2031. Do not change its rules first.
5. **Cover ADS-listed companies.** Market cap is blank for them because the ADS-to-share ratio is not in the data.

## Interview prep: questions to be ready for

- Why a market model against XBI and not the S&P 500? What changes if you switch? (Section 5 of the paper: almost nothing.)
- Why is the window [0,+3] and not [0,+1]? (The FDA's date leads the announcement. See the timing table.)
- The mean is −24.0% but the median is −17.7%. Which one do you quote, and why are they different?
- One CAR is −112%. How can a stock lose more than 100%? (It can't: summing daily returns overstates a crash. The BHAR check compounds instead.)
- Why four significance tests? What does the BMP test fix that a t-test does not?
- What is the placebo test and what would it have meant if it had failed?
- What is survivorship bias here, and which way does it push the result?
- Is this a trading strategy? (Not the main result: you cannot know the outcome in advance. The post-approval drift is a candidate, but it is untested out of sample and shorting small biotechs is costly.)
- Why cluster standard errors by company?
- Unfiled rejections lose 6% and filed ones 28%. Does that mean companies should not file? (No. Filing is required when news is material, so the unfiled ones are the immaterial ones. That is selection, not an effect.)
- Small companies lose more, yet market cap is not significant in the regression. How can both be true?
- How did you find the wrong Evofem match, and what does that say about the other matches?
- A ticker can be reused by another company. How did you avoid mixing their prices? (CRSP PERMNO, checked by name.)

## Resume bullet

> **Biotech FDA Event Study** — Built a Python pipeline that assembles 600+ FDA approval and rejection decisions (2012–2026) from openFDA records, links them to CRSP and SEC EDGAR data, and measures abnormal returns with a market model vs. XBI. Found rejections cost small and mid-cap sponsors a mean 24.0% over four days (t = −8.4, n = 105) vs. +7.0% for approvals (n = 198), with the loss concentrated in companies with no approved product (−30% vs. −6%) and in rejections citing clinical rather than manufacturing deficiencies (−33% vs. −17%, coded from the FDA letter text); corrected survivorship bias with CRSP delisted-stock returns and validated with placebo dates and a large-pharma control group.
