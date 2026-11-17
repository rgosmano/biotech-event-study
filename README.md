# How Do Biotech Stocks Price FDA Decisions?

An event study of abnormal stock returns around 223 FDA approvals and Complete Response Letters (CRLs), 2012–2026.

**Write-up: [docs/paper.pdf](docs/paper.pdf)** ([Markdown](docs/paper.md), [LaTeX](docs/paper.tex)). All tables: [output/results.md](output/results.md).

## Findings

| | Approval (n = 143) | CRL (n = 80) |
|---|---|---|
| Mean abnormal return, days 0 to +3 | **+5.6%** (t = 3.9) | **−22.3%** (t = −6.8) |
| Median | +1.8% | −13.7% |
| Run-up, days −10 to −1 | +0.8% (t = 0.9) | −1.3% (t = −0.4) |
| Drift, days +4 to +20 | −3.3% (t = −2.8, not robust) | +0.9% (t = 0.4) |

- A rejection moves the stock four times as much as an approval.
- The rejection effect is concentrated in companies with no approved drug: −29.7% for them, −4.9% for companies that already had one. Market cap and cash runway add nothing once that is controlled.
- The FDA's reason matters: a clinical deficiency costs −32.3%, a manufacturing-only one −14.1% (p = 0.011). A clinical rejection at a company with no approved drug costs −43.6%.
- Rejections the company reported in an 8-K cost −28.5%. Rejections it did not file about cost −6.1%.
- There is no sign of leakage before the decision and no drift after a rejection.
- The reaction arrives on day +1. Only 4% of rejection 8-Ks reach the market on the FDA's date. Anchoring on the 8-K instead gives the same loss (−28.2% vs −28.5% for the same events).
- Falsification checks pass: no effect 60 trading days earlier, and no effect for large pharma.

![Mean cumulative abnormal return around FDA decisions](output/fig_car_paths.png)

## Running it

```bash
pip install -r requirements.txt
python -m src.build_events --refresh   # FDA records -> data/events.csv
python run.py                          # prices, statistics, tables, charts
python run.py --market SPY             # same study against the S&P 500
python tests/test_event_study.py       # checks the maths on simulated data
python tests/test_data_steps.py        # checks the data steps on made-up inputs
```

Prices download from Yahoo Finance the first time and are cached in `data/prices.csv`. Use `python run.py --retry-missing` to ask again for tickers that returned nothing.

### Optional data that needs your own account

**SEC EDGAR (8-K filing times, market cap, cash runway).** The SEC requires a contact address from automated clients, so you set it yourself and it never enters the repo:

```powershell
$env:SEC_USER_AGENT = "biotech-event-study you@example.com"
python -m src.sec_data
```

Then `python -m src.announcements` and `python -m src.fundamentals` turn the download into `data/announcements.csv` and `data/fundamentals.csv`.

**CRSP (prices for acquired and delisted companies).** `python run.py` writes `data/crsp_ticker_list.txt`, the 68 tickers Yahoo no longer carries. In WRDS, open CRSP → Stock / Security Files → Daily Stock File, upload that list as ticker codes, choose 2011-01-01 to today, select ticker, return, delisting return (if offered), price and volume, and download as CSV. Save it as `data/crsp_daily.csv` and re-run `python run.py`. The file is licensed to you: it is in `.gitignore` and must not be published.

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
| `docs/paper.md` | The write-up (the source for the PDF and LaTeX versions) |
| `tools/build_paper.py` | Turns `docs/paper.md` into `docs/paper.tex` and `docs/paper.pdf` |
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
2. **Fix survivorship with CRSP.** 98 events were dropped because Yahoo has no prices for acquired or delisted companies. CRSP daily returns (WRDS, free through Penn) include them and their delisting returns.
3. **Use press-release timestamps.** 8-K acceptance times are now in (`src/announcements.py`), but a press release often precedes the 8-K. Wire-service timestamps would allow a clean one-day window.
4. **Test the post-approval reversal on new data.** It is borderline here. A pre-registered test on CRSP data would settle it.
5. **Cover ADS-listed companies.** Market cap is blank for them because the ADS-to-share ratio is not in the data.

## Interview prep: questions to be ready for

- Why a market model against XBI and not the S&P 500? What changes if you switch? (Section 5 of the paper: almost nothing.)
- Why is the window [0,+3] and not [0,+1]? (The FDA's date leads the announcement. See the timing table.)
- The mean is −21.9% but the median is −13.3%. Which one do you quote, and why are they different?
- Why four significance tests? What does the BMP test fix that a t-test does not?
- What is the placebo test and what would it have meant if it had failed?
- What is survivorship bias here, and which way does it push the result?
- Is this a trading strategy? (No. You cannot know the outcome in advance. The only tradeable-looking pattern is not robust.)
- Why cluster standard errors by company?
- Unfiled rejections lose 6% and filed ones 28%. Does that mean companies should not file? (No. Filing is required when news is material, so the unfiled ones are the immaterial ones. That is selection, not an effect.)
- Small companies lose more, yet market cap is not significant in the regression. How can both be true?
- How did you find the wrong Evofem match, and what does that say about the other matches?

## Resume bullet

> **Biotech FDA Event Study** — Built a Python pipeline that assembles 650+ FDA approval and rejection decisions (2012–2026) from openFDA records, matches sponsors to tickers, and measures abnormal returns with a market model vs. XBI. Found rejections cost small and mid-cap sponsors a mean 22.3% over four days (t = −6.8, n = 80) vs. +5.6% for approvals (n = 143), with the loss concentrated in companies with no approved product (−30% vs. −5%) and in rejections citing clinical rather than manufacturing deficiencies (−32% vs. −14%, coded from the FDA letter text); confirmed timing against SEC 8-K acceptance times and validated with placebo dates and a large-pharma control group.
