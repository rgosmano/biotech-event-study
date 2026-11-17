"""Download what the study needs from SEC EDGAR and cache it in data/raw/sec/.

The SEC asks every automated client to identify itself with a contact address, so
this script will not run until you set one yourself (it is never stored in the repo):

    PowerShell:   $env:SEC_USER_AGENT = "biotech-event-study you@example.com"
    bash:         export SEC_USER_AGENT="biotech-event-study you@example.com"
    then:         python -m src.sec_data

What it fetches, for every small/mid-cap company in data/events.csv:
  1. company_tickers.json           ticker -> CIK (the SEC's company id)
  2. submissions/CIK##########.json  every filing: form, date, acceptance time
  3. the text of each 8-K / 6-K filed from 1 day before to 10 days after an FDA decision
  4. api/xbrl/companyfacts           shares outstanding, cash, operating cash flow

It is safe to stop and re-run: anything already downloaded is skipped. It makes about
1,500 requests at under 7 per second (the SEC's limit is 10), so allow 5-10 minutes.
"""
from __future__ import annotations

import html
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEC = ROOT / "data" / "raw" / "sec"
FORMS = {"8-K", "8-K/A", "6-K", "6-K/A"}
DAYS_BEFORE, DAYS_AFTER = 1, 10
TEXT_CAP = 120_000  # characters of filing text kept per filing

# XBRL facts kept from companyfacts (the full file is several MB per company).
FACTS = {
    "dei": ["EntityCommonStockSharesOutstanding"],
    "us-gaap": ["CommonStockSharesOutstanding", "CashAndCashEquivalentsAtCarryingValue",
                "CashCashEquivalentsAndShortTermInvestments", "ShortTermInvestments",
                "MarketableSecuritiesCurrent", "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
                "AvailableForSaleSecuritiesCurrent", "NetCashProvidedByUsedInOperatingActivities",
                "NetIncomeLoss", "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"],
}

_session = None


def _get(url: str):
    """GET with the user's SEC_USER_AGENT, a polite delay, and retries. None on 404."""
    global _session
    import requests
    if _session is None:
        agent = os.environ.get("SEC_USER_AGENT", "").strip()
        if "@" not in agent:
            sys.exit("Set SEC_USER_AGENT first (see the top of src/sec_data.py). "
                     'Example: $env:SEC_USER_AGENT = "biotech-event-study you@example.com"')
        _session = requests.Session()
        _session.headers.update({"User-Agent": agent, "Accept-Encoding": "gzip, deflate"})
    for attempt in range(5):
        time.sleep(0.15)
        try:
            r = _session.get(url, timeout=60)
        except Exception as exc:  # network hiccup: wait and retry
            print(f"    retry after error: {exc}")
            time.sleep(3 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r
        if r.status_code == 404:
            return None
        if r.status_code == 403 and attempt == 0 and "Request Rate Threshold" not in r.text:
            sys.exit(f"SEC refused the request (403) for {url}. Check that SEC_USER_AGENT "
                     "looks like 'name email@domain'.")
        time.sleep(10 * (attempt + 1))  # 429 / 403 rate limit / 5xx
    print(f"    gave up on {url}")
    return None


def _cached_json(path: Path, url: str):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    r = _get(url)
    if r is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(r.text, encoding="utf-8")
    return r.json()


def filing_table(cik: int) -> pd.DataFrame:
    """Every filing of one company: form, filingDate, accessionNumber, items."""
    sub = _cached_json(SEC / "submissions" / f"CIK{cik:010d}.json",
                       f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    if sub is None:
        return pd.DataFrame()
    parts = [sub["filings"]["recent"]]
    for f in sub["filings"].get("files", []):
        older = _cached_json(SEC / "submissions" / f["name"], f"https://data.sec.gov/submissions/{f['name']}")
        if older:
            parts.append(older)
    cols = ["form", "filingDate", "acceptanceDateTime", "accessionNumber", "items", "primaryDocument"]
    df = pd.concat([pd.DataFrame({c: p.get(c, []) for c in cols}) for p in parts], ignore_index=True)
    df["filingDate"] = pd.to_datetime(df["filingDate"], errors="coerce")
    return df


def clean_text(raw: str) -> str:
    """Complete-submission text -> readable text: drop binary attachments and tags."""
    raw = re.sub(r"<TYPE>(GRAPHIC|ZIP|EXCEL|XML|JSON|PDF).*?</DOCUMENT>", " ", raw, flags=re.S)
    raw = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", raw)
    text = html.unescape(re.sub(r"<[^>]+>", " ", raw))
    return re.sub(r"\s+", " ", text)


def filing_text(cik: int, accession: str) -> str | None:
    """Text of one filing, with the SEC's own acceptance time (US Eastern) on line 1."""
    path = SEC / "filings" / f"{accession}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")
    r = _get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{accession}.txt")
    if r is None:
        return None
    m = re.search(r"<ACCEPTANCE-DATETIME>(\d{14})", r.text[:3000])
    out = f"ACCEPTED_ET={m.group(1) if m else ''}\n" + clean_text(r.text)[:TEXT_CAP]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(out, encoding="utf-8")
    return out


def slim_facts(cik: int) -> dict | None:
    path = SEC / "facts" / f"CIK{cik:010d}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    r = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json")
    slim = {}
    if r is not None:
        facts = r.json().get("facts", {})
        for taxonomy, names in FACTS.items():
            for name in names:
                units = facts.get(taxonomy, {}).get(name, {}).get("units", {})
                rows = [x for unit in ("shares", "USD") for x in units.get(unit, [])]
                if rows:
                    keep = ("start", "end", "val", "fy", "fp", "form", "filed")
                    slim[name] = [{k: x.get(k) for k in keep} for x in rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(slim), encoding="utf-8")
    return slim


def main():
    events = pd.read_csv(ROOT / "data" / "events.csv", parse_dates=["event_date"])
    events = events[~events.large_pharma & events.outcome.isin(["approval", "crl"])]
    tickers = _cached_json(SEC / "company_tickers.json", "https://www.sec.gov/files/company_tickers.json")
    cik_of = {v["ticker"].upper(): int(v["cik_str"]) for v in tickers.values()}

    todo = sorted(t for t in events.ticker.unique() if t in cik_of)
    skipped = sorted(set(events.ticker) - set(todo))
    print(f"{len(todo)} companies to fetch; {len(skipped)} tickers not in the SEC's current list "
          f"(delisted or renamed): {' '.join(skipped)}")

    index_rows = []
    for n, ticker in enumerate(todo, 1):
        cik = cik_of[ticker]
        filings = filing_table(cik)
        slim_facts(cik)
        got = 0
        if not filings.empty:
            cand = filings[filings.form.isin(FORMS)]
            for _, e in events[events.ticker == ticker].iterrows():
                lo = e.event_date - pd.Timedelta(days=DAYS_BEFORE)
                hi = e.event_date + pd.Timedelta(days=DAYS_AFTER)
                for _, f in cand[(cand.filingDate >= lo) & (cand.filingDate <= hi)].iterrows():
                    text = filing_text(cik, f.accessionNumber)
                    got += text is not None
                    index_rows.append({"ticker": ticker, "cik": cik, "event_date": e.event_date.date(),
                                       "outcome": e.outcome, "form": f.form,
                                       "filing_date": f.filingDate.date(), "accession": f.accessionNumber,
                                       "items": f["items"], "have_text": text is not None})
        print(f"[{n}/{len(todo)}] {ticker}: {len(filings)} filings listed, {got} candidate 8-K/6-K texts")
    pd.DataFrame(index_rows).to_csv(SEC / "candidate_filings.csv", index=False)
    print(f"\nDone. {len(index_rows)} candidate filings indexed in {SEC / 'candidate_filings.csv'}")


if __name__ == "__main__":
    main()
