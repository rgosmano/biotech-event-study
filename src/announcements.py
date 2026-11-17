"""Find the company's own disclosure of each FDA decision in its SEC filings.

    python -m src.announcements     # needs data/raw/sec/ (run src.sec_data first)

For every small/mid-cap event, look at the 8-K / 6-K filings the company made from one
day before to ten days after the FDA's decision date and keep the first one whose text
talks about the decision. The SEC stamps each filing with the time it was accepted (US
Eastern), which gives the trading day on which the market could first react:

    accepted before 16:00 ET on a trading day  ->  that day
    accepted at or after 16:00, or on a weekend ->  the next trading day

Analysis plan, fixed before any of these filings were downloaded:
  * the filing-anchored window is CAR[-1,+1] around that day. Day -1 is included
    because a press release often goes out hours before the 8-K is filed;
  * rejections with no matching filing are reported as their own group, since a
    company that says nothing should show little reaction.

Output: data/announcements.csv, one row per event.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEC = ROOT / "data" / "raw" / "sec"

_FDA = r"(?:FDA|Food and Drug Administration)"
MENTIONS = {
    "crl": re.compile(r"complete response", re.I),
    "approval": re.compile(rf"{_FDA}[^.]{{0,250}}\bapprov|\bapprov[^.]{{0,250}}{_FDA}", re.I),
}


def parse_filing(text: str) -> tuple[pd.Timestamp | None, str]:
    """Split a cached filing into (acceptance time in US Eastern, body text)."""
    first, _, body = text.partition("\n")
    m = re.fullmatch(r"ACCEPTED_ET=(\d{14})?", first.strip())
    if not m:
        return None, text
    stamp = pd.to_datetime(m.group(1), format="%Y%m%d%H%M%S") if m.group(1) else None
    return stamp, body


def announcement_day(accepted: pd.Timestamp, calendar: pd.DatetimeIndex) -> pd.Timestamp | None:
    """First trading day on which a filing accepted at `accepted` (Eastern) could move the price."""
    day = accepted.normalize()
    pos = calendar.searchsorted(day)
    if pos < len(calendar) and calendar[pos] == day and accepted.hour < 16:
        return day
    pos = calendar.searchsorted(day, side="right")
    return calendar[pos] if pos < len(calendar) else None


def match_event(cands: pd.DataFrame, outcome: str, read_text) -> dict:
    """First candidate filing that mentions the decision. `read_text(accession) -> str | None`."""
    rows = []
    for _, f in cands.iterrows():
        text = read_text(f.accession)
        if text is None:
            continue
        accepted, body = parse_filing(text)
        if accepted is None:  # no time stamp: fall back to the filing date, treated as after the close
            accepted = pd.Timestamp(f.filing_date) + pd.Timedelta(hours=17)
        rows.append((accepted, f.accession, f.form, f["items"], bool(MENTIONS[outcome].search(body))))
    rows.sort()
    hit = next((r for r in rows if r[4]), None)
    out = {"n_candidates": len(rows), "found": hit is not None}
    if hit:
        out.update(accepted_et=hit[0], accession=hit[1], form=hit[2], items=hit[3])
    return out


def build(calendar: pd.DatetimeIndex) -> pd.DataFrame:
    events = pd.read_csv(ROOT / "data" / "events.csv", parse_dates=["event_date"])
    events = events[~events.large_pharma & events.outcome.isin(["approval", "crl"])]
    cands = pd.read_csv(SEC / "candidate_filings.csv", parse_dates=["event_date", "filing_date"])
    listed = json.loads((SEC / "company_tickers.json").read_text(encoding="utf-8")).values()
    fetched = {v["ticker"].upper() for v in listed
               if (SEC / "submissions" / f"CIK{int(v['cik_str']):010d}.json").exists()}

    def read_text(accession):
        p = SEC / "filings" / f"{accession}.txt"
        return p.read_text(encoding="utf-8") if p.exists() else None

    rows = []
    for _, e in events.iterrows():
        c = cands[(cands.ticker == e.ticker) & (cands.event_date == e.event_date) & (cands.outcome == e.outcome)]
        row = {"ticker": e.ticker, "event_date": e.event_date, "outcome": e.outcome,
               "sec_filings_available": e.ticker in fetched, **match_event(c, e.outcome, read_text)}
        if row.get("found"):
            row["announce_day"] = announcement_day(row["accepted_et"], calendar)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data" / "announcements.csv", index=False)
    return out


if __name__ == "__main__":
    px = pd.read_csv(ROOT / "data" / "prices.csv", index_col=0, parse_dates=True)
    a = build(px["XBI"].dropna().index)
    have = a[a.sec_filings_available]
    print(f"{len(a)} events; {len(have)} at companies with SEC filings downloaded")
    print(have.groupby("outcome").found.agg(["size", "sum", "mean"]).round(3).to_string())
