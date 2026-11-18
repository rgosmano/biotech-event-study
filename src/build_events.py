"""Build the event sample from primary FDA sources.

    python -m src.build_events            # uses cached raw files in data/raw/
    python -m src.build_events --refresh  # re-download from the FDA first

Sources (all public, no API key):
  * openFDA "Complete Response Letters" (api.fda.gov/transparency/crl.json):
    the letters themselves, with the date each was issued.
  * openFDA Drugs@FDA (api.fda.gov/drug/drugsfda.json): original approvals of
    new molecular entities (NDA, class "TYPE 1") and of biologics (BLA).
  * Nasdaq Trader symbol directory: current US listings, used to match a
    sponsor name to a ticker.
  * data/sponsor_aliases.csv: hand-reviewed name -> ticker rules for sponsors
    the automatic match misses (subsidiaries, renamed or acquired companies).
  * data/events_manual.csv: hand-collected events (mostly CBER gene/cell
    therapies, which the two CDER datasets above do not cover).

Outputs:
  * data/events.csv           one row per (ticker, decision date, outcome)
  * data/sponsor_ticker_map.csv  every sponsor name and how it was matched
  * output/sample_funnel.csv  how many events survive each filter
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "event-study-research-script/1.0"}
FIRST_YEAR = 2012

# Large diversified drug makers: one FDA decision is a small part of firm value.
# They are kept in events.csv (flagged) and analysed as a separate group.
LARGE_PHARMA = {"ABBV", "AMGN", "AZN", "BMY", "GILD", "GSK", "JNJ", "LLY", "MRK",
                "NVO", "NVS", "PFE", "SNY", "TAK", "TEVA", "VTRS", "BAX", "ALC",
                "BHC", "OGN", "RDY"}

# Subsidiary / acquisition rules that only hold from a given date onwards.
VALID_FROM = {("LOXO", "LLY"): "2019-02-15", ("ACTAVIS", "TEVA"): "2016-08-02",
              # Evofem was private until its reverse merger into Neothetics (then renamed EVFM).
              ("EVOFEM", "EVFM"): "2018-01-18",
              # Not yet listed: Agile's IPO; Melinta was private until its merger into Cempra.
              ("AGILE THERAPEUTICS", "AGRX"): "2014-05-23", ("MELINTA", "MLNT"): "2017-11-03"}

# Acquisitions: from the closing date on, an FDA letter still addressed to the old company
# belongs to the buyer ("" = a buyer outside the sample: private, or listed only abroad).
# Dates are the day after the target's last trading day in CRSP, or the announced closing date.
ACQUIRED = {"ALEXION": ("2021-07-21", "AZN"), "CELGENE": ("2019-11-20", "BMY"),
            "ANACOR": ("2016-06-24", "PFE"), "ANTARES": ("2022-05-24", "HALO"),
            "CHIMERIX": ("2025-04-21", "JAZZ"), "PROGENICS": ("2020-06-22", "LNTH"),
            "ENTASIS": ("2022-07-11", "INVA"), "DECIPHERA": ("2024-06-11", ""),
            "INTERCEPT": ("2023-11-08", ""), "STEMLINE": ("2020-06-10", ""),
            "CORIUM": ("2018-11-15", ""), "DYAX": ("2016-01-22", "")}

_DROP = set("INC INCORPORATED CORP CORPORATION CO COMPANY LLC LTD LIMITED PLC AG SA NV "
            "AB SE USA US HOLDINGS HOLDING GROUP INTERNATIONAL INTL THE AND OF NORTH "
            "AMERICA GMBH KK LP BV DAC UNLIMITED IRELAND".split())
_ABBR = {"PHARMS": "PHARMACEUTICALS", "PHARMA": "PHARMACEUTICALS", "PHARM": "PHARMACEUTICALS",
         "PHARMACEUTICAL": "PHARMACEUTICALS", "THERAP": "THERAPEUTICS", "THERAPS": "THERAPEUTICS",
         "LABS": "LABORATORIES", "BIOPHARM": "BIOPHARMACEUTICALS", "BIOPHARMA": "BIOPHARMACEUTICALS"}


def norm(name: str) -> str:
    """Company name -> comparable key: upper case, no punctuation, no legal suffixes."""
    s = re.sub(r"[^A-Z0-9 ]", " ", (name or "").upper().replace("&", " AND "))
    return " ".join(_ABBR.get(t, t) for t in s.split() if t not in _DROP)


# ----------------------------------------------------------------- download ----
def _get(url: str, params: dict | None = None):
    import requests
    r = requests.get(url, params=params, headers=UA, timeout=180)
    r.raise_for_status()
    return r


def fetch_raw():
    RAW.mkdir(parents=True, exist_ok=True)
    crl = _get("https://api.fda.gov/transparency/crl.json", {"limit": 1000}).json()["results"]
    (RAW / "openfda_crl.json").write_text(json.dumps(crl))

    apps = {}
    for search in ('submissions.submission_class_code:"TYPE 1"', "application_number:BLA*"):
        skip = 0
        while True:
            j = _get("https://api.fda.gov/drug/drugsfda.json",
                     {"search": search, "limit": 1000, "skip": skip}).json()
            for a in j["results"]:
                apps[a["application_number"]] = a
            skip += 1000
            if skip >= j["meta"]["results"]["total"]:
                break
            time.sleep(0.5)
    (RAW / "openfda_drugsfda_nme_bla.json").write_text(json.dumps(list(apps.values())))

    for f in ("nasdaqlisted", "otherlisted"):
        (RAW / f"{f}.txt").write_bytes(
            _get(f"https://www.nasdaqtrader.com/dynamic/SymDir/{f}.txt").content)


# ------------------------------------------------------------ raw -> events ----
def crl_events() -> pd.DataFrame:
    rows = []
    for x in json.loads((RAW / "openfda_crl.json").read_text()):
        if x.get("letter_type") != "COMPLETE RESPONSE" or not x.get("letter_date"):
            continue
        appl = "; ".join(x.get("application_number") or [])
        fname = x.get("file_name") or ""
        rows.append({
            "sponsor": (x.get("company_name") or "").strip(),
            "drug": appl,
            "event_date": pd.to_datetime(x["letter_date"], format="%m/%d/%Y", errors="coerce"),
            "outcome": "crl",
            "application": appl,
            # a supplement adds an indication or change to a drug that is already approved
            "original_application": not re.search(r"s0*[1-9]\d*", fname.split("Orig")[-1]),
            "source": "openFDA CRL",
            "source_ref": fname,
        })
    return pd.DataFrame(rows)


def approval_events() -> pd.DataFrame:
    rows = []
    for a in json.loads((RAW / "openfda_drugsfda_nme_bla.json").read_text()):
        num = a["application_number"]
        is_bla = num.startswith("BLA")
        prod = (a.get("products") or [{}])[0]
        for s in a.get("submissions", []):
            if s.get("submission_type") != "ORIG" or s.get("submission_status") != "AP":
                continue
            if not (is_bla or s.get("submission_class_code") == "TYPE 1"):
                continue
            ingredients = "/".join(i.get("name", "") for i in prod.get("active_ingredients", []))
            rows.append({
                "sponsor": (a.get("sponsor_name") or "").strip(),
                "drug": f"{prod.get('brand_name') or ''} ({ingredients.lower()})".strip(),
                "event_date": pd.to_datetime(s.get("submission_status_date"), format="%Y%m%d",
                                             errors="coerce"),
                "outcome": "approval",
                "application": num,
                "original_application": True,
                "priority_review": s.get("review_priority") == "PRIORITY",
                "source": "openFDA Drugs@FDA",
                "source_ref": "https://www.accessdata.fda.gov/scripts/cder/daf/index.cfm"
                              f"?event=overview.process&ApplNo={re.sub(r'\D', '', num)}",
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------- sponsor -> ticker ----
def listings() -> dict[str, str]:
    """Normalised listed-company name -> ticker, for names that map to one ticker."""
    a = pd.read_csv(RAW / "nasdaqlisted.txt", sep="|")
    a = a[(a["ETF"] == "N") & (a["Test Issue"] == "N")][["Symbol", "Security Name"]]
    b = pd.read_csv(RAW / "otherlisted.txt", sep="|")
    b = b[(b["ETF"] == "N") & (b["Test Issue"] == "N")][["ACT Symbol", "Security Name"]]
    L = pd.concat([a, b.rename(columns={"ACT Symbol": "Symbol"})]).dropna()
    L = L[~L["Security Name"].str.contains("Warrant|Unit|Right|Preferred|Notes due|Debenture")]
    L = L[~L["Symbol"].str.contains(r"[\.\$]")]
    cut = r" - | Common Stock| Ordinary Shares| American Depositary| Class [A-Z] | ADS| Depositary"
    L["key"] = L["Security Name"].map(lambda s: norm(re.split(cut, s)[0]))
    L = L[L["key"] != ""]
    counts = L.groupby("key")["Symbol"].nunique()
    L = L[L["key"].map(counts) == 1]
    return dict(zip(L["key"], L["Symbol"]))


def map_sponsors(names: pd.Series, extra_aliases: dict[str, str] | None = None) -> pd.DataFrame:
    listed = listings()
    aliases = pd.read_csv(ROOT / "data" / "sponsor_aliases.csv").fillna("")
    aliases = list(zip(aliases.prefix, aliases.ticker)) + list((extra_aliases or {}).items())
    aliases = sorted(aliases, key=lambda t: -len(t[0]))
    rows = []
    for name in sorted(set(names)):
        key = norm(name)
        ticker, how, rule = "", "unmatched", ""
        for prefix, t in aliases:
            if key == prefix or key.startswith(prefix + " "):
                ticker, how, rule = t, "alias", prefix
                break
        if not ticker and key in listed:
            ticker, how = listed[key], "exact listing name"
        rows.append({"sponsor": name, "normalised": key, "ticker": ticker,
                     "matched_by": how, "alias_rule": rule})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ holdout ----
# Approvals from before the main sample, used once to test the post-approval drift found
# in 2012-2026 (see holdout.py). Fixed on 2026-11-18, before any holdout return was computed.
HOLDOUT_YEARS = (2002, 2011)

# Drug developers that were listed in 2002-2011 but have since been acquired or delisted, so
# their names are not in today's listings. Prefix of the normalised Drugs@FDA sponsor name ->
# ticker at the time. CRSP's security name is checked against these after download.
HOLDOUT_ALIASES = {
    "CUBIST": "CBST", "SALIX": "SLXP", "IMCLONE": "IMCL", "OSI": "OSIP",
    "HUMAN GENOME SCIENCES": "HGSI", "AUXILIUM": "AUXL", "SUCAMPO": "SCMP", "VIVUS": "VVUS",
    "CEPHALON": "CEPH", "SEATTLE GENETICS": "SGEN", "BIOMARIN": "BMRN", "ALLERGAN": "AGN",
    "FOREST LABORATORIES": "FRX", "EMERGENT": "EBS", "AKORN": "AKRX", "HORIZON PHARMACEUTICALS": "HZNP",
    "VICURON": "MICU", "EURAND": "EURX", "SCHERING": "SGP", "GENENTECH": "DNA", "GILEAD": "GILD",
    "LILLY": "LLY", "PHARMACIA": "PHA", "CENTOCOR": "JNJ",
}


def build_holdout() -> pd.DataFrame:
    """Novel approvals dated 2002-2011, matched to tickers -> data/events_holdout.csv.

    Drugs@FDA names each application's current holder, which for an old approval is often a
    later buyer of the drug. Holdout events are therefore used only when the company's own SEC
    filing confirms the approval (holdout.py); this step only proposes candidates."""
    fda = approval_events().dropna(subset=["event_date"])
    lo, hi = HOLDOUT_YEARS
    fda = fda[fda.event_date.dt.year.between(lo, hi)]
    funnel = [(f"Novel approvals dated {lo}-{hi}", len(fda))]
    smap = map_sponsors(fda.sponsor, extra_aliases=HOLDOUT_ALIASES)
    fda = fda.merge(smap[["sponsor", "ticker", "alias_rule"]], on="sponsor", how="left")
    for rule, (closed, buyer) in ACQUIRED.items():
        fda.loc[(fda.alias_rule == rule) & (fda.event_date >= closed), "ticker"] = buyer
    fda = fda[fda.ticker != ""].drop(columns="alias_rule")
    funnel.append(("Sponsor matched to a ticker", len(fda)))
    fda = fda.sort_values("event_date").drop_duplicates(["ticker", "event_date", "outcome"])
    fda["large_pharma"] = fda.ticker.isin(LARGE_PHARMA)
    cols = ["ticker", "sponsor", "drug", "event_date", "outcome", "large_pharma", "priority_review",
            "application", "source", "source_ref"]
    fda = fda[cols].reset_index(drop=True)
    fda.to_csv(ROOT / "data" / "events_holdout.csv", index=False)
    tickers = sorted(fda.ticker.unique())
    (ROOT / "data" / "crsp_holdout_ticker_list.txt").write_text("\n".join(tickers) + "\n")
    out = ROOT / "output" / "holdout"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(funnel, columns=["step", "events"]).to_csv(out / "sample_funnel.csv", index=False)
    return fda


# ---------------------------------------------------------------------- main ----
def build(refresh: bool = False) -> pd.DataFrame:
    if refresh or not (RAW / "openfda_crl.json").exists():
        fetch_raw()

    fda = pd.concat([crl_events(), approval_events()], ignore_index=True)
    fda = fda.dropna(subset=["event_date"])
    funnel = [("FDA decisions downloaded (CRLs + novel approvals)", len(fda),
               (fda.outcome == "crl").sum(), (fda.outcome == "approval").sum())]
    smap = map_sponsors(fda.sponsor)
    smap.to_csv(ROOT / "data" / "sponsor_ticker_map.csv", index=False)
    fda = fda.merge(smap[["sponsor", "ticker", "alias_rule"]], on="sponsor", how="left")
    for (rule, ticker), start in VALID_FROM.items():
        too_early = (fda.alias_rule == rule) & (fda.ticker == ticker) & (fda.event_date < start)
        fda.loc[too_early, "ticker"] = ""
    for rule, (closed, buyer) in ACQUIRED.items():
        fda.loc[(fda.alias_rule == rule) & (fda.event_date >= closed), "ticker"] = buyer
    # Every novel approval the same ticker ever received (any year), for prior_approvals below.
    history = fda[(fda.outcome == "approval") & (fda.ticker != "")][["ticker", "event_date"]]

    fda = fda[fda.event_date.dt.year >= FIRST_YEAR]
    funnel.append((f"dated {FIRST_YEAR} or later", len(fda),
                   (fda.outcome == "crl").sum(), (fda.outcome == "approval").sum()))
    fda = fda[fda.ticker != ""].drop(columns="alias_rule")
    funnel.append(("sponsor matched to a US-listed ticker", len(fda),
                   (fda.outcome == "crl").sum(), (fda.outcome == "approval").sum()))

    manual = pd.read_csv(ROOT / "data" / "events_manual.csv", parse_dates=["event_date"])
    manual = manual.rename(columns={"company": "sponsor"})
    manual["source"], manual["source_ref"] = "manual (company press release)", manual["notes"]
    manual["original_application"] = True

    # One row per ticker/outcome/date. An FDA record wins over a manual one when both
    # describe the same decision (same ticker and outcome, dates within 5 calendar days).
    fda = (fda.sort_values(["original_application", "event_date"], ascending=[False, True])
              .drop_duplicates(["ticker", "event_date", "outcome"]))
    keep_manual, checks = [], []
    for _, m in manual.iterrows():
        near = fda[(fda.ticker == m.ticker) & (fda.outcome == m.outcome)
                   & ((fda.event_date - m.event_date).abs() <= pd.Timedelta(days=5))]
        if near.empty:
            keep_manual.append(m)
        else:
            checks.append({"ticker": m.ticker, "drug": m.drug, "manual_date": m.event_date.date(),
                           "fda_date": near.event_date.iloc[0].date(),
                           "days_apart": int((near.event_date.iloc[0] - m.event_date).days)})
    pd.DataFrame(checks).to_csv(ROOT / "output" / "manual_date_check.csv", index=False)
    events = pd.concat([fda, pd.DataFrame(keep_manual)], ignore_index=True)
    events["large_pharma"] = events.ticker.isin(LARGE_PHARMA)
    # Novel approvals (FDA records plus the hand-collected ones) the company already had
    # before this decision. Zero means no approved novel drug yet under this ticker.
    history = pd.concat([history, events.loc[events.outcome == "approval", ["ticker", "event_date"]]])
    history = history.drop_duplicates()
    by_ticker = {t: g.event_date.sort_values().to_numpy() for t, g in history.groupby("ticker")}
    events["prior_approvals"] = [
        int((by_ticker.get(t, pd.Series(dtype="datetime64[ns]").to_numpy()) < d.to_datetime64()).sum())
        for t, d in zip(events.ticker, events.event_date)]
    events["priority_review"] = events.get("priority_review").fillna(False).astype(bool)
    # Why the FDA said no, read from the letter text (src/crl_reasons.py).
    from src.crl_reasons import build as build_reasons
    reasons = build_reasons()[["source_ref", "event_date", "reason"]].rename(columns={"reason": "crl_reason"})
    events = events.merge(reasons, on=["source_ref", "event_date"], how="left")
    events.loc[events.outcome != "crl", "crl_reason"] = None
    cols = ["ticker", "sponsor", "drug", "event_date", "outcome", "large_pharma",
            "original_application", "priority_review", "prior_approvals", "crl_reason", "application",
            "source", "source_ref"]
    events = events[cols].sort_values(["event_date", "ticker"]).reset_index(drop=True)
    funnel.append(("after de-duplication, plus hand-collected events", len(events),
                   (events.outcome == "crl").sum(), (events.outcome == "approval").sum()))

    (ROOT / "output").mkdir(exist_ok=True)
    events.to_csv(ROOT / "data" / "events.csv", index=False)
    pd.DataFrame(funnel, columns=["step", "events", "crl", "approval"]).to_csv(
        ROOT / "output" / "sample_funnel.csv", index=False)
    return events


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download raw FDA files")
    ap.add_argument("--holdout", action="store_true", help="build the 2002-2011 holdout candidates instead")
    args = ap.parse_args()
    if args.holdout:
        h = build_holdout()
        print(f"{len(h)} holdout candidates, {h.ticker.nunique()} tickers -> data/events_holdout.csv")
        print(h.groupby("large_pharma").size().to_string())
        raise SystemExit
    ev = build(args.refresh)
    print(pd.read_csv(ROOT / "output" / "sample_funnel.csv").to_string(index=False))
    print(f"\n{len(ev)} events, {ev.ticker.nunique()} tickers -> data/events.csv")
    print(ev.groupby(["outcome", "large_pharma"]).size().to_string())
