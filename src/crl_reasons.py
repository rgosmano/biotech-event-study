"""Classify each Complete Response Letter by the kind of deficiency the FDA cited.

    python -m src.crl_reasons     # writes data/crl_reasons.csv

A CRL lists its deficiencies under capitalised section headings ("CLINICAL",
"PRODUCT QUALITY", "FACILITY INSPECTIONS", ...). The headings are read from the
letter text published by openFDA and mapped to three flags:

  clinical        the FDA asked for more or better evidence that the drug works or
                  is safe in patients (clinical, statistical, safety sections)
  manufacturing   product quality, CMC, or a failed facility inspection
  other_science   nonclinical, clinical pharmacology, biopharmaceutics, device,
                  human factors, immunogenicity

and one mutually exclusive `reason` used in the analysis:

  "clinical"            any clinical deficiency (alone or with others)
  "manufacturing only"  manufacturing deficiency and no clinical one
  "other / unclear"     everything else, including letters whose reasons are redacted

Sections every letter carries (labeling, safety update, proprietary name) are not
deficiencies and are ignored. When a letter has no deficiency heading at all, a short
list of phrases in the body is used instead, and `method` records that.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

_UPPER = re.compile(r"[A-Z][A-Z /,&\-\(\)\[\]]{3,69}")
# Newer letters (and all CBER letters) use Title Case headings, so a mixed-case line
# counts only if it is short and starts with one of these words.
_TITLE = re.compile(r"(Clinical|Statistic|Efficacy|Effectiveness|Safety|Nonclinical|Non-clinical|Product Quality|"
                    r"Facilit|Manufactur|Chemistry|CMC\b|Microbi|Biopharm|Human Factors|Device|Immunogenicity|"
                    r"Toxicology|Pharmacology)[A-Za-z /,&\-\(\)\[\]]{0,50}")
_NOT_CLINICAL = re.compile(r"NON-?CLINICAL|CLINICAL PHARMACOLOGY|SAFETY UPDATE|CLINICAL SITE INSPECTIONS?")
_CLINICAL = re.compile(r"CLINICAL|STATISTIC|EFFICACY|EFFECTIVENESS|\bSAFETY\b")
_MANUFACTURING = re.compile(r"PRODUCT QUALITY|FACILIT|MANUFACTUR|\bCMC\b|CHEMISTRY|MICROBI|\bPROCESS\b|"
                            r"DRUG SUBSTANCE|DRUG PRODUCT")
_OTHER = re.compile(r"NON-?CLINICAL|CLINICAL PHARMACOLOGY|BIOPHARMACEUTICS|HUMAN FACTORS|"
                    r"IMMUNOGENICITY|\bDEVICE|DEVICES AND RADIOLOG|TOXICOLOGY")

# Used only when a letter has no deficiency heading (the section is often redacted).
_BODY_CLINICAL = re.compile(
    r"substantial evidence of effectiveness|adequate and well.controlled|additional clinical (trial|study)|"
    r"did not demonstrate|failed to demonstrate|efficacy (has|have) not been|benefit.risk", re.I)
_BODY_MANUFACTURING = re.compile(
    r"facility inspection|manufacturing facilit|form fda.?483|objectionable conditions|"
    r"pre.?approval inspection|drug substance|product quality", re.I)


def body(text: str) -> str:
    """The letter between the salutation and the signature: no address block, no sign-off."""
    t = text or ""
    start = re.search(r"^\s*Dear\b.*$", t, re.M)
    end = re.search(r"^\s*Sincerely", t, re.M)
    return t[start.end() if start else 0: end.start() if end else len(t)]


def headings(text: str) -> list[str]:
    """Stand-alone heading lines of the letter body, upper-cased."""
    out = []
    for line in body(text).split("\n"):
        s = line.strip()
        if _UPPER.fullmatch(s) or (len(s.split()) <= 8 and _TITLE.fullmatch(s)):
            out.append(s.upper())
    return out


def classify(text: str) -> dict:
    heads = headings(text)
    clinical = any(_CLINICAL.search(_NOT_CLINICAL.sub(" ", h)) for h in heads)
    manufacturing = any(_MANUFACTURING.search(h) for h in heads)
    other = any(_OTHER.search(h) for h in heads)
    method = "headings"
    if not (clinical or manufacturing or other):
        method = "body phrases"
        clinical = bool(_BODY_CLINICAL.search(body(text)))
        manufacturing = bool(_BODY_MANUFACTURING.search(body(text)))
        if not (clinical or manufacturing):
            method = "none found"
    reason = "clinical" if clinical else "manufacturing only" if manufacturing else "other / unclear"
    return {"clinical": clinical, "manufacturing": manufacturing, "other_science": other,
            "reason": reason, "method": method}


def build() -> pd.DataFrame:
    """One row per (file name, letter date): one PDF can hold several letters."""
    letters = json.loads((ROOT / "data" / "raw" / "openfda_crl.json").read_text())
    rows = [{"source_ref": x.get("file_name"),
             "event_date": pd.to_datetime(x.get("letter_date"), format="%m/%d/%Y", errors="coerce"),
             "company_name": x.get("company_name"), **classify(x.get("text") or ""),
             "text_chars": len(x.get("text") or "")}
            for x in letters if x.get("letter_type") == "COMPLETE RESPONSE"]
    df = pd.DataFrame(rows).dropna(subset=["event_date"])
    flags = df.groupby(["source_ref", "event_date"], as_index=False).agg(
        company_name=("company_name", "first"), clinical=("clinical", "any"),
        manufacturing=("manufacturing", "any"), other_science=("other_science", "any"),
        method=("method", "first"), text_chars=("text_chars", "max"))
    flags["reason"] = ["clinical" if c else "manufacturing only" if m else "other / unclear"
                       for c, m in zip(flags.clinical, flags.manufacturing)]
    flags.to_csv(ROOT / "data" / "crl_reasons.csv", index=False)
    return flags


if __name__ == "__main__":
    d = build()
    print(f"{len(d)} letters -> data/crl_reasons.csv")
    print(pd.crosstab(d.reason, d.method).to_string())
