"""Checks for the data steps around the event study: letter coding, CRSP loading,
SEC filing timing, and fundamentals. All on small made-up inputs, no network.

    python -m pytest tests            (or)   python tests/test_data_steps.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.announcements import announcement_day, match_event, parse_filing  # noqa: E402
from src.crl_reasons import classify  # noqa: E402
from src.event_study import load_crsp  # noqa: E402
from src.fundamentals import event_fundamentals, split_factor  # noqa: E402
from src.sec_data import clean_text  # noqa: E402

LETTER = """Senior Vice President, Clinical and Regulatory Affairs
Dear Dr. Smith:
We have completed our review.
{sections}
PRESCRIBING INFORMATION
We reserve comment on the proposed labeling.
SAFETY UPDATE
When you respond, include a safety update.
Sincerely,
Division of Clinical Evaluation
"""


def _letter(*sections):
    return LETTER.format(sections="\n".join(f"{s}\n1. Details of the deficiency." for s in sections))


def test_crl_reason_from_headings():
    assert classify(_letter("CLINICAL", "PRODUCT QUALITY"))["reason"] == "clinical"
    assert classify(_letter("PRODUCT QUALITY", "FACILITY INSPECTIONS"))["reason"] == "manufacturing only"
    assert classify(_letter("Clinical and Biostatistics"))["reason"] == "clinical"       # CBER style
    assert classify(_letter("Chemistry, Manufacturing, and Controls"))["reason"] == "manufacturing only"
    assert classify(_letter("NONCLINICAL"))["reason"] == "other / unclear"


def test_crl_reason_ignores_boilerplate_and_address_block():
    # "SAFETY UPDATE", the job title above "Dear" and the sign-off are not deficiencies.
    r = classify(_letter("FACILITY INSPECTIONS", "CLINICAL PHARMACOLOGY", "CLINICAL SITE INSPECTIONS"))
    assert r["clinical"] is False and r["reason"] == "manufacturing only"
    assert classify(_letter())["method"] == "none found"


def test_crl_reason_falls_back_to_body_phrases():
    text = LETTER.format(sections="The data do not provide substantial evidence of effectiveness.")
    r = classify(text)
    assert r["reason"] == "clinical" and r["method"] == "body phrases"


def test_load_crsp_both_formats_and_delisting_return():
    with tempfile.TemporaryDirectory() as tmp:
        legacy = Path(tmp) / "legacy.csv"
        pd.DataFrame({"date": ["2020-01-02", "2020-01-03", "2020-01-03"], "TICKER": ["ABC", "ABC", "XYZ"],
                      "RET": ["0.10", "C", "0.5"], "DLRET": [None, "-0.30", None],
                      "PRC": [-10.0, 9.0, 1.0], "VOL": [100, 200, 5]}).to_csv(legacy, index=False)
        ret, dv = load_crsp(legacy, ["ABC"])
        assert list(ret.columns) == ["ABC"]
        assert ret["ABC"].round(4).tolist() == [0.10, -0.30]          # 'C' + delisting return
        assert dv["ABC"].tolist() == [1000.0, 1800.0]                 # negative price = bid/ask midpoint
        current = Path(tmp) / "v2.csv"
        pd.DataFrame({"DlyCalDt": ["2021-05-03"], "Ticker": ["abc"], "DlyRet": [0.02],
                      "DlyPrc": [5.0], "DlyVol": [10]}).to_csv(current, index=False)
        ret2, _ = load_crsp(current, ["ABC"])
        assert ret2["ABC"].iloc[0] == 0.02


def test_load_crsp_picks_the_security_that_traded_under_the_ticker_at_the_event():
    # "RDUS" was one company until 2022, then a different one from 2023 (a reused ticker).
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "ciz.csv"
        pd.DataFrame({"PERMNO": [1, 1, 2, 2, 3], "SecurityNm": ["RADIUS", "RADIUS", "STEEL", "STEEL", "OTHER"],
                      "Ticker": ["RDUS", "RDUS", "RDUS", "RDUS", "ZZZ"],
                      "DlyCalDt": ["2021-03-01", "2021-03-02", "2023-09-01", "2023-09-05", "2021-03-01"],
                      "DlyRet": [0.01, 0.02, 0.50, 0.60, 0.9], "DlyPrc": [10, 10, 5, 5, 1],
                      "DlyVol": [100, 100, 100, 100, 1]}).to_csv(f, index=False)
        events = pd.DataFrame({"ticker": ["RDUS"], "event_date": pd.to_datetime(["2021-03-01"])})
        audit = Path(tmp) / "audit.csv"
        ret, _ = load_crsp(f, ["RDUS"], events, audit=audit)
        assert ret["RDUS"].dropna().tolist() == [0.01, 0.02]          # the steel company is left out
        a = pd.read_csv(audit)
        assert a.permno.tolist() == [1] and a.crsp_name.tolist() == ["RADIUS"] and bool(a.used.iloc[0])
        late = pd.DataFrame({"ticker": ["RDUS"], "event_date": pd.to_datetime(["2019-01-01"])})
        assert "RDUS" not in load_crsp(f, ["RDUS"], late)[0].columns   # no security traded as RDUS then


def test_announcement_day_rules():
    cal = pd.bdate_range("2024-03-11", "2024-03-22")   # Mon 11th .. Fri 22nd
    assert announcement_day(pd.Timestamp("2024-03-14 07:05"), cal) == pd.Timestamp("2024-03-14")   # pre-market
    assert announcement_day(pd.Timestamp("2024-03-14 15:59"), cal) == pd.Timestamp("2024-03-14")
    assert announcement_day(pd.Timestamp("2024-03-14 16:05"), cal) == pd.Timestamp("2024-03-15")   # after close
    assert announcement_day(pd.Timestamp("2024-03-15 17:30"), cal) == pd.Timestamp("2024-03-18")   # Friday night
    assert announcement_day(pd.Timestamp("2024-03-16 10:00"), cal) == pd.Timestamp("2024-03-18")   # Saturday
    assert announcement_day(pd.Timestamp("2024-03-22 18:00"), cal) is None                          # off the calendar


def test_match_event_takes_first_filing_that_mentions_the_decision():
    texts = {
        "a-1": "ACCEPTED_ET=20240313080000\nThe Company announced quarterly results.",
        "a-2": "ACCEPTED_ET=20240314163000\nThe Company received a Complete Response Letter from the FDA.",
        "a-3": "ACCEPTED_ET=20240318090000\nFollowing the complete response letter, a conference call was held.",
    }
    cands = pd.DataFrame({"accession": list(texts), "form": "8-K", "items": "8.01",
                          "filing_date": pd.to_datetime(["2024-03-13", "2024-03-14", "2024-03-18"])})
    hit = match_event(cands, "crl", texts.get)
    assert hit["found"] and hit["accession"] == "a-2" and hit["n_candidates"] == 3
    assert hit["accepted_et"] == pd.Timestamp("2024-03-14 16:30")
    assert match_event(cands, "approval", texts.get)["found"] is False
    ok = {"b-1": "ACCEPTED_ET=20240314070000\nThe U.S. Food and Drug Administration (FDA) has approved DRUGX."}
    one = pd.DataFrame({"accession": ["b-1"], "form": "8-K", "items": "8.01",
                        "filing_date": pd.to_datetime(["2024-03-14"])})
    assert match_event(one, "approval", ok.get)["found"]
    assert parse_filing("no header here")[0] is None


def test_clean_text_drops_tags_and_binary_attachments():
    raw = ("<SEC-HEADER><ACCEPTANCE-DATETIME>20240314163000</SEC-HEADER><DOCUMENT><TYPE>8-K<TEXT><p>FDA&nbsp;issued a "
           "<b>Complete Response</b> Letter</p></TEXT></DOCUMENT><DOCUMENT><TYPE>GRAPHIC<TEXT>begin 644 logo.jpg "
           "M_]C_X</TEXT></DOCUMENT>")
    out = clean_text(raw)
    assert "Complete Response Letter" in out and "logo.jpg" not in out and "<" not in out


def test_split_factor_and_market_cap():
    splits = pd.Series([0.1, 2.0], index=pd.to_datetime(["2021-06-01", "2023-01-10"]))
    assert split_factor(splits, pd.Timestamp("2020-01-01")) == 0.2
    assert split_factor(splits, pd.Timestamp("2022-01-01")) == 2.0
    assert split_factor(splits, pd.Timestamp("2024-01-01")) == 1.0
    assert split_factor(None, pd.Timestamp("2024-01-01")) == 1.0
    facts = {
        # 100m shares on the cover page before a 1-for-10 reverse split; price is on today's basis.
        "EntityCommonStockSharesOutstanding": [
            {"end": "2021-02-20", "filed": "2021-03-01", "val": 100e6},
            {"end": "2021-08-01", "filed": "2021-08-10", "val": 11e6}],          # filed after the event: ignored
        "CashAndCashEquivalentsAtCarryingValue": [{"end": "2020-12-31", "filed": "2021-03-01", "val": 40e6}],
        "ShortTermInvestments": [{"end": "2020-12-31", "filed": "2021-03-01", "val": 20e6}],
        "NetCashProvidedByUsedInOperatingActivities": [
            {"start": "2020-01-01", "end": "2020-12-31", "filed": "2021-03-01", "val": -30e6},
            {"start": "2020-01-01", "end": "2020-03-31", "filed": "2020-05-01", "val": -5e6}],  # a quarter: ignored
    }
    only_reverse = pd.Series([0.1], index=pd.to_datetime(["2021-06-01"]))
    f = event_fundamentals(facts, pd.Timestamp("2021-05-01"), price_before=20.0, splits=only_reverse)
    assert f["shares_outstanding"] == 100e6
    assert np.isclose(f["market_cap"], 100e6 * 0.1 * 20.0)        # = $200m: 100m old shares at $2 each
    assert f["cash"] == 60e6 and f["annual_burn"] == 30e6 and f["runway_years"] == 2.0
    profitable = dict(facts, NetCashProvidedByUsedInOperatingActivities=[
        {"start": "2020-01-01", "end": "2020-12-31", "filed": "2021-03-01", "val": 5e6}])
    assert event_fundamentals(profitable, pd.Timestamp("2021-05-01"), 20.0, None)["runway_years"] == 5.0
    assert np.isnan(event_fundamentals({}, pd.Timestamp("2021-05-01"), 20.0, None)["market_cap"])


def test_find_delisted_ciks_picks_the_filer_active_around_the_event():
    import json
    import src.sec_data as sd
    with tempfile.TemporaryDirectory() as tmp:
        root, sec = Path(tmp), Path(tmp) / "raw"
        (root / "data").mkdir(); (root / "output").mkdir(); (sec / "submissions").mkdir(parents=True)
        # Two filers share the name: an old shell (CIK 1) and the real company (CIK 2).
        (sec / "cik-lookup-data.txt").write_text("OLDCO PHARMA INC:0000000001:\nOLDCO PHARMACEUTICALS INC.:0000000002:\n"
                                                  "OTHER CO:0000000003:\nSTATECO INC /DE/:0000000004:\n",
                                                  encoding="latin-1")

        def sub(name, dates):
            n = len(dates)
            return {"name": name, "filings": {"files": [], "recent": {
                "form": ["10-Q"] * n, "filingDate": dates, "acceptanceDateTime": [""] * n,
                "accessionNumber": [f"a-{k}" for k in range(n)], "items": [""] * n, "primaryDocument": [""] * n}}}
        (sec / "submissions" / "CIK0000000001.json").write_text(json.dumps(sub("OLDCO PHARMA INC", ["2001-05-01"])))
        (sec / "submissions" / "CIK0000000002.json").write_text(
            json.dumps(sub("OLDCO PHARMACEUTICALS INC", ["2017-02-01", "2017-05-01", "2017-08-01"])))
        events = pd.DataFrame({"ticker": ["OLDC", "LIVE"], "sponsor": ["Oldco Pharmaceuticals, Inc.", "Live Co"],
                               "event_date": pd.to_datetime(["2017-06-15", "2017-06-15"])})
        old_root, old_sec = sd.ROOT, sd.SEC
        sd.ROOT, sd.SEC = root, sec
        try:
            out = sd.find_delisted_ciks(events, current={"LIVE": 99})
        finally:
            sd.ROOT, sd.SEC = old_root, old_sec
        assert out.ticker.tolist() == ["OLDC"]               # only tickers missing from the current list
        assert int(out.cik.iloc[0]) == 2 and out.candidates.iloc[0] == 2
        assert out.filings_near_events.iloc[0] == 3
        sd.SEC = sec
        try:
            assert sd._lookup_names({"STATECO"}) == {"STATECO": {4}}   # state tag in the SEC name
        finally:
            sd.SEC = old_sec


if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for f in tests:
        f()
        print("ok  ", f.__name__)
    print(f"{len(tests)} tests passed")
