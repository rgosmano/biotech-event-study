"""Pre-registered out-of-sample test of the post-approval drift.

    python drift_test.py            # runs the test on approvals after the cutoff, when enough exist

Registered 2026-11-18, before any approval after the cutoff was looked at. Do not change the
rules below after that date; if they must change, record why in the commit message.

Background. In the 2012-2026 sample, small and mid-cap drug developers' stocks rise on an FDA
approval and then give back 4.2% over trading days +4 to +20 (n = 196). The pattern was noted
as "not robust" on the first sample, then strengthened when acquired and delisted companies
were added from CRSP. It could still be a chance finding, so it is tested on new data.

Rules (fixed):
  * Sample: novel approvals (Drugs@FDA original NDA type 1 or BLA) with an FDA decision date
    after CUTOFF, built with src/build_events.py and priced with run.py's code unchanged.
  * Small and mid-cap sponsors only (not on src.build_events.LARGE_PHARMA), and confirmed by
    the company's own 8-K or 6-K (src/announcements.py), because Drugs@FDA can name a later
    owner of the drug.
  * Measure: CAR[+4,+20], market model against XBI, estimation window -250 to -30.
  * Hypothesis: the mean is negative. Primary test: BMP standardised test, one-sided, 5% level.
  * When: once MIN_EVENTS confirmed approvals exist (about 80% power to detect a 4.2% drift,
    given the 16.7% standard deviation in the original sample), or at REVIEW_DATE, whichever
    comes first. One test, no interim looks.
  * Reading: "replicated" if the mean is negative and one-sided p < 0.05; "contradicted" if the
    mean is zero or positive; otherwise "inconclusive".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).parent
CUTOFF = pd.Timestamp("2026-11-18")
MIN_EVENTS = 99
REVIEW_DATE = pd.Timestamp("2031-12-31")
WINDOW = "CAR[+4,+20]"


def main():
    r = pd.read_csv(ROOT / "output" / "results_by_event.csv", parse_dates=["event_date"])
    new = r[(r.event_date > CUTOFF) & (r.outcome == "approval") & (r.status == "ok") & ~r.large_pharma]
    if "found" in new:
        new = new[new.found == True]  # noqa: E712
    d = new.dropna(subset=[WINDOW])
    today = pd.Timestamp.today().normalize()
    print(f"{len(d)} confirmed approvals after {CUTOFF.date()} with a complete {WINDOW}.")
    if len(d) < MIN_EVENTS and today < REVIEW_DATE:
        print(f"Not run: the test waits for {MIN_EVENTS} events or {REVIEW_DATE.date()}.")
        return
    s = d["S" + WINDOW]
    z = s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))
    p = stats.t.cdf(z, len(s) - 1)  # one-sided, H1: mean < 0
    verdict = ("contradicted" if d[WINDOW].mean() >= 0 else "replicated" if p < 0.05 else "inconclusive")
    print(f"mean {d[WINDOW].mean():+.2%}, BMP z = {z:.2f}, one-sided p = {p:.4f}: {verdict}")


if __name__ == "__main__":
    main()
