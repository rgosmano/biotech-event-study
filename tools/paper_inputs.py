"""Turn the result files in output/ into LaTeX inputs for the paper.

    python tools/paper_inputs.py      (also run by tools/build_paper.py)

Writes paper/generated/numbers.tex (one macro per number quoted in the text) and
paper/generated/tab_*.tex (the tables). The paper never contains a hand-typed result:
re-run run.py, then rebuild the paper, and every number follows.
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
GEN = ROOT / "paper" / "generated"
sys.path.insert(0, str(ROOT))

P = "CAR[0,+3]"


# ------------------------------------------------------------------ formatting ----
def tex_esc(s) -> str:
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
    return "".join(rep.get(c, c) for c in str(s))


def neg(text: str) -> str:
    """Typeset a leading minus sign as a real minus."""
    return text.replace("-", r"\ensuremath{-}", 1) if text.startswith("-") else text


def pct(v, signed=True, digits=1) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    s = f"{v * 100:+.{digits}f}" if signed else f"{v * 100:.{digits}f}"
    return neg(s) + r"\%"


def num(v, digits=2) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    return neg(f"{v:.{digits}f}")


def pval(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    return r"$<$0.001" if v < 0.001 else f"{v:.3f}"


def count(v) -> str:
    return f"{int(v):,}".replace(",", "{,}")


def points(v) -> str:
    """A coefficient on CAR (a return) as percentage points, unsigned."""
    return f"{abs(v) * 100:.0f}"


# ------------------------------------------------------------------ inputs ----
def read(name):
    return pd.read_csv(OUT / name)


summary = read("summary.csv")
rob = read("robustness.csv")
asym = read("asymmetry.csv")
reg = read("regression.csv")
prior = read("prior_approval_split.csv")
timing = read("timing.csv")
reason = read("crl_reason_split.csv")
reason_test = read("crl_reason_test.csv")
reason_reg = read("crl_reason_regression.csv")
funnel = read("sample_funnel.csv")
res = read("results_by_event.csv")
surv = read("survivorship.csv")
filing_timing = read("filing_timing.csv")
filing_car = read("filing_car.csv")
disc = read("crl_disclosure.csv")
f_cov = read("fundamentals_coverage.csv")
f_reg = read("fundamentals_regression.csv")
mcap = read("market_cap_terciles.csv")
matches = read("crsp_matches.csv")

ok = res[(res.status == "ok") & res.outcome.isin(["approval", "crl"])]
sm = ok[~ok.large_pharma]


def srow(sample, outcome, window):
    return summary[(summary["sample"] == sample) & (summary.outcome == outcome) & (summary.window == window)].iloc[0]


def rrow(check, outcome):
    return rob[rob.check.str.startswith(check) & (rob.outcome == outcome)].iloc[0]


macros: dict[str, str] = {}


def m(name: str, value: str):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    macros[name] = value


# sample
f = funnel.set_index("step")
m("NFdaDecisions", count(funnel.events.iloc[0]))
m("NFdaCrl", count(funnel.crl.iloc[0]))
m("NFdaApproval", count(funnel.approval.iloc[0]))
m("NMain", count(len(sm)))
m("NMainCrl", count((sm.outcome == "crl").sum()))
m("NMainAppr", count((sm.outcome == "approval").sum()))
m("NCompanies", count(sm.ticker.nunique()))
m("NLargeEvents", count(ok.large_pharma.sum()))
m("NLargeCos", count(ok[ok.large_pharma].ticker.nunique()))
m("NUnpriced", count((res.status != "ok").sum()))
used = matches[matches.used == True]  # noqa: E712
m("NCrspMatched", count(len(used)))
m("NCrspStocks", count(used.ticker.nunique()))
from src.build_events import ACQUIRED  # noqa: E402
m("NAcquisitions", count(len(ACQUIRED)))
m("FirstYear", str(pd.to_datetime(sm.event_date).dt.year.min()))
m("LastYear", str(pd.to_datetime(sm.event_date).dt.year.max()))

# headline
for tag, outcome in (("Appr", "approval"), ("Crl", "crl")):
    r = srow("small/mid-cap", outcome, P)
    m(f"{tag}Mean", pct(r.mean_car)); m(f"{tag}Med", pct(r.median_car))
    m(f"{tag}T", num(r.t_stat)); m(f"{tag}BMP", num(r.bmp_z))
    m(f"{tag}CIlo", pct(r.ci95_low)); m(f"{tag}CIhi", pct(r.ci95_high))
    m(f"{tag}N", count(r.n))
    u = srow("small/mid-cap", outcome, "CAR[-10,-1]")
    m(f"{tag}Runup", pct(u.mean_car)); m(f"{tag}RunupT", num(u.t_stat))
    m(f"{tag}RunupPbmp", pval(u.p_bmp)); m(f"{tag}RunupPwil", pval(u.p_wilcoxon))
    d = srow("small/mid-cap", outcome, "CAR[+4,+20]")
    m(f"{tag}Drift", pct(d.mean_car)); m(f"{tag}DriftT", num(d.t_stat)); m(f"{tag}DriftPt", pval(d.p_ttest))
    m(f"{tag}DriftZ", num(d.bmp_z)); m(f"{tag}DriftPbmp", pval(d.p_bmp)); m(f"{tag}DriftPwil", pval(d.p_wilcoxon))
    m(f"{tag}DriftCIlo", pct(d.ci95_low)); m(f"{tag}DriftCIhi", pct(d.ci95_high))
    lg = srow("large pharma", outcome, P)
    m(f"Large{tag}", pct(lg.mean_car)); m(f"Large{tag}T", num(lg.t_stat)); m(f"Large{tag}N", count(lg.n))
    pl = rrow("PLACEBO", outcome)
    m(f"Placebo{tag}", pct(pl.mean_car)); m(f"Placebo{tag}T", num(pl.t_stat))
    bh = rrow("Buy-and-hold", outcome)
    m(f"Bhar{tag}", pct(bh.mean_car)); m(f"Bhar{tag}T", num(bh.t_stat))
    nar = rrow("Narrow window", outcome)
    m(f"Narrow{tag}", pct(nar.mean_car))

appr_mean = srow("small/mid-cap", "approval", P).mean_car
crl_mean = srow("small/mid-cap", "crl", P).mean_car
m("AsymRatio", f"{abs(crl_mean) / appr_mean:.1f}")
a0 = asym.iloc[0]
m("AsymT", num(a0.stat)); m("AsymP", pval(a0.p)); m("AsymMWp", pval(asym.iloc[1].p))
crl_cars = sm[sm.outcome == "crl"][P]
m("CrlShareBelowTen", f"{(crl_cars < -0.10).mean() * 100:.0f}\\%")
m("CrlSharePositive", f"{(crl_cars > 0).mean() * 100:.0f}\\%")
m("CrlShareRecent", f"{(pd.to_datetime(sm[sm.outcome == 'crl'].event_date).dt.year >= 2020).mean() * 100:.0f}\\%")
worst = sm.loc[sm[P].idxmin()]
m("WorstCar", pct(worst[P])); m("WorstBhar", pct(worst["BHAR[0,+3]"]))
m("WorstName", tex_esc(worst.sponsor.title()) if isinstance(worst.sponsor, str) else tex_esc(worst.ticker))

# prior approval
pp = prior.set_index(["outcome", "company"])
for tag, outcome in (("Crl", "crl"), ("Appr", "approval")):
    a = pp.loc[(outcome, "no prior approval")]; b = pp.loc[(outcome, "has a prior approval")]
    m(f"{tag}NoPrior", pct(a.mean_car)); m(f"{tag}NoPriorN", count(a.n)); m(f"{tag}NoPriorT", num(a.t_stat))
    m(f"{tag}Prior", pct(b.mean_car)); m(f"{tag}PriorN", count(b.n)); m(f"{tag}PriorT", num(b.t_stat))
rg = reg.set_index(["outcome", "term"])
m("PriorCoef", points(rg.loc[("crl", "has_prior_approval")].coef))
m("PriorT", num(rg.loc[("crl", "has_prior_approval")].t)); m("PriorP", pval(rg.loc[("crl", "has_prior_approval")].p))
m("VolumeT", num(rg.loc[("crl", "log10_dollar_volume")].t))
m("ApprPriorRegT", num(rg.loc[("approval", "has_prior_approval")].t))

# FDA reason
rs = reason.set_index(["fda_reason", "company"])
for tag, label in (("Clin", "clinical"), ("Mfg", "manufacturing only")):
    a = rs.loc[(label, "all companies")]
    m(f"{tag}Mean", pct(a.mean_car)); m(f"{tag}N", count(a.n))
    m(f"{tag}NoPrior", pct(rs.loc[(label, "no prior approval")].mean_car))
    m(f"{tag}NoPriorN", count(rs.loc[(label, "no prior approval")].n))
    m(f"{tag}Prior", pct(rs.loc[(label, "has a prior approval")].mean_car))
m("ReasonGap", points(rs.loc[("clinical", "all companies")].mean_car - rs.loc[("manufacturing only", "all companies")].mean_car))
m("ReasonWelchT", num(reason_test.iloc[0].stat)); m("ReasonP", pval(reason_test.iloc[0].p))
m("ReasonMWp", pval(reason_test.iloc[1].p))
rr = reason_reg.set_index("term")
m("ReasonCoefClin", points(rr.loc["clinical_deficiency"].coef)); m("ReasonTClin", num(rr.loc["clinical_deficiency"].t))
m("ReasonPClin", pval(rr.loc["clinical_deficiency"].p))
m("ReasonCoefPrior", points(rr.loc["has_prior_approval"].coef)); m("ReasonTPrior", num(rr.loc["has_prior_approval"].t))
m("ReasonPPrior", pval(rr.loc["has_prior_approval"].p))
m("ReasonRsq", f"{rr.r2.iloc[0]:.2f}"); m("ReasonRegN", count(rr.n.iloc[0]))
cr = pd.read_csv(ROOT / "data" / "crl_reasons.csv")
fda_crl = sm[(sm.outcome == "crl") & (sm.source == "openFDA CRL")].merge(cr, on=["source_ref", "event_date"])
m("NCrlFda", count(len(fda_crl)))
m("NCrlOther", count((fda_crl.reason == "other / unclear").sum()))
m("NCrlHeadings", count((fda_crl.method == "headings").sum()))
m("NCrlBody", count((fda_crl.method == "body phrases").sum()))
m("NCrlManual", count(((sm.outcome == "crl") & sm.source.str.startswith("manual")).sum()))

# timing
tt = timing.set_index(["outcome", "day"])
m("CrlDayOneShare", f"{tt.loc[('crl', 1)].share_with_biggest_move_this_day * 100:.0f}\\%")
m("CrlDayOneAR", pct(tt.loc[("crl", 1)].mean_ar)); m("CrlDayZeroAR", pct(tt.loc[("crl", 0)].mean_ar))

# SEC filings
ft = filing_timing.set_index("outcome"); fc = filing_car.set_index("outcome")
m("NFilingCrl", count(ft.loc["crl"].filing_found)); m("NFilingAppr", count(ft.loc["approval"].filing_found))
m("CrlSameDayShare", tex_esc(ft.loc["crl"].same_day_as_fda))
m("CrlNextDayShare", tex_esc(ft.loc["crl"]["1_day_later"]))
m("CrlTwoDayShare", tex_esc(ft.loc["crl"]["2_days_later"]))
m("CrlFilingCar", pct(fc.loc["crl"]["mean_car_filing[-1,+1]"])); m("CrlFilingCarT", num(fc.loc["crl"].t_stat))
m("CrlFilingDayAR", pct(fc.loc["crl"].mean_ar_filing_day))
m("CrlSameEventsCar", pct(fc.loc["crl"][f"same_events_{P}_from_fda_date"]))
m("ApprFilingCar", pct(fc.loc["approval"]["mean_car_filing[-1,+1]"]))
dd = disc.set_index("disclosure")
filed = dd[dd.index.str.startswith("8-K")].iloc[0]; quiet = dd[dd.index.str.startswith("filings held")].iloc[0]
m("DiscFiled", pct(filed.mean_car)); m("DiscFiledN", count(filed.n))
m("DiscQuiet", pct(quiet.mean_car)); m("DiscQuietN", count(quiet.n))
w = re.search(r"Welch t = (-?[\d.]+), p ([^.]+)", (OUT / "results.md").read_text(encoding="utf-8"))
m("DiscT", neg(w.group(1)) if w else "--")

# survivorship
sv = surv.set_index(["outcome", "price_source"])
for tag, outcome in (("Appr", "approval"), ("Crl", "crl")):
    y = sv.loc[(outcome, "Yahoo (still listed)")]; c = sv.loc[(outcome, "CRSP (later acquired or delisted)")]
    m(f"SurvYahoo{tag}", pct(y.mean_car)); m(f"SurvYahoo{tag}N", count(y.n))
    m(f"SurvCrsp{tag}", pct(c.mean_car)); m(f"SurvCrsp{tag}N", count(c.n)); m(f"SurvP{tag}", pval(c.p_crsp_vs_yahoo))
    m(f"SurvDriftCrsp{tag}", pct(c["mean_drift_+4_+20"])); m(f"SurvDriftYahoo{tag}", pct(y["mean_drift_+4_+20"]))

# market cap and runway
fr = f_reg.set_index(["outcome", "term"])
m("McapT", num(fr.loc[("crl", "log10_market_cap")].t)); m("RunwayT", num(fr.loc[("crl", "runway_years")].t))
m("McapPriorCoef", points(fr.loc[("crl", "has_prior_approval")].coef)); m("McapPriorP", pval(fr.loc[("crl", "has_prior_approval")].p))
m("McapRegN", count(fr.loc[("crl", "const")].n)); m("McapRegNAppr", count(fr.loc[("approval", "const")].n))
mc = mcap[mcap.outcome == "crl"].reset_index(drop=True)
for i, tag in enumerate(("Small", "Mid", "Large")):
    m(f"McapCrl{tag}", pct(mc.loc[i].mean_car))
    v = mc.loc[i].median_market_cap_musd
    m(f"McapCrl{tag}Size", f"\\${v / 1000:.1f}~billion" if v >= 1000 else f"\\${v:.0f}~million")
fcv = f_cov.set_index("outcome")
m("NMcapCrl", count(fcv.loc["crl"].with_market_cap))
m("MarketCapUnderTenAppr", pct(rrow("Market cap under", "approval").mean_car))
m("MarketCapUnderTenCrl", pct(rrow("Market cap under", "crl").mean_car))

# clustering-adjusted tests
cl = read("clustering.csv").set_index(["sample", "outcome", "window"])
for tag, outcome, wdw in (("KpCrl", "crl", P), ("KpAppr", "approval", P), ("KpDrift", "approval", "CAR[+4,+20]")):
    r = cl.loc[("small/mid-cap", outcome, wdw)]
    m(f"{tag}Z", num(r.kp_z)); m(f"{tag}P", pval(r.p_kp))
    m(f"{tag}WeekT", num(r.t_week_clustered)); m(f"{tag}WeekP", pval(r.p_week_clustered))
small = cl.loc["small/mid-cap"]
m("KpMaxCorr", f"{small.avg_correlation.max():.4f}")
m("KpPairsCrl", count(cl.loc[("small/mid-cap", "crl", P)].overlapping_pairs))

# events confirmed by the company's own filing; drift in subsets
conf = rrow("Confirmed by", "approval"); confc = rrow("Confirmed by", "crl")
m("ConfAppr", pct(conf.mean_car)); m("ConfApprN", count(conf.n)); m("ConfCrl", pct(confc.mean_car))
from scipy import stats as _st  # noqa: E402
ca = sm[(sm.outcome == "approval") & (sm.found == True)]["CAR[+4,+20]"].dropna()  # noqa: E712
m("ConfDrift", pct(ca.mean())); m("ConfDriftT", num(_st.ttest_1samp(ca, 0).statistic)); m("ConfDriftN", count(len(ca)))
cr_ = sv.loc[("approval", "CRSP (later acquired or delisted)")]
m("SurvDriftCrspApprT", num(cr_.t_drift)); m("SurvDriftCrspApprP", pval(cr_.p_drift))
m("SurvDriftCrspApprPwil", pval(cr_.p_drift_wilcoxon))
m("SurvDriftCrspApprN", count(sm[(sm.outcome == "approval") & sm.ticker.isin(set(used.ticker))]["CAR[+4,+20]"].notna().sum()))

# forward test and power
import importlib.util as _ilu  # noqa: E402
_spec = _ilu.spec_from_file_location("drift_test", ROOT / "drift_test.py"); _dt = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_dt)
drift_all = sm[sm.outcome == "approval"]["CAR[+4,+20]"].dropna()
m("DriftSD", pct(drift_all.std(), signed=False))
m("ForwardN", count(_dt.MIN_EVENTS)); m("ForwardCutoff", f"{_dt.CUTOFF:%B} {_dt.CUTOFF.day}, {_dt.CUTOFF.year}")
m("ForwardReview", str(_dt.REVIEW_DATE.year))
z80 = _st.norm.ppf(0.95) + _st.norm.ppf(0.80)
m("MdeSixty", pct(z80 * drift_all.std() / np.sqrt(60), signed=False))
m("PowerSixty", f"{_st.norm.cdf(abs(drift_all.mean()) / (drift_all.std() / np.sqrt(60)) - _st.norm.ppf(0.95)) * 100:.0f}\\%")
yrs = pd.to_datetime(sm[sm.outcome == "approval"].event_date).dt.year
m("ApprPerYear", f"{(yrs.between(2020, 2025)).sum() / 6:.0f}")

# ------------------------------------------------------------------ tables ----
def table(rows, header, spec, caption, label, note=None, size=r"\small"):
    lines = [r"\begin{table}[t]", r"\centering", size, rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{spec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r == "MIDRULE" else " & ".join(r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines.append(rf"\par\smallskip\parbox{{\linewidth}}{{\footnotesize {note}}}")
    lines.append(r"\end{table}")
    return "\n".join(lines) + "\n"


tables = {}
WIN = {"CAR[0,+3]": r"$[0,+3]$", "CAR[0,+1]": r"$[0,+1]$", "CAR[-1,+1]": r"$[-1,+1]$",
       "CAR[-10,-1]": r"$[-10,-1]$", "CAR[+4,+20]": r"$[+4,+20]$"}
OUTC = {"approval": "Approval", "crl": "CRL"}

rows = []
for outcome in ("approval", "crl"):
    for wdw in ("CAR[0,+3]", "CAR[-10,-1]", "CAR[+4,+20]"):
        r = srow("small/mid-cap", outcome, wdw)
        rows.append([OUTC[outcome], WIN[wdw], count(r.n), pct(r.mean_car), pct(r.median_car), num(r.t_stat),
                     num(r.bmp_z), f"{pct(r.ci95_low)} to {pct(r.ci95_high)}"])
    if outcome == "approval":
        rows.append("MIDRULE")
tables["tab_main"] = table(
    rows, ["Outcome", "Window", "$n$", "Mean", "Median", "$t$", "BMP $z$", "95\\% CI"], "llrrrrrc",
    "Cumulative abnormal returns around FDA decisions, small and mid-cap sponsors.", "tab:main",
    "Market model against XBI, estimated over trading days $-250$ to $-30$. Day 0 is the first trading day on or "
    "after the FDA decision date. CI: bootstrap, 5{,}000 draws.")

rows = [["All rejections", count(srow("small/mid-cap", "crl", P).n), pct(crl_mean),
         pct(srow("small/mid-cap", "crl", P).median_car), f"{srow('small/mid-cap', 'crl', P).pct_negative * 100:.0f}\\%"]]
for label, outcome in (("No prior novel approval", "no prior approval"), ("Has a prior novel approval", "has a prior approval")):
    r = pp.loc[("crl", outcome)]
    sub = sm[(sm.outcome == "crl") & ((sm.prior_approvals > 0) == (outcome == "has a prior approval"))][P]
    rows.append([r"\quad " + label, count(r.n), pct(r.mean_car), pct(r.median_car), f"{(sub < 0).mean() * 100:.0f}\\%"])
rows.append("MIDRULE")
for label, key in (("Clinical deficiency", "clinical"), ("Manufacturing only", "manufacturing only")):
    for who, comp in (("", "all companies"), (r"\quad no prior approval", "no prior approval"), (r"\quad has a prior approval", "has a prior approval")):
        r = rs.loc[(key, comp)]
        rows.append([label if not who else who, count(r.n), pct(r.mean_car), pct(r.median_car),
                     f"{r.share_negative * 100:.0f}\\%"])
tables["tab_crl"] = table(
    rows, ["Rejections", "$n$", "Mean CAR$[0,+3]$", "Median", "Negative"], "lrrrr",
    "Who loses on a rejection: by prior approval and by the reason the FDA gave.", "tab:crl",
    "Prior approval: the company already had an approved novel drug (Drugs@FDA) under the same ticker. Reason: "
    "coded from the section headings of the FDA letter (Appendix~\\ref{app:reasons}).")

steps = ["FDA decisions downloaded (CRLs and novel approvals)", "Dated 2012 or later",
         "Sponsor matched to a US-listed ticker", "After de-duplication, plus hand-collected events",
         "With 120+ days of price history (Yahoo, or CRSP if delisted)", r"\textbf{Small/mid-cap sponsors (main sample)}"]
rows = [[s, count(r.events), count(r.crl), count(r.approval)] for s, r in zip(steps, funnel.head(6).itertuples())]
tables["tab_funnel"] = table(rows, ["Step", "Events", "CRLs", "Approvals"], "lrrr",
                             "From FDA records to the estimation sample.", "tab:funnel")

rows = []
for sample in ("small/mid-cap", "large pharma"):
    for outcome in ("approval", "crl"):
        for wdw in ("CAR[0,+3]", "CAR[0,+1]", "CAR[-1,+1]", "CAR[-10,-1]", "CAR[+4,+20]"):
            r = srow(sample, outcome, wdw)
            rows.append([sample.capitalize() if wdw == "CAR[0,+3]" else "", OUTC[outcome] if wdw == "CAR[0,+3]" else "",
                         WIN[wdw], count(r.n), pct(r.mean_car), pct(r.median_car), num(r.t_stat), num(r.bmp_z),
                         pval(r.p_bmp), pval(r.p_wilcoxon)])
        rows.append("MIDRULE")
rows = rows[:-1]
tables["tab_windows"] = table(
    rows, ["Sample", "Outcome", "Window", "$n$", "Mean", "Median", "$t$", "BMP $z$", "$p_{\\text{BMP}}$",
           "$p_{\\text{Wilcoxon}}$"], "lllrrrrrrr",
    "All event windows, main sample and large-pharma control group.", "tab:windows", size=r"\footnotesize")

rows = []
for check in rob.check.unique():
    a = rob[(rob.check == check) & (rob.outcome == "approval")].iloc[0]
    c = rob[(rob.check == check) & (rob.outcome == "crl")].iloc[0]
    label = check.replace("PLACEBO: ", "Placebo: ")
    label = tex_esc((lambda x: x[0].upper() + x[1:])(label.replace("Baseline: ", "")) + " (baseline)" if label.startswith("Baseline") else label)
    rows.append([label, pct(a.mean_car), num(a.t_stat), pct(c.mean_car), num(c.t_stat)])
tables["tab_robust"] = table(rows, ["Specification", "Approval", "$t$", "CRL", "$t$"], "lrrrr",
                             f"Robustness of the headline CAR$[0,+3]$, small and mid-cap sponsors.", "tab:robust",
                             size=r"\footnotesize")

rows = []
for day in range(-2, 7):
    a = tt.loc[("approval", day)]; c = tt.loc[("crl", day)]
    sh = c.share_with_biggest_move_this_day
    rows.append([f"{day:+d}" if day else "0", pct(a.mean_ar), pct(c.mean_ar), pct(c.median_ar),
                 "" if pd.isna(sh) else f"{sh * 100:.0f}\\%"])
tables["tab_timing"] = table(rows, ["Day", "Approval mean AR", "CRL mean AR", "CRL median AR", "CRL: biggest move"],
                             "rrrrr", "Abnormal return by trading day relative to the FDA decision date.", "tab:timing",
                             "Last column: share of rejections whose largest absolute move in days 0--5 fell on that day.")

rows = []
for outcome in ("approval", "crl"):
    r = ft.loc[outcome]
    rows.append([OUTC[outcome], count(r.events), count(r.filing_found),
                 tex_esc(f"{r.before_open} / {r.market_hours} / {r.after_close}"), tex_esc(r.same_day_as_fda),
                 tex_esc(r["1_day_later"]), tex_esc(r["2_days_later"]), tex_esc(r["3+_days_later"])])
tables["tab_filing_timing"] = table(
    rows, ["", "Events", "Filing found", "Pre-open / hours / after", "Same day", "+1", "+2", "+3 or more"],
    "lrrcrrrr", "When the company's own 8-K or 6-K reached the market, relative to the FDA's date.",
    "tab:filingtiming", "Trading days between the FDA decision date and the first trading day the filing could "
    "move the price (accepted after 16:00 ET counts for the next day).", size=r"\footnotesize")

rows = []
for outcome in ("approval", "crl"):
    r = fc.loc[outcome]
    rows.append([OUTC[outcome], count(r.n), pct(r.mean_ar_filing_day), pct(r["mean_car_filing[-1,+1]"]),
                 pct(r["median_car_filing[-1,+1]"]), num(r.t_stat), num(r.bmp_z),
                 pct(r[f"same_events_{P}_from_fda_date"])])
tables["tab_filing_car"] = table(
    rows, ["", "$n$", "AR, filing day", "CAR$[-1,+1]$", "Median", "$t$", "BMP $z$", "FDA-dated CAR$[0,+3]$"],
    "lrrrrrrr", "Abnormal returns anchored on the day the company's filing reached the market.", "tab:filingcar",
    "Last column: the same events measured from the FDA decision date.", size=r"\footnotesize")

rows = []
for label, r in dd.iterrows():
    rows.append([tex_esc(label[0].upper() + label[1:]), count(r.n), pct(r.mean_car), pct(r.median_car), tex_esc(r.share_negative),
                 tex_esc(r.share_within_5pct)])
tables["tab_disclosure"] = table(rows, ["Rejections", "$n$", "Mean", "Median", "Negative", "Within $\\pm$5\\%"],
                                 "p{5.2cm}rrrrr", "Rejections by whether the company filed about the letter "
                                 "(CAR$[0,+3]$ from the FDA date).", "tab:disclosure", size=r"\footnotesize")

rows = []
for outcome in ("approval", "crl"):
    for r in mcap[mcap.outcome == outcome].itertuples():
        rows.append([OUTC[outcome] if r.market_cap_tercile == "smallest third" else "", tex_esc(r.market_cap_tercile.capitalize()),
                     count(r.n), f"{r.median_market_cap_musd:,.0f}".replace(",", "{,}"), pct(r.mean_car),
                     pct(r.median_car), num(r.t_stat)])
    if outcome == "approval":
        rows.append("MIDRULE")
tables["tab_mcap"] = table(rows, ["", "Market cap", "$n$", "Median (\\$m)", "Mean", "Median", "$t$"], "llrrrrr",
                           "Reaction by market capitalisation the day before the decision.", "tab:mcap",
                           size=r"\footnotesize")

TERM = {"const": "Constant", "has_prior_approval": "Has a prior approval", "log10_market_cap": "log$_{10}$ market cap",
        "runway_years": "Cash runway (years)", "priority_review": "Priority review",
        "clinical_deficiency": "Clinical deficiency", "log10_dollar_volume": "log$_{10}$ dollar volume"}


def reg_rows(df, outcome=None):
    d = df if outcome is None else df[df.outcome == outcome]
    return [[TERM.get(r.term, tex_esc(r.term)), num(r.coef), num(r.se), num(r.t), pval(r.p)] for r in d.itertuples()]


rows = reg_rows(f_reg, "crl") + ["MIDRULE"] + reg_rows(f_reg, "approval")
note = (f"OLS of CAR$[0,+3]$ with standard errors clustered by company. Top: rejections "
        f"($n={count(fr.loc[('crl', 'const')].n)}$, $R^2={fr.loc[('crl', 'const')].r2:.2f}$). Bottom: approvals "
        f"($n={count(fr.loc[('approval', 'const')].n)}$, $R^2={fr.loc[('approval', 'const')].r2:.2f}$). "
        "Market cap and runway are centred.")
tables["tab_mcap_reg"] = table(rows, ["Term", "Coef.", "SE", "$t$", "$p$"], "lrrrr",
                               "What explains the size of the reaction, with SEC fundamentals.", "tab:mcapreg", note,
                               size=r"\footnotesize")

rows = reg_rows(reason_reg)
tables["tab_reason_reg"] = table(
    rows, ["Term", "Coef.", "SE", "$t$", "$p$"], "lrrrr", "Rejection CAR$[0,+3]$ on the FDA's reason.", "tab:reasonreg",
    f"OLS, standard errors clustered by company; $n={count(rr.n.iloc[0])}$ rejections at "
    f"{count(rr.companies.iloc[0])} companies, $R^2={rr.r2.iloc[0]:.2f}$.", size=r"\footnotesize")

rows = []
for outcome in ("approval", "crl"):
    for r in surv[surv.outcome == outcome].itertuples():
        rows.append([OUTC[outcome] if r.price_source.startswith("Yahoo") else "", tex_esc(r.price_source.replace("all", "All")),
                     count(r.n), pct(r.mean_car), pct(r.median_car), pct(getattr(r, "_8")), num(r.t_drift)])
    rows.append("MIDRULE")
rows = rows[:-1]
tables["tab_surv"] = table(rows, ["", "Price source", "$n$", "Mean CAR$[0,+3]$", "Median", "CAR$[+4,+20]$", "$t$"],
                           "llrrrrr", "Companies still listed against companies later acquired or delisted.",
                           "tab:surv", f"Welch $p$ for the difference: approvals {pval(sv.loc[('approval', 'all')].p_crsp_vs_yahoo)}, "
                           f"rejections {pval(sv.loc[('crl', 'all')].p_crsp_vs_yahoo)}.", size=r"\footnotesize")

ext = sm.dropna(subset=[P]).sort_values(P)
rows = []
for r in pd.concat([ext.head(8), ext.tail(8)]).itertuples():
    drug = r.drug if isinstance(r.drug, str) and not r.drug.startswith(("NDA", "BLA", "BL ")) else r.application
    rows.append([tex_esc(r.ticker), tex_esc(str(drug)[:34]), str(r.day0), OUTC[r.outcome], pct(getattr(r, "_" + str(list(ext.columns).index(P) + 1)))])
tables["tab_extremes"] = table(rows, ["Ticker", "Drug or application", "Day 0", "Outcome", "CAR$[0,+3]$"], "llllr",
                               "The eight largest moves in each direction.", "tab:extremes", size=r"\footnotesize")

rows = []
for sample in ("small/mid-cap", "large pharma"):
    for outcome in ("approval", "crl"):
        for wdw in ("CAR[0,+3]", "CAR[-10,-1]", "CAR[+4,+20]"):
            r = cl.loc[(sample, outcome, wdw)]
            rows.append([sample.capitalize() if (outcome, wdw) == ("approval", "CAR[0,+3]") else "",
                         OUTC[outcome] if wdw == "CAR[0,+3]" else "", WIN[wdw], count(r.n), count(r.overlapping_pairs),
                         f"{r.avg_correlation:.4f}", num(r.bmp_z), num(r.kp_z), pval(r.p_kp), num(r.t_week_clustered),
                         pval(r.p_week_clustered)])
    rows.append("MIDRULE")
rows = rows[:-1]
tables["tab_clustering"] = table(
    rows, ["Sample", "", "Window", "$n$", "Overlaps", r"$\bar\rho$", "BMP $z$", "KP $z$", r"$p_{\text{KP}}$",
           "Week $t$", "$p$"], "lllrrrrrrrr",
    "Tests allowing for decisions on nearby dates.", "tab:clustering",
    r"Overlaps: pairs of events whose windows share trading days. $\bar\rho$: average correlation over all pairs, "
    "from estimation-window residuals of overlapping pairs, weighted by the share of the window they share. KP: "
    "\\citet{kolari2010} adjustment of the BMP $z$. Week $t$: mean CAR with standard errors clustered by the calendar "
    "week of day 0.", size=r"\footnotesize\setlength{\tabcolsep}{3.5pt}")

# ------------------------------------------------------------ factor study ----
FS = OUT / "factor_study"
if (FS / "meta.csv").exists():
    meta = pd.read_csv(FS / "meta.csv").iloc[0]
    fit = pd.read_csv(FS / "holdout_fit.csv").set_index("model")
    sp = pd.read_csv(FS / "size_power.csv")
    rl = pd.read_csv(FS / "real_events.csv").set_index(["model", "outcome"])
    spec = pd.read_csv(FS / "spectrum.csv").set_index("k")
    ks_ = int(meta.k_star)
    star = f"pca{ks_}"
    m("KStar", str(ks_)); m("NPlacebo", count(meta.n_placebo)); m("NFactorEvents", count(meta.n_real_events))
    m("FactorUniverse", count(meta.median_universe)); m("FactorTrials", count(meta.trials))
    m("FactorTrialSize", count(meta.trial_size))

    def gain(model):  # geometric-mean out-of-sample MSE relative to the market model, in percent
        return pct(np.exp(fit.loc[model].mean_log_mse_ratio) - 1, signed=True, digits=0)
    m("FitStar", pct(np.exp(fit.loc[star].mean_log_mse_ratio) - 1, digits=1)); m("FitOne", gain("pca1")); m("FitMean", gain("mean"))
    m("FitMax", gain(f"pca{int(fit.k.max())}")); m("KMax", str(int(fit.k.max())))
    m("FitStarBetter", f"{fit.loc[star].share_better_than_market * 100:.0f}\\%")
    m("SpecOne", pct(spec.loc[1].cumulative_share, signed=False, digits=0))
    m("SpecStar", pct(spec.loc[ks_].cumulative_share, signed=False, digits=0))

    def rate(model, test, shock):
        r = sp[(sp.model == model) & (sp.test == test) & np.isclose(sp.shock, shock)].rejection_rate.iloc[0]
        return f"{r * 100:.1f}\\%"
    for tag, model in (("Mkt", "market"), ("Star", star)):
        m(f"Size{tag}T", rate(model, "t-test", 0)); m(f"Size{tag}B", rate(model, "BMP", 0))
        m(f"Pow{tag}T", rate(model, "t-test", -0.01)); m(f"Pow{tag}B", rate(model, "BMP", -0.01))
    for tag, model in (("Mkt", "market"), ("Star", star)):
        for o, ot in (("crl", "Crl"), ("approval", "Appr")):
            r = rl.loc[(model, o)]
            m(f"F{tag}{ot}", pct(r.mean_car)); m(f"F{tag}{ot}T", num(r.t_stat)); m(f"F{tag}{ot}B", num(r.bmp_z))
            m(f"F{tag}{ot}SE", pct(r.se, signed=False)); m(f"F{tag}{ot}N", count(r.n))
        m(f"F{tag}Drift", pct(rl.loc[(model, "approval")].mean_drift))
        m(f"F{tag}DriftT", num(rl.loc[(model, "approval")].drift_t))
        m(f"F{tag}DriftB", num(rl.loc[(model, "approval")].drift_bmp_z))
    m("FSigmaRatio", f"{rl.loc[(star, 'crl')].median_sigma / rl.loc[('market', 'crl')].median_sigma:.2f}")
    m("SpecTen", pct(spec.loc[10].cumulative_share, signed=False, digits=0))
    m("FitTen", gain("pca10"))
    m("RsqOne", num(fit.loc["pca1"].median_r2_in_sample)); m("RsqMax", num(fit.loc[f"pca{int(fit.k.max())}"].median_r2_in_sample))
    m("SizeFiveT", rate("pca5", "t-test", 0)); m("SizeFiveB", rate("pca5", "BMP", 0)); m("PowFiveB", rate("pca5", "BMP", -0.01))
    big = rl.reset_index()
    big = big[(big.outcome == "approval") & big.model.str.startswith("pca")]
    big = big[big.model.str[3:].astype(int) >= 10]
    m("DriftBigMin", num(big.drift_bmp_z.abs().min())); m("DriftBigMax", num(big.drift_bmp_z.abs().max()))
    crl_all = rl.reset_index()
    crl_all = crl_all[crl_all.outcome == "crl"]
    m("CrlModelMin", pct(crl_all.mean_car.max())); m("CrlModelMax", pct(crl_all.mean_car.min()))

    order = ["mean", "market"] + [f"pca{k}" for k in sorted(fit.k.dropna().astype(int)) if f"pca{k}" in fit.index]
    label = lambda x: {"mean": "Constant mean", "market": "XBI market model"}.get(x, f"PCA, $k={x[3:]}$")  # noqa: E731
    rows = []
    for x in order:
        r = fit.loc[x]
        name = label(x) + (r" $\star$" if x == star else "")
        rows.append([name, pct(np.exp(r.mean_log_mse_ratio) - 1, digits=1), f"{r.share_better_than_market * 100:.0f}\\%",
                     num(r.median_r2_in_sample)])
    tables["tab_factor_fit"] = table(
        rows, ["Normal-return model", "Holdout error vs market", "Beats market", "In-sample $R^2$"], "lrrr",
        "Out-of-sample fit of normal-return models on placebo events.", "tab:factorfit",
        f"{count(meta.n_placebo)} placebo stock-days with no FDA decision within 40 trading days. Holdout error: "
        "geometric mean of the squared residual on days $-29$ to $-11$ (used by no model), relative to the market "
        r"model. Beats market: share of placebo events where it is lower. $\star$: the selected $k^\star$.",
        size=r"\footnotesize")

    rows = []
    for x in ["mean", "market", "pca1", star, f"pca{int(fit.k.max())}"]:
        rows.append([label(x)] + [rate(x, t, sh) for sh in (0.0, -0.01, 0.01) for t in ("t-test", "BMP")])
    tables["tab_factor_size"] = table(
        rows, ["Model", "Size $t$", "Size BMP", "Power $-1\\%$ $t$", "BMP", "Power $+1\\%$ $t$", "BMP"], "lrrrrrr",
        "Size and power of event-study tests by normal-return model.", "tab:factorsize",
        f"Rejection rates at 5\\% (two-sided) in {count(meta.trials)} draws of {count(meta.trial_size)} placebo "
        "events, with nothing added (size) or a $\\pm$1\\% abnormal return added on day 0 (power), following "
        "\\citet{brownwarner1985}.", size=r"\footnotesize")

    rows = []
    for x in ["market", "pca1", star, f"pca{int(fit.k.max())}"]:
        a, c = rl.loc[(x, "approval")], rl.loc[(x, "crl")]
        rows.append([label(x), pct(a.mean_car), num(a.t_stat), pct(c.mean_car), num(c.t_stat), pct(c.se, signed=False),
                     pct(a.mean_drift), num(a.drift_t)])
    tables["tab_factor_real"] = table(
        rows, ["Model", "Approval", "$t$", "CRL", "$t$", "CRL s.e.", "Drift", "$t$"], "lrrrrrrr",
        "The FDA results under low-rank normal-return models (small and mid-cap).", "tab:factorreal",
        "Same events for every model: those for which each model can be estimated. Drift: approvals, "
        "CAR$[+4,+20]$.", size=r"\footnotesize")

# ---------------------------------------------------------- diffusion null ----
DN = OUT / "diffusion_null"
if (DN / "meta.csv").exists():
    dm = pd.read_csv(DN / "meta.csv").iloc[0]
    dc = pd.read_csv(DN / "calibration.csv").set_index("null")
    dt = pd.read_csv(DN / "tails.csv").set_index("threshold")
    dfs = pd.read_csv(DN / "fda_significance.csv").set_index("outcome")
    m("DnTrainEvents", count(dm.n_train_events)); m("DnTrainWindows", count(dm.n_train_windows))
    m("DnTestEvents", count(dm.n_test_events)); m("DnFdaEvents", count(dm.n_fda_events)); m("DnDraws", count(dm.draws))
    m("DnSteps", count(dm.steps)); m("DnIters", count(dm.iters)); m("DnHidden", count(dm.hidden))
    m("DnTrainTickers", count(dm.train_tickers)); m("DnTestTickers", count(dm.test_tickers))
    m("DnMinutes", f"{dm.minutes:.0f}")
    tags = {"gaussian": "Gauss", "own": "Own", "pooled": "Pooled", "binned": "Binned", "diffusion": "Diff",
            "pooled_oos": "PooledOos", "diffusion_oos": "DiffOos"}
    for key, tag in tags.items():
        r = dc.loc[key]
        m(f"Rej{tag}One", f"{r.reject_1pct * 100:.1f}\\%"); m(f"Rej{tag}Five", f"{r.reject_5pct * 100:.1f}\\%")
        m(f"Rej{tag}Ten", f"{r.reject_10pct * 100:.1f}\\%"); m(f"Ks{tag}", f"{r.ks_distance:.3f}")
        m(f"Pow{tag}Five", f"{r.power_5pct_shock * 100:.0f}\\%"); m(f"Pow{tag}Ten", f"{r.power_10pct_shock * 100:.0f}\\%")
        for o, ot in (("crl", "Crl"), ("approval", "Appr")):
            m(f"Sig{tag}{ot}", f"{dfs.loc[o, key] * 100:.0f}\\%")
    m("TailFourData", f"{dt.loc[4].test_placebo * 100:.2f}\\%"); m("TailFourGauss", f"{dt.loc[4].gaussian * 100:.4f}\\%")
    m("TailFourDiff", f"{dt.loc[4].diffusion * 100:.2f}\\%"); m("TailFourPooled", f"{dt.loc[4].pooled * 100:.2f}\\%")
    m("TailThreeData", f"{dt.loc[3].test_placebo * 100:.1f}\\%"); m("TailThreeGauss", f"{dt.loc[3].gaussian * 100:.2f}\\%")
    m("TailThreeDiff", f"{dt.loc[3].diffusion * 100:.1f}\\%")
    m("TailFourDiffOos", f"{dt.loc[4].diffusion_oos * 100:.2f}\\%")
    m("TailThreeDiffOos", f"{dt.loc[3].diffusion_oos * 100:.1f}\\%")
    m("TailFourPooledOos", f"{dt.loc[4].pooled_oos * 100:.2f}\\%")
    m("DnOosWindows", count(dm.n_oos_windows))
    m("DnCrlN", count(dfs.loc["crl", "n"])); m("DnApprN", count(dfs.loc["approval", "n"]))

    names = {"gaussian": "Gaussian $N(0,1)$", "own": "Own bootstrap", "pooled": "Pooled empirical",
             "binned": "Kurtosis-binned empirical", "diffusion": "Diffusion",
             "pooled_oos": "Pooled empirical, out of sample", "diffusion_oos": "Diffusion, out of sample"}
    rows = []
    for key in names:
        r = dc.loc[key]
        rows.append([names[key], f"{r.reject_1pct * 100:.1f}\\%", f"{r.reject_5pct * 100:.1f}\\%",
                     f"{r.reject_10pct * 100:.1f}\\%", f"{r.ks_distance:.3f}", f"{r.power_5pct_shock * 100:.0f}\\%",
                     f"{r.power_10pct_shock * 100:.0f}\\%"])
    tables["tab_null_calib"] = table(
        rows, ["Null for $S$", "Reject 1\\%", "5\\%", "10\\%", "KS", "Power $-5\\%$", "$-10\\%$"], "lrrrrrr",
        "Per-event tests on placebo events from held-out stocks: calibration and power.", "tab:nullcalib",
        f"{count(dm.n_test_events)} test placebo events from {count(dm.test_tickers)} stocks never used in training. "
        "Reject: share with $p$ below the level (a calibrated test rejects at the level). KS: Kolmogorov--Smirnov "
        "distance of the $p$-values from uniform. Power: share rejected at 5\\% when a $-5\\%$ or $-10\\%$ abnormal "
        "return is added on day 0. Binomial standard error of a 5\\% rate: about 0.7 points.", size=r"\footnotesize")

    rows = []
    for o, lab in (("crl", "Rejections"), ("approval", "Approvals")):
        rows.append([lab, count(dfs.loc[o, "n"])] + [f"{dfs.loc[o, k] * 100:.0f}\\%" for k in names])
    tables["tab_null_fda"] = table(
        rows, ["", "$n$", "Gauss.", "Own", "Pooled", "Binned", "Diff.", "Pooled OOS", "Diff. OOS"], "lrrrrrrrr",
        "Share of FDA decisions individually significant at 5\\% under each null.", "tab:nullfda",
        size=r"\footnotesize")

# ------------------------------------------------- learned null: robustness ----
RB = OUT / "diffusion_robustness"
if (RB / "summary.csv").exists():
    rm = pd.read_csv(RB / "meta.csv").iloc[0]
    rs = pd.read_csv(RB / "summary.csv").set_index("null")
    rp = pd.read_csv(RB / "paired_diffusion_vs_pooled.csv").set_index("measure")
    m("RbSplits", count(rm.splits)); m("RbPool", count(rm.pool_events)); m("RbTestEvents", count(rm.test_events_per_split))
    m("RbTDraws", count(rm.t_draws))
    rtags = {"gaussian": "Gauss", "ewma": "Ewma", "student_t": "StudT", "pooled": "Pooled",
             "pooled_oos": "PooledOos", "diffusion_oos": "DiffOos"}
    for key, tag in rtags.items():
        r = rs.loc[key]
        for lvl, word in (("1", "One"), ("5", "Five"), ("10", "Ten")):
            c = f"reject_{lvl}pct"
            m(f"Rb{tag}{word}", f"{r[c] * 100:.1f}\\%")
            m(f"Rb{tag}{word}Lo", f"{r[c + '_lo'] * 100:.1f}"); m(f"Rb{tag}{word}Hi", f"{r[c + '_hi'] * 100:.1f}")
        m(f"RbKs{tag}", f"{r.ks_distance:.3f}"); m(f"RbPow{tag}", f"{r.power_10pct_shock * 100:.0f}\\%")
    m("RbPairPowDiff", num(rp.loc["power_10pct_shock", "mean_difference"] * 100, 1))
    m("RbPairPowT", num(rp.loc["power_10pct_shock", "t"]))
    m("RbPairOneDiff", num(rp.loc["reject_1pct", "mean_difference"] * 100, 1))
    m("RbPairOneT", num(rp.loc["reject_1pct", "t"]))
    m("RbPairTenDiff", num(rp.loc["reject_10pct", "mean_difference"] * 100, 1))
    m("RbPairTenT", num(rp.loc["reject_10pct", "t"]))
    m("RbTCrit", f"{_st.t.ppf(0.975, int(rm.splits) - 1):.2f}"); m("RbDf", count(int(rm.splits) - 1))

    rnames = {"gaussian": "Gaussian $N(0,1)$", "ewma": "Gaussian, EWMA volatility", "student_t": "Student $t$, per stock",
              "pooled": "Pooled empirical, in sample", "pooled_oos": "Pooled empirical, out of sample",
              "diffusion_oos": "Diffusion, out of sample"}

    def ci(r, c):
        return f"{r[c] * 100:.1f} [{r[c + '_lo'] * 100:.1f}, {r[c + '_hi'] * 100:.1f}]"

    rows = [[rnames[k], ci(rs.loc[k], "reject_1pct"), ci(rs.loc[k], "reject_5pct"), ci(rs.loc[k], "reject_10pct"),
             f"{rs.loc[k].ks_distance:.3f}", f"{rs.loc[k].power_10pct_shock * 100:.0f}\\%"] for k in rnames]
    tables["tab_null_robust"] = table(
        rows, ["Null for $S$", "Reject 1\\%", "5\\%", "10\\%", "KS", "Power $-10\\%$"], "lrrrrr",
        f"Calibration over {count(rm.splits)} random splits of the stocks into training and test halves.", "tab:nullrobust",
        f"Each split retrains the diffusion model and tests on up to {count(rm.test_events_per_split)} placebo events "
        f"from held-out stocks, drawn from one pool of {count(rm.pool_events)}. Rejection rates in \\%: mean over splits "
        "with a 95\\% interval in brackets. EWMA: RiskMetrics volatility ($\\lambda=0.94$) at day 0 in place of the "
        "estimation-window $\\hat\\sigma$. Student $t$: fitted to the stock's own standardised residuals.",
        size=r"\footnotesize")

# ------------------------------------- learned null: calibration within groups ----
CD = OUT / "diffusion_conditional"
if (CD / "worst_group.csv").exists():
    cm = pd.read_csv(CD / "meta.csv").iloc[0]
    cw = pd.read_csv(CD / "worst_group.csv").set_index("null")
    cg = pd.read_csv(CD / "by_group.csv")
    cp = pd.read_csv(CD / "paired.csv")
    m("CdKnn", count(cm.k_nn)); m("CdTestEvents", count(cm.test_events))
    ctags = {"gaussian": "Gauss", "student_t": "StudT", "pooled_oos": "PooledOos", "knn_oos": "Knn",
             "diffusion_oos": "DiffOos"}
    words = (("1", "One"), ("5", "Five"), ("10", "Ten"))
    for key, tag in ctags.items():
        for lvl, word in words:
            m(f"CdWorst{tag}{word}", f"{cw.loc[key, f'worst_{lvl}pct'] * 100:.1f}")
        for grouping, gword in (("Volatility", "Vol"), ("Kurtosis", "Kurt")):
            for lev, lword in (("low", "Low"), ("high", "High")):
                r = cg[(cg.grouping == grouping) & (cg.group == lev) & (cg.null == key)].iloc[0]
                for lvl, word in words[1:]:
                    m(f"Cd{tag}{lword}{gword}{word}", f"{r[f'reject_{lvl}pct'] * 100:.1f}\\%")
    for other, otag in (("pooled_oos", "Pooled"), ("knn_oos", "Knn")):
        for lvl, word in words:
            r = cp[(cp.versus == other) & (cp.measure == f"worst_{lvl}pct")].iloc[0]
            m(f"CdPair{otag}{word}Diff", num(r.mean_difference * 100, 1)); m(f"CdPair{otag}{word}T", num(r.t))

    cnames = {"gaussian": "Gaussian $N(0,1)$", "student_t": "Student $t$, per stock",
              "pooled_oos": "Pooled empirical, out of sample",
              "knn_oos": f"Nearest {count(cm.k_nn)} stocks, out of sample", "diffusion_oos": "Diffusion, out of sample"}

    def wci(key, lvl):
        r = cw.loc[key]
        c = f"worst_{lvl}pct"
        return f"{r[c] * 100:.1f} [{r[c + '_lo'] * 100:.1f}, {r[c + '_hi'] * 100:.1f}]"

    def grate(key, grouping, lev):
        r = cg[(cg.grouping == grouping) & (cg.group == lev) & (cg.null == key)].iloc[0]
        return f"{r.reject_10pct * 100:.1f}"

    rows = [[cnames[k], wci(k, "1"), wci(k, "5"), wci(k, "10"), grate(k, "Kurtosis", "low"), grate(k, "Kurtosis", "high"),
             grate(k, "Volatility", "low"), grate(k, "Volatility", "high")] for k in cnames]
    tables["tab_null_cond"] = table(
        rows, ["Null for $S$", "Worst 1\\%", "Worst 5\\%", "Worst 10\\%", "Low $\\kappa$", "High $\\kappa$",
               "Low $\\sigma$", "High $\\sigma$"], "lrrrrrrr",
        "Calibration within groups of held-out stocks.", "tab:nullcond",
        f"{count(cm.test_events)} test placebo events over {count(cm.splits)} random splits, in terciles of residual "
        f"kurtosis $\\kappa$ (cuts at about {' and '.join(f'{np.exp(float(c)):.0f}' for c in cm.log_kurt_cuts.split('/'))}) and of estimation-window volatility $\\sigma$ (cuts {cm.vol_cuts.replace('%', chr(92) + '%')}). "
        "Worst: the largest absolute gap between the rejection rate and the nominal level over the six groups, in "
        "percentage points, mean over splits with a 95\\% interval. Last four columns: rejection rate (\\%) at the 10\\% "
        f"level in the lowest and highest terciles. Nearest stocks: out-of-sample windows of the {count(cm.k_nn)} "
        "training events closest in the diffusion model's three conditioning features.",
        size=r"\scriptsize")

# ------------------------------------------- learned null: large-cap universe ----
LC = OUT / "diffusion_largecap"
if (LC / "summary.csv").exists():
    lm = pd.read_csv(LC / "meta.csv").iloc[0]
    ls_ = pd.read_csv(LC / "summary.csv").set_index("null")
    lp = pd.read_csv(LC / "paired.csv")
    m("LcStocks", count(lm.stocks)); m("LcPool", count(lm.pool_events)); m("LcTestEvents", count(lm.test_events_per_split))
    m("LcVol", f"{lm.mean_annual_vol_pct:.0f}\\%"); m("LcKurt", f"{lm.median_kurtosis:.1f}")
    m("LcTailFour", f"{lm.tail4_data_pct:.1f}\\%")
    ltags = {"gaussian": "Gauss", "ewma": "Ewma", "student_t": "StudT", "pooled": "Pooled", "pooled_oos": "PooledOos",
             "knn_oos": "Knn", "diffusion_oos": "DiffOos"}
    for key, tag in ltags.items():
        r = ls_.loc[key]
        for lvl, word in (("1", "One"), ("5", "Five"), ("10", "Ten")):
            m(f"Lc{tag}{word}", f"{r[f'reject_{lvl}pct'] * 100:.1f}\\%")
        m(f"LcKs{tag}", f"{r.ks_distance:.3f}"); m(f"LcWorst{tag}Ten", f"{r.worst_10pct * 100:.1f}")
        m(f"LcPow{tag}", f"{r.power_10pct_shock * 100:.0f}\\%")
    lwords = {"reject_1pct": "One", "reject_5pct": "Five", "reject_10pct": "Ten", "power_10pct_shock": "Pow",
              "worst_10pct": "Worst"}
    for _, r in lp.iterrows():
        k = f"LcPair{'Pooled' if r.versus == 'pooled_oos' else 'Knn'}{lwords[r.measure]}"
        m(k + "Diff", num(r.mean_difference * 100, 2)); m(k + "T", num(r.t))
    lnames = {"gaussian": "Gaussian $N(0,1)$", "ewma": "Gaussian, EWMA volatility", "student_t": "Student $t$, per stock",
              "pooled": "Pooled empirical, in sample", "pooled_oos": "Pooled empirical, out of sample",
              "knn_oos": "Nearest 100 stocks, out of sample", "diffusion_oos": "Diffusion, out of sample"}

    def lci(r, c, d=1):
        return f"{r[c] * 100:.{d}f} [{r[c + '_lo'] * 100:.{d}f}, {r[c + '_hi'] * 100:.{d}f}]"

    rows = [[lnames[k], lci(ls_.loc[k], "reject_1pct", 2), lci(ls_.loc[k], "reject_5pct"), lci(ls_.loc[k], "reject_10pct"),
             f"{ls_.loc[k].ks_distance:.3f}", lci(ls_.loc[k], "worst_10pct")] for k in lnames]
    tables["tab_null_largecap"] = table(
        rows, ["Null for $S$", "Reject 1\\%", "5\\%", "10\\%", "KS", "Worst group, 10\\%"], "lrrrrr",
        f"The same comparison on {count(lm.stocks)} large-cap US stocks.", "tab:nulllargecap",
        f"Market model against SPY; {count(lm.splits)} random splits, up to {count(lm.test_events_per_split)} test placebo "
        f"events per split from a pool of {count(lm.pool_events)}; mean over splits with a 95\\% interval in brackets "
        "(rates in \\%). Worst group: the largest gap from the nominal 10\\% over the six volatility and kurtosis terciles, "
        "in percentage points. No pharmaceutical or biotech stocks; current large caps with history from 2011, so the "
        "universe is survivor-biased.",
        size=r"\scriptsize")

# --------------------------------------------- macro funding conditions (FRED) ----
MC = OUT / "macro_conditions"
if (MC / "regressions.csv").exists():
    mr = pd.read_csv(MC / "regressions.csv")
    ms = pd.read_csv(MC / "rate_split.csv").iloc[0]
    mtag = {"DGS10": "Yield", "VIXCLS": "Vix", "BAA10Y": "Spread"}
    for _, r in mr.iterrows():
        k = f"Macro{'Crl' if r.outcome == 'crl' else 'Appr'}{mtag[r.measure]}"
        m(k + "Coef", num(r.coef_pp_per_unit, 1)); m(k + "T", num(r.t)); m(k + "P", num(r.p))
    y = mr[(mr.outcome == "crl") & (mr.measure == "DGS10")].iloc[0]
    m("MacroYieldMin", f"{y['min']:.1f}\\%"); m("MacroYieldMax", f"{y['max']:.1f}\\%")
    m("MacroMedYield", f"{ms.median_yield:.1f}\\%"); m("MacroHighMean", pct(ms.mean_high))
    m("MacroLowMean", pct(ms.mean_low)); m("MacroSplitP", num(ms.welch_p))
    m("MacroSecondaryN", count(len(mr) - 1))
    mnames = {"DGS10": "10-year Treasury yield (pp)", "VIXCLS": "VIX (points)", "BAA10Y": "Baa minus 10-year spread (pp)"}
    rows = []
    for meas in ("DGS10", "VIXCLS", "BAA10Y"):
        row = [mnames[meas]]
        for oc in ("crl", "approval"):
            r = mr[(mr.outcome == oc) & (mr.measure == meas)].iloc[0]
            row += [num(r.coef_pp_per_unit, 2), num(r.t), num(r.p)]
        rows.append(row)
    tables["tab_macro"] = table(
        rows, ["Measure, day before decision", "CRL coef.", "$t$", "$p$", "Approval coef.", "$t$", "$p$"], "lrrrrrr",
        "FDA reactions and macro funding conditions.", "tab:macro",
        "OLS of CAR$[0,+3]$ (percentage points) on one FRED series at a time, with a prior-approval dummy; "
        f"standard errors clustered by company ({count(y.n)} rejections, {count(mr[mr.outcome == 'approval'].n.iloc[0])} approvals). "
        "Pre-specified primary test: rejections on the 10-year yield (first row); the other five are exploratory.",
        size=r"\footnotesize")

# ------------------------------------------------------------------ write ----
GEN.mkdir(parents=True, exist_ok=True)
(GEN / "numbers.tex").write_text(
    "% Generated by tools/paper_inputs.py from output/. Do not edit.\n"
    + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())), encoding="utf-8")
for name, body in tables.items():
    (GEN / f"{name}.tex").write_text("% Generated by tools/paper_inputs.py. Do not edit.\n" + body, encoding="utf-8")
print(f"{len(macros)} numbers and {len(tables)} tables -> {GEN.relative_to(ROOT)}")
