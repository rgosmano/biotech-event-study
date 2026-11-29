"""Build the paper PDF from paper/main.tex.

    python tools/build_paper.py

1. tools/paper_inputs.py turns output/ (from run.py) into paper/generated/: one LaTeX
   macro per number in the text, and every table.
2. pdflatex + bibtex + pdflatex x2 compile paper/main.tex, and the anonymous workshop version paper/workshop.tex, in paper/build/.
3. The PDF is copied to docs/paper.pdf, and paper/build/overleaf.zip is written:
   upload it to Overleaf to edit the paper online.

Needs a LaTeX installation with pdflatex and bibtex (MiKTeX or TeX Live).
"""
from __future__ import annotations

import runpy
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
BUILD = PAPER / "build"
FIGURES = ["fig_car_paths.png", "fig_car_by_prior_approval.png", "fig_car_distribution.png",
           "factor_study/fig_factor_holdout.png", "factor_study/fig_factor_spectrum.png",
           "diffusion_null/fig_null_calibration.png", "diffusion_null/fig_null_tails.png",
           "diffusion_robustness/fig_null_robustness.png", "diffusion_conditional/fig_null_conditional.png",
           "diffusion_largecap/fig_null_largecap.png"]


def tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    local = Path.home() / f"AppData/Local/Programs/MiKTeX/miktex/bin/x64/{name}.exe"
    if local.exists():
        return str(local)
    raise SystemExit(f"{name} not found: install MiKTeX or TeX Live, or upload paper/ to Overleaf.")


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=PAPER, capture_output=True, text=True, timeout=600,
                          encoding="utf-8", errors="replace")


def compile_tex(name: str) -> tuple[str, list[str]]:
    """pdflatex, bibtex, pdflatex twice; returns the log and its warnings."""
    latex = [tool("pdflatex"), "-interaction=nonstopmode", "-halt-on-error", "-output-directory=build", f"{name}.tex"]
    for step in (latex, [tool("bibtex"), f"build/{name}"], latex, latex):
        r = run(step)
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise SystemExit(f"failed: {' '.join(step[:1])}; see paper/build/{name}.log")
    log = (BUILD / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    return log, [line for line in log.splitlines() if "Warning" in line or "Overfull" in line]


def main():
    runpy.run_path(str(ROOT / "tools" / "paper_inputs.py"), run_name="__main__")
    runpy.run_path(str(ROOT / "tools" / "build_guide.py"), run_name="__main__")
    BUILD.mkdir(exist_ok=True)
    log, warnings = compile_tex("main")
    shutil.copyfile(BUILD / "main.pdf", ROOT / "docs" / "paper.pdf")
    wlog, wwarn = compile_tex("workshop")
    shutil.copyfile(BUILD / "workshop.pdf", ROOT / "docs" / "workshop.pdf")
    print(f"workshop: {next((l for l in wlog.splitlines() if l.startswith('Output written')), '')}; "
          f"{len(wwarn)} warnings" + "".join(f"\n  {w}" for w in wwarn[:10]))

    with zipfile.ZipFile(BUILD / "overleaf.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["main.tex", "pennwp.sty", "references.bib", *[p.relative_to(PAPER).as_posix()
                                                                  for p in (PAPER / "generated").glob("*.tex")]]:
            z.write(PAPER / f, f)
        for f in FIGURES:
            z.write(ROOT / "output" / f, f"figures/{Path(f).name}")
    pages = log.count("[") and next((l for l in log.splitlines() if l.startswith("Output written")), "")
    print(pages)
    print(f"{len(warnings)} warnings" + ("".join(f"\n  {w}" for w in warnings[:15])))
    print("docs/paper.pdf, docs/workshop.pdf and paper/build/overleaf.zip written")


if __name__ == "__main__":
    main()
