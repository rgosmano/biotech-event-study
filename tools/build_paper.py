"""Build the paper from docs/paper.md: a LaTeX source and a PDF.

    python tools/build_paper.py

Outputs:
    docs/paper.tex                    LaTeX source. Compile with pdflatex, or upload to Overleaf.
    docs/paper_build/paper_overleaf.zip   paper.tex + figures, ready to upload to Overleaf.
    docs/paper.pdf                    Typeset by pdflatex when LaTeX is installed (MiKTeX, TeX Live).
                                      Otherwise printed from an HTML rendering by Edge or Chrome.

docs/paper.md stays the single source: edit it (or re-run run.py and update its numbers),
then run this again. Only the Markdown the paper uses is supported: headings, paragraphs,
bullet and numbered lists, pipe tables, images, fenced code, **bold**, *italic*, `code`.
"""
from __future__ import annotations

import html
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
BUILD = DOCS / "paper_build"

AUTHOR = "Renat Gosmanov"
AFFILIATION = "University of Pennsylvania"
DATE = "November 2026"

NUMERIC = re.compile(r"^(\*\*)?[+\-−<$]?\s?\d")


# ------------------------------------------------------------------ parse ----
def parse(md: str) -> list[tuple]:
    """Markdown -> list of blocks: (kind, payload)."""
    lines, blocks, i = md.splitlines(), [], 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("```"):
            j = i + 1
            while not lines[j].startswith("```"):
                j += 1
            blocks.append(("code", "\n".join(lines[i + 1:j])))
            i = j + 1
        elif m := re.match(r"(#{1,3}) (.*)", line):
            blocks.append((f"h{len(m.group(1))}", m.group(2).strip()))
            i += 1
        elif m := re.match(r"!\[(.*?)\]\((.*?)\)\s*$", line):
            blocks.append(("image", (m.group(1), Path(m.group(2)).name)))
            i += 1
        elif line.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in lines[i:j]]
            blocks.append(("table", (rows[0], rows[2:])))
            i = j
        elif re.match(r"(- |\d+\. )", line):
            ordered = line[0].isdigit()
            items = []
            while i < len(lines) and re.match(r"(- |\d+\. )", lines[i]):
                items.append(re.sub(r"^(- |\d+\. )", "", lines[i]))
                i += 1
            blocks.append(("ol" if ordered else "ul", items))
        else:
            j = i
            while j < len(lines) and lines[j].strip() and not re.match(r"(#|\||```|- |\d+\. |!\[)", lines[j]):
                j += 1
            blocks.append(("p", " ".join(lines[i:j])))
            i = j
    return blocks


def inline(text: str, esc, bold, italic, code) -> str:
    """Apply `code`, **bold** and *italic* with the given renderers; escape the rest."""
    out, pos = [], 0
    for m in re.finditer(r"`([^`]+)`|\*\*(.+?)\*\*|\*(.+?)\*", text):
        out.append(esc(text[pos:m.start()]))
        if m.group(1) is not None:
            out.append(code(m.group(1)))
        elif m.group(2) is not None:
            out.append(bold(inline(m.group(2), esc, bold, italic, code)))
        else:
            out.append(italic(inline(m.group(3), esc, bold, italic, code)))
        pos = m.end()
    out.append(esc(text[pos:]))
    return "".join(out)


def is_numeric_col(rows: list[list[str]], k: int) -> bool:
    cells = [r[k] for r in rows if k < len(r) and r[k]]
    return bool(cells) and sum(bool(NUMERIC.match(c)) for c in cells) >= 0.7 * len(cells)


# ------------------------------------------------------------------ LaTeX ----
_TEX = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
        "−": r"$-$", "–": "--", "→": r"$\rightarrow$", "²": r"$^2$", "±": r"$\pm$"}


def tex_esc(s: str) -> str:
    s = "".join(_TEX.get(ch, ch) for ch in s)
    return re.sub(r'"([^"]+)"', r"``\1''", s)


def tex_code(s: str) -> str:
    body = "".join(_TEX.get(ch, ch) for ch in s).replace("/", r"/\allowbreak{}")
    return rf"\texttt{{{body}}}"


def tex_inline(s: str) -> str:
    return inline(s, tex_esc, lambda x: rf"\textbf{{{x}}}", lambda x: rf"\emph{{{x}}}", tex_code)


def tex_table(header: list[str], rows: list[list[str]]) -> str:
    n = len(header)
    weight = []
    for k in range(n):
        longest = max([len(r[k]) for r in rows if k < len(r)] + [0])
        weight.append(max(min(longest, 42), min(len(header[k]), 15), 5) + 3)  # +3: room for padding
    total = sum(weight)
    spec = []
    for k in range(n):
        align = r"\raggedleft" if k and is_numeric_col(rows, k) else r"\raggedright"
        spec.append(rf">{{{align}\arraybackslash}}p{{\dimexpr {weight[k] / total:.3f}\linewidth-2\tabcolsep\relax}}")
    body = [" & ".join(tex_inline(c) for c in header) + r" \\", r"\midrule"]
    body += [" & ".join(tex_inline(c) for c in r) + r" \\" for r in rows]
    return "\n".join([r"\begin{table}[H]", r"\centering\small", r"\begin{tabular}{" + "".join(spec) + "}",
                      r"\toprule", *body, r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def to_tex(blocks: list[tuple]) -> str:
    title = next(p for k, p in blocks if k == "h1")
    body, subtitle, note = [], "", ""
    for kind, p in blocks:
        if kind == "h1":
            continue
        if kind == "p" and not body and not subtitle and p.startswith("**"):
            subtitle = p.strip("*")
        elif kind == "p" and not body and not note and p.startswith("*"):
            note = p.strip("*")
        elif kind == "h2":
            body.append(rf"\section*{{{tex_inline(p)}}}")
        elif kind == "h3":
            body.append(rf"\subsection*{{{tex_inline(p)}}}")
        elif kind == "p":
            body.append(tex_inline(p))
        elif kind in ("ul", "ol"):
            env = "itemize" if kind == "ul" else "enumerate"
            body.append("\n".join([rf"\begin{{{env}}}", *[r"\item " + tex_inline(x) for x in p], rf"\end{{{env}}}"]))
        elif kind == "code":
            body.append("{\\small\n\\begin{verbatim}\n" + p + "\n\\end{verbatim}}")
        elif kind == "image":
            body.append("\n".join([r"\begin{figure}[H]", r"\centering",
                                   rf"\includegraphics[width=0.85\linewidth]{{{p[1]}}}",
                                   rf"\caption{{{tex_inline(p[0])}}}", r"\end{figure}"]))
        elif kind == "table":
            body.append(tex_table(*p))
    thanks = rf"\thanks{{{tex_inline(note)}}}" if note else ""
    preamble = r"""\documentclass[11pt]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[margin=1in]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{float}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\graphicspath{{../output/}{figures/}{./}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.6em}
\setlength{\tabcolsep}{4pt}
\setlist{itemsep=0.2em, topsep=0.3em}
"""
    head = (rf"\title{{{tex_inline(title)}{thanks}\\[0.4em]\large {tex_inline(subtitle)}}}" + "\n"
            rf"\author{{{tex_esc(AUTHOR)}\\{tex_esc(AFFILIATION)}}}" + "\n" rf"\date{{{DATE}}}")
    return (preamble + head + "\n\n\\begin{document}\n\\maketitle\n\n" + "\n\n".join(body)
            + "\n\n\\end{document}\n")


# ------------------------------------------------------------------- HTML ----
def html_inline(s: str) -> str:
    return inline(s, html.escape, lambda x: f"<strong>{x}</strong>", lambda x: f"<em>{x}</em>",
                  lambda x: f"<code>{html.escape(x)}</code>")


CSS = """
@page { size: Letter; margin: 1in 1in 1.05in 1in;
        @bottom-center { content: counter(page); font-family: Cambria, Georgia, serif; font-size: 10pt; } }
body { font-family: Cambria, Georgia, "Times New Roman", serif; font-size: 11pt; line-height: 1.42; color: #111; }
h1 { font-size: 20pt; text-align: center; margin: 0 0 4pt; font-weight: 600; }
.subtitle { text-align: center; font-size: 13pt; margin: 0 0 10pt; }
.author { text-align: center; margin: 0 0 2pt; }
.note { text-align: center; font-size: 9.5pt; color: #444; margin: 8pt 0 18pt; }
h2 { font-size: 14pt; margin: 20pt 0 6pt; break-after: avoid; }
h3 { font-size: 12pt; margin: 14pt 0 5pt; break-after: avoid; }
p { margin: 0 0 8pt; text-align: justify; hyphens: auto; }
ul, ol { margin: 0 0 8pt; padding-left: 20pt; } li { margin-bottom: 3pt; }
code { font-family: Consolas, "Courier New", monospace; font-size: 9.5pt; }
pre { font-family: Consolas, "Courier New", monospace; font-size: 8.8pt; background: #f5f5f3; padding: 7pt 9pt;
      border-radius: 3pt; white-space: pre-wrap; break-inside: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0 14pt; font-size: 9.6pt; break-inside: avoid;
        border-top: 1.4pt solid #111; border-bottom: 1.4pt solid #111; }
th { text-align: left; font-weight: 600; border-bottom: 0.7pt solid #111; padding: 4pt 6pt; vertical-align: bottom; }
td { padding: 3pt 6pt; vertical-align: top; }
.num { text-align: right; white-space: nowrap; } th.num { white-space: normal; }
figure { margin: 10pt 0 14pt; text-align: center; break-inside: avoid; }
figure img { width: 88%; } figcaption { font-size: 9.5pt; color: #333; margin-top: 4pt; }
"""


def to_html(blocks: list[tuple], figure_dir: Path) -> str:
    title = next(p for k, p in blocks if k == "h1")
    out, subtitle, note, started, fig = [], "", "", False, 0
    for kind, p in blocks:
        if kind == "h1":
            continue
        if kind == "p" and not started and not subtitle and p.startswith("**"):
            subtitle = p.strip("*")
            continue
        if kind == "p" and not started and not note and p.startswith("*"):
            note = p.strip("*")
            continue
        started = True
        if kind in ("h2", "h3"):
            out.append(f"<{kind}>{html_inline(p)}</{kind}>")
        elif kind == "p":
            out.append(f"<p>{html_inline(p)}</p>")
        elif kind in ("ul", "ol"):
            out.append(f"<{kind}>" + "".join(f"<li>{html_inline(x)}</li>" for x in p) + f"</{kind}>")
        elif kind == "code":
            out.append(f"<pre>{html.escape(p)}</pre>")
        elif kind == "image":
            fig += 1
            out.append(f'<figure><img src="{(figure_dir / p[1]).as_uri()}"><figcaption>Figure {fig}: '
                       f"{html_inline(p[0])}</figcaption></figure>")
        elif kind == "table":
            header, rows = p
            cls = ['class="num"' if k and is_numeric_col(rows, k) else "" for k in range(len(header))]
            cells = lambda r, tag: "".join(f"<{tag} {cls[k]}>{html_inline(c)}</{tag}>" for k, c in enumerate(r))  # noqa: E731
            out.append("<table><thead><tr>" + cells(header, "th") + "</tr></thead><tbody>"
                       + "".join("<tr>" + cells(r, "td") + "</tr>" for r in rows) + "</tbody></table>")
    head = (f"<h1>{html_inline(title)}</h1><div class='subtitle'>{html_inline(subtitle)}</div>"
            f"<div class='author'>{html.escape(AUTHOR)}<br>{html.escape(AFFILIATION)}<br>{DATE}</div>"
            f"<div class='note'>{html_inline(note)}</div>")
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{CSS}</style></head><body>{head}{''.join(out)}</body></html>")


def print_pdf(html_file: Path, pdf_file: Path) -> bool:
    """Print an HTML file to PDF with a Chromium browser (Edge or Chrome) in headless mode."""
    candidates = [shutil.which("msedge"), shutil.which("chrome"),
                  r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                  r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                  r"C:\Program Files\Google\Chrome\Application\chrome.exe",
                  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    browser = next((c for c in candidates if c and Path(c).exists()), None)
    if not browser:
        print("No Edge or Chrome found: skipped the PDF. Compile docs/paper.tex instead.")
        return False
    with tempfile.TemporaryDirectory() as profile:  # own profile, so a running browser is not reused
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={profile}", f"--print-to-pdf={pdf_file}", html_file.as_uri()],
                       check=False, capture_output=True, timeout=120)
    return pdf_file.exists()


def latex_pdf(pdf_file: Path) -> bool:
    """Compile docs/paper.tex with pdflatex, if a LaTeX installation can be found."""
    local = Path.home() / "AppData/Local/Programs/MiKTeX/miktex/bin/x64/pdflatex.exe"
    engine = shutil.which("pdflatex") or (str(local) if local.exists() else None)
    if not engine:
        return False
    out = BUILD / "latex"
    out.mkdir(exist_ok=True)
    for _ in range(2):  # twice, so PDF bookmarks and references settle
        run = subprocess.run([engine, "-interaction=nonstopmode", "-halt-on-error",
                              f"-output-directory={out}", "paper.tex"], cwd=DOCS, capture_output=True, timeout=600)
    if run.returncode != 0 or not (out / "paper.pdf").exists():
        print("pdflatex failed; see", out / "paper.log")
        return False
    shutil.copyfile(out / "paper.pdf", pdf_file)
    log = (out / "paper.log").read_text(encoding="utf-8", errors="replace")
    print(f"pdflatex: {log.count('Overfull')} overfull boxes, {log.count('LaTeX Warning')} warnings")
    return True


def main():
    blocks = parse((DOCS / "paper.md").read_text(encoding="utf-8"))
    BUILD.mkdir(exist_ok=True)
    tex = to_tex(blocks)
    (DOCS / "paper.tex").write_text(tex, encoding="utf-8")
    figures = [p[1] for k, p in blocks if k == "image"]
    with zipfile.ZipFile(BUILD / "paper_overleaf.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("paper.tex", tex)
        for f in figures:
            z.write(ROOT / "output" / f, f"figures/{f}")
    html_file = BUILD / "paper.html"
    html_file.write_text(to_html(blocks, ROOT / "output"), encoding="utf-8")
    pdf = DOCS / "paper.pdf"
    how = "pdflatex" if latex_pdf(pdf) else "browser print" if print_pdf(html_file, pdf) else None
    print(f"docs/paper.tex ({len(tex):,} chars), {len(figures)} figures, Overleaf zip written"
          + (f", docs/paper.pdf via {how} ({pdf.stat().st_size / 1024:.0f} KB)" if how else ""))


if __name__ == "__main__":
    main()
