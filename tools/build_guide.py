"""Build the plain-language study guide (docs/guide.html) from its source.

    python tools/build_guide.py

docs/guide.src.html holds {{Name}} placeholders. Each is filled from the macro of the
same name in paper/generated/numbers.tex, so the guide always quotes the same numbers
as the latest paper build. An unknown placeholder stops the build.
tools/build_paper.py runs this automatically after writing the macros.
"""
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "guide.src.html"
OUT = ROOT / "docs" / "guide.html"
NUMBERS = ROOT / "paper" / "generated" / "numbers.tex"


def tex_to_text(v):
    v = v.replace(r"\ensuremath{-}", "\u2212").replace(r"\%", "%").replace("{,}", ",")
    v = v.replace(r"\&", "&").replace("~", "\u00a0").replace("--", "\u2013")
    v = re.sub(r"\\(?:textit|emph|textbf)\{([^}]*)\}", r"\1", v)
    if "\\" in v or "{" in v:
        raise ValueError(f"cannot convert LaTeX value {v!r}")
    return v.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def load_macros():
    text = NUMBERS.read_text(encoding="utf-8")
    macros = {}
    for name, value in re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", text, flags=re.M):
        macros[name] = value
    return macros


def build():
    macros = load_macros()
    macros_txt = {"GuideBuilt": date.today().isoformat()}
    src = SRC.read_text(encoding="utf-8")
    missing = []

    def fill(m):
        name = m.group(1)
        if name in macros_txt:
            return macros_txt[name]
        if name not in macros:
            missing.append(name)
            return m.group(0)
        return tex_to_text(macros[name])

    html = re.sub(r"\{\{(\w+)\}\}", fill, src)
    if missing:
        sys.exit(f"build_guide: no macro for {sorted(set(missing))} in {NUMBERS.name}")
    OUT.write_text(html, encoding="utf-8")
    n = len(re.findall(r"\{\{\w+\}\}", src))
    print(f"guide: {n} numbers filled -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
