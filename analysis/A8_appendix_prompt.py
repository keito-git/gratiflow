"""
A8_appendix_prompt.py
=====================
Regenerates the verbatim Affect-Analysis prompt printed in Appendix A.5.

Why this exists
---------------
The submitted manuscript printed an obsolete version of this prompt, which is
correction C5 of the response letter. The appendix must therefore reproduce the
prompt that the reported experiments actually executed, and it must stay in
step with the source if that source is ever touched. This script extracts the
prompt straight from the execution script and emits the block that Appendix A.5
contains, so the appendix is regenerable rather than hand-maintained.

Line wrapping
-------------
The prompt has no newlines inside its long lines, so any printed form must wrap.
Wrapping is done on DISPLAY width, not character count: the few-shot examples are
Japanese, and a full-width character occupies two columns in a monospaced face.
An earlier version counted every character as one column, which pushed four
Japanese lines past the frame. LaTeX does not warn about this, because a Verbatim
environment does not break lines and does not report an overfull box, so the
defect is only visible by rendering the page.

At \\footnotesize in this 11 pt document the 160 mm text block fits roughly 95
monospaced columns; the limit below leaves a margin on top of that.

Usage
-----
  python3 A8_appendix_prompt.py            # print the block
  python3 A8_appendix_prompt.py --check    # verify the manuscript matches
  python3 A8_appendix_prompt.py --write    # rewrite the block in the manuscript

Author: Keito Inoshita
Date  : 2026-09-02
"""

from __future__ import annotations

import argparse
import ast
import re
import textwrap
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
SOURCE = PROJECT / "python" / "generate_and_run_ext_study1_fixed.py"
TEX = HERE.parent / "03_manuscript" / "main_jaihc.tex"

LIMIT = 88          # display columns; the frame holds about 95 at \footnotesize
CJK = re.compile(r"[぀-ゟ゠-ヿ一-鿿、。「」『』（）]")


def display_width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def wrap_line(line: str) -> list[str]:
    if display_width(line) <= LIMIT:
        return [line]
    indent = len(line) - len(line.lstrip())
    cont = " " * (indent + 2)
    if CJK.search(line):
        # Japanese has no spaces to break on, so break on display width instead.
        out, cur = [], ""
        for ch in line:
            if display_width(cur) + display_width(ch) > LIMIT:
                out.append(cur)
                cur = cont + ch
            else:
                cur += ch
        if cur.strip():
            out.append(cur)
        return out
    return textwrap.wrap(line, width=LIMIT, subsequent_indent=cont,
                         break_long_words=False, break_on_hyphens=False) or [line]


def extract_prompt() -> str:
    """The executed AFFECT_SYSTEM_PROMPT, read from the execution script."""
    src = SOURCE.read_text(encoding="utf-8")
    m = re.search(r"AFFECT_SYSTEM_PROMPT = (\(.*?\n\))\n", src, re.S)
    if not m:
        raise SystemExit(f"AFFECT_SYSTEM_PROMPT not found in {SOURCE}")
    return ast.literal_eval(m.group(1))


def build_block() -> str:
    lines: list[str] = []
    for line in extract_prompt().splitlines():
        lines.extend(wrap_line(line))
    over = [l for l in lines if display_width(l) > LIMIT]
    if over:
        raise SystemExit(f"{len(over)} line(s) still exceed {LIMIT} columns")
    return "\n".join(lines)


def current_block() -> str | None:
    m = re.search(r"label=affect\]\n(.*?)\\end\{Verbatim\}", TEX.read_text(encoding="utf-8"), re.S)
    return m.group(1).rstrip("\n") if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="verify that Appendix A.5 matches the executed prompt")
    ap.add_argument("--write", action="store_true",
                    help="rewrite the Appendix A.5 block in the manuscript")
    args = ap.parse_args()

    block = build_block()
    widths = [display_width(l) for l in block.split("\n")]
    print(f"{len(widths)} lines, max display width {max(widths)} (limit {LIMIT})")

    if args.check:
        cur = current_block()
        if cur is None:
            raise SystemExit("no Verbatim block labelled 'affect' found in the manuscript")
        print("manuscript matches the executed prompt" if cur == block
              else "MISMATCH: the manuscript block differs from the executed prompt")
        raise SystemExit(0 if cur == block else 1)

    if args.write:
        tex = TEX.read_text(encoding="utf-8")
        new = re.sub(r"(label=affect\]\n).*?(\\end\{Verbatim\})",
                     lambda m: m.group(1) + block + "\n" + m.group(2), tex, flags=re.S)
        TEX.write_text(new, encoding="utf-8")
        print(f"rewrote the Appendix A.5 block in {TEX}")
        return

    print()
    print(block)


if __name__ == "__main__":
    main()
