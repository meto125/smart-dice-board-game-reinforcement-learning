"""Prints the Markdown result tables as aligned boxes in the terminal.

    python dicerl/console.py                          show all saved results
    python dicerl/console.py results/ext_reward.md    show one saved result
"""
import os
import re
import shutil
import sys
import textwrap
from pathlib import Path


def _wrap(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width, break_long_words=False, break_on_hyphens=False) or [""]


def _style(text: str, code: str) -> str:
    """Bold/colour, but only in a real terminal (never in piped output or log files)."""
    return f"\033[{code}m{text}\033[0m" if sys.stdout.isatty() else text


def _bold_spans(text: str) -> str:
    """Turn Markdown **bold** into terminal bold and drop the stars of *italics*."""
    text = re.sub(r"(?<!\*)\*(\w[^*]*)\*(?!\*)", r"\1", text)
    return re.sub(r"\*\*(.+?)\*\*", lambda m: _style(m.group(1), "1"), text, flags=re.S)


def _column_widths(header, rows, room):
    """Narrowest header wrapping (1 line, 2 lines, ...) that fits into ``room`` characters."""
    cells = [max(len(r[c]) for r in rows) for c in range(len(header))]
    words = [max(map(len, h.split())) for h in header]
    for lines in range(1, 7):
        widths = []
        for h, cell, word in zip(header, cells, words):
            w = max(cell, word)
            while len(_wrap(h, w)) > lines:
                w += 1
            widths.append(w)
        if sum(widths) <= room:
            return widths
    while sum(widths) > room and max(widths) > 12:      # still too wide: wrap the widest column
        widths[widths.index(max(widths))] -= 1
    return widths


def format_table(header: list[str], rows: list[list[str]], width: int) -> str:
    strong = [["**" in c for c in r] for r in rows]
    # "±" and "—" take up two cells in the classic cmd window and would shift the borders
    plain = str.maketrans({"±": "+/-", "—": "-"})
    header = [h.translate(plain) for h in header]
    rows = [[c.replace("**", "").translate(plain) for c in r] for r in rows]
    n = len(header)
    pad = " "
    widths = _column_widths(header, rows, width - 3 * n - 1)
    if sum(widths) + 3 * n + 1 > width:                 # small window: drop the cell padding
        pad = ""
        widths = _column_widths(header, rows, width - n - 1)
    # number columns are right-aligned, text columns left-aligned
    right = [all(re.match(r"[-\d]", r[c]) for r in rows) for c in range(n)]
    grouped = any(a[0] == b[0] for a, b in zip(rows, rows[1:]))

    def rule(left, mid, end):
        return left + mid.join("─" * (w + 2 * len(pad)) for w in widths) + end

    def line(cells, bold):
        wrapped = [_wrap(c, w) for c, w in zip(cells, widths)]
        out = []
        for k in range(max(map(len, wrapped))):
            parts = []
            for c, w in enumerate(widths):
                text = wrapped[c][k] if k < len(wrapped[c]) else ""
                text = text.rjust(w) if right[c] else text.ljust(w)
                parts.append(_style(text, bold[c]) if bold[c] else text)
            out.append("│" + pad + f"{pad}│{pad}".join(parts) + pad + "│")
        return out

    out = [rule("┌", "┬", "┐")] + line(header, ["1;36"] * n) + [rule("├", "┼", "┤")]
    for i, r in enumerate(rows):
        same = grouped and i > 0 and r[0] == rows[i - 1][0]
        if grouped and i > 0 and not same:
            out.append(rule("├", "┼", "┤"))             # line between boards
        out += line([""] + r[1:] if same else r, ["1;33" if s else "" for s in strong[i]])
    return "\n".join(out + [rule("└", "┴", "┘")])


def show(markdown: str) -> None:
    """Print Markdown text: tables as boxes, headings in bold, paragraphs wrapped."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")        # box characters also work when piped
    if os.name == "nt" and sys.stdout.isatty():
        os.system("")                                   # switches on colours in cmd.exe
    width = shutil.get_terminal_size((120, 30)).columns - 1
    prose = min(width, 110)
    lines, i = markdown.splitlines(), 0
    while i < len(lines):
        text = lines[i]
        if text.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            box = format_table(block[0], block[2:], width)
            print(box)
            needed = len(box.splitlines()[0])
            if needed > width:
                print(f"(This table needs a window at least {needed + 1} characters wide.)")
            continue
        if text.startswith("#"):
            title = text.lstrip("# ")
            print(_style(f"{title}\n{'═' * len(title)}", "1"))
        elif text.startswith("- "):
            body = _wrap(text[2:], prose - 4)
            print(_bold_spans("  • " + "\n    ".join(body)))
        else:
            print(_bold_spans("\n".join(_wrap(text, prose))))
        i += 1
    sys.stdout.flush()


if __name__ == "__main__":
    results = Path(__file__).resolve().parents[1] / "results"
    names = ["core_table", "ext_stochastic", "ext_shield", "ext_dynamic", "ext_reward"]
    files = [Path(a) for a in sys.argv[1:]] or [f for f in (results / f"{n}.md" for n in names) if f.exists()]
    for f in files:
        print()
        show(f.read_text(encoding="utf-8"))
