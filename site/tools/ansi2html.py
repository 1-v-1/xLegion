#!/usr/bin/env python3
"""Turn a terminal capture with colour codes into a standalone HTML page.

    tmux capture-pane -e -p -t <pane> > screen.ansi
    python3 ansi2html.py screen.ansi ../screens/spark-1x.html --title "DGX Spark, one GB10"

`capture-pane -e` keeps the SGR colour sequences (16 colours, the 256-colour palette and 24-bit
RGB); everything else (cursor moves, OSC titles) is dropped. The page draws the text in a <pre>
whose font size follows the frame's width, so an <iframe> of the page shows the whole screen at
any width. Python standard library only.
"""

import argparse
import html
import re
import sys
import unicodedata

# The 16 basic colours: a dark terminal palette close to the site's phosphor theme. Bright black
# (the dashboard's labels) is light enough for 4.5:1 contrast on the background.
BASIC = [
    "#0b120d", "#e5534b", "#57d36b", "#e3b341", "#5b8def", "#c46fd6", "#45c7d4", "#c9d6cb",
    "#7a8a7e", "#ff7b72", "#8af59b", "#ffd166", "#86aefc", "#e29bef", "#7fe3ee", "#f4fbf5",
]
FG = "#dce8dd"
BG = "#08100b"

SGR = re.compile(r"\x1b\[([0-9;:]*)m")
OTHER = re.compile(r"\x1b(\[[0-9;?]*[A-Za-ln-z@`]|\][^\x07\x1b]*(\x07|\x1b\\)|[()][0-9A-B]|[=>78DEHM])")


def xterm256(n):
    if n < 16:
        return BASIC[n]
    if n < 232:
        n -= 16
        steps = [0, 95, 135, 175, 215, 255]
        r, g, b = steps[n // 36], steps[(n // 6) % 6], steps[n % 6]
        return f"#{r:02x}{g:02x}{b:02x}"
    v = 8 + (n - 232) * 10
    return f"#{v:02x}{v:02x}{v:02x}"


def dim(color):
    r, g, b = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return f"#{r * 6 // 10:02x}{g * 6 // 10:02x}{b * 6 // 10:02x}"


class State:
    def __init__(self):
        self.reset()

    def reset(self):
        self.fg = self.bg = None
        self.bold = self.dim = self.italic = self.underline = self.reverse = False

    def apply(self, params):
        # Parameters are split by ';'. A colour can also come as one ':' group: 38:5:N, 38:2:R:G:B or
        # 38:2:CS:R:G:B (CS, the colourspace, is often empty); it is rewritten to the ';' form here.
        codes = []
        for group in (params or "0").split(";"):
            sub = group.split(":")
            if sub[0] == "58":
                continue  # underline colour: not drawn
            if len(sub) > 1 and sub[0] in ("38", "48"):
                if sub[1] == "2" and len(sub) >= 5:
                    sub = sub[:2] + sub[-3:]
                elif sub[1] == "5" and len(sub) >= 3:
                    sub = sub[:3]
                else:
                    sub = sub[:1] + ["-1"]
            elif len(sub) > 1:
                sub = sub[:1]  # 4:3 (curly underline) and the like: the base code only
            codes += [int(p) if p.lstrip("-").isdigit() else 0 for p in sub]
        i = 0
        while i < len(codes):
            c = codes[i]
            if c == 0:
                self.reset()
            elif c == 1:
                self.bold = True
            elif c == 2:
                self.dim = True
            elif c == 3:
                self.italic = True
            elif c == 4:
                self.underline = True
            elif c == 7:
                self.reverse = True
            elif c == 22:
                self.bold = self.dim = False
            elif c == 23:
                self.italic = False
            elif c == 24:
                self.underline = False
            elif c == 27:
                self.reverse = False
            elif 30 <= c <= 37:
                self.fg = BASIC[c - 30]
            elif 90 <= c <= 97:
                self.fg = BASIC[c - 90 + 8]
            elif c == 39:
                self.fg = None
            elif 40 <= c <= 47:
                self.bg = BASIC[c - 40]
            elif 100 <= c <= 107:
                self.bg = BASIC[c - 100 + 8]
            elif c == 49:
                self.bg = None
            elif c in (38, 48) and i + 1 < len(codes):
                if codes[i + 1] == 5 and i + 2 < len(codes):
                    color = xterm256(codes[i + 2])
                    i += 2
                elif codes[i + 1] == 2 and i + 4 < len(codes):
                    color = "#{:02x}{:02x}{:02x}".format(*(min(v, 255) for v in codes[i + 2:i + 5]))
                    i += 4
                else:
                    color = None
                if c == 38:
                    self.fg = color
                else:
                    self.bg = color
            i += 1

    def style(self):
        fg, bg = self.fg, self.bg
        if self.bold and fg in BASIC[:8]:
            fg = BASIC[BASIC.index(fg) + 8]
        if self.reverse:
            fg, bg = (bg or BG), (fg or FG)
        if self.dim:
            fg = dim(fg or FG)
        css = []
        if fg:
            css.append(f"color:{fg}")
        if bg:
            css.append(f"background:{bg}")
        if self.bold:
            css.append("font-weight:700")
        if self.italic:
            css.append("font-style:italic")
        if self.underline:
            css.append("text-decoration:underline")
        return ";".join(css)


def width(line):
    """Terminal cells a line takes: wide (East Asian) characters take two, combining marks none."""
    return sum(0 if unicodedata.combining(ch) else 2 if unicodedata.east_asian_width(ch) in "WF" else 1
               for ch in line)


def convert(text):
    state = State()
    out = []
    for line in text.rstrip("\n").split("\n"):
        line = OTHER.sub("", line.replace("\r", ""))
        pos = 0
        parts = []
        for m in SGR.finditer(line):
            parts.append((state.style(), line[pos:m.start()]))
            state.apply(m.group(1))
            pos = m.end()
        parts.append((state.style(), line[pos:]))
        row = []
        for style, chunk in parts:
            if not chunk:
                continue
            chunk = html.escape(chunk, quote=False)
            row.append(f'<span style="{style}">{chunk}</span>' if style else chunk)
        out.append("".join(row))
    cols = max((width(SGR.sub("", OTHER.sub("", l))) for l in text.rstrip("\n").split("\n")), default=80)
    return "\n".join(out), cols, len(out)


PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>{title}</title>
<style>
  html, body {{ margin: 0; background: {bg}; }}
  pre {{
    margin: 0;
    padding: 0;
    color: {fg};
    background: {bg};
    font-family: ui-monospace, "SF Mono", SFMono-Regular, "Cascadia Mono", Menlo, Consolas, "DejaVu Sans Mono", "Liberation Mono", monospace;
    /* One terminal cell is about 0.6em wide: the {cols} columns fill the frame's width. */
    font-size: calc(100vw / {cols} / 0.6);
    line-height: 1.2;
    white-space: pre;
    font-variant-ligatures: none;
  }}
</style>
</head>
<body>
<!-- {title}: {cols} x {rows} terminal, converted by site/tools/ansi2html.py -->
<pre role="img" aria-label="{title}">{body}</pre>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("input", help="capture-pane -e output ('-' for stdin)")
    ap.add_argument("output", help="the HTML page to write")
    ap.add_argument("--title", default="Legion dashboard", help="page title and label")
    ap.add_argument("--cols", type=int, help="the terminal's width (default: the longest line)")
    args = ap.parse_args()
    text = sys.stdin.read() if args.input == "-" else open(args.input, encoding="utf-8").read()
    body, cols, rows = convert(text)
    cols = args.cols or cols
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(PAGE.format(title=html.escape(args.title), bg=BG, fg=FG, cols=cols, rows=rows, body=body))
    # The embedding page sizes its <iframe> with this ratio (a cell is 0.6 x 1.2 em).
    print(f"{args.output}: {cols} x {rows}, aspect-ratio {cols * 6} / {rows * 12}")


if __name__ == "__main__":
    main()
