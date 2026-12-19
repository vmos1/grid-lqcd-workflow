"""Render a markdown report to one self-contained HTML page (figures inlined), for publishing.

To keep a published page's link, republish the output to that same page.

Handles the subset of markdown such a report uses: # / ## headings, **bold**-only lines as
subheadings, paragraphs, '- ' bullet lists with two-space continuation lines, pipe tables,
images (inlined as base64 data URIs, with the following paragraph as the caption), inline
**bold**, `code`, escaped \\*. Section stamps ('Updated on ...') are dropped.

usage: python3 render_candidates_brief.py <brief.md> <out.html> [--page-title T] [--eyebrow E]
       [--footer F] [--search S]   (system python 3.6 is enough; the defaults are the first brief's)
"""
import argparse
import base64
import html
import os
import re

_ap = argparse.ArgumentParser()
_ap.add_argument("src")
_ap.add_argument("out")
_ap.add_argument("--page-title", default="48³×96 HMC Candidates")
_ap.add_argument("--eyebrow", default="HMC tuning · 2+1 clover · November 2026")
_ap.add_argument("--footer", default="Grid and Chroma runs on Perlmutter, 40 GB A100 nodes. "
                 "Every number is from the runs described in each section.")
_ap.add_argument("--search", default="", help="a short description for the page's search tag")
_ARGS = _ap.parse_args()
SRC, OUT = _ARGS.src, _ARGS.out
DOCS = os.path.dirname(os.path.abspath(SRC))

CSS = r"""
/* Layout: one reading column for prose; tables and figures run the full container width. */
:root {
  --bg: #f6f7f9;
  --surface: #ffffff;
  --ink: #1a2230;
  --muted: #586374;
  --rule: #d9dee6;
  --accent: #1d5c96;
  --accent-soft: #e7eef6;
  --plate: #ffffff;
  --font-display: "Space Grotesk", system-ui, -apple-system, "Segoe UI", sans-serif;
  --font-body: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #10151c;
    --surface: #17202a;
    --ink: #e2e7ee;
    --muted: #9aa5b4;
    --rule: #2a3542;
    --accent: #84b6e6;
    --accent-soft: #1c2a39;
    --plate: #ffffff;
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #10151c;
  --surface: #17202a;
  --ink: #e2e7ee;
  --muted: #9aa5b4;
  --rule: #2a3542;
  --accent: #84b6e6;
  --accent-soft: #1c2a39;
  --plate: #ffffff;
  color-scheme: dark;
}
body {
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font-body);
  font-size: 16px;
  line-height: 1.6;
  padding-left: max(16px, env(safe-area-inset-left, 0px));
  padding-right: max(16px, env(safe-area-inset-right, 0px));
}
.page {
  max-width: 1120px;
  margin: 0 auto;
  padding-block: 40px 72px;
  display: flex;
  flex-direction: column;
  gap: 18px;
}
.prose, h2, h3, p, ul { max-width: 74ch; }
header { display: flex; flex-direction: column; gap: 12px; padding-bottom: 8px; }
.eyebrow {
  font-family: var(--font-mono);
  font-size: 0.78rem;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--muted);
}
h1 {
  font-family: var(--font-display);
  font-weight: 600;
  font-size: clamp(1.7rem, 3.4vw, 2.4rem);
  line-height: 1.15;
  margin: 0;
  text-wrap: balance;
  max-width: 30ch;
}
.spec {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 8px;
  margin: 0;
  padding: 0;
  list-style: none;
  max-width: none;
}
.spec li {
  font-family: var(--font-mono);
  font-size: 0.8rem;
  padding: 2px 8px;
  border: 1px solid var(--rule);
  border-radius: 4px;
  background: var(--surface);
  color: var(--ink);
}
nav ol {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 18px;
  margin: 0;
  padding: 0;
  list-style: none;
  font-size: 0.88rem;
}
nav a { color: var(--accent); text-decoration: none; }
nav a:hover { text-decoration: underline; }
section { display: flex; flex-direction: column; gap: 14px; padding-top: 22px; border-top: 1px solid var(--rule); }
h2 {
  font-family: var(--font-display);
  font-weight: 600;
  font-size: 1.45rem;
  line-height: 1.25;
  margin: 0;
  text-wrap: balance;
}
h3 {
  font-family: var(--font-display);
  font-weight: 600;
  font-size: 1.05rem;
  margin: 6px 0 0;
}
p { margin: 0; }
ul { margin: 0; padding-left: 1.2em; display: flex; flex-direction: column; gap: 8px; }
strong { font-weight: 600; }
a { color: var(--accent); text-underline-offset: 2px; }
a:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 2px; }
code {
  font-family: var(--font-mono);
  font-size: 0.86em;
  background: var(--accent-soft);
  padding: 1px 4px;
  border-radius: 3px;
}
.note { font-size: 0.88rem; color: var(--muted); }
.table-wrap {
  overflow-x: auto;
  border: 1px solid var(--rule);
  border-radius: 6px;
  background: var(--surface);
}
table {
  border-collapse: collapse;
  width: 100%;
  font-size: 0.84rem;
  line-height: 1.4;
  font-variant-numeric: tabular-nums;
}
th, td { padding: 7px 10px; text-align: left; vertical-align: top; border-bottom: 1px solid var(--rule); }
th { background: var(--accent-soft); font-weight: 600; }
tr:last-child td { border-bottom: none; }
td:first-child { font-weight: 500; white-space: nowrap; }
figure { margin: 0; display: flex; flex-direction: column; gap: 8px; }
.plate { background: var(--plate); border: 1px solid var(--rule); border-radius: 6px; padding: 8px; }
.plate img { display: block; width: 100%; max-width: 100%; height: auto; }
figcaption { font-size: 0.86rem; color: var(--muted); max-width: 90ch; }
footer { font-size: 0.82rem; color: var(--muted); border-top: 1px solid var(--rule); padding-top: 14px; }
@media (max-width: 600px) {
  body { font-size: 15px; }
  .page { padding-block: 24px 48px; }
}
"""

SPEC = ["48³×96", "β 6.3", "clover c_SW 1.2054", "2+1 flavours", "m_l −0.2416, m_s −0.2050",
        "force-gradient, trajectory length 1.0", "4 × A100 40 GB nodes"]


def inline(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = s.replace("\\*", "*")
    s = s.replace("e^−ΔH", "e<sup>−ΔH</sup>")
    s = re.sub(r"§(\d)", r'<a href="#s\1">§\1</a>', s)
    return s


def image(alt, path):
    data = open(os.path.join(DOCS, path), "rb").read()
    uri = "data:image/png;base64," + base64.b64encode(data).decode("ascii")
    return '<div class="plate"><img src="%s" alt="%s" loading="lazy"></div>' % (uri, html.escape(alt))


def table(rows):
    cells = [r.strip().strip("|").split("|") for r in rows]
    head, body = cells[0], cells[2:]
    out = ['<div class="table-wrap"><table><thead><tr>']
    out += ["<th>%s</th>" % inline(c.strip()) for c in head]
    out.append("</tr></thead><tbody>")
    for r in body:
        out.append("<tr>" + "".join("<td>%s</td>" % inline(c.strip()) for c in r) + "</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


def main():
    lines = [l for l in open(SRC, encoding="utf-8").read().split("\n")
             if not re.match(r"^Updated on \d{4}-\d\d-\d\d ", l)]
    title, sections, cur = None, [], None
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("# "):
            title = line[2:].strip()
            i += 1
            continue
        if line.startswith("## "):
            text = line[3:].strip()
            m = re.match(r"(\d+)\.", text)
            sid = "s" + m.group(1) if m else "summary"
            cur = {"id": sid, "title": text, "body": []}
            sections.append(cur)
            i += 1
            continue
        body = cur["body"]
        if line.startswith("|"):
            rows = []
            while i < n and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            body.append(table(rows))
            continue
        m = re.match(r"^!\[(.*?)\]\((.*?)\)\s*$", line)
        if m:
            fig = ["<figure>", image(m.group(1), m.group(2))]
            i += 1
            while i < n and not lines[i].strip():
                i += 1
            if i < n and not re.match(r"^(- |\||!|#|\*\*)", lines[i]):
                cap = []
                while i < n and lines[i].strip():
                    cap.append(lines[i].strip())
                    i += 1
                fig.append("<figcaption>%s</figcaption>" % inline(" ".join(cap)))
            fig.append("</figure>")
            body.append("".join(fig))
            continue
        if line.startswith("- "):
            items = []
            while i < n and (lines[i].startswith("- ") or lines[i].startswith("  ")):
                if lines[i].startswith("- "):
                    items.append(lines[i][2:].strip())
                else:
                    items[-1] += " " + lines[i].strip()
                i += 1
            body.append("<ul>" + "".join("<li>%s</li>" % inline(t) for t in items) + "</ul>")
            continue
        para = []
        while i < n and lines[i].strip() and not re.match(r"^(- |\||!\[|#)", lines[i]):
            para.append(lines[i].strip())
            i += 1
        text = " ".join(para)
        if re.match(r"^\*\*[^*]+\*\*$", text):
            body.append("<h3>%s</h3>" % inline(text[2:-2]))
        elif text.startswith("\\*") or text.startswith("†"):
            body.append('<p class="note">%s</p>' % inline(text))
        else:
            body.append("<p>%s</p>" % inline(text))

    nav = "".join('<li><a href="#%s">%s</a></li>' % (s["id"], html.escape(s["title"])) for s in sections)
    parts = [
        "<!DOCTYPE html>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>%s</title>" % html.escape(_ARGS.page_title),
    ]
    if _ARGS.search:
        parts.append('<meta name="claude:search" content="%s">' % html.escape(_ARGS.search))
    parts += [
        '<meta name="claude:viewport-fit-sides" content="cover">',
        '<link rel="preconnect" href="https://fonts.googleapis.com">',
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>',
        '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600'
        '&family=IBM+Plex+Mono:wght@400;500&family=Space+Grotesk:wght@500;600&display=swap">',
        "<style>%s</style>" % CSS,
        '<div class="page">',
        "<header>",
        '<div class="eyebrow">%s</div>' % html.escape(_ARGS.eyebrow),
        "<h1>%s</h1>" % inline(title),
        '<ul class="spec">%s</ul>' % "".join("<li>%s</li>" % html.escape(s) for s in SPEC),
        '<nav aria-label="Sections"><ol>%s</ol></nav>' % nav,
        "</header>",
    ]
    for s in sections:
        parts.append('<section id="%s"><h2>%s</h2>%s</section>'
                     % (s["id"], inline(s["title"]), "".join(s["body"])))
    parts.append("<footer>%s</footer>" % html.escape(_ARGS.footer))
    parts.append("</div>")
    os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
    open(OUT, "w", encoding="utf-8").write("\n".join(parts) + "\n")
    print("wrote %s (%.1f MB)" % (OUT, os.path.getsize(OUT) / 1e6))


main()
