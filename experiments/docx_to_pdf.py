"""
Convert the project's generated .docx files to PDF without Word or LibreOffice:
python-docx -> styled HTML -> PyMuPDF Story layout (no external programs).

Handles what the generators produce: title, headings, paragraphs with bold/italic runs, bullet lists,
tables (header shading, cell fills, column widths) and inline PNG images.

Usage:
    python -m experiments.docx_to_pdf docs/Literature_Survey.docx docs/Research_Gaps.docx
"""

import base64
import html
import sys
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn

CSS = """
@page { size: A4; margin: 20mm 22mm; }
body { font-family: Calibri, 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; color: #1F2328; line-height: 1.38; }
h1.title { font-size: 20pt; color: #1F4E79; margin: 0 0 4pt; line-height: 1.2; }
h1 { font-size: 15pt; color: #1F4E79; margin: 16pt 0 5pt; break-after: avoid; }
h2 { font-size: 12.5pt; color: #1F4E79; margin: 12pt 0 4pt; break-after: avoid; }
h3 { font-size: 11pt; color: #1F4E79; margin: 10pt 0 4pt; break-after: avoid; }
p { margin: 0 0 6pt; }
p.sub { color: #5B636E; font-size: 10pt; margin-bottom: 14pt; }
p.small { font-size: 9pt; color: #5B636E; }
p.ref { font-size: 9.5pt; padding-left: 6mm; text-indent: -6mm; margin-bottom: 3pt; }
p.code { font-family: Consolas, monospace; font-size: 9pt; margin: 0 0 0 5mm; white-space: pre-wrap; }
ul { margin: 0 0 6pt 0; padding-left: 16pt; }
li { margin-bottom: 3pt; }
table { border-collapse: collapse; margin: 2pt 0 10pt; }
th, td { border: 0.6pt solid #9AA4AE; padding: 3pt 4pt; vertical-align: top; font-size: 8.5pt; line-height: 1.25; }
th { text-align: left; color: #1F4E79; border-bottom: 1.4pt solid #1F4E79; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
img { display: block; margin: 6pt auto 2pt; max-width: 100%; }
"""


def runs_html(p):
    out = []
    for r in p.runs:
        t = html.escape(r.text)
        if not t:
            continue
        if r.bold:
            t = f"<b>{t}</b>"
        if r.italic:
            t = f"<i>{t}</i>"
        out.append(t)
    return "".join(out)


STATUS_TEXT = {"E2F0D9": "#2E7D32", "FFF2CC": "#9A6700", "F4CCCC": "#B42318"}   # green / amber / red


def cell_fill(cell):
    shd = cell._tc.tcPr.find(qn("w:shd")) if cell._tc.tcPr is not None else None
    return shd.get(qn("w:fill")) if shd is not None else None


def table_html(t):
    widths = [c.width.cm if c.width else 1.0 for c in t.rows[0].cells]
    total = sum(widths)
    cols = "".join(f'<col width="{100 * w / total:.1f}%">' for w in widths)
    rows = []
    for i, row in enumerate(t.rows):
        tag = "th" if i == 0 else "td"
        cells = []
        for c in row.cells:
            # PyMuPDF Story repeats cell backgrounds on later pages, so fills become text colour instead
            fill = (cell_fill(c) or "").upper()
            body = "<br>".join(runs_html(p) for p in c.paragraphs)
            if i and fill in STATUS_TEXT:
                body = f'<b><span style="color:{STATUS_TEXT[fill]}">{body}</span></b>'
            cells.append(f"<{tag}>{body}</{tag}>")
        r = "<tr>" + "".join(cells) + "</tr>"
        rows.append(f"<thead>{r}</thead><tbody>" if i == 0 else r)
    return f'<table width="100%">{cols}{''.join(rows)}</tbody></table>'


def images_in(p, doc):
    out = []
    for blip in p._p.iter(qn("a:blip")):
        rid = blip.get(qn("r:embed"))
        part = doc.part.related_parts[rid]
        ext = part.content_type.split("/")[-1]
        b64 = base64.b64encode(part.blob).decode()
        extent = next(p._p.iter(qn("wp:extent")), None)
        # fixed size in pt (12700 EMU = 1 pt): without a height, Story shrinks an image to fit the
        # space left on the page instead of moving it to the next page
        w = (f' width="{int(extent.get("cx")) / 12700:.0f}" height="{int(extent.get("cy")) / 12700:.0f}"'
             if extent is not None else "")
        out.append(f'<img src="data:image/{ext};base64,{b64}"{w}>')
    return "".join(out)


def to_html(path: Path) -> str:
    doc = Document(path)
    body, in_list = [], False
    block_items = doc.element.body.iterchildren()
    tables = {t._tbl: t for t in doc.tables}
    paras = {p._p: p for p in doc.paragraphs}
    for el in block_items:
        if el in tables:
            if in_list:
                body.append("</ul>")
                in_list = False
            body.append(table_html(tables[el]))
            continue
        p = paras.get(el)
        if p is None:
            continue
        style = p.style.name
        img = images_in(p, doc)
        text = runs_html(p)
        if style == "List Bullet":
            if not in_list:
                body.append("<ul>")
                in_list = True
            body.append(f"<li>{text}</li>")
            continue
        if in_list:
            body.append("</ul>")
            in_list = False
        if img:
            body.append(img)
        elif style == "Title":
            body.append(f'<h1 class="title">{text}</h1>')
        elif style.startswith("Heading"):
            lvl = style.split()[-1]
            body.append(f"<h{lvl}>{text}</h{lvl}>")
        elif not text.strip():
            continue
        else:
            sizes = {r.font.size.pt for r in p.runs if r.font.size}
            fonts = {r.font.name for r in p.runs if r.font.name}
            indent = p.paragraph_format.first_line_indent
            if "Consolas" in fonts:
                cls = "code"
            elif indent is not None and indent < 0:
                cls = "ref"
            elif len(body) <= 1 and sizes == {10.0}:
                cls = "sub"
            elif sizes and max(sizes) <= 9.0:
                cls = "small"
            else:
                cls = ""
            body.append(f'<p class="{cls}">{text}</p>' if cls else f"<p>{text}</p>")
    if in_list:
        body.append("</ul>")
    title = html.escape(next((p.text for p in doc.paragraphs if p.style.name == "Title"), path.stem))
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
            f"<style>{CSS}</style></head><body>{''.join(body)}</body></html>")


def convert(path: Path) -> Path:
    import pymupdf
    out = path.with_suffix(".pdf").resolve()
    story = pymupdf.Story(html=to_html(path))
    writer = pymupdf.DocumentWriter(str(out))
    page = pymupdf.paper_rect("a4")
    frame = page + (62, 57, -62, -57)          # ~22 mm sides, 20 mm top/bottom
    more = 1
    while more:
        dev = writer.begin_page(page)
        more, _ = story.place(frame)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return out


if __name__ == "__main__":
    for a in sys.argv[1:]:
        print("written", convert(Path(a)))
