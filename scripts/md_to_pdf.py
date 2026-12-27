#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Minimal Markdown → PDF renderer for the RFB paper (ReportLab, no LaTeX needed).

Usage::

    python3 -m pip install --target .tmp/pylibs reportlab
    PYTHONPATH=.tmp/pylibs python3 scripts/md_to_pdf.py docs/paper/RFB_paper_final.md \
        docs/paper/RFB_paper_final.pdf --title "Restricted Financial Benchmark"

Supports: ATX headings (#..####), paragraphs, bold/italic/inline code/links,
bullet & numbered lists, blockquotes, fenced code blocks, pipe tables, images
(``![alt](path)``), horizontal rules, and ``<!-- pagebreak -->``.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

try:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        Image,
        KeepTogether,
        ListFlowable,
        ListItem,
        PageBreak,
        Paragraph,
        Preformatted,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
except ImportError:  # pragma: no cover
    sys.stderr.write("缺少 reportlab：python3 -m pip install --target .tmp/pylibs reportlab\n")
    raise

FONT_CANDIDATES = {
    "body": ["/Library/Fonts/Arial Unicode.ttf",
             "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"],
    "bold": ["/System/Library/Fonts/STHeiti Medium.ttc",
             "/Library/Fonts/Arial Unicode.ttf"],
    "mono": ["/System/Library/Fonts/STHeiti Light.ttc",
              "/Library/Fonts/Arial Unicode.ttf"],
}

INK = colors.HexColor("#1c1917")
MUTED = colors.HexColor("#6b6257")
ACCENT = colors.HexColor("#b23a2b")
ACCENT2 = colors.HexColor("#1f5f5b")
SOFT = colors.HexColor("#f4f1ea")
LINE = colors.HexColor("#d8cfc0")


def _register_fonts() -> Tuple[str, str, str]:
    names = {}
    for role, paths in FONT_CANDIDATES.items():
        chosen = next((p for p in paths if os.path.exists(p)), None)
        if chosen is None:
            names[role] = "Helvetica"
            continue
        name = f"RFB-{role}"
        try:
            pdfmetrics.registerFont(TTFont(name, chosen))
            names[role] = name
        except Exception:  # pragma: no cover
            names[role] = "Helvetica"
    try:
        pdfmetrics.registerFontFamily(
            "RFB-body", normal=names["body"], bold=names["bold"],
            italic=names["body"], boldItalic=names["bold"])
    except Exception:  # pragma: no cover
        pass
    return names["body"], names["bold"], names["mono"]


def _styles(body: str, bold: str, mono: str):
    ss = getSampleStyleSheet()
    out = {}
    out["title"] = ParagraphStyle(
        "RFBTitle", parent=ss["Title"], fontName=bold, fontSize=20,
        leading=25, textColor=INK, alignment=TA_LEFT, spaceAfter=4)
    out["h1"] = ParagraphStyle(
        "RFBH1", parent=ss["Heading1"], fontName=bold, fontSize=15.5,
        leading=20, textColor=INK, spaceBefore=14, spaceAfter=6)
    out["h2"] = ParagraphStyle(
        "RFBH2", parent=ss["Heading2"], fontName=bold, fontSize=12.8,
        leading=17, textColor=colors.HexColor("#14304a"), spaceBefore=11,
        spaceAfter=5)
    out["h3"] = ParagraphStyle(
        "RFBH3", parent=ss["Heading3"], fontName=bold, fontSize=11.2,
        leading=15, textColor=colors.HexColor("#14304a"), spaceBefore=9,
        spaceAfter=4)
    out["h4"] = ParagraphStyle(
        "RFBH4", parent=ss["Heading4"], fontName=bold, fontSize=10.4,
        leading=14, textColor=ACCENT2, spaceBefore=7, spaceAfter=3)
    out["body"] = ParagraphStyle(
        "RFBBody", parent=ss["BodyText"], fontName=body, fontSize=9.6,
        leading=14.2, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6)
    out["bullet"] = ParagraphStyle(
        "RFBBullet", parent=out["body"], fontSize=9.4, leading=13.6,
        spaceAfter=2.5)
    out["quote"] = ParagraphStyle(
        "RFBQuote", parent=out["body"], fontName=body, fontSize=9.0,
        leading=13.0, textColor=MUTED, leftIndent=8, rightIndent=8,
        spaceBefore=2, spaceAfter=7)
    out["code"] = ParagraphStyle(
        "RFBCode", parent=ss["Code"], fontName=mono, fontSize=7.6,
        leading=10.0, textColor=colors.HexColor("#1f2937"))
    out["table"] = ParagraphStyle(
        "RFBTable", parent=out["body"], fontSize=7.9, leading=10.4,
        alignment=TA_LEFT, spaceAfter=0)
    out["table_head"] = ParagraphStyle(
        "RFBTableHead", parent=out["table"], fontName=bold,
        textColor=colors.white)
    out["caption"] = ParagraphStyle(
        "RFBCaption", parent=out["body"], fontSize=8.2, leading=11,
        textColor=MUTED, alignment=TA_CENTER, spaceBefore=2, spaceAfter=8)
    return out


def _inline(text: str) -> str:
    """Escape XML and translate inline Markdown to ReportLab paragraph markup."""
    s = text
    # protect inline code first
    code_slots: List[str] = []

    def _code(m):
        code_slots.append(m.group(1))
        return f"\x00CODE{len(code_slots) - 1}\x00"

    s = re.sub(r"`([^`]+)`", _code, s)
    s = (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
    # links [text](url)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)",
               lambda m: (f'<link href="{m.group(2)}" color="#1f5f7a">'
                           f"{m.group(1)}</link>"), s)
    # images are handled at block level; if inline remains, keep alt text
    s = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", lambda m: m.group(1), s)
    # bold / italic
    s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?!\*)", r"<i>\1</i>", s)
    # restore inline code as colored font
    for i, code in enumerate(code_slots):
        esc = code.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        s = s.replace(f"\x00CODE{i}\x00",
                      f'<font name="Courier" size="8.2" color="#8b1a1a">{esc}</font>')
    return s


def _split_table_row(line: str) -> List[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    # split on | not escaped
    cells = re.split(r"(?<!\\)\|", line)
    return [c.strip().replace("\\|", "|") for c in cells]


def _is_table_sep(line: str) -> bool:
    cells = _split_table_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c or "") for c in cells)


def _build_flowables(md: str, base_dir: Path, st: dict, usable_width: float) -> list:
    flow = []
    lines = md.replace("\r\n", "\n").split("\n")
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # page break
        if stripped in ("<!-- pagebreak -->", "<!--pagebreak-->"):
            flow.append(PageBreak())
            i += 1
            continue

        # fenced code block
        if stripped.startswith("```"):
            lang = stripped[3:].strip()
            j = i + 1
            buf = []
            while j < n and not lines[j].strip().startswith("```"):
                buf.append(lines[j])
                j += 1
            code = "\n".join(buf)
            # wrap long lines for readability
            wrapped = []
            for ln in code.split("\n"):
                while len(ln) > 108:
                    wrapped.append(ln[:108])
                    ln = "  " + ln[108:]
                wrapped.append(ln)
            all_ascii = all(ord(ch) < 128 for ch in code)
            if all_ascii:
                pre = Preformatted("\n".join(wrapped), st["code"])
            else:
                # mixed CJK: use Paragraph so glyphs render
                pre = Paragraph(
                    "<br/>".join(_inline(x) if x else "&nbsp;" for x in wrapped),
                    ParagraphStyle("codeCJK", parent=st["code"], fontName=st["body"].fontName))
            tbl = Table([[pre]], colWidths=[usable_width])
            tbl.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, -1), SOFT),
                ("BOX", (0, 0), (-1, -1), 0.4, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            flow.append(Spacer(1, 2))
            flow.append(tbl)
            flow.append(Spacer(1, 7))
            i = j + 1
            continue

        # image on its own line
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", stripped)
        if m:
            alt, rel = m.group(1), m.group(2)
            p = (base_dir / rel).resolve()
            if p.exists():
                from reportlab.lib.utils import ImageReader
                try:
                    ir = ImageReader(str(p))
                    iw, ih = ir.getSize()
                    w = min(usable_width, float(iw))
                    h = ih * w / iw if iw else 100
                    max_h = 190 * mm
                    if h > max_h:
                        h = max_h
                        w = iw * h / ih
                    flow.append(Image(str(p), width=w, height=h))
                    flow.append(Spacer(1, 3))
                    if alt:
                        flow.append(Paragraph(_inline(alt), st["caption"]))
                    else:
                        flow.append(Spacer(1, 6))
                except Exception:
                    flow.append(Paragraph(f"[图缺失: {alt}]", st["caption"]))
            else:
                flow.append(Paragraph(f"[图缺失: {alt} — {rel}]", st["caption"]))
            i += 1
            continue

        # headings
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            level = len(m.group(1))
            text = m.group(2).strip()
            key = {1: "h1", 2: "h2", 3: "h3", 4: "h4"}[level]
            flow.append(Paragraph(_inline(text), st[key]))
            i += 1
            continue

        # horizontal rule
        if re.fullmatch(r"(-{3,}|\*{3,}|_{3,})", stripped):
            tbl = Table([[""]], colWidths=[usable_width], rowHeights=[2])
            tbl.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE)]))
            flow.append(Spacer(1, 4))
            flow.append(tbl)
            flow.append(Spacer(1, 6))
            i += 1
            continue

        # table
        if stripped.startswith("|") and i + 1 < n and _is_table_sep(lines[i + 1]):
            header = _split_table_row(stripped)
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_table_row(lines[i]))
                i += 1
            ncol = len(header)
            rows = [(r + [""] * ncol)[:ncol] for r in rows]
            # Choose the largest font size (8.0 → 6.0 pt) for which the widest
            # unbreakable token in each column fits without mid-token wrapping.
            # Header text may wrap at spaces; numeric cells must stay on one line.
            def _longest_word(txt: str) -> int:
                words = str(txt).replace("/", "/ ").split()
                return max((len(w) for w in words), default=1)

            req_chars = []
            for j in range(ncol):
                head_need = _longest_word(header[j])
                cell_need = max((len(str(r[j])) + (2 if "_" in str(r[j]) else 0)
                                  for r in rows), default=1)
                req_chars.append(max(3, head_need, cell_need))
            pad = 7.5
            chosen = 6.0
            for fs in (8.0, 7.8, 7.6, 7.4, 7.2, 7.0, 6.8, 6.6, 6.4, 6.2, 6.0):
                need = [c * 0.65 * fs + pad for c in req_chars]
                if sum(need) <= usable_width:
                    chosen = fs
                    break
            body_style = ParagraphStyle(
                "RFBTableFit", parent=st["table"], fontSize=chosen,
                leading=chosen * 1.28)
            head_style = ParagraphStyle(
                "RFBTableHeadFit", parent=st["table_head"], fontSize=chosen,
                leading=chosen * 1.28)
            data = [[Paragraph(_inline(c), head_style) for c in header]]
            for r in rows:
                data.append([Paragraph(_inline(c), body_style) for c in r])
            need = [max(6.0 * mm, c * 0.65 * chosen + pad) for c in req_chars]
            if sum(need) > usable_width:
                scale = usable_width / sum(need)
                need = [x * scale for x in need]
            tbl = Table(data, colWidths=need, repeatRows=1)
            style = [
                ("BACKGROUND", (0, 0), (-1, 0), ACCENT2),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 3.2),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3.2),
                ("TOPPADDING", (0, 0), (-1, -1), 2.6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
            ]
            for ri in range(1, len(data)):
                if ri % 2 == 0:
                    style.append(("BACKGROUND", (0, ri), (-1, ri),
                                  colors.HexColor("#faf7f1")))
            tbl.setStyle(TableStyle(style))
            flow.append(Spacer(1, 2))
            flow.append(tbl)
            flow.append(Spacer(1, 8))
            continue

        # blockquote
        if stripped.startswith(">"):
            buf = []
            while i < n and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip()[1:].strip())
                i += 1
            text = " ".join(x for x in buf if x)
            tbl = Table([[Paragraph(_inline(text), st["quote"])]],
                         colWidths=[usable_width])
            tbl.setStyle(TableStyle([
                ("LINEBEFORE", (0, 0), (0, -1), 2.0, ACCENT),
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#fbf8f3")),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]))
            flow.append(tbl)
            flow.append(Spacer(1, 7))
            continue

        # bullet list
        if re.match(r"^[-*+]\s+", stripped):
            items = []
            while i < n and re.match(r"^[-*+]\s+", lines[i].strip()):
                txt = re.sub(r"^[-*+]\s+", "", lines[i].strip())
                # continuation lines indented
                i += 1
                while i < n and lines[i].startswith("  ") and lines[i].strip() and not re.match(r"^[-*+]\s+", lines[i].strip()):
                    txt += " " + lines[i].strip()
                    i += 1
                items.append(ListItem(Paragraph(_inline(txt), st["bullet"]),
                                       leftIndent=10, value=None))
            flow.append(ListFlowable(items, bulletType="bullet", start="•",
                                      leftIndent=10, bulletFontSize=8,
                                      bulletColor=ACCENT))
            flow.append(Spacer(1, 5))
            continue

        # numbered list
        if re.match(r"^\d+[.)]\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+[.)]\s+", lines[i].strip()):
                txt = re.sub(r"^\d+[.)]\s+", "", lines[i].strip())
                i += 1
                while i < n and lines[i].startswith("  ") and lines[i].strip() and not re.match(r"^\d+[.)]\s+", lines[i].strip()):
                    txt += " " + lines[i].strip()
                    i += 1
                items.append(ListItem(Paragraph(_inline(txt), st["bullet"]),
                                       leftIndent=10, value=None))
            flow.append(ListFlowable(items, bulletType="1",
                                      leftIndent=12, bulletFontSize=8.5))
            flow.append(Spacer(1, 5))
            continue

        # blank
        if not stripped:
            i += 1
            continue

        # paragraph (gather until blank / block start)
        buf = [stripped]
        i += 1
        while i < n and lines[i].strip():
            nxt = lines[i].strip()
            if (nxt.startswith(("#", "```", "|", ">", "- ", "* ", "+ ",
                                 "<!-- pagebreak"))
                    or re.match(r"^\d+[.)]\s+", nxt)
                    or re.match(r"^!\[", nxt)):
                break
            buf.append(nxt)
            i += 1
        flow.append(Paragraph(_inline(" ".join(buf)), st["body"]))
    return flow


def convert(md_path: str, pdf_path: str, *, title: str = "RFB",
            author: str = "Restricted Financial Benchmark (RFB)",
            subtitle: Optional[str] = None) -> str:
    md_path = Path(md_path)
    pdf_path = Path(pdf_path)
    md = md_path.read_text(encoding="utf-8")
    body, bold, mono = _register_fonts()
    st = _styles(body, bold, mono)

    # The first H1 becomes the cover title.
    lines = md.split("\n")
    cover_title = title
    for ln in lines:
        if ln.startswith("# "):
            cover_title = ln[2:].strip()
            break
    md_body = md

    doc = SimpleDocTemplate(
        str(pdf_path), pagesize=A4,
        leftMargin=17 * mm, rightMargin=17 * mm,
        topMargin=16 * mm, bottomMargin=17 * mm,
        title=cover_title, author=author,
        subject=subtitle or "Restricted Financial Benchmark paper",
        creator="RFB scripts/md_to_pdf.py (ReportLab)",
    )
    usable_width = doc.width

    # drop the first H1 from body (shown as cover title)
    body_md = re.sub(r"^#\s+.*\n", "", md_body, count=1)

    story = []
    story.append(Paragraph(_inline(cover_title), st["title"]))
    if subtitle:
        story.append(Paragraph(_inline(subtitle), st["quote"]))
    story.append(Spacer(1, 8))
    story += _build_flowables(body_md, md_path.parent, st, usable_width)

    def _footer(canv, doc_):
        canv.saveState()
        canv.setFont(body, 7.5)
        canv.setFillColor(MUTED)
        canv.drawString(17 * mm, 9 * mm,
                         "Restricted Financial Benchmark (RFB) · synthetic data · "
                         "not investment advice")
        canv.drawRightString(A4[0] - 17 * mm, 9 * mm, f"{canv.getPageNumber()}")
        canv.setStrokeColor(LINE)
        canv.setLineWidth(0.4)
        canv.line(17 * mm, 13 * mm, A4[0] - 17 * mm, 13 * mm)
        canv.restoreState()

    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return str(pdf_path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Markdown → PDF (ReportLab)")
    ap.add_argument("input", help="input .md")
    ap.add_argument("output", help="output .pdf")
    ap.add_argument("--title", default="Restricted Financial Benchmark (RFB)")
    ap.add_argument("--author", default="Restricted Financial Benchmark (RFB)")
    ap.add_argument("--subtitle", default=None)
    args = ap.parse_args(argv)
    out = convert(args.input, args.output, title=args.title,
                   author=args.author, subtitle=args.subtitle)
    print(f"[md_to_pdf] {args.input} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
