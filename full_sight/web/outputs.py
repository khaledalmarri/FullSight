"""Approved summary PDF export using MuPDF's shaping engine for Arabic."""
from __future__ import annotations

from html import escape
from io import BytesIO

import pymupdf


def render_summary_pdf(title, summary, language: str) -> bytes:
    if not summary.approved:
        raise ValueError("summary must be approved")
    ar = language == "ar"
    missing = "غير محدد" if ar else "Not specified"
    topics = summary.topics_ar if ar else summary.topics_en
    decisions = summary.decisions_ar if ar else summary.decisions_en
    parts = [f'<h1>{escape(title)}</h1>', '<p class="eyebrow">' +
             ("ملخص معتمد" if ar else "APPROVED MEETING SUMMARY") + '</p>']
    for heading, values in [("الموضوعات" if ar else "Discussion points", topics),
                            ("القرارات" if ar else "Decisions", decisions)]:
        parts.append(f'<h2>{heading}</h2>')
        parts.extend(f'<p>{escape(v)}</p>' for v in values)
        if not values:
            parts.append('<p>' + ("لا يوجد ما تم تسجيله" if ar else "None recorded") + '</p>')
    parts.append('<h2>' + ("بنود العمل" if ar else "Action items") + '</h2>')
    for action in summary.actions:
        description = action.description_ar if ar else action.description_en
        parts.append(f'<div class="action"><p>{escape(description)}</p><p class="meta">' +
                     ("المسؤول: " if ar else "Owner: ") + escape(action.owner or missing) +
                     '<br/>' + ("الموعد: " if ar else "Deadline: ") + escape(action.due or missing) +
                     '</p></div>')
    if not summary.actions:
        parts.append('<p>' + ("لا توجد بنود عمل مسجلة" if ar else "None recorded") + '</p>')
    html = '<html><body>' + ''.join(parts) + '</body></html>'
    css = f'''body {{ font-family: sans-serif; font-size: 12pt; line-height: 1.6;
               color: #21352f; text-align: {"right" if ar else "left"}; }}
               h1, h2, p {{ text-align: {"right" if ar else "left"}; }}
               h1 {{ font-size: 23pt; }} h2 {{ font-size: 15pt; color: #167465; }}
               .eyebrow, .meta {{ color: #566b63; font-size: 10pt; }}
               .action {{ margin-bottom: 12pt; }}'''
    story = pymupdf.Story(html=html, user_css=css)
    buffer = BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    more = True
    while more:
        device = writer.begin_page(pymupdf.Rect(0, 0, 595, 842))
        more, _ = story.place(pymupdf.Rect(48, 48, 547, 794))
        story.draw(device)
        writer.end_page()
    writer.close()
    return buffer.getvalue()


def render_summary_docx(title, summary, language: str, when: str | None = None,
                        highlights: list[dict] | None = None) -> bytes:
    """Approved minutes as an editable Word document.

    Arabic paragraphs are marked right-to-left at the paragraph and run level;
    without both, Word lays the words out RTL but keeps the paragraph
    left-aligned with punctuation on the wrong side.
    """
    if not summary.approved:
        raise ValueError("summary must be approved")
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    from docx.shared import Pt, RGBColor

    ar = language == "ar"
    missing = "غير محدد" if ar else "Not specified"
    accent = RGBColor(0x12, 0x66, 0x57)
    muted = RGBColor(0x63, 0x74, 0x7F)

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(11)
    style.element.rPr.rFonts.set(qn("w:cs"), "Arial")

    def rtl(paragraph) -> None:  # noqa: ANN001
        if not ar:
            return
        paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        bidi = OxmlElement("w:bidi")
        paragraph._p.get_or_add_pPr().append(bidi)
        for run in paragraph.runs:
            run._r.get_or_add_rPr().append(OxmlElement("w:rtl"))

    def para(text: str, *, size: int | None = None, bold: bool = False,
             color: RGBColor | None = None, bullet: bool = False):  # noqa: ANN202
        p = doc.add_paragraph(style="List Bullet" if bullet else None)
        run = p.add_run(text)
        run.bold = bold
        if size:
            run.font.size = Pt(size)
        if color is not None:
            run.font.color.rgb = color
        rtl(p)
        return p

    para(title, size=22, bold=True)
    para(("محضر اجتماع معتمد" if ar else "Approved meeting minutes") + (f" · {when}" if when else ""),
         size=10, color=muted)

    def section(heading: str, values: list[str]) -> None:
        para(heading, size=14, bold=True, color=accent)
        if not values:
            para("لا يوجد ما تم تسجيله" if ar else "None recorded", color=muted)
        for v in values:
            if v.strip():
                para(v, bullet=True)

    section("نقاط النقاش" if ar else "Discussion points", summary.topics_ar if ar else summary.topics_en)
    section("القرارات" if ar else "Decisions", summary.decisions_ar if ar else summary.decisions_en)

    para("بنود العمل" if ar else "Action items", size=14, bold=True, color=accent)
    if summary.actions:
        table = doc.add_table(rows=1, cols=4)
        table.style = "Light Grid Accent 1"
        head = (["الإجراء", "المسؤول", "الموعد", "الحالة"] if ar
                else ["Action", "Owner", "Deadline", "Status"])
        for cell, text in zip(table.rows[0].cells, head, strict=True):
            cell.text = text
            rtl(cell.paragraphs[0])
        for a in summary.actions:
            row = table.add_row().cells
            status = ("منجز" if a.done else "مفتوح") if ar else ("Done" if a.done else "Open")
            values = [a.description_ar if ar else a.description_en, a.owner or missing, a.due or missing, status]
            for cell, text in zip(row, values, strict=True):
                cell.text = text
                rtl(cell.paragraphs[0])
        if ar:
            table._tbl.tblPr.append(OxmlElement("w:bidiVisual"))
    else:
        para("لا توجد بنود عمل مسجلة" if ar else "None recorded", color=muted)

    if highlights:
        para("لحظات مثبتة أثناء الاجتماع" if ar else "Pinned during the meeting", size=14, bold=True, color=accent)
        for h in highlights:
            label = ("قرار" if ar else "Decision") if h.get("kind") == "decision" else ("ملاحظة" if ar else "Note")
            para(f"[{h.get('timestamp', '')}] {label}: {h.get('text', '')}", bullet=True)

    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
