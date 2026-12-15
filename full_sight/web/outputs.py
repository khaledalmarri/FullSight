"""Approved summary exports: PDF via MuPDF's shaping engine (Arabic-capable),
and an editable Word document. Both lead with the meeting's title, date, time,
place and attendees, then an overview, the discussion in detail, decisions and
an action table."""
from __future__ import annotations

import time
from datetime import datetime
from html import escape
from io import BytesIO

import pymupdf

_MONTHS_AR = ["يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو",
              "أغسطس", "سبتمبر", "أكتوبر", "نوفمبر", "ديسمبر"]
_DAYS_AR = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]

ACCENT = "#126657"
INK = "#1d2b27"
MUTED = "#5f6f6a"
LINE = "#dfe7e4"


def _t(ar: bool, en: str, arabic: str) -> str:
    return arabic if ar else en


def _date(ts: float | None, ar: bool) -> str:
    if not ts:
        return ""
    d = datetime.fromtimestamp(ts)
    if ar:
        return f"{_DAYS_AR[d.weekday()]} {d.day} {_MONTHS_AR[d.month - 1]} {d.year}"
    return d.strftime("%A, %-d %B %Y")


def _clock(ts: float | None) -> str:
    return datetime.fromtimestamp(ts).strftime("%H:%M") if ts else ""


def _duration(seconds: float | None, ar: bool) -> str:
    if not seconds or seconds <= 0:
        return ""
    minutes = max(1, round(seconds / 60))
    if minutes < 60:
        return _t(ar, f"{minutes} min", f"{minutes} دقيقة")
    h, m = divmod(minutes, 60)
    return _t(ar, f"{h} h {m} min", f"{h} ساعة و{m} دقيقة")


def meeting_details(meta: dict | None, ar: bool) -> list[tuple[str, str]]:
    """(label, value) rows for the header block; empty values are left out."""
    meta = meta or {}
    start, end = meta.get("start"), meta.get("end")
    when = _clock(start) + (f" – {_clock(end)}" if start and end else "")
    attendees = ", ".join(meta.get("attendees") or [])
    rows = [
        (_t(ar, "Date", "التاريخ"), _date(start, ar)),
        (_t(ar, "Time", "الوقت"), when),
        (_t(ar, "Recorded", "مدة التسجيل"), _duration(meta.get("recorded_seconds"), ar)),
        (_t(ar, "Place", "المكان"), meta.get("place") or ""),
        (_t(ar, "Organizer", "المنظم"), meta.get("organizer") or ""),
        (_t(ar, "Attendees", "الحضور"), attendees),
    ]
    return [(k, v) for k, v in rows if v]


def _lang_fields(summary, ar: bool):  # noqa: ANN001
    sfx = "ar" if ar else "en"
    topics = getattr(summary, f"topics_{sfx}")
    details = getattr(summary, f"topic_details_{sfx}", []) or []
    details = (list(details) + [""] * len(topics))[: len(topics)]
    return (getattr(summary, f"overview_{sfx}", "") or "", topics, details,
            getattr(summary, f"decisions_{sfx}"))


def _due(action, ar: bool) -> str | None:  # noqa: ANN001
    return (action.due_ar if ar else action.due_en) or action.due


def render_summary_pdf(title, summary, language: str, meta: dict | None = None,
                       highlights: list[dict] | None = None) -> bytes:
    if not summary.approved:
        raise ValueError("summary must be approved")
    ar = language == "ar"
    missing = _t(ar, "Not specified", "غير محدد")
    none = _t(ar, "None recorded", "لا يوجد ما تم تسجيله")
    overview, topics, details, decisions = _lang_fields(summary, ar)
    e = escape

    p: list[str] = [
        '<p class="brand">FULL SIGHT</p>',
        f'<p class="eyebrow">{_t(ar, "APPROVED MEETING MINUTES", "محضر اجتماع معتمد")}</p>',
        f'<h1>{e(title)}</h1>',
    ]
    rows = meeting_details(meta, ar)
    if rows:
        # Paragraphs, not a table: MuPDF ignores column widths, so a two-column
        # table overlapped the labels and values.
        p.append('<div class="meta">' + "".join(
            f'<p><span class="k">{e(k)}:</span> {e(v)}</p>' for k, v in rows) + "</div>")

    if overview:
        p.append(f'<h2>{_t(ar, "Summary", "الملخص")}</h2><div class="box"><p>{e(overview)}</p></div>')

    p.append(f'<h2>{_t(ar, "Decisions", "القرارات")}</h2>')
    if decisions:
        # Numbered paragraphs, not a list element: MuPDF draws list markers on
        # the left even in a right-to-left body.
        p.extend(f'<p class="item">{i}. {e(d)}</p>'
                 for i, d in enumerate([d for d in decisions if d.strip()], 1))
    else:
        p.append(f'<p class="muted">{none}</p>')

    p.append(f'<h2>{_t(ar, "Action items", "بنود العمل")}</h2>')
    if summary.actions:
        head = [_t(ar, "#", "#"), _t(ar, "Action", "الإجراء"), _t(ar, "Owner", "المسؤول"),
                _t(ar, "Deadline", "الموعد"), _t(ar, "Status", "الحالة")]
        body = "".join(
            "<tr>"
            f'<td class="n">{i}</td>'
            f"<td>{e(a.description_ar if ar else a.description_en)}</td>"
            f"<td>{e(a.owner or missing)}</td>"
            f"<td>{e(_due(a, ar) or missing)}</td>"
            f"<td>{_t(ar, 'Done', 'منجز') if a.done else _t(ar, 'Open', 'مفتوح')}</td>"
            "</tr>"
            for i, a in enumerate(summary.actions, 1))
        p.append('<table class="actions"><tr>' + "".join(f"<th>{h}</th>" for h in head)
                 + "</tr>" + body + "</table>")
    else:
        p.append(f'<p class="muted">{_t(ar, "None recorded", "لا توجد بنود عمل مسجلة")}</p>')

    p.append(f'<h2>{_t(ar, "Discussion", "النقاش")}</h2>')
    if not topics:
        p.append(f'<p class="muted">{none}</p>')
    for i, (topic, detail) in enumerate(zip(topics, details), 1):
        p.append(f'<h3>{i}. {e(topic)}</h3>')
        if detail:
            p.append(f'<p>{e(detail)}</p>')

    if highlights:
        p.append(f'<h2>{_t(ar, "Pinned during the meeting", "لحظات مثبتة أثناء الاجتماع")}</h2>')
        for h in highlights:
            label = (_t(ar, "Decision", "قرار") if h.get("kind") == "decision" else _t(ar, "Note", "ملاحظة"))
            p.append(f'<p class="item"><span class="muted">{e(h.get("timestamp", ""))}</span> '
                     f'<b>{label}:</b> {e(h.get("text", ""))}</p>')

    # MuPDF reads text-align relative to the paragraph direction: in a dir="rtl"
    # body "left" is the start side, i.e. the right edge. "right" put every
    # Arabic line flush left.
    side = "left"
    css = f"""
    body {{ font-family: sans-serif; font-size: 10.5pt; line-height: 1.5; color: {INK}; text-align: {side}; }}
    p, h1, h2, h3, li, td, th {{ text-align: {side}; }}
    .brand {{ font-size: 8pt; font-weight: bold; color: {ACCENT}; letter-spacing: 2pt; margin: 0; }}
    .eyebrow {{ font-size: 8.5pt; color: {MUTED}; margin: 2pt 0 0 0; }}
    h1 {{ font-size: 22pt; margin: 2pt 0 10pt 0; color: {INK}; }}
    h2 {{ font-size: 13pt; color: {ACCENT}; margin: 16pt 0 5pt 0; padding-bottom: 3pt;
          border-bottom: 1pt solid {LINE}; }}
    h3 {{ font-size: 11pt; margin: 9pt 0 2pt 0; }}
    p {{ margin: 0 0 5pt 0; }}
    .muted {{ color: {MUTED}; }}
    .box {{ padding: 0; }}
    table {{ border-collapse: collapse; width: 100%; }}
    .meta {{ padding: 6pt 0; border-top: 1pt solid {LINE}; border-bottom: 1pt solid {LINE}; }}
    .meta p {{ margin: 0 0 1pt 0; }}
    .meta .k {{ color: {MUTED}; }}
    .actions th {{ color: {ACCENT}; font-size: 9.5pt; padding: 4pt 6pt; border-bottom: 1.5pt solid {ACCENT}; }}
    .actions td {{ border-bottom: 1pt solid {LINE}; padding: 4pt 6pt; vertical-align: top; font-size: 9.5pt; }}
    .actions .n {{ color: {MUTED}; }}
    .item {{ margin: 0 0 3pt 0; }}
    """
    # No background-color anywhere: MuPDF's Story repaints earlier elements'
    # backgrounds onto later pages, leaving stray bars on page 2.
    html = f'<html><body dir="{"rtl" if ar else "ltr"}">' + "".join(p) + "</body></html>"
    story = pymupdf.Story(html=html, user_css=css)
    buffer = BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    page_rect = pymupdf.Rect(0, 0, 595, 842)
    more = True
    while more:
        device = writer.begin_page(page_rect)
        more, _ = story.place(pymupdf.Rect(54, 54, 541, 780))
        story.draw(device)
        writer.end_page()
    writer.close()

    # Footer on every page: title, generation date, page x of y.
    doc = pymupdf.open("pdf", buffer.getvalue())
    generated = _date((meta or {}).get("generated") or time.time(), ar)
    for i, page in enumerate(doc, 1):
        text = (f"{e(title)} · {_t(ar, 'Generated by Full Sight on', 'أُنشئ بواسطة Full Sight في')} "
                f"{e(generated)} · {_t(ar, 'Page', 'صفحة')} {i} / {len(doc)}")
        page.draw_line((54, 798), (541, 798), color=(0.87, 0.9, 0.89), width=0.6)
        page.insert_htmlbox(pymupdf.Rect(54, 802, 541, 822),
                            f'<p dir="{"rtl" if ar else "ltr"}">{text}</p>',
                            css=f"p {{ font-family: sans-serif; font-size: 7.5pt; color: {MUTED}; text-align: {side}; }}")
    out = doc.tobytes(garbage=3, deflate=True)
    doc.close()
    return out


def render_summary_docx(title, summary, language: str, meta: dict | None = None,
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
    para("محضر اجتماع معتمد" if ar else "Approved meeting minutes", size=9, color=muted)
    rows = meeting_details(meta, ar)
    if rows:
        info = doc.add_table(rows=0, cols=2)
        for label, value in rows:
            cells = info.add_row().cells
            cells[0].text, cells[1].text = label, value
            for c in cells:
                rtl(c.paragraphs[0])
            for run in cells[0].paragraphs[0].runs:
                run.font.color.rgb = muted
        if ar:
            info._tbl.tblPr.append(OxmlElement("w:bidiVisual"))

    overview, topics, details, decisions = _lang_fields(summary, ar)
    none = "لا يوجد ما تم تسجيله" if ar else "None recorded"
    if overview:
        para("الملخص" if ar else "Summary", size=14, bold=True, color=accent)
        para(overview)

    para("القرارات" if ar else "Decisions", size=14, bold=True, color=accent)
    if not [d for d in decisions if d.strip()]:
        para(none, color=muted)
    for d in decisions:
        if d.strip():
            para(d, bullet=True)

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
            values = [a.description_ar if ar else a.description_en, a.owner or missing, _due(a, ar) or missing, status]
            for cell, text in zip(row, values, strict=True):
                cell.text = text
                rtl(cell.paragraphs[0])
        if ar:
            table._tbl.tblPr.append(OxmlElement("w:bidiVisual"))
    else:
        para("لا توجد بنود عمل مسجلة" if ar else "None recorded", color=muted)

    para("النقاش" if ar else "Discussion", size=14, bold=True, color=accent)
    if not topics:
        para(none, color=muted)
    for i, (topic, detail) in enumerate(zip(topics, details), 1):
        para(f"{i}. {topic}", size=12, bold=True)
        if detail:
            para(detail)


    if highlights:
        para("لحظات مثبتة أثناء الاجتماع" if ar else "Pinned during the meeting", size=14, bold=True, color=accent)
        for h in highlights:
            label = ("قرار" if ar else "Decision") if h.get("kind") == "decision" else ("ملاحظة" if ar else "Note")
            para(f"[{h.get('timestamp', '')}] {label}: {h.get('text', '')}", bullet=True)

    buffer = BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
