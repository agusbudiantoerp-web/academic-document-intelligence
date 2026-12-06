"""Portable DOCX/PDF exports for Academic Document Intelligence."""
from __future__ import annotations

import io
import re
from datetime import datetime, timezone
from xml.sax.saxutils import escape

from docx import Document
from docx.shared import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
    KeepTogether,
)


DISCLAIMER_AI = (
    "This is a heuristic writing-style indicator, not a calibrated probability "
    "or proof of AI authorship. Human-written academic text may be flagged and "
    "AI-generated text may not be detected. Human review is required."
)
DISCLAIMER_SIM = (
    "This is not an official Turnitin report. Similarity analysis is limited "
    "to the comparison corpus supplied or explicitly retrieved for this session. "
    "It does not search Turnitin's proprietary database and cannot certify originality."
)


def _safe(value, limit=500):
    text = "" if value is None else str(value)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


def _filename_stem(filename):
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", str(filename or "document"))
    return stem[:80] or "document"


def _add_docx_table(doc, rows):
    table = doc.add_table(rows=0, cols=2)
    table.style = "Light Shading Accent 1"
    for left, right in rows:
        cells = table.add_row().cells
        cells[0].text = _safe(left, 120)
        cells[1].text = _safe(right, 1000)
    return table


def _make_docx(kind, filename, timestamp, ai_style, similarity, corpus_count, similarity_scope):
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.65)
    doc.styles["Normal"].font.name = "Arial"
    doc.styles["Normal"].font.size = Pt(9)
    title = doc.add_heading("Academic Document Intelligence", 0)
    title.alignment = 0
    doc.add_heading("AI-style assessment report" if kind == "ai" else "Similarity analysis report", 1)
    doc.add_paragraph(f"Document: {_safe(filename, 180)}")
    doc.add_paragraph(f"Assessment time (UTC): {_safe(timestamp, 80)}")
    doc.add_paragraph("Assessment status: REVIEW REQUIRED")

    if kind == "ai":
        score = float(ai_style.get("score", 0) or 0) * 100
        doc.add_heading("Result", 2)
        _add_docx_table(doc, [
            ("Heuristic style indicator", f"{score:.1f}/100"),
            ("Style band", _safe(ai_style.get("label", "Not available"))),
            ("Classifier probability", "Not available" if ai_style.get("classifier_prob") is None else f"{float(ai_style['classifier_prob'])*100:.1f}% (separate uncalibrated classifier output)"),
            ("Perplexity", _safe(ai_style.get("perplexity", "Not calculated"))),
        ])
        doc.add_heading("Heuristic signal contributions (points out of 100)", 2)
        components = ai_style.get("components") or {}
        _add_docx_table(doc, [(key, value) for key, value in components.items()] or [("Signal contributions", "Not available")])
        doc.add_heading("Underlying text features", 2)
        features = ai_style.get("features") or {}
        _add_docx_table(doc, [(key.replace("_", " ").title(), value) for key, value in features.items()] or [("Features", "Not available")])
        paragraphs = ai_style.get("paragraphs") or []
        if paragraphs:
            doc.add_heading("Paragraph-level indicators", 2)
            _add_docx_table(doc, [
                (f"Paragraph {p.get('index', '')} · {p.get('words', 0)} words",
                 f"{float(p.get('score', 0))*100:.1f}/100 · {_safe(p.get('label', ''))} · {_safe(p.get('preview', ''), 180)}")
                for p in paragraphs[:100]
            ])
        doc.add_heading("Interpretation and limitations", 2)
        doc.add_paragraph(DISCLAIMER_AI)
        note = _safe(ai_style.get("note", ""), 1000)
        if note:
            doc.add_paragraph(note)
    else:
        sim = similarity or {}
        assessed = bool(corpus_count) and similarity_scope not in ("Not assessed", "Not assessed: no comparison corpus")
        doc.add_heading("Result", 2)
        _add_docx_table(doc, [
            ("Similarity assessment", f"{float(sim.get('overall_pct', 0) or 0):.1f}%" if assessed else "NOT ASSESSED — no comparison corpus"),
            ("Exact overlap indicator", f"{float(sim.get('exact_pct', 0) or 0):.1f}%" if assessed else "Not assessed"),
            ("Paraphrase indicator", f"{float(sim.get('paraphrase_pct', 0) or 0):.1f}%" if assessed else "Not assessed"),
            ("Words checked", sim.get("words_checked", 0)),
            ("Comparison corpus files", corpus_count),
            ("Scope", similarity_scope),
        ])
        cosine = sim.get("doc_cosine") or {}
        if cosine:
            doc.add_heading("Document-level relative cosine scores", 2)
            _add_docx_table(doc, [(source, f"{float(value):.4f}") for source, value in list(cosine.items())[:100]])
        matches = sim.get("matches") or []
        doc.add_heading(f"Sentence-level evidence ({len(matches)} matches)", 2)
        if matches:
            _add_docx_table(doc, [
                (f"{_safe(m.get('kind', 'match'))} · score {float(m.get('score', 0) or 0):.3f} · {_safe(m.get('source', ''), 150)}",
                 f"Document: {_safe(m.get('sentence', ''), 450)}\nSource: {_safe(m.get('source_sentence', ''), 450)}")
                for m in matches[:150]
            ])
        else:
            doc.add_paragraph("No sentence-level matches were returned by the available comparison corpus.")
        doc.add_heading("Interpretation and limitations", 2)
        doc.add_paragraph(DISCLAIMER_SIM)

    doc.add_paragraph("Generated by Academic Document Intelligence · Decision-support only · Human verification required.")
    output = io.BytesIO()
    doc.save(output)
    return output.getvalue()


def _pdf_table(rows, widths=None):
    data = [[Paragraph(f"<b>{escape(_safe(a, 120))}</b>", _pdf_styles()["small"]),
             Paragraph(escape(_safe(b, 1000)).replace("\n", "<br/>"), _pdf_styles()["small"])]
            for a, b in rows]
    table = Table(data, colWidths=widths or [55*mm, 115*mm], repeatRows=0)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef2f7")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return table


_PDF_STYLE_CACHE = None


def _pdf_styles():
    global _PDF_STYLE_CACHE
    if _PDF_STYLE_CACHE is None:
        base = getSampleStyleSheet()
        _PDF_STYLE_CACHE = {
            "title": ParagraphStyle("ADI_Title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=18, leading=22, alignment=TA_CENTER, spaceAfter=8),
            "h1": ParagraphStyle("ADI_H1", parent=base["Heading1"], fontSize=14, leading=17, spaceBefore=10, spaceAfter=6),
            "h2": ParagraphStyle("ADI_H2", parent=base["Heading2"], fontSize=11, leading=14, spaceBefore=8, spaceAfter=4),
            "body": ParagraphStyle("ADI_Body", parent=base["BodyText"], fontSize=8.5, leading=12, spaceAfter=5),
            "small": ParagraphStyle("ADI_Small", parent=base["BodyText"], fontSize=7.5, leading=10, wordWrap="CJK"),
        }
    return _PDF_STYLE_CACHE


def _make_pdf(kind, filename, timestamp, ai_style, similarity, corpus_count, similarity_scope):
    styles = _pdf_styles()
    story = [
        Paragraph("Academic Document Intelligence", styles["title"]),
        Paragraph("AI-style assessment report" if kind == "ai" else "Similarity analysis report", styles["h1"]),
        Paragraph(f"<b>Document:</b> {escape(_safe(filename, 180))}", styles["body"]),
        Paragraph(f"<b>Assessment time (UTC):</b> {escape(_safe(timestamp, 80))}", styles["body"]),
        Paragraph("<b>Assessment status:</b> REVIEW REQUIRED", styles["body"]),
        Spacer(1, 4),
    ]
    if kind == "ai":
        score = float(ai_style.get("score", 0) or 0) * 100
        story += [Paragraph("Result", styles["h2"]), _pdf_table([
            ("Heuristic style indicator", f"{score:.1f}/100"),
            ("Style band", ai_style.get("label", "Not available")),
            ("Classifier probability", "Not available" if ai_style.get("classifier_prob") is None else f"{float(ai_style['classifier_prob'])*100:.1f}% (separate uncalibrated output)"),
            ("Perplexity", ai_style.get("perplexity", "Not calculated")),
        ]), Paragraph("Heuristic signal contributions (points out of 100)", styles["h2"])]
        story.append(_pdf_table([(k, v) for k, v in (ai_style.get("components") or {}).items()] or [("Signal contributions", "Not available")]))
        story.append(Paragraph("Underlying text features", styles["h2"]))
        story.append(_pdf_table([(k.replace("_", " ").title(), v) for k, v in (ai_style.get("features") or {}).items()] or [("Features", "Not available")]))
        paragraphs = ai_style.get("paragraphs") or []
        if paragraphs:
            story.append(Paragraph("Paragraph-level indicators", styles["h2"]))
            story.append(_pdf_table([
                (f"Paragraph {p.get('index', '')} · {p.get('words', 0)} words",
                 f"{float(p.get('score', 0))*100:.1f}/100 · {_safe(p.get('label', ''))} · {_safe(p.get('preview', ''), 180)}")
                for p in paragraphs[:100]
            ]))
        story += [Paragraph("Interpretation and limitations", styles["h2"]),
                  Paragraph(escape(DISCLAIMER_AI), styles["body"])]
        if ai_style.get("note"):
            story.append(Paragraph(escape(_safe(ai_style["note"], 1000)), styles["body"]))
    else:
        sim = similarity or {}
        assessed = bool(corpus_count) and similarity_scope not in ("Not assessed", "Not assessed: no comparison corpus")
        story += [Paragraph("Result", styles["h2"]), _pdf_table([
            ("Similarity assessment", f"{float(sim.get('overall_pct', 0) or 0):.1f}%" if assessed else "NOT ASSESSED — no comparison corpus"),
            ("Exact overlap indicator", f"{float(sim.get('exact_pct', 0) or 0):.1f}%" if assessed else "Not assessed"),
            ("Paraphrase indicator", f"{float(sim.get('paraphrase_pct', 0) or 0):.1f}%" if assessed else "Not assessed"),
            ("Words checked", sim.get("words_checked", 0)),
            ("Comparison corpus files", corpus_count),
            ("Scope", similarity_scope),
        ])]
        cosine = sim.get("doc_cosine") or {}
        if cosine:
            story += [Paragraph("Document-level relative cosine scores", styles["h2"]),
                      _pdf_table([(k, f"{float(v):.4f}") for k, v in list(cosine.items())[:100]])]
        matches = sim.get("matches") or []
        story.append(Paragraph(f"Sentence-level evidence ({len(matches)} matches)", styles["h2"]))
        if matches:
            story.append(_pdf_table([
                (f"{_safe(m.get('kind', 'match'))} · {float(m.get('score', 0) or 0):.3f} · {_safe(m.get('source', ''), 150)}",
                 f"Document: {_safe(m.get('sentence', ''), 450)}\nSource: {_safe(m.get('source_sentence', ''), 450)}")
                for m in matches[:150]
            ]))
        else:
            story.append(Paragraph("No sentence-level matches were returned by the available comparison corpus.", styles["body"]))
        story += [Paragraph("Interpretation and limitations", styles["h2"]),
                  Paragraph(escape(DISCLAIMER_SIM), styles["body"])]

    story.append(Spacer(1, 10))
    story.append(Paragraph("Generated by Academic Document Intelligence · Decision-support only · Human verification required.", styles["small"]))
    output = io.BytesIO()
    pdf = SimpleDocTemplate(output, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=16*mm, bottomMargin=16*mm, title="Academic Document Intelligence Report")
    pdf.build(story)
    return output.getvalue()


def build_report_files(kind, filename, timestamp, ai_style=None, similarity=None, corpus_count=0, similarity_scope="Not assessed"):
    """Return (docx_bytes, pdf_bytes); kind must be 'ai' or 'similarity'."""
    if kind not in ("ai", "similarity"):
        raise ValueError("kind must be 'ai' or 'similarity'")
    ai_style = ai_style or {}
    similarity = similarity or {}
    return (
        _make_docx(kind, filename, timestamp, ai_style, similarity, corpus_count, similarity_scope),
        _make_pdf(kind, filename, timestamp, ai_style, similarity, corpus_count, similarity_scope),
    )


def report_filename(filename, kind, extension):
    stem = _filename_stem(filename)
    label = "ai_style" if kind == "ai" else "similarity_analysis"
    return f"{stem}_{label}_report.{extension}"
