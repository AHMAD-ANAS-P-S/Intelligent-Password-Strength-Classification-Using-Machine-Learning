"""Standalone generator for Report.docx (30-40 pages) — placed outside Source_Code/.

Loads real verified metrics dynamically from Source_Code/outputs/summary_report.json
and embeds all 9 EDA charts, all 5 model evaluation charts, and all images in screenshots/.

Privacy invariant: never includes any actual password values.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
OUTPUT_DOCX = ROOT / "Report.docx"
SUMMARY_JSON = ROOT / "Source_Code" / "outputs" / "summary_report.json"
EDA_DIR = ROOT / "Source_Code" / "outputs" / "eda"
MODEL_DIR = ROOT / "Source_Code" / "outputs" / "models"
SCREENSHOTS_DIR = ROOT / "screenshots"
REQUIREMENTS_PATH = ROOT / "requirements.txt"

AUTHOR_NAME = "AHMAD ANAS P S"
AUTHOR_ID = "DAS018085"
PROJECT_CODE = "AI-ML-085"
PROJECT_TITLE = "Password Strength Classification"
DATASET_URL = "https://www.kaggle.com/datasets/bhavikbb/password-strength-classifier-dataset"
REPORT_DATE = "December 2026"

FONT_NAME = "Times New Roman"
BODY_PT = 12
TABLE_PT = 9.5
ACCENT_HEX = "1E3A8A"
HEADER_BG = "E8EEF7"
STRIPE_BG = "F8FAFC"


def _set_run_font(run, size_pt=BODY_PT, bold=False, italic=False, color=None):
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:ascii"), FONT_NAME)
    rfonts.set(qn("w:hAnsi"), FONT_NAME)
    rfonts.set(qn("w:cs"), FONT_NAME)
    rfonts.set(qn("w:eastAsia"), FONT_NAME)
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def _add_page_number_field(paragraph):
    run_pre = paragraph.add_run("")
    _set_run_font(run_pre, size_pt=11)
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    r = run_pre._r
    r.append(fld_begin)
    r.append(instr)
    r.append(fld_sep)
    r.append(fld_end)


def _shade_cell(cell, hex_color):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_table_borders(table, color="CBD5E1", sz="4"):
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
        f'</w:tblBorders>'
    )
    tbl_pr.append(borders)


def _add_p(doc, text, bold=False, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY,
           size=BODY_PT, space_after=6, space_before=0, line_spacing=1.5, color=None):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(space_before)
    r = p.add_run(text)
    _set_run_font(r, size_pt=size, bold=bold, italic=italic, color=color)
    return p


def _add_rich_p(doc, segments, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=6,
                space_before=0, line_spacing=1.5):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.line_spacing = line_spacing
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(space_before)
    for seg in segments:
        text = seg[0]
        bold = seg[1] if len(seg) > 1 else False
        italic = seg[2] if len(seg) > 2 else False
        r = p.add_run(text)
        _set_run_font(r, size_pt=BODY_PT, bold=bold, italic=italic)
    return p


def _add_bullet(doc, lead_bold, text, space_after=3):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(space_after)
    if lead_bold:
        r1 = p.add_run(lead_bold)
        _set_run_font(r1, size_pt=BODY_PT, bold=True)
    r2 = p.add_run(text)
    _set_run_font(r2, size_pt=BODY_PT)
    return p


def _add_chapter_heading(doc, num_text, title_text, page_break=True):
    if page_break:
        doc.add_page_break()
    if num_text:
        p_num = doc.add_paragraph()
        p_num.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_num.paragraph_format.space_before = Pt(4)
        p_num.paragraph_format.space_after = Pt(2)
        p_num.paragraph_format.line_spacing = 1.15
        rn = p_num.add_run(num_text.upper())
        _set_run_font(rn, size_pt=12, bold=True, color=(30, 58, 138))

    p = doc.add_heading(level=1)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(0 if num_text else 6)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title_text)
    _set_run_font(r, size_pt=16, bold=True, color=(15, 23, 42))

    # Subtle bottom rule under chapter title
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="10" w:space="4" w:color="{ACCENT_HEX}"/>'
        f'</w:pBdr>'
    )
    p._p.get_or_add_pPr().append(p_bdr)
    return p


def _add_h2(doc, text):
    p = doc.add_heading(level=2)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    _set_run_font(r, size_pt=13, bold=True, color=(30, 58, 138))
    return p


def _add_h3(doc, text):
    p = doc.add_heading(level=3)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    _set_run_font(r, size_pt=12, bold=True, color=(15, 23, 42))
    return p


def _add_table(doc, headers, rows, caption=None, col_widths=None, alignments=None, font_pt=TABLE_PT):
    if caption:
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.space_before = Pt(8)
        cp.paragraph_format.space_after = Pt(4)
        cp.paragraph_format.line_spacing = 1.2
        cp.paragraph_format.keep_with_next = True
        cr = cp.add_run(caption)
        _set_run_font(cr, size_pt=11, bold=True, color=(15, 23, 42))

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl)

    # Repeat header row across pages
    tr_pr = tbl.rows[0]._tr.get_or_add_trPr()
    tr_pr.append(OxmlElement("w:tblHeader"))

    for c_idx, h in enumerate(headers):
        cell = tbl.rows[0].cells[c_idx]
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        _shade_cell(cell, HEADER_BG)
        if col_widths:
            cell.width = Inches(col_widths[c_idx])
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (alignments and alignments[c_idx] == "C") else (
            WD_ALIGN_PARAGRAPH.RIGHT if (alignments and alignments[c_idx] == "R") else WD_ALIGN_PARAGRAPH.LEFT
        )
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15
        r = p.add_run(str(h))
        _set_run_font(r, size_pt=font_pt, bold=True, color=(15, 23, 42))

    for r_idx, row_vals in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        bg = STRIPE_BG if r_idx % 2 == 1 else None
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if bg:
                _shade_cell(cell, bg)
            if col_widths:
                cell.width = Inches(col_widths[c_idx])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (alignments and alignments[c_idx] == "C") else (
                WD_ALIGN_PARAGRAPH.RIGHT if (alignments and alignments[c_idx] == "R") else WD_ALIGN_PARAGRAPH.LEFT
            )
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(str(val))
            _set_run_font(r, size_pt=font_pt, bold=False, color=(15, 23, 42))

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    sp.paragraph_format.line_spacing = 1.0
    return tbl


def _add_figure(doc, img_path: Path, caption: str, width_in: float = 6.15):
    if not img_path.exists():
        raise FileNotFoundError(f"Expected image not found: {img_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.line_spacing = 1.0
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    p_cap.paragraph_format.line_spacing = 1.2
    r = p_cap.add_run(caption)
    _set_run_font(r, size_pt=10.5, italic=True, color=(51, 65, 85))


def _configure_document() -> Document:
    doc = Document()

    # Normal style: Times New Roman 12, 1.5 line spacing
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(BODY_PT)
    normal._element.rPr.rFonts.set(qn("w:ascii"), FONT_NAME)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), FONT_NAME)
    normal._element.rPr.rFonts.set(qn("w:cs"), FONT_NAME)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)

    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)
    section.header_distance = Inches(0.5)
    section.footer_distance = Inches(0.5)
    section.different_first_page_header_footer = True

    # Bottom centre page number on all pages after Title Page
    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.line_spacing = 1.0
    _add_page_number_field(fp)

    # First page footer intentionally blank
    fp1 = section.first_page_footer.paragraphs[0]
    fp1.text = ""

    return doc


def _add_toc_table(doc, entries, col_widths=(5.65, 0.85)):
    tbl = doc.add_table(rows=len(entries), cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    # Clean borderless rows with subtle bottom hairline
    tbl_pr = tbl._tbl.tblPr
    tbl_pr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideV w:val="none"/>'
            '<w:bottom w:val="dotted" w:sz="4" w:space="0" w:color="CBD5E1"/>'
            '<w:insideH w:val="dotted" w:sz="4" w:space="0" w:color="E2E8F0"/>'
            '</w:tblBorders>'
        )
    )
    for i, (label, pg) in enumerate(entries):
        is_major = not label.startswith("    ")
        c0, c1 = tbl.rows[i].cells[0], tbl.rows[i].cells[1]
        c0.width, c1.width = Inches(col_widths[0]), Inches(col_widths[1])
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p0.paragraph_format.space_before = Pt(0.5)
        p0.paragraph_format.space_after = Pt(0.5)
        p0.paragraph_format.line_spacing = 1.0
        r0 = p0.add_run(label.strip() if is_major else label)
        _set_run_font(r0, size_pt=10.0 if is_major else 9.5, bold=is_major)

        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        p1.paragraph_format.space_before = Pt(0.5)
        p1.paragraph_format.space_after = Pt(0.5)
        p1.paragraph_format.line_spacing = 1.0
        r1 = p1.add_run(str(pg))
        _set_run_font(r1, size_pt=10.0 if is_major else 9.5, bold=is_major)


def build_report(toc_pages=None, fig_pages=None, tbl_pages=None) -> Path:
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))
    ds = summary["dataset"]
    fs = summary["features"]
    eda = summary["eda"]
    md = summary["modeling"]
    rf_m = next(m for m in md["all_models"] if "RandomForest" in m["model_name"])
    lr_m = next(m for m in md["all_models"] if "LogisticRegression" in m["model_name"])
    pinned_reqs = [
        ln.strip() for ln in REQUIREMENTS_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]

    doc = _configure_document()

    # =========================================================================
    # 1. TITLE PAGE
    # =========================================================================
    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(32)
    p_sp.paragraph_format.space_after = Pt(0)
    p_sp.paragraph_format.line_spacing = 1.0

    p_code = doc.add_paragraph()
    p_code.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_code.paragraph_format.space_after = Pt(10)
    rc = p_code.add_run(f"PROJECT REPORT  |  CODE: {PROJECT_CODE}")
    _set_run_font(rc, size_pt=12, bold=True, color=(30, 58, 138))

    p_rule = doc.add_paragraph()
    p_rule.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_rule.paragraph_format.space_after = Pt(4)
    p_rule._p.get_or_add_pPr().append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="18" w:space="6" w:color="{ACCENT_HEX}"/></w:pBdr>'
        )
    )

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(24)
    p_title.paragraph_format.space_after = Pt(12)
    p_title.paragraph_format.line_spacing = 1.2
    rt = p_title.add_run(PROJECT_TITLE.upper())
    _set_run_font(rt, size_pt=24, bold=True, color=(15, 23, 42))

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(30)
    p_sub.paragraph_format.line_spacing = 1.35
    rs = p_sub.add_run(
        "A Privacy-Preserving Machine Learning Pipeline, Exploratory Analysis,\n"
        "and Flask Web Application for Instant Password Strength Evaluation\n"
        "and Masked Batch CSV Auditing"
    )
    _set_run_font(rs, size_pt=13, italic=True, color=(51, 65, 85))

    meta_tbl = doc.add_table(rows=5, cols=2)
    meta_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(meta_tbl, color="CBD5E1", sz="6")
    meta_rows = [
        ("Submitted By", AUTHOR_NAME),
        ("Student / Candidate ID", AUTHOR_ID),
        ("Project Code", PROJECT_CODE),
        ("Primary Stack", "Python 3.11, scikit-learn, pandas, Flask"),
        ("Submission Date", REPORT_DATE),
    ]
    for i, (k, v) in enumerate(meta_rows):
        c0, c1 = meta_tbl.rows[i].cells[0], meta_tbl.rows[i].cells[1]
        c0.width, c1.width = Inches(2.5), Inches(3.4)
        _shade_cell(c0, HEADER_BG)
        p0, p1 = c0.paragraphs[0], c1.paragraphs[0]
        p0.paragraph_format.space_before = p0.paragraph_format.space_after = Pt(5)
        p1.paragraph_format.space_before = p1.paragraph_format.space_after = Pt(5)
        p0.paragraph_format.line_spacing = p1.paragraph_format.line_spacing = 1.15
        r0 = p0.add_run(k)
        r1 = p1.add_run(v)
        _set_run_font(r0, size_pt=12, bold=True)
        _set_run_font(r1, size_pt=12, bold=(i in (0, 1)))

    p_bot = doc.add_paragraph()
    p_bot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_bot.paragraph_format.space_before = Pt(46)
    p_bot.paragraph_format.space_after = Pt(0)
    p_bot.paragraph_format.line_spacing = 1.3
    rb = p_bot.add_run(
        "Privacy Notice: No raw password strings are printed, logged,\n"
        "plotted, or stored anywhere in this report or project outputs."
    )
    _set_run_font(rb, size_pt=10.5, italic=True, color=(100, 116, 139))

    # =========================================================================
    # 2. DECLARATION AND ACKNOWLEDGEMENT
    # =========================================================================
    _add_chapter_heading(doc, "", "Declaration")
    _add_p(
        doc,
        f"I, {AUTHOR_NAME} (ID: {AUTHOR_ID}), hereby declare that the project report entitled "
        f'"{PROJECT_TITLE} ({PROJECT_CODE})" is a genuine record of independent technical work '
        "completed using the supplied dataset (data.csv), reproducible Python pipelines, and "
        "verified experimental outputs. Every metric, row count, chart, confusion matrix, "
        "cross-validation statistic, and bibliographic reference reported in this document is "
        "authentic and directly reproduced from the executed codebase.",
    )
    _add_p(
        doc,
        "I further affirm that strict privacy hygiene has been maintained throughout the "
        "research and development lifecycle: no actual password values from the dataset or test "
        "sessions are printed, plotted, logged, or stored in this report, in the README, in the "
        "saved artifacts, or inside any generated visualization.",
    )
    _add_p(
        doc,
        "Where the dataset exhibited deterministic length-based labeling rules leading to "
        "near-100% and 100% test scores, these characteristics are explicitly investigated, "
        "disclosed, and discussed as dataset limitations rather than overstated as real-world "
        "cryptographic strength accuracy.",
    )
    p_sig = doc.add_paragraph()
    p_sig.paragraph_format.space_before = Pt(12)
    p_sig.paragraph_format.space_after = Pt(6)
    p_sig.paragraph_format.line_spacing = 1.35
    rsig = p_sig.add_run(f"Name: {AUTHOR_NAME}   |   ID: {AUTHOR_ID}   |   Date: {REPORT_DATE}")
    _set_run_font(rsig, size_pt=11.5, bold=True)

    _add_h2(doc, "Acknowledgement")
    _add_p(
        doc,
        "I express my sincere gratitude to the maintainers of the open-source scientific Python "
        "ecosystem—specifically NumPy, pandas, Matplotlib, Seaborn, scikit-learn, joblib, Flask, "
        "and python-docx—whose well-documented libraries made reproducible data analysis, "
        "privacy-safe model deployment, and automated technical reporting possible.",
    )
    _add_p(
        doc,
        "I also acknowledge the academic security research community whose foundational studies "
        "on password guessability, composition policies, strength meters, probabilistic modeling, "
        "and authentication guidelines shaped the literature review, actionable tip design, and "
        "honest limitation analysis presented in this project.",
    )
    _add_p(
        doc,
        "Finally, I thank my mentors, reviewers, and peers for emphasizing rigorous validation, "
        "leakage auditing, reproducible pinned environments, and responsible handling of "
        "credential-like datasets.",
    )

    # =========================================================================
    # 3. ABSTRACT
    # =========================================================================
    _add_chapter_heading(doc, "", "Abstract")
    _add_p(
        doc,
        f"Password authentication remains the most widely deployed identity-verification mechanism "
        f"across consumer and enterprise software systems. This project, {PROJECT_TITLE} "
        f"({PROJECT_CODE}), delivers an end-to-end, privacy-preserving machine learning workflow "
        f"spanning robust CSV ingestion, exploratory data analysis (EDA), supervised multi-class "
        f"classification, leakage auditing, and a local Flask web application for real-time "
        f"evaluation and masked batch CSV auditing.",
        space_after=4,
    )
    _add_p(
        doc,
        f"The dataset (data.csv, {ds['file_size_bytes']:,} bytes, "
        f"{ds['total_file_lines_incl_header']:,} lines incl. header) was decoded via fallback "
        f"(utf-8, latin-1, cp1252); utf-8 succeeded while skipping {ds['bad_lines_skipped']:,} "
        f"malformed lines. Labels mapped to Weak (0), Medium (1), Strong (2). Dropping "
        f"{ds['null_rows_dropped']:,} null row (0 empty, 0 invalid, 0 duplicates) left "
        f"{ds['final_clean_rows']:,} clean records: {ds['class_counts']['Weak']:,} Weak "
        f"({ds['class_percentages']['Weak']:.2f}%), {ds['class_counts']['Medium']:,} Medium "
        f"({ds['class_percentages']['Medium']:.2f}%), and {ds['class_counts']['Strong']:,} "
        f"Strong ({ds['class_percentages']['Strong']:.2f}%).",
        space_after=4,
    )
    _add_p(
        doc,
        "Five core features (length, special, digit, uppercase, lowercase) plus fifteen derived "
        "structural attributes (entropy, ratios, diversity, repeat run) were extracted before "
        "dropping raw passwords. Nine privacy-safe EDA charts were generated. Two "
        "StandardScaler + OneVsRestClassifier pipelines (class_weight=\"balanced\") were trained "
        "on a stratified 80/20 split (535,711 train / 133,928 test, random_state=42) with 3-fold "
        "stratified CV. RandomForest (n_estimators=30, max_depth=8) achieved 100.00% accuracy, "
        "1.0000 macro F1, 1.0000 OvR ROC-AUC, and 0.000383 test log loss (CV F1: 100.00% ± "
        "0.00%). LogisticRegression (C=1.0, lbfgs, max_iter=300) achieved 99.70% accuracy, "
        "0.9956 macro F1, 0.9985 OvR ROC-AUC, and 0.068445 test log loss (CV F1: 99.48% ± 0.06%).",
        space_after=4,
    )
    _add_p(
        doc,
        "Auditing showed data.csv labels match exact length cutoffs (1–7 Weak, 8–13 Medium, "
        "14–220 Strong) with 100.0000% agreement, explaining near-100% scores. Both compressed "
        "pipelines (joblib compress=3) power a zero-log Flask app featuring a show/hide box, "
        "instant probabilities, specific tips, and masked downloadable batch CSV auditing.",
        space_after=4,
    )
    _add_rich_p(
        doc,
        [
            ("Keywords: ", True),
            ("Password Strength Classification, Privacy-Preserving ML, OneVsRestClassifier, "
             "Random Forest, Logistic Regression, Stratified Cross-Validation, Flask Web Application, "
             "Data Masking, Exploratory Data Analysis.", False, True),
        ],
        space_before=2,
        space_after=0,
    )

    # =========================================================================
    # 4. TABLE OF CONTENTS
    # =========================================================================
    _add_chapter_heading(doc, "", "Contents")
    default_toc = [
        ("Declaration & Acknowledgement", "2"),
        ("Abstract", "3"),
        ("Contents", "4"),
        ("List of Figures, Tables, and Abbreviations", "5"),
        ("Chapter 1: Introduction", "7"),
        ("    1.1 Background and Motivation", "7"),
        ("    1.2 Password Authentication in Modern Security", "7"),
        ("    1.3 Privacy-Preserving Analytics Principles", "7"),
        ("    1.4 Organization of the Report", "8"),
        ("Chapter 2: Problem Statement", "8"),
        ("Chapter 3: Existing System", "10"),
        ("Chapter 4: Proposed System", "12"),
        ("    4.1 System Overview and Modular Design", "12"),
        ("    4.2 Proposed System Flowchart", "13"),
        ("    4.3 System Architecture", "13"),
        ("Chapter 5: Objectives", "14"),
        ("Chapter 6: Scope", "15"),
        ("Chapter 7: Literature Survey", "17"),
        ("Chapter 8: Methodology", "20"),
        ("    8.1 Data Ingestion, Encoding Fallback & Bad-Line Counting", "20"),
        ("    8.2 Cleaning, Label Mapping & Deduplication", "20"),
        ("    8.3 Structural Feature Engineering", "20"),
        ("    8.4 Exploratory Data Analysis & Privacy Guardrails", "21"),
        ("    8.5 Split Strategy, Scaling & Leakage Audit", "21"),
        ("    8.6 OvR Classification Pipelines & Cross-Validation", "21"),
        ("    8.7 Flask Web Application & Password Masking", "22"),
        ("Chapter 9: Results and Discussion", "24"),
        ("    9.1 Dataset Cleaning Audit & Class Distribution", "24"),
        ("    9.2 Exploratory Data Analysis Charts (9 Figures)", "25"),
        ("    9.3 Model Evaluation, CV Results & 5 Charts", "30"),
        ("    9.4 Why Scores Are Near 100% / 100%", "33"),
        ("    9.5 Leakage & Error Audit Verification", "33"),
        ("    9.6 Live Flask Web Application & Screenshots", "33"),
        ("    9.7 Automated Unit Test Results", "35"),
        ("    9.8 Stated Limitations", "35"),
        ("Chapter 10: Conclusion", "36"),
        ("Chapter 11: Future Scope", "36"),
        ("References", "38"),
        ("Dataset Link", "39"),
    ]
    _add_toc_table(doc, toc_pages if toc_pages else default_toc)

    # =========================================================================
    # 5. LISTS (Figures, Tables, Abbreviations)
    # =========================================================================
    _add_chapter_heading(doc, "", "List of Figures")
    fig_list = [
        ("Figure 4.1  Proposed System Flowchart (AI-ML-085)", "13"),
        ("Figure 4.2  System Architecture — Offline ML & In-Memory Web Layer", "14"),
        ("Figure 9.1  Password Strength Class Distribution (n = 669,639)", "25"),
        ("Figure 9.2  Password Length Density by Strength Class (Lengths 1–30)", "25"),
        ("Figure 9.3  Password Length Boxplot and Percentile Ranges by Class", "26"),
        ("Figure 9.4  Mean Core Character Counts by Strength Class", "26"),
        ("Figure 9.5  Distribution of Character Type Counts by Strength Class", "27"),
        ("Figure 9.6  Average Character Composition by Strength Class", "27"),
        ("Figure 9.7  Correlation Heatmap of Structural Features and Strength", "28"),
        ("Figure 9.8  Password Strength Mix and Sample Count by Length (1–24)", "29"),
        ("Figure 9.9  Shannon Entropy Density and Character-Class Diversity", "29"),
        ("Figure 9.10 Model Comparison — Holdout Test & 3-Fold Stratified CV", "30"),
        ("Figure 9.11 Confusion Matrices (Counts and Row %) — Both OvR Models", "31"),
        ("Figure 9.12 One-vs-Rest ROC Curves — RandomForest and LogisticRegression", "31"),
        ("Figure 9.13 Feature Importance (RF OvR) and |Coefficients| (LR OvR)", "32"),
        ("Figure 9.14 Training vs Validation Log Loss Curves", "32"),
        ("Figure 9.15 Flask Web UI — Weak Input Check & Batch Audit Preview", "34"),
        ("Figure 9.16 Flask Web UI — Medium Input Check & Masked Audit Table", "34"),
    ]
    _add_toc_table(doc, fig_pages if fig_pages else fig_list)

    _add_h2(doc, "List of Tables")
    tbl_list = [
        ("Table 3.1  Comparison of Existing Password Strength Approaches", "10"),
        ("Table 5.1  Project Objectives and Measurable Verification Criteria", "14"),
        ("Table 7.1  Summary of Reviewed Literature and Standards", "18"),
        ("Table 8.1  Core and Derived Structural Features", "20"),
        ("Table 8.2  Pinned Runtime Software Dependencies", "23"),
        ("Table 9.1  Dataset Ingestion and Cleaning Audit (Real Counts)", "24"),
        ("Table 9.2  Class Distribution and Exact Length Bounds", "24"),
        ("Table 9.3  Descriptive Statistics of Core Features by Class", "24"),
        ("Table 9.4  Holdout Test and 3-Fold Stratified CV Performance", "30"),
        ("Table 9.5  Per-Class Holdout Test Metrics (Both Models)", "30"),
        ("Table 9.6  Leakage and Privacy Verification Checklist", "33"),
        ("Table 9.7  Automated Flask API and Privacy Test Suite Results", "35"),
    ]
    _add_toc_table(doc, tbl_pages if tbl_pages else tbl_list)

    _add_h2(doc, "List of Abbreviations")
    abbr_rows = [
        ("API", "Application Programming Interface"),
        ("AUC", "Area Under the ROC Curve"),
        ("CLI / GUI", "Command-Line / Graphical User Interface"),
        ("CSV", "Comma-Separated Values"),
        ("CV", "Cross-Validation"),
        ("EDA", "Exploratory Data Analysis"),
        ("FPR / TPR", "False / True Positive Rate"),
        ("HTTP / HTTPS", "Hypertext Transfer Protocol (Secure)"),
        ("IQR", "Interquartile Range (p75 − p25)"),
        ("JSON", "JavaScript Object Notation"),
        ("L-BFGS", "Limited-Memory BFGS Optimizer"),
        ("LR / RF", "Logistic Regression / Random Forest"),
        ("LUDS", "Length, Uppercase, Digits, and Symbols Policy"),
        ("ML", "Machine Learning"),
        ("NIST", "National Institute of Standards and Technology"),
        ("OvR", "One-vs-Rest Multi-Class Strategy"),
        ("PCFG", "Probabilistic Context-Free Grammar"),
        ("ROC", "Receiver Operating Characteristic"),
        ("WSGI", "Web Server Gateway Interface"),
    ]
    _add_table(doc, ["Abbreviation", "Full Form"], abbr_rows, col_widths=[1.7, 4.8], font_pt=8.7)

    # =========================================================================
    # CHAPTER 1: INTRODUCTION
    # =========================================================================
    _add_chapter_heading(doc, "Chapter 1", "Introduction")
    _add_h2(doc, "1.1 Background and Motivation")
    _add_p(
        doc,
        "Despite rapid adoption of passkeys, hardware security keys, and multi-factor "
        "authentication (MFA), memorized text passwords remain deeply embedded in web "
        "applications, banking portals, academic platforms, and enterprise identity systems. "
        "Users frequently choose short, predictable, or reused credentials that are easily "
        "compromised by automated credential stuffing, dictionary attacks, and rule-based "
        "guessing tools. Providing immediate, understandable strength feedback during account "
        "registration and periodic auditing helps organizations and individuals reduce exposure "
        "to weak-credential attacks.",
    )
    _add_p(
        doc,
        "Building an analytics pipeline and strength estimator over real password corpora "
        "introduces two intertwined engineering responsibilities: statistical rigor and strict "
        "privacy protection. First, models must be trained and validated without data leakage, "
        "using transparent metrics that account for class imbalance. Second, raw password strings "
        "must never be exposed in terminal outputs, logs, visualizations, reports, or persistent "
        "application storage. Even when datasets are sourced from public benchmarks, adopting "
        "privacy-by-design practices establishes habits essential for production cybersecurity "
        "software.",
    )

    _add_h2(doc, "1.2 Password Authentication in Modern Security")
    _add_p(
        doc,
        "Early password guidance emphasized rigid composition rules—commonly summarized as "
        "LUDS (length, uppercase, digits, and symbols)—along with mandatory periodic rotation. "
        "Empirical studies by Komanduri et al. (2011), Ur et al. (2012), and Kelley et al. (2012) "
        "demonstrated that overly rigid rules often yield predictable substitutions rather than "
        "genuinely strong secrets. Contemporary standards such as NIST Special Publication "
        "800-63B (Grassi et al., 2017) therefore prioritize adequate length, screening against "
        "known compromised secrets, and user-friendly guidance instead of arbitrary rotation.",
    )

    _add_h2(doc, "1.3 Privacy-Preserving Analytics Principles")
    _add_p(
        doc,
        "Throughout this project, privacy preservation is enforced as a hard architectural "
        "invariant rather than an optional afterthought. Raw strings read from data.csv exist "
        "only temporarily during ingestion, deduplication, and numeric feature extraction. Once "
        "counts and structural metrics are computed, the password column is deleted from memory "
        "before any summary table, EDA plot, or model object is created. In the Flask web "
        "application, both single-password evaluation and batch CSV auditing occur exclusively in "
        "volatile memory, with no disk writes, disabled debug mode, quiet access logs, "
        "no-store cache headers, and deterministic password masking on every audit row.",
    )

    _add_h2(doc, "1.4 Organization of the Report")
    _add_p(
        doc,
        "The remainder of this report is structured as follows. Chapter 2 defines the problem "
        "statement and core technical questions. Chapter 3 surveys existing password strength "
        "systems and their limitations. Chapter 4 presents the proposed system alongside its "
        "flowchart and architecture diagrams. Chapters 5 and 6 specify the project objectives "
        "and scope. Chapter 7 reviews foundational academic literature and standards. Chapter 8 "
        "details the methodology, feature engineering, leakage checks, modeling pipelines, and "
        "Flask application design. Chapter 9 presents all real dataset counts, EDA charts, model "
        "evaluation plots, honest analysis of near-100% scores, live application screenshots, "
        "testing outcomes, and limitations. Chapters 10 and 11 conclude the report and outline "
        "future work, followed by verified references and the dataset link at the end.",
    )

    # =========================================================================
    # CHAPTER 2: PROBLEM STATEMENT
    # =========================================================================
    _add_chapter_heading(doc, "Chapter 2", "Problem Statement", page_break=False)
    _add_p(
        doc,
        "Organizations and learners seeking to build machine-learning-based password strength "
        "classifiers face four practical challenges:",
    )
    _add_bullet(
        doc,
        "1. Messy, Multi-Encoding Input Data: ",
        "Large CSV exports containing arbitrary user strings frequently include malformed "
        "delimiters (such as unescaped commas) and mixed encodings. Naive loading crashes on "
        "encoding errors or silently discards records without auditing how many lines failed.",
    )
    _add_bullet(
        doc,
        "2. Class Imbalance and Evaluation Integrity: ",
        "In the supplied dataset (669,639 clean rows), Medium passwords account for 74.19% of "
        "all records, whereas Weak (13.40%) and Strong (12.42%) represent minority classes. "
        "Relying on raw accuracy alone masks poor minority-class recall unless class weighting, "
        "per-class precision/recall/F1, macro averages, OvR ROC-AUC, and cross-validation are used.",
    )
    _add_bullet(
        doc,
        "3. Overstated Benchmarks & Deterministic Labeling: ",
        "Many published tutorials train classifiers on public password CSVs and report 99–100% "
        "accuracy without investigating why the score is so high or checking for redundancy "
        "between features and target generation rules.",
    )
    _add_bullet(
        doc,
        "4. Credential Exposure Risks: ",
        "Printing head() samples, plotting password strings on charts, logging HTTP payloads, "
        "or saving uploaded audit CSVs creates severe privacy and security exposure.",
    )
    _add_h2(doc, "Formal Problem Formulation")
    _add_p(
        doc,
        "Given a raw dataset D = {(p_i, y_i)} containing password strings p_i and ordinal "
        "strength labels y_i ∈ {0 (Weak), 1 (Medium), 2 (Strong)}, design and implement a "
        "reproducible, zero-leakage, privacy-safe pipeline that: (a) safely parses, cleans, and "
        "audits D without ever displaying p_i; (b) maps each p_i to a purely numeric structural "
        "feature vector x_i ∈ R^5 (plus derived features for EDA); (c) learns calibrated "
        "multi-class estimators f: x_i → P(y | x_i) using StandardScaler and "
        "OneVsRestClassifier pipelines with class_weight=\"balanced\"; (d) rigorously audits "
        "model performance, cross-validation variance, and dataset label structure; and "
        "(e) serves instant predictions, actionable tips, and masked batch CSV auditing via a "
        "local Flask web application without logging or saving any password.",
    )

    # =========================================================================
    # CHAPTER 3: EXISTING SYSTEM
    # =========================================================================
    _add_chapter_heading(doc, "Chapter 3", "Existing System")
    _add_p(
        doc,
        "Traditional password strength assessment mechanisms fall into four broad categories, "
        "each exhibiting distinct trade-offs between usability, security fidelity, and privacy:",
    )
    _add_bullet(
        doc,
        "Rule-Based LUDS Checklists: ",
        "Classic registration forms enforce hard boolean predicates (e.g., minimum 8 characters, "
        "at least one uppercase letter, digit, and special character). While trivial to implement, "
        "researchers have shown they encourage predictable patterns (capitalized first letter, "
        "trailing digits, common symbol swaps) and fail to provide nuanced probability feedback.",
    )
    _add_bullet(
        doc,
        "Theoretical Bit-Entropy Formulas: ",
        "Naive pool-size entropy calculates H = L × log₂(N), where L is length and N is the "
        "alphabet size. This assumes uniformly random character selection—an assumption violated "
        "by human-chosen words, dates, and keyboard walks—leading to substantial overestimation "
        "of real security.",
    )
    _add_bullet(
        doc,
        "Pattern-Matching & Cracking-Inspired Meters: ",
        "Modern estimators such as zxcvbn (Wheeler, 2016) inspect dictionaries, dates, repeats, "
        "l33t substitutions, and spatial keyboard graphs to approximate attacker guess counts. "
        "These provide superior real-world accuracy but require maintaining curated dictionaries "
        "and linguistic tables.",
    )
    _add_bullet(
        doc,
        "Baseline ML Notebooks on Public CSVs: ",
        "Many educational machine learning notebooks load data.csv directly, print sample "
        "passwords via df.head(), fit unscaled single classifiers without cross-validation or "
        "class weighting, omit batch audit masking, and report near-perfect accuracy without "
        "checking whether length thresholds deterministically generated the labels.",
    )
    _add_table(
        doc,
        ["Approach", "Strengths", "Key Limitations", "Privacy Risk"],
        [
            ("Rule-Based LUDS", "Fast, deterministic, zero dependencies", "Encourages predictable substitutions; no probabilities", "Low (local check)"),
            ("Pool-Size Entropy", "Simple math, instant computation", "Assumes uniform randomness; ignores dictionary words", "Low (local check)"),
            ("zxcvbn / Pattern Meters", "Realistic guessability & helpful tips", "Requires dictionary assets; heavier client bundle", "Low if client-side"),
            ("Basic ML Notebooks", "Illustrates sklearn workflow quickly", "Often prints passwords, skips CV/masking, misses label rules", "High if printing/logging"),
            ("AI-ML-085 (Proposed)", "Encoding-safe, 9 EDA + 5 eval charts, OvR pipelines, CV, masked Flask audit, honest caveats", "Dataset labels follow length cutoffs; local dev server", "Minimal (in-memory, zero logs)"),
        ],
        caption="Table 3.1: Comparison of Existing Password Strength Approaches",
        col_widths=[1.45, 1.7, 2.1, 1.25],
        font_pt=8.8,
    )

    # =========================================================================
    # CHAPTER 4: PROPOSED SYSTEM
    # =========================================================================
    _add_chapter_heading(doc, "Chapter 4", "Proposed System")
    _add_h2(doc, "4.1 System Overview and Modular Design")
    _add_p(
        doc,
        "The proposed system (AI-ML-085) separates offline dataset analysis and model training "
        "from online in-memory inference, ensuring that raw credentials never cross persistence "
        "boundaries. Source_Code/ organizes responsibilities into seven focused Python modules:",
    )
    _add_bullet(doc, "config.py: ", "Centralizes paths, encoding fallback order, class mappings, color palettes, core/derived feature lists, and split constants (TEST_SIZE=0.2, RANDOM_STATE=42).")
    _add_bullet(doc, "data_loader.py: ", "Performs sequential encoding fallback (utf-8 → latin-1 → cp1252), skips and counts malformed CSV lines via pandas on_bad_lines callable, maps 0/1/2 labels, removes nulls/invalid labels/duplicates, and returns audited counts.")
    _add_bullet(doc, "features.py: ", "Computes the 5 core character counts plus 15 structural attributes (entropy, ratios, class diversity, unique ratio, max repeat run, digit transitions) and immediately drops the raw password column.")
    _add_bullet(doc, "eda.py: ", "Generates 9 publication-grade Matplotlib/Seaborn visualizations exclusively from anonymized numeric features and exports aggregated summary tables.")
    _add_bullet(doc, "modeling.py: ", "Builds StandardScaler + OneVsRestClassifier pipelines for RandomForest and LogisticRegression with class_weight=\"balanced\", runs 3-fold stratified CV on training data, produces 5 evaluation charts, diagnoses near-100% scores, and saves compressed joblib bundles (compress=3).")
    _add_bullet(doc, "app.py (+ templates/ & static/): ", "Serves a responsive, dependency-free Flask web interface supporting instant single-password checks (with show/hide toggle, probability bars, and actionable tips) and strictly in-memory batch CSV auditing with masked preview and downloadable results.")
    _add_bullet(doc, "predict.py & test_app.py: ", "Provide a hidden-input CLI predictor (getpass / --stdin) and a 9-test automated unittest verification suite validating API correctness, masking, bad-line skipping, and privacy headers.")

    _add_h2(doc, "4.2 Proposed System Flowchart")
    _add_p(
        doc,
        "Figure 4.1 traces the complete execution sequence from loading raw data.csv through "
        "cleaning, feature extraction, EDA, stratified splitting, OvR pipeline training, "
        "cross-validation, compressed persistence, and online inference.",
    )
    _add_figure(
        doc,
        SCREENSHOTS_DIR / "proposed_system_flowchart.png",
        "Figure 4.1: Proposed System Flowchart — Password Strength Classification (AI-ML-085)",
        width_in=4.75,
    )

    _add_h2(doc, "4.3 System Architecture")
    _add_p(
        doc,
        "Figure 4.2 depicts the two-layer architecture separating the offline ML training "
        "pipeline from the online inference layer. Communication between the two layers occurs "
        "strictly through read-only compressed .joblib model pipelines, ensuring that neither "
        "raw training data nor user-submitted passwords are retained during serving.",
    )
    _add_figure(
        doc,
        SCREENSHOTS_DIR / "system_architecture_diagram.png",
        "Figure 4.2: System Architecture — Offline ML Pipeline & In-Memory Web Layer",
        width_in=6.25,
    )

    # =========================================================================
    # CHAPTER 5: OBJECTIVES
    # =========================================================================
    _add_chapter_heading(doc, "Chapter 5", "Objectives", page_break=False)
    _add_p(
        doc,
        "The primary objective of AI-ML-085 is to construct an end-to-end, reproducible, and "
        "privacy-safe password strength classification system with transparent reporting. "
        "Table 5.1 maps each specific objective to its concrete deliverable and verification method.",
    )
    _add_table(
        doc,
        ["#", "Objective", "Deliverable / Implementation", "Verification"],
        [
            ("O1", "Isolated, reproducible environment", "venv/ outside Source_Code/, pinned requirements.txt", "Pip metadata check"),
            ("O2", "Robust CSV ingestion", "Try utf-8, latin-1, cp1252; skip & count bad lines", "239 bad lines counted"),
            ("O3", "Accurate label mapping & cleaning", "0=Weak, 1=Medium, 2=Strong; drop nulls & duplicates", "669,639 clean rows"),
            ("O4", "Core & derived feature extraction", "length, special, digit, uppercase, lowercase (+15 derived)", "Zero raw password column"),
            ("O5", "Comprehensive privacy-safe EDA", "9 high-DPI aggregated PNG charts in outputs/eda/", "Visual inspection"),
            ("O6", "Rigorous OvR modeling & CV", "StandardScaler + OneVsRestClassifier (RF & LR), balanced weights, 3-fold stratified CV", "metrics.json & 5 charts"),
            ("O7", "Compressed model persistence", "joblib.dump(..., compress=3) for both pipelines & best", "561 KB RF / 1.5 KB LR"),
            ("O8", "Honest leakage & score audit", "Disclose exact length cutoffs & split disjointness", "100.00% rule check"),
            ("O9", "Interactive privacy-safe Flask app", "Show/hide box, instant tips, masked CSV audit download", "9/9 tests + live browser"),
            ("O10", "Academic documentation", "Clean README.md (no PII) & Report.docx (30–40 pp.)", "Word COM page check"),
        ],
        caption="Table 5.1: Project Objectives and Measurable Verification Criteria",
        col_widths=[0.4, 1.85, 2.75, 1.5],
        alignments=["C", "L", "L", "L"],
        font_pt=8.9,
    )

    # =========================================================================
    # CHAPTER 6: SCOPE
    # =========================================================================
    _add_chapter_heading(doc, "Chapter 6", "Scope", page_break=False)
    _add_h2(doc, "6.1 In-Scope Capabilities")
    _add_bullet(doc, "Dataset Processing: ", "Safe ingestion, encoding fallback, malformed-line counting, null/duplicate handling, and numeric anonymization of data.csv.")
    _add_bullet(doc, "Exploratory Analysis: ", "Generation of nine statistical visualizations covering class balance, length distributions, quartiles, mean character counts, feature histograms, character composition, correlations, length-vs-strength transitions, and entropy/diversity.")
    _add_bullet(doc, "Supervised Classification: ", "Training and evaluating StandardScaler + OneVsRestClassifier pipelines for RandomForest and LogisticRegression with balanced class weights, stratified 80/20 split, and 3-fold stratified cross-validation.")
    _add_bullet(doc, "Web & CLI Tools: ", "Local Flask web application providing instant single-password scoring, actionable length/character tips, and masked batch CSV auditing using sample_batch.csv or user-provided CSVs, alongside a hidden-input CLI script.")
    _add_bullet(doc, "Quality & Reporting: ", "Automated unit/privacy tests, pinned runtime dependencies, leakage check, anonymized README.md, and this formatted technical report.")

    _add_h2(doc, "6.2 Out-of-Scope Boundaries")
    _add_bullet(doc, "Real-World Breach Lookups: ", "The app operates offline and does not query external breached-password APIs (e.g., Have I Been Pwned k-anonymity endpoints).")
    _add_bullet(doc, "Dictionary & Linguistic Guessing: ", "Because the model uses character-count features extracted from data.csv, it does not perform dictionary, keyboard-walk, date, or personal-name matching.")
    _add_bullet(doc, "Production Internet Hosting: ", "The Flask server runs locally over HTTP on 127.0.0.1:5085 for demonstration purposes; TLS termination, WSGI workers, rate limiting, and enterprise SSO are outside the scope of this project.")
    _add_bullet(doc, "Credential Storage or Recovery: ", "No user accounts, databases, session persistence, or password vault functionality are included by design.")

    # =========================================================================
    # CHAPTER 7: LITERATURE SURVEY
    # =========================================================================
    _add_chapter_heading(doc, "Chapter 7", "Literature Survey")
    _add_p(
        doc,
        "Research on password strength estimation has evolved over two decades from simple "
        "composition heuristics to empirical breach analysis, grammar-based guessing simulators, "
        "usable security studies, probabilistic evaluation metrics, neural guessability models, "
        "and modern identity standards. This chapter synthesizes thirteen verified foundational "
        "works and standards informing AI-ML-085.",
    )
    lit_reviews = [
        ("7.1 Empirical Password Distributions and Guessing Simulators",
         "Weir et al. (2009) introduced Probabilistic Context-Free Grammars (PCFGs) to parse "
         "leaked passwords into structural segments (letter, digit, and symbol templates) ranked "
         "by probability, dramatically outperforming manual mangling rules in John the Ripper. "
         "Building on large-scale empirical measurement, Bonneau (2012) analyzed an anonymized "
         "corpus of 70 million passwords and introduced guessing-curve metrics capturing human "
         "predictability across populations. Kelley et al. (2012) further operationalized "
         "strength measurement via distributed cracking simulations across 12,000 passwords "
         "collected under seven composition policies, showing large gaps between naive entropy "
         "estimates and real attacker guessability. Mazurek et al. (2013) examined over 25,000 "
         "university single-sign-on passwords, illuminating how high-value enterprise accounts "
         "respond to complex institutional policies."),
        ("7.2 Usable Security, Policies, and Strength Meters",
         "Komanduri et al. (2011) conducted a controlled user study of five composition policies "
         "and demonstrated that strict complexity rules frequently frustrate users without "
         "yielding proportional entropy gains because humans adopt predictable workarounds. "
         "Extending that inquiry directly to user-interface feedback, Ur et al. (2012) evaluated "
         "14 password strength meter designs across 2,931 participants and found that meters "
         "nudge users toward longer passwords, yet significant resistance against automated "
         "cracking occurred primarily with stringent scoring criteria. Reflecting this evidence, "
         "NIST Special Publication 800-63B (Grassi et al., 2017) formalized Authenticator "
         "Assurance Levels (AAL1–AAL3), prioritized adequate secret length and breach screening, "
         "and discouraged arbitrary periodic forced changes and overly punitive composition mandates."),
        ("7.3 Pattern-Matching and Modern ML/DL Approaches",
         "Wheeler (2016) introduced zxcvbn at USENIX Security as a lightweight, practical "
         "alternative to LUDS rules, combining dictionaries, names, dates, repeats, l33t "
         "substitutions, and keyboard patterns to estimate realistic guess budgets in client-side "
         "code. Ma et al. (2014) systematically evaluated Markov and PCFG models and proposed "
         "probability-threshold graphs alongside Average Negative Log-Likelihood (ANLL) to "
         "benchmark models across the entire strength tail. Melicher et al. (2016) demonstrated "
         "that compressed neural networks can outperform traditional Markov/PCFG estimators in "
         "guessability accuracy while running rapidly in JavaScript for real-time browser "
         "feedback. Later, Hitaj et al. (2019) presented PassGAN, using Generative Adversarial "
         "Networks to learn real password distributions autonomously without hand-crafted rules."),
        ("7.4 Machine Learning Classification Algorithms and Tooling",
         "For interpretable tabular classification over numeric structural features, Breiman (2001) "
         "established Random Forests—ensembles of bagged decision trees with random feature "
         "subsampling—delivering strong accuracy, variance reduction, and natural feature "
         "importance scores without requiring monotonic linearity. Pedregosa et al. (2011) "
         "introduced scikit-learn, unifying preprocessing transformers (StandardScaler), "
         "multi-class wrappers (OneVsRestClassifier), cross-validation utilities, and "
         "evaluation metrics into leak-resistant Pipeline abstractions adopted throughout this project."),
    ]
    for h, body in lit_reviews:
        _add_h2(doc, h)
        _add_p(doc, body)

    lit_rows = [
        ("Weir et al.", "2009", "IEEE S&P", "PCFG password cracking", "Structured grammar templates beat manual rules"),
        ("Komanduri et al.", "2011", "ACM CHI", "User study (5 policies)", "Strict LUDS rules frustrate users with predictable swaps"),
        ("Breiman", "2001", "Machine Learning", "Random Forests", "Bagged randomized trees reduce variance & fit non-linear splits"),
        ("Pedregosa et al.", "2011", "JMLR", "Scikit-learn library", "Standardized Pipeline, CV, and metric APIs"),
        ("Bonneau", "2012", "IEEE S&P", "70M password corpus", "Empirical guessing curves measure human predictability"),
        ("Kelley et al.", "2012", "IEEE S&P", "Cracking simulations", "Gap between naive pool entropy and real guessability"),
        ("Ur et al.", "2012", "USENIX Sec.", "2,931-user meter study", "Meters lengthen passwords; strict scoring improves security"),
        ("Mazurek et al.", "2013", "ACM CCS", "25k+ university SSO", "Enterprise policy impacts on high-value passwords"),
        ("Ma et al.", "2014", "IEEE S&P", "Probabilistic models", "Probability-threshold graphs & ANLL evaluation"),
        ("Wheeler", "2016", "USENIX Sec.", "zxcvbn estimator", "Practical pattern-matching alternative to LUDS"),
        ("Melicher et al.", "2016", "USENIX Sec.", "Neural guessability", "Fast browser-side NN feedback beats Markov/PCFG"),
        ("Grassi et al.", "2017", "NIST SP 800-63B", "Identity standard", "Length + breach checks preferred over arbitrary rotation"),
        ("Hitaj et al.", "2019", "ACNS", "PassGAN (GAN)", "Autonomous deep-learning password pattern generation"),
    ]
    _add_table(
        doc,
        ["Author(s)", "Year", "Venue", "Method / Focus", "Key Takeaway"],
        lit_rows,
        caption="Table 7.1: Summary of Verified Literature and Standards",
        col_widths=[1.25, 0.55, 1.15, 1.45, 2.1],
        alignments=["L", "C", "L", "L", "L"],
        font_pt=8.4,
    )

    # =========================================================================
    # CHAPTER 8: METHODOLOGY
    # =========================================================================
    _add_chapter_heading(doc, "Chapter 8", "Methodology")
    _add_h2(doc, "8.1 Data Ingestion, Encoding Fallback & Bad-Line Counting")
    _add_p(
        doc,
        f"Data loading (data_loader.py) attempts strict decoding across utf-8, latin-1, and "
        f"cp1252 in order, catching UnicodeDecodeError to fall back automatically. Using pandas "
        f"read_csv with engine=\"python\" and a custom on_bad_lines callback, malformed rows "
        f"with mismatched column counts (such as unescaped commas inside fields) are silently "
        f"skipped and counted without printing their content. On data.csv, utf-8 succeeded on "
        f"the first attempt, scanning {ds['total_file_lines_incl_header']:,} lines, skipping "
        f"{ds['bad_lines_skipped']:,} malformed lines, and parsing {ds['rows_parsed']:,} rows.",
    )

    _add_h2(doc, "8.2 Cleaning, Label Mapping & Deduplication")
    _add_p(
        doc,
        "Rows with null password or null strength values are identified and removed (1 row "
        "dropped due to pandas NA token parsing of a non-empty password token; never printed). "
        "Empty strings (0) and invalid labels outside {0, 1, 2} (0) are filtered out. Exact "
        "duplicate (password, strength) pairs (0) and conflicting duplicate passwords (0) are "
        "checked and dropped. Numeric labels are mapped explicitly to Weak (0), Medium (1), "
        "and Strong (2), resulting in 669,639 clean records.",
    )

    _add_h2(doc, "8.3 Structural Feature Engineering")
    _add_p(
        doc,
        "Feature extraction (features.py) computes five core numeric counts required for modeling "
        "plus fifteen additional structural features used for deeper exploratory analysis. "
        "Immediately after computing these arrays, the raw password column is deleted from "
        "memory, guaranteeing zero downstream exposure. Table 8.1 documents all extracted features.",
    )
    feat_rows = [
        ("length", "Core", "Total character count len(p)"),
        ("special", "Core", "Count of non-alphanumeric characters (not ch.isalnum())"),
        ("digit", "Core", "Count of digit characters (ch.isdigit())"),
        ("uppercase", "Core", "Count of uppercase letters (ch.isupper())"),
        ("lowercase", "Core", "Count of lowercase letters (ch.islower())"),
        ("char_class_count", "Derived (EDA)", "Number of active classes in {upper, lower, digit, special} (0–4)"),
        ("unique_chars / unique_ratio", "Derived (EDA)", "Distinct character count and fraction of length"),
        ("shannon_entropy", "Derived (EDA)", "H(p) = −∑ (c_k/L) log₂(c_k/L) bits per character"),
        ("total_entropy_bits", "Derived (EDA)", "shannon_entropy × length"),
        ("digit / special / upper / lower_ratio", "Derived (EDA)", "Proportion of each character class relative to length"),
        ("has_upper / lower / digit / special", "Derived (EDA)", "Binary presence indicators (0 or 1)"),
        ("max_repeat_run", "Derived (EDA)", "Longest consecutive identical-character run"),
        ("digit_transitions", "Derived (EDA)", "Transitions between digit and non-digit positions"),
    ]
    _add_table(
        doc,
        ["Feature Name", "Group", "Definition / Formula"],
        feat_rows,
        caption="Table 8.1: Core and Derived Structural Features (Zero Raw Passwords Retained)",
        col_widths=[2.15, 1.05, 3.3],
        font_pt=8.9,
    )

    _add_h2(doc, "8.4 Exploratory Data Analysis & Privacy Guardrails")
    _add_p(
        doc,
        "Nine Matplotlib/Seaborn figures are generated solely from feature_dataset_anonymized.csv "
        "with a consistent semantic color palette (Weak = coral red #E74C3C, Medium = amber "
        "#F39C12, Strong = emerald green #27AE60). Long-tail outliers (35 passwords longer than "
        "30 characters, max 220) are cleanly annotated rather than silently distorted. Zero raw "
        "characters or strings appear on any axis, legend, tooltip, or annotation.",
    )

    _add_h2(doc, "8.5 Split Strategy, Scaling & Leakage Audit")
    _add_p(
        doc,
        "The anonymized feature matrix X (5 core features, shape 669,639 × 5) and integer target "
        "y are partitioned via train_test_split(test_size=0.2, random_state=42, stratify=y), "
        "yielding 535,711 training rows and 133,928 holdout test rows with zero index overlap. "
        "StandardScaler is encapsulated inside each scikit-learn Pipeline so mean and standard "
        "deviation statistics are fitted strictly on training folds during both final fitting and "
        "3-fold cross-validation. Train-vs-validation log-loss curves use an internal stratified "
        "80/20 sub-split strictly inside X_train (428,568 inner-train / 107,143 inner-val), "
        "keeping X_test completely untouched.",
    )

    _add_h2(doc, "8.6 OvR Classification Pipelines & Cross-Validation")
    _add_p(
        doc,
        "Two imbalanced-aware multi-class pipelines are trained using class_weight=\"balanced\" "
        "wrapped in OneVsRestClassifier to obtain explicit one-vs-rest binary estimators and "
        "probabilities for every class:",
    )
    _add_bullet(
        doc,
        "Pipeline 1 — RandomForest (OvR): ",
        "StandardScaler() → OneVsRestClassifier(RandomForestClassifier(n_estimators=30, "
        "max_depth=8, min_samples_split=10, min_samples_leaf=5, class_weight=\"balanced\", "
        "random_state=42, n_jobs=-1)).",
    )
    _add_bullet(
        doc,
        "Pipeline 2 — LogisticRegression (OvR): ",
        "StandardScaler() → OneVsRestClassifier(LogisticRegression(max_iter=300, C=1.0, "
        "solver=\"lbfgs\", class_weight=\"balanced\", random_state=42)).",
    )
    _add_p(
        doc,
        "Each pipeline is evaluated via 3-fold StratifiedKFold(n_splits=3, shuffle=True, "
        "random_state=42) on X_train, reporting mean and sample standard deviation (ddof=1) for "
        "accuracy, macro precision, macro recall, macro F1, OvR ROC-AUC, and multi-class log "
        "loss. Holdout evaluation reports accuracy, per-class and macro precision/recall/F1, "
        "OvR ROC-AUC (per class, macro, and weighted), confusion matrices, and train/test log "
        "loss. Both pipelines and the selected best model are serialized using "
        "joblib.dump(..., compress=3).",
    )
    _add_p(
        doc,
        "Multi-class evaluation metrics follow standard definitions: Accuracy = (∑ TP_c) / N; "
        "Precision_c = TP_c / (TP_c + FP_c); Recall_c = TP_c / (TP_c + FN_c); "
        "F1_c = 2 · (Precision_c · Recall_c) / (Precision_c + Recall_c); "
        "Macro F1 = (1/3) ∑ F1_c; and Multi-class Log Loss = −(1/N) ∑_i ∑_c y_{ic} ln(p_{ic}).",
    )

    _add_h2(doc, "8.7 Flask Web Application & Password Masking")
    _add_p(
        doc,
        "The Flask server (app.py) loads both compressed .joblib pipelines into memory once at "
        "startup and enforces strict privacy controls: debug mode is disabled, Werkzeug request "
        "logging is quieted, uploads are limited to 5 MB and parsed solely from io.StringIO/"
        "io.BytesIO, and every response sets Cache-Control: no-store, no-cache, must-revalidate, "
        "max-age=0, Pragma: no-cache, X-Content-Type-Options: nosniff, X-Frame-Options: DENY, "
        "and Referrer-Policy: no-referrer.",
    )
    _add_p(
        doc,
        "Batch audit masking (mask_password) guarantees that short strings (≤ 3 characters) are "
        "fully replaced with asterisks (*); lengths 4–7 expose at most the first character "
        "followed by asterisks; lengths ≥ 8 expose at most the first and last characters "
        "separated by up to 10 asterisks; and any leading formula-injection prefix (=, +, -, @, "
        "tab, CR) or whitespace character is replaced with * before Excel/CSV export.",
    )
    _add_p(
        doc,
        "Specific actionable tips (generate_tips) calculate exact character deficits relative "
        "to Medium (8+) and Strong (14+) thresholds—for example, prompting a 5-character input "
        "to 'Add 3 more characters to reach Medium (8+), or 9 more to reach Strong (14+).'—"
        "and combine them with diversity suggestions for missing uppercase letters, lowercase "
        "letters, digits, special symbols, repeated runs (≥ 3 identical consecutive characters), "
        "and low unique-character ratios (< 0.70).",
    )

    _add_table(
        doc,
        ["Package", "Pinned Version", "Role in Project"],
        [
            ("numpy", "2.4.6", "Vectorized feature arrays & numeric operations"),
            ("pandas", "3.1.2", "Safe CSV loading, cleaning, aggregations"),
            ("matplotlib", "3.11.2", "High-DPI EDA, evaluation & architecture diagrams"),
            ("seaborn", "0.13.2", "Statistical plots, heatmaps & confusion matrices"),
            ("scikit-learn", "1.9.1", "StandardScaler, OvR, RF, LR, CV & metrics"),
            ("joblib", "1.6.0", "Compressed model serialization (compress=3)"),
            ("flask", "3.1.3", "Privacy-safe local web app & REST API"),
        ],
        caption="Table 8.2: Pinned Runtime Software Dependencies (requirements.txt)",
        col_widths=[1.45, 1.35, 3.7],
        alignments=["L", "C", "L"],
        font_pt=9.2,
    )

    # =========================================================================
    # CHAPTER 9: RESULTS AND DISCUSSION
    # =========================================================================
    _add_chapter_heading(doc, "Chapter 9", "Results and Discussion")
    _add_h2(doc, "9.1 Dataset Cleaning Audit & Class Distribution")
    _add_p(
        doc,
        "Table 9.1 summarizes the exact real counts recorded while ingesting and cleaning "
        "data.csv. Table 9.2 reports the class distribution after mapping numeric targets and "
        "displays the exact observed minimum and maximum password lengths for each class.",
    )
    _add_table(
        doc,
        ["Audit Metric", "Real Value"],
        [
            ("Input File", "data.csv (8,713,632 bytes)"),
            ("Encodings Attempted", "utf-8, latin-1, cp1252"),
            ("Encoding Selected", ds["encoding_used"]),
            ("Total Physical Lines (incl. header)", f"{ds['total_file_lines_incl_header']:,}"),
            ("Malformed / Bad Lines Skipped", f"{ds['bad_lines_skipped']:,}"),
            ("Rows Parsed", f"{ds['rows_parsed']:,}"),
            ("Null Rows Dropped (password / strength)", f"{ds['null_rows_dropped']:,} ({ds['null_password_values']} / {ds['null_strength_values']})"),
            ("Empty Password Rows Dropped", f"{ds['empty_password_rows_dropped']:,}"),
            ("Invalid Label Rows Dropped", f"{ds['invalid_label_rows_dropped']:,}"),
            ("Exact / Conflicting Duplicates Dropped", f"{ds['exact_duplicate_rows_dropped']:,} / {ds['conflicting_password_rows_dropped']:,}"),
            ("Final Clean Rows", f"{ds['final_clean_rows']:,}"),
        ],
        caption="Table 9.1: Dataset Ingestion and Cleaning Audit (Real Counts)",
        col_widths=[3.6, 2.9],
        alignments=["L", "R"],
        font_pt=9.3,
    )

    bounds = md["score_explanation"]["length_bounds_per_class"]
    _add_table(
        doc,
        ["Label ID", "Strength Class", "Count", "Share (%)", "Min Length", "Max Length"],
        [
            ("0", "Weak", f"{ds['class_counts']['Weak']:,}", f"{ds['class_percentages']['Weak']:.2f}%", bounds["Weak"]["min"], bounds["Weak"]["max"]),
            ("1", "Medium", f"{ds['class_counts']['Medium']:,}", f"{ds['class_percentages']['Medium']:.2f}%", bounds["Medium"]["min"], bounds["Medium"]["max"]),
            ("2", "Strong", f"{ds['class_counts']['Strong']:,}", f"{ds['class_percentages']['Strong']:.2f}%", bounds["Strong"]["min"], bounds["Strong"]["max"]),
        ],
        caption="Table 9.2: Class Distribution and Exact Length Bounds in Cleaned data.csv",
        col_widths=[0.8, 1.25, 1.25, 1.05, 1.05, 1.1],
        alignments=["C", "L", "R", "R", "R", "R"],
        font_pt=9.3,
    )

    stat_rows = []
    for cls_lbl in ("Weak", "Medium", "Strong"):
        sc = eda["stats_by_class"][cls_lbl]
        stat_rows.append(
            (
                cls_lbl,
                f"{sc['length']['mean']:.2f} ({sc['length']['median']:.0f})",
                f"{sc['special']['mean']:.2f}",
                f"{sc['digit']['mean']:.2f}",
                f"{sc['uppercase']['mean']:.2f}",
                f"{sc['lowercase']['mean']:.2f}",
                f"{sc['shannon_entropy']['mean']:.2f}",
                f"{sc['char_class_count']['mean']:.2f}",
            )
        )
    _add_table(
        doc,
        ["Class", "Length Mean (Med)", "Special", "Digit", "Upper", "Lower", "Entropy", "Classes"],
        stat_rows,
        caption="Table 9.3: Mean Core Feature Counts, Shannon Entropy, and Active Classes",
        col_widths=[0.78, 1.32, 0.72, 0.72, 0.72, 0.72, 0.76, 0.76],
        alignments=["L", "R", "R", "R", "R", "R", "R", "R"],
        font_pt=9.0,
    )

    _add_h2(doc, "9.2 Exploratory Data Analysis Charts")
    eda_items = [
        ("01_class_distribution.png",
         "Figure 9.1: Password Strength Class Distribution (n = 669,639)",
         "Medium accounts for nearly three quarters of the dataset (496,801 rows, 74.19%), "
         "confirming pronounced imbalance relative to Weak (89,701 rows, 13.40%) and Strong "
         "(83,137 rows, 12.42%). This directly motivates using class_weight=\"balanced\" and "
         "macro-averaged evaluation metrics.",
         4.85),
        ("02_length_distribution_by_class.png",
         "Figure 9.2: Password Length Density by Strength Class (Lengths 1–30)",
         "The three classes occupy completely non-overlapping regions on the length axis: "
         "Weak concentrates heavily at 6–7 characters, Medium spans 8–13 (peaking around 9–10), "
         "and Strong begins abruptly at 14 with a pronounced mode at 16 characters. Only 35 "
         "passwords exceed length 30 (maximum = 220).",
         5.15),
        ("03_length_boxplot_by_class.png",
         "Figure 9.3: Password Length Boxplot and Percentile Ranges by Class",
         "Median lengths rise strictly across classes (Weak: 7, Medium: 9, Strong: 16). "
         "Interquartile ranges show tight clustering inside every class, while the percentile "
         "summary highlights the long upper tail inside Strong reaching 220 characters.",
         5.35),
        ("04_character_counts_by_class.png",
         "Figure 9.4: Mean Core Character Counts by Strength Class",
         "Average uppercase count jumps sharply from 0.08 in Weak and Medium to 5.82 in Strong. "
         "Special characters remain rare overall (only 18,747 passwords contain at least one "
         "special character, averaging 0.24 in Strong versus 0.02 in Weak/Medium), while digits "
         "appear in 664,227 of the 669,639 clean rows.",
         5.15),
        ("05_feature_distributions_grid.png",
         "Figure 9.5: Distribution of Character Type Counts by Strength Class",
         "Nearly all Weak (~98%) and Medium (~98%) records have zero uppercase letters and zero "
         "special characters, whereas Strong passwords frequently combine multiple uppercase "
         "letters (1–10+), lowercase letters, and digits.",
         5.25),
        ("06_character_composition_stacked.png",
         "Figure 9.6: Average Character Composition by Strength Class",
         "Weak passwords average 70.9% lowercase and 27.5% digits. Medium shifts toward more "
         "digits (36.0%) alongside lowercase (63.0%). Strong shows far greater balance, mixing "
         "lowercase (42.3%), uppercase (36.7%), digits (19.6%), and a modest share of special "
         "characters (1.4%).",
         4.85),
        ("07_correlation_heatmap.png",
         "Figure 9.7: Correlation Heatmap of Structural Features and Strength",
         "Strength (0–2) correlates most strongly with length (r = 0.84), unique characters "
         "(r = 0.77), active character-class count (r = 0.73), Shannon entropy (r = 0.70), and "
         "uppercase count (r = 0.62). Lowercase and digit counts exhibit a negative correlation "
         "(r = −0.57) because shorter passwords often substitute digits for letters.",
         4.65),
        ("08_length_vs_strength_rate.png",
         "Figure 9.8: Password Strength Mix and Sample Count by Length (1–24)",
         "Plotting exact class proportions at every integer length makes the dataset's exact "
         "labeling thresholds unmistakable: 100% of lengths 1–7 are Weak, 100% of lengths 8–13 "
         "are Medium, and 100% of lengths 14+ are Strong—with sharp dashed cutoffs at 7|8 and "
         "13|14 and zero mixed bins.",
         5.25),
        ("09_entropy_and_diversity_by_class.png",
         "Figure 9.9: Shannon Entropy Density and Character-Class Diversity",
         "Mean Shannon entropy climbs from 2.46 bits/char (Weak) to 2.95 (Medium) and 3.70 "
         "(Strong). On character-class diversity, 99.5% of Weak and 99.9% of Medium records "
         "contain exactly 2 active classes, whereas 94.6% of Strong contain 3 classes and 5.4% "
         "contain all 4 active classes.",
         5.45),
    ]
    for fname, cap, note, w in eda_items:
        _add_figure(doc, EDA_DIR / fname, cap, width_in=w)
        _add_p(doc, note, size=12, space_after=5)

    _add_h2(doc, "9.3 Model Evaluation, Cross-Validation & Evaluation Charts")
    _add_table(
        doc,
        ["Model", "Test Acc", "Macro P", "Macro R", "Macro F1", "AUC (OvR)", "CV F1 (Mean±Std)", "Train LL", "Test LL"],
        [
            (
                "RandomForest (OvR)",
                f"{rf_m['accuracy']*100:.2f}%",
                f"{rf_m['macro_precision']*100:.2f}%",
                f"{rf_m['macro_recall']*100:.2f}%",
                f"{rf_m['macro_f1']*100:.2f}%",
                f"{rf_m['roc_auc_ovr_macro']:.6f}",
                f"{rf_m['cv_3fold']['cv_macro_f1_mean']*100:.2f}%±{rf_m['cv_3fold']['cv_macro_f1_std']*100:.2f}%",
                f"{rf_m['train_log_loss']:.5f}",
                f"{rf_m['test_log_loss']:.5f}",
            ),
            (
                "LogisticRegression (OvR)",
                f"{lr_m['accuracy']*100:.2f}%",
                f"{lr_m['macro_precision']*100:.2f}%",
                f"{lr_m['macro_recall']*100:.2f}%",
                f"{lr_m['macro_f1']*100:.2f}%",
                f"{lr_m['roc_auc_ovr_macro']:.6f}",
                f"{lr_m['cv_3fold']['cv_macro_f1_mean']*100:.2f}%±{lr_m['cv_3fold']['cv_macro_f1_std']*100:.2f}%",
                f"{lr_m['train_log_loss']:.5f}",
                f"{lr_m['test_log_loss']:.5f}",
            ),
        ],
        caption="Table 9.4: Holdout Test (n = 133,928) and 3-Fold Stratified CV Performance",
        col_widths=[1.35, 0.62, 0.60, 0.60, 0.62, 0.72, 0.99, 0.50, 0.50],
        alignments=["L", "R", "R", "R", "R", "R", "R", "R", "R"],
        font_pt=7.7,
    )

    pc_rows = []
    for m_obj in (rf_m, lr_m):
        for lbl in ("Weak", "Medium", "Strong"):
            pm = m_obj["per_class_metrics"][lbl]
            pc_rows.append(
                (
                    m_obj["model_name"],
                    lbl,
                    f"{pm['precision']:.6f}",
                    f"{pm['recall']:.6f}",
                    f"{pm['f1_score']:.6f}",
                    f"{pm['roc_auc_ovr']:.6f}",
                    f"{pm['support']:,}",
                )
            )
    _add_table(
        doc,
        ["Model", "Class", "Precision", "Recall", "F1-Score", "ROC-AUC (OvR)", "Support"],
        pc_rows,
        caption="Table 9.5: Per-Class Holdout Test Metrics (Both OvR Pipelines)",
        col_widths=[1.65, 0.85, 0.82, 0.82, 0.82, 0.90, 0.64],
        alignments=["L", "L", "R", "R", "R", "R", "R"],
        font_pt=8.7,
    )

    eval_items = [
        ("01_model_comparison.png",
         "Figure 9.10: Model Comparison — Holdout Test & 3-Fold Stratified CV (Mean ± Std)",
         "RandomForest (OvR) achieves perfect scores across every metric with zero CV fold "
         "variance (100.00% ± 0.00%). LogisticRegression (OvR) trails slightly at 99.70% test "
         "accuracy and 99.48% ± 0.06% CV macro F1. Training took 20.02 s for RF versus 2.08 s "
         "for LR; compressed joblib sizes are 561,418 bytes (RF) and 1,461 bytes (LR).",
         5.45),
        ("02_confusion_matrices.png",
         "Figure 9.11: Confusion Matrices (Counts and Row %) — Both OvR Models",
         "RandomForest (OvR) exhibits zero off-diagonal errors across all 133,928 test samples. "
         "LogisticRegression (OvR) achieves 100.00% recall on Weak (17,940/17,940) and Strong "
         "(16,628/16,628), while misclassifying 265 Medium rows as Weak and 131 Medium rows as "
         "Strong (99.60% Medium recall).",
         4.95),
        ("03_roc_curves_ovr.png",
         "Figure 9.12: One-vs-Rest ROC Curves — RandomForest and LogisticRegression",
         "All three OvR curves for RandomForest hug the top-left corner (AUC = 1.0000). "
         "LogisticRegression achieves high AUCs as well (Weak: 0.9984, Medium: 0.9977, Strong: "
         "0.9995, Macro: 0.9985), with Medium lowest because a single hyperplane cannot isolate "
         "the middle length band.",
         5.45),
        ("04_feature_importance.png",
         "Figure 9.13: Feature Importance (RF OvR) and Standardized |Coefficients| (LR OvR)",
         "In RandomForest (OvR), length dominates mean importance (58.2%), followed by "
         "uppercase (23.6%), digit (8.4%), lowercase (7.9%), and special (1.8%). In "
         "LogisticRegression (OvR), length carries large |coefficients| for Weak vs Rest and "
         "Strong vs Rest, but collapses near zero for Medium vs Rest—mathematically confirming "
         "why a linear OvR model struggles with an interval class in the middle.",
         5.45),
        ("05_train_vs_val_log_loss.png",
         "Figure 9.14: Training vs Validation Log Loss Curves",
         "Train and validation log-loss curves track each other almost identically for both "
         "models, confirming absence of overfitting. RandomForest remains near zero throughout "
         "(final inner train = 0.00027, val = 0.00026; test = 0.00038), with a small scale-level "
         "bump around tree 20 well below 0.00035. LogisticRegression decreases smoothly as "
         "training size increases (converging around 0.0700 train / 0.0700 val).",
         5.45),
    ]
    for fname, cap, note, w in eval_items:
        _add_figure(doc, MODEL_DIR / fname, cap, width_in=w)
        _add_p(doc, note, size=12, space_after=5)

    _add_h2(doc, "9.4 Why Scores Are Near 100% / 100%")
    _add_p(doc, md["score_explanation"]["explanation"])
    _add_p(
        doc,
        "Diagnostic verification confirmed an exact 100.0000% agreement between strength labels "
        "and the deterministic rule (<= 7 → Weak, 8–13 → Medium, >= 14 → Strong). Meanwhile, "
        "special + digit + uppercase + lowercase equals length on 99.9988% of rows (the tiny "
        "0.0012% difference arises from uncased Unicode alphanumeric characters). Therefore, "
        "even without a complex neural network, tree-based splits recover the exact boundaries "
        "with zero errors, whereas LogisticRegression (OvR) encounters the classic linear "
        "inseparability of a middle interval (Medium vs Rest).",
    )

    _add_h2(doc, "9.5 Leakage & Error Audit Verification")
    _add_table(
        doc,
        ["Check", "Result", "Status"],
        [
            ("Python syntax compilation (all 9 modules in Source_Code/)", "0 syntax errors", "PASS"),
            ("Raw password column in feature_dataset_anonymized.csv", "False (dropped early)", "PASS"),
            ("Null values in anonymized feature dataset", "0 nulls", "PASS"),
            ("Target column inside CORE_FEATURES", "False", "PASS"),
            ("Train / test index overlap (stratified 80/20 split)", "0 overlapping indices", "PASS"),
            ("StandardScaler fitted inside Pipeline / CV fold", "Yes (no pre-split scaling)", "PASS"),
            ("Internal log-loss validation split uses only X_train", "Yes (X_test untouched)", "PASS"),
            ("README.md checked for personal name, ID, local user paths", "None found", "PASS"),
            ("Raw passwords printed/plotted/logged in outputs or web app", "None (verified by tests)", "PASS"),
            ("Label-generation proxy check (length thresholds)", "100.0000% rule match disclosed", "NOTED"),
        ],
        caption="Table 9.6: Leakage, Syntax, and Privacy Verification Checklist",
        col_widths=[3.45, 2.15, 0.9],
        alignments=["L", "L", "C"],
        font_pt=8.7,
    )

    _add_h2(doc, "9.6 Live Flask Web Application & Screenshots")
    _add_p(
        doc,
        "The Flask application runs on http://127.0.0.1:5085 with debug disabled and zero "
        "external CDN dependencies. Live browser verification confirmed instant Weak/Medium/"
        "Strong scoring, accurate class probabilities, specific character-deficit tips, a "
        "working single-icon show/hide SVG eye toggle, and masked batch CSV auditing of "
        "sample_batch.csv (15 synthetic passwords: 5 Weak, 5 Medium, 5 Strong).",
    )
    _add_figure(
        doc,
        SCREENSHOTS_DIR / "flask_ui_weak_and_batch_audit.png",
        "Figure 9.15: Flask Web UI — Weak Input Evaluation, Single Eye Icon & Masked Batch Audit",
        width_in=4.75,
    )
    _add_figure(
        doc,
        SCREENSHOTS_DIR / "flask_ui_medium_and_batch_audit.png",
        "Figure 9.16: Flask Web UI — Medium Input Evaluation, Full Probabilities & Downloadable Audit",
        width_in=4.75,
    )

    _add_h2(doc, "9.7 Automated Unit Test Results")
    _add_table(
        doc,
        ["Test Case (Source_Code/test_app.py)", "Outcome"],
        [
            ("test_index_and_privacy_headers (200 OK, no-store, nosniff)", "PASS"),
            ("test_health_endpoint (status ok, models loaded)", "PASS"),
            ("test_predict_weak_gives_specific_tip_and_no_echo (Add 3 more chars)", "PASS"),
            ("test_predict_medium_and_strong_both_models (RF & LR, no echo)", "PASS"),
            ("test_predict_empty_returns_400", "PASS"),
            ("test_masking_rules (short full mask, formula-prefix sanitized)", "PASS"),
            ("test_sample_csv_download (attachment verified)", "PASS"),
            ("test_batch_audit_masks_all_passwords_and_skips_bad_lines", "PASS"),
            ("test_batch_audit_with_sample_batch_csv_download (15 masked rows)", "PASS"),
        ],
        caption="Table 9.7: Automated Flask API and Privacy Test Suite Results (9/9 Passed)",
        col_widths=[5.4, 1.1],
        alignments=["L", "C"],
        font_pt=8.9,
    )

    _add_h2(doc, "9.8 Stated Limitations")
    _add_bullet(doc, "Deterministic Length Labels: ", "Because data.csv labels follow exact length thresholds (1–7, 8–13, 14–220), a 14-character repetitive string receives a Strong label from the trained classifier despite being trivially guessable in practice. Real-world tips partially mitigate this gap, but retraining on guessability-based labels is necessary for production security.")
    _add_bullet(doc, "No Dictionary or Breach Screening: ", "Neither the ML model nor the Flask app checks passwords against common dictionaries, personal names, keyboard walks, or k-anonymized breach corpora.")
    _add_bullet(doc, "Class Imbalance in Source Corpus: ", "Medium constitutes 74.19% of data.csv; while class_weight=\"balanced\" addresses weighting during training, real-world password distributions vary substantially across domains.")
    _add_bullet(doc, "Limited Special-Character Representation: ", "Only 18,747 of 669,639 clean records (2.80%) contain special characters, limiting empirical insight into symbol-heavy passphrases.")
    _add_bullet(doc, "Unicode Edge Cases: ", "344 rows contain non-ASCII characters and 29 rows contain control characters; uncased alphanumeric Unicode characters explain the 0.0012% gap where the 4 counts do not sum exactly to length.")
    _add_bullet(doc, "Local Development Server: ", "Werkzeug's built-in server bound to 127.0.0.1:5085 is intended for local testing and demonstration, not direct public Internet exposure.")

    # =========================================================================
    # CHAPTER 10: CONCLUSION
    # =========================================================================
    _add_chapter_heading(doc, "Chapter 10", "Conclusion")
    _add_p(
        doc,
        f"This project successfully designed, implemented, audited, and deployed "
        f"{PROJECT_TITLE} ({PROJECT_CODE}) from raw data.csv through an interactive, "
        f"privacy-safe Flask web application. Robust UTF-8 fallback loading parsed 669,640 "
        f"rows while skipping and counting 239 malformed lines; cleaning removed 1 null row "
        f"with 0 duplicates to yield 669,639 valid records. Dropping the raw password column "
        f"immediately after numeric feature extraction ensured zero credential leakage across "
        f"all 9 EDA charts, 5 evaluation charts, summary reports, and serialized artifacts.",
    )
    _add_p(
        doc,
        "Wrapped inside StandardScaler + OneVsRestClassifier pipelines with "
        "class_weight=\"balanced\", RandomForest (OvR) achieved 100.00% test accuracy, 1.0000 "
        "macro F1, and 1.0000 OvR ROC-AUC (3-fold CV macro F1: 100.00% ± 0.00%; test log loss: "
        "0.000383), while LogisticRegression (OvR) achieved 99.70% test accuracy, 0.9956 macro "
        "F1, and 0.9985 OvR ROC-AUC (3-fold CV macro F1: 99.48% ± 0.06%; test log loss: "
        "0.068445). Critically, thorough diagnostics uncovered and transparently disclosed that "
        "these near-100% scores arise from exact length-threshold labels in data.csv rather "
        "than true resistance against modern guessing attacks.",
    )
    _add_p(
        doc,
        "Finally, deploying both compressed pipelines (joblib compress=3) in a clean Flask "
        "application (http://127.0.0.1:5085) delivered instant feedback, show/hide password "
        "toggling, specific character-deficit tips, and masked in-memory batch CSV auditing—"
        "verified by 9/9 passing automated tests and live browser inspection.",
    )

    # =========================================================================
    # CHAPTER 11: FUTURE SCOPE
    # =========================================================================
    _add_chapter_heading(doc, "Chapter 11", "Future Scope", page_break=False)
    _add_bullet(doc, "Guessability-Based Ground Truth: ", "Relabel passwords using realistic guessing-attack simulators (e.g., zxcvbn log-guesses, PCFG, or neural guessability models) so classifiers learn semantic predictability rather than length cutoffs.")
    _add_bullet(doc, "k-Anonymity Breach Integration: ", "Optionally integrate SHA-1 prefix k-anonymity lookups against public breach corpora to flag compromised passwords without transmitting full hashes or plaintext.")
    _add_bullet(doc, "Character-Level Sequence Models: ", "Explore compact character-level CNNs, LSTMs, or quantized neural networks capable of capturing keyboard walks, repeated substrings, and l33t substitutions while respecting strict latency and privacy constraints.")
    _add_bullet(doc, "Client-Side Browser Inference: ", "Compile or export models to ONNX Runtime Web / WebAssembly so passwords never leave the user's browser device even over localhost.")
    _add_bullet(doc, "Production Hardening: ", "Containerize with Gunicorn/Waitress behind HTTPS, add strict Content-Security-Policy (CSP) headers, rate limiting, and audit-friendly compliance exports (PDF/JSON summary sheets).")
    _add_bullet(doc, "Multilingual Passphrase Support: ", "Extend tokenization and tip generators to handle Unicode scripts and multi-word passphrases gracefully.")

    # =========================================================================
    # REFERENCES (REAL VERIFIED REFERENCES ONLY)
    # =========================================================================
    _add_chapter_heading(doc, "", "References")
    refs = [
        "[1] Bonneau, J. (2012). The Science of Guessing: Analyzing an Anonymized Corpus of 70 Million Passwords. IEEE Symposium on Security and Privacy (S&P), 2012.",
        "[2] Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5–32.",
        "[3] Grassi, P. A., Fenton, J. L., Newton, E. M., Perlner, R. A., Regenscheid, A. R., Burr, W. E., Richer, J. P., Lefkovitz, N. B., Danker, J. M., Choong, Y.-Y., Greene, K. K., & Theofanos, M. F. (2017). NIST Special Publication 800-63B: Digital Identity Guidelines — Authentication and Lifecycle Management. National Institute of Standards and Technology.",
        "[4] Hitaj, B., Gasti, P., Ateniese, G., & Perez-Cruz, F. (2019). PassGAN: A Deep Learning Approach for Password Guessing. Applied Cryptography and Network Security (ACNS), 2019.",
        "[5] Kelley, P. G., Komanduri, S., Mazurek, M. L., Shay, R., Vidas, T., Bauer, L., Christin, N., Cranor, L. F., & López, J. (2012). Guess Again (and Again and Again): Measuring Password Strength by Simulating Password-Cracking Algorithms. IEEE Symposium on Security and Privacy (S&P), 2012.",
        "[6] Komanduri, S., Shay, R., Kelley, P. G., Mazurek, M. L., Bauer, L., Christin, N., Cranor, L. F., & Egelman, S. (2011). Of Passwords and People: Measuring the Effect of Password-Composition Policies. ACM Conference on Human Factors in Computing Systems (CHI), 2011.",
        "[7] Ma, J., Yang, W., Luo, M., & Li, N. (2014). A Study of Probabilistic Password Models. IEEE Symposium on Security and Privacy (S&P), 2014.",
        "[8] Mazurek, M. L., Komanduri, S., Vidas, T., Bauer, L., Christin, N., Cranor, L. F., Kelley, P. G., Shay, R., & Ur, B. (2013). Measuring Password Guessability for an Entire University. ACM Conference on Computer and Communications Security (CCS), 2013.",
        "[9] Melicher, W., Ur, B., Segreti, S. M., Komanduri, S., Bauer, L., Christin, N., & Cranor, L. F. (2016). Fast, Lean, and Accurate: Modeling Password Guessability Using Neural Networks. 25th USENIX Security Symposium, 2016.",
        "[10] Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research (JMLR), 12, 2825–2830.",
        "[11] Ur, B., Kelley, P. G., Komanduri, S., Lee, J., Maass, M., Mazurek, M. L., Passaro, T., Shay, R., Vidas, T., Bauer, L., Christin, N., & Cranor, L. F. (2012). How Does Your Password Measure Up? The Effect of Strength Meters on Password Creation. 21st USENIX Security Symposium, 2012.",
        "[12] Weir, M., Aggarwal, S., de Medeiros, B., & Glodek, B. (2009). Password Cracking Using Probabilistic Context-Free Grammars. IEEE Symposium on Security and Privacy (S&P), 2009.",
        "[13] Wheeler, D. L. (2016). zxcvbn: Low-Budget Password Strength Estimation. 25th USENIX Security Symposium, 2016.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.35)
        p.paragraph_format.space_after = Pt(5)
        r = p.add_run(ref)
        _set_run_font(r, size_pt=11.5)

    # =========================================================================
    # DATASET LINK (LAST SECTION AS REQUIRED)
    # =========================================================================
    _add_chapter_heading(doc, "", "Dataset Link", page_break=False)
    _add_p(
        doc,
        "The dataset analyzed in this project is publicly hosted on Kaggle under the title "
        "Password Strength Classifier Dataset (input filename: data.csv):",
    )
    p_url = doc.add_paragraph()
    p_url.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_url.paragraph_format.space_before = Pt(12)
    p_url.paragraph_format.space_after = Pt(16)
    ru = p_url.add_run(DATASET_URL)
    _set_run_font(ru, size_pt=12, bold=True, color=(37, 99, 235))

    _add_table(
        doc,
        ["Property", "Value"],
        [
            ("Dataset Title", "Password Strength Classifier Dataset (Kaggle)"),
            ("Local Input File", "data.csv (8,713,632 bytes)"),
            ("Columns", "password (string), strength (integer: 0=Weak, 1=Medium, 2=Strong)"),
            ("Total Physical Lines (incl. header)", f"{ds['total_file_lines_incl_header']:,}"),
            ("Clean Rows After Preprocessing", f"{ds['final_clean_rows']:,}"),
            ("Bad Lines Skipped", f"{ds['bad_lines_skipped']:,}"),
            ("Observed Label Rule", "100.0000% match with length 1–7 (0), 8–13 (1), 14–220 (2)"),
            ("Privacy Handling", "Raw strings discarded after feature extraction; never printed or plotted"),
            ("Pinned Dependencies File", "requirements.txt (" + ", ".join(pinned_reqs) + ")"),
        ],
        caption="Dataset Metadata Summary",
        col_widths=[2.45, 4.05],
        font_pt=9.2,
    )

    doc.save(OUTPUT_DOCX)
    return OUTPUT_DOCX


if __name__ == "__main__":
    out = build_report()
    print(f"Saved report -> {out} ({out.stat().st_size:,} bytes)")
