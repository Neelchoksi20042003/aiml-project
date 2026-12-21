from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable
)
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "final_report.md"
OUTPUT = ROOT / "reports" / "final_report.pdf"

# Prefer Arial on Windows; fall back to DejaVu Sans on Linux/macOS.
windows_fonts = Path("C:/Windows/Fonts")
if (windows_fonts / "arial.ttf").exists():
    regular = windows_fonts / "arial.ttf"
    bold = windows_fonts / "arialbd.ttf"
    italic = windows_fonts / "ariali.ttf"
else:
    regular = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    bold = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
    italic = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf")
    if not regular.exists():
        raise FileNotFoundError("Install Arial (Windows) or DejaVu Sans fonts to build the PDF.")
pdfmetrics.registerFont(TTFont("Arial", str(regular)))
pdfmetrics.registerFont(TTFont("Arial-Bold", str(bold)))
pdfmetrics.registerFont(TTFont("Arial-Italic", str(italic)))

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="ReportTitle", fontName="Arial-Bold", fontSize=20,
    leading=25, spaceAfter=12, textColor=colors.HexColor("#17365D")
))
styles.add(ParagraphStyle(
    name="HeadingOneCustom", fontName="Arial-Bold", fontSize=14,
    leading=17, spaceBefore=10, spaceAfter=5,
    textColor=colors.HexColor("#17365D")
))
styles.add(ParagraphStyle(
    name="HeadingTwoCustom", fontName="Arial-Bold", fontSize=11,
    leading=13, spaceBefore=8, spaceAfter=4,
    textColor=colors.HexColor("#24476B")
))
styles.add(ParagraphStyle(
    name="BodyCustom", fontName="Arial", fontSize=9,
    leading=12, spaceAfter=4, alignment=TA_LEFT
))
styles.add(ParagraphStyle(
    name="BulletCustom", fontName="Arial", fontSize=9,
    leading=11.5, leftIndent=14, firstLineIndent=-8, spaceAfter=3
))
styles.add(ParagraphStyle(
    name="TableCustom", fontName="Arial", fontSize=8,
    leading=10, spaceAfter=0
))
styles.add(ParagraphStyle(
    name="TableHeaderCustom", fontName="Arial-Bold", fontSize=8,
    leading=10, textColor=colors.white
))

def inline_markup(value):
    value = escape(value)
    value = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", value)
    value = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", value)
    value = re.sub(r"`([^`]+)`", r"<font name='Courier'>\1</font>", value)
    return value

def is_table_separator(line):
    return bool(re.match(r"^\s*\|?[\s:|-]+\|?\s*$", line)) and "-" in line

def cells(line):
    return [part.strip() for part in line.strip().strip("|").split("|")]

def build():
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)

    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    story = []
    i = 0

    while i < len(lines):
        line = lines[i].strip()

        if not line:
            i += 1
            continue

        if line.startswith("|") and i + 1 < len(lines) and is_table_separator(lines[i + 1]):
            headers = cells(line)
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(cells(lines[i]))
                i += 1

            data = [[Paragraph(inline_markup(c), styles["TableHeaderCustom"])
                     for c in headers]]
            for row in rows:
                data.append([
                    Paragraph(inline_markup(c), styles["TableCustom"])
                    for c in row
                ])

            table = Table(data, repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#24476B")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B7C9D6")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1),
                 [colors.white, colors.HexColor("#F2F5F8")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]))
            story.extend([table, Spacer(1, 8)])
            continue

        if line == "---":
            story.extend([Spacer(1, 4), HRFlowable(
                width="100%", color=colors.HexColor("#B7C9D6")
            ), Spacer(1, 8)])
            i += 1
            continue

        if line.startswith("# "):
            story.append(Paragraph(inline_markup(line[2:]), styles["ReportTitle"]))
        elif line.startswith("## "):
            story.append(Paragraph(inline_markup(line[3:]), styles["HeadingOneCustom"]))
        elif line.startswith("### "):
            story.append(Paragraph(inline_markup(line[4:]), styles["HeadingTwoCustom"]))
        elif re.match(r"^[-*]\s+", line):
            content = re.sub(r"^[-*]\s+", "", line)
            story.append(Paragraph("• " + inline_markup(content), styles["BulletCustom"]))
        elif re.match(r"^\d+\.\s+", line):
            content = re.sub(r"^\d+\.\s+", "", line)
            story.append(Paragraph(inline_markup(content), styles["BulletCustom"]))
        else:
            story.append(Paragraph(inline_markup(line), styles["BodyCustom"]))

        i += 1

    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4,
        rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=15 * mm, bottomMargin=15 * mm,
        title="Credit Card Default Risk Prediction",
        author="Credit Card Default Prediction Capstone"
    )
    doc.build(story)
    print(f"PDF created: {OUTPUT}")
    print(f"Source Markdown: {SOURCE}")
    print(f"PDF size: {OUTPUT.stat().st_size:,} bytes")

if __name__ == "__main__":
    build()
