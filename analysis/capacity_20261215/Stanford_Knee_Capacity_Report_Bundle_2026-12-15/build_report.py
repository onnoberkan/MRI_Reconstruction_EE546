"""Build a PDF and self-contained HTML report from audited analysis outputs.

Run analyze_capacity.py first. Dependencies here: reportlab and Pillow.
No archived experiment code is executed.
"""
from pathlib import Path
import base64
import csv
import html
import json
import zipfile

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                               Image, PageBreak, KeepTogether)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
PDFDIR = ROOT / "output/pdf"
PDFDIR.mkdir(parents=True, exist_ok=True)
S = json.loads((OUT / "analysis_summary.json").read_text())
W = 512
NAVY = colors.HexColor("#16384B")
TEAL = colors.HexColor("#176B91")
INK = colors.HexColor("#263A46")
GRAY = colors.HexColor("#5E6E78")
LIGHT = colors.HexColor("#EDF4F7")
from report_content import build_pages
pages = build_pages(S, ROOT, OUT, W)

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="ReportTitle", fontName="Helvetica-Bold", fontSize=22, leading=25,
                          textColor=NAVY, spaceAfter=7))
styles.add(ParagraphStyle(name="Subtitle", fontName="Helvetica", fontSize=9, leading=12,
                          textColor=GRAY, spaceAfter=14))
styles.add(ParagraphStyle(name="Body", fontName="Helvetica", fontSize=9.5, leading=13.1,
                          textColor=INK, spaceAfter=8))
styles.add(ParagraphStyle(name="ReportHeading", fontName="Helvetica-Bold", fontSize=11.2, leading=14,
                          textColor=TEAL, spaceBefore=7, spaceAfter=5))
styles.add(ParagraphStyle(name="Caption", fontName="Helvetica", fontSize=7.5, leading=10,
                          textColor=GRAY, spaceBefore=4, spaceAfter=10))


def make_table(headers, rows, widths, size):
    cell = ParagraphStyle("Cell", parent=styles["Body"], fontSize=size, leading=size+2.5, spaceAfter=0)
    head = ParagraphStyle("CellHead", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
    data = [[Paragraph(html.escape(str(x)), head) for x in headers]]
    data.extend([[Paragraph(html.escape(str(x)), cell) for x in row] for row in rows])
    table = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT, colors.white]),
        ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, -1), (-1, -1), .5, colors.HexColor("#CDD9DF")),
    ]))
    return table


story = []
html_sections = []
for index, page in enumerate(pages):
    if index:
        story.append(PageBreak())
    story.extend([Paragraph(page["title"], styles["ReportTitle"]), Paragraph(page["subtitle"], styles["Subtitle"])])
    section = [f"<section><h1>{html.escape(page['title'])}</h1><p class='subtitle'>{html.escape(page['subtitle'])}</p>"]
    for block in page["blocks"]:
        if block[0] in ("p", "h"):
            style = styles["Body"] if block[0] == "p" else styles["ReportHeading"]
            story.append(Paragraph(block[1], style))
            tag = "p" if block[0] == "p" else "h2"
            section.append(f"<{tag}>{block[1]}</{tag}>")
        elif block[0] == "table":
            _, headers, rows, widths, size = block
            story.extend([make_table(headers, rows, widths, size), Spacer(1, 8)])
            section.append("<div class='tablewrap'><table><thead><tr>" + "".join(f"<th>{html.escape(str(x))}</th>" for x in headers) + "</tr></thead><tbody>")
            section.extend("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in row) + "</tr>" for row in rows)
            section.append("</tbody></table></div>")
        elif block[0] == "image":
            _, path, caption, width = block
            with PILImage.open(path) as im:
                height = width * im.height / im.width
            story.append(KeepTogether([Image(str(path), width=width, height=height), Paragraph(caption, styles["Caption"])]))
            encoded = base64.b64encode(path.read_bytes()).decode()
            section.append(f"<figure><img src='data:image/png;base64,{encoded}' alt='{html.escape(caption, quote=True)}'/><figcaption>{html.escape(caption)}</figcaption></figure>")
    section.append("</section>")
    html_sections.append("\n".join(section))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#CDD9DF"))
    canvas.line(50, 31, 562, 31)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(GRAY)
    canvas.drawString(50, 20, "Stanford knee capacity study | December 15, 2026 | Exploratory, seed 0")
    canvas.drawRightString(562, 20, str(doc.page))
    canvas.restoreState()


pdf_path = PDFDIR / "Stanford_Knee_Capacity_Findings_2026-12-15.pdf"
doc = SimpleDocTemplate(str(pdf_path), pagesize=letter, rightMargin=50, leftMargin=50,
                        topMargin=38, bottomMargin=42, title="E2E-VarNet-style U-Net capacity experiments: findings",
                        author="EE 546 experiment analysis")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
css = """body{margin:0;background:#edf2f5;color:#263a46;font:16px/1.6 system-ui,sans-serif}main{max-width:1020px;margin:auto;padding:24px}section{background:white;margin:20px 0;padding:36px;border-radius:10px}h1{font-size:29px;line-height:1.2;color:#16384b}h2{font-size:20px;color:#176b91}.subtitle,figcaption{color:#5e6e78;font-size:13px}figure{margin:24px 0}img{max-width:100%;height:auto}table{width:100%;border-collapse:collapse;font-size:13px}th{background:#16384b;color:white;text-align:left}td,th{padding:9px;vertical-align:top;border-bottom:1px solid #cdd9df}tbody tr:nth-child(odd){background:#edf4f7}.tablewrap{overflow:auto}@media print{body{background:white}main{padding:0}section{break-before:page;margin:0;padding:0;border-radius:0}section:first-child{break-before:auto}table,figure{break-inside:avoid}}"""
html_path = OUT / "Stanford_Knee_Capacity_Findings_2026-12-15.html"
html_path.write_text("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>Stanford knee capacity findings</title><style>"+css+"</style></head><body><main>"+"\n".join(html_sections)+"</main></body></html>")
readme = ROOT / "REPRODUCE.txt"
readme.write_text("Stanford knee capacity findings - December 15, 2026\n\n"
                  "Evidence: the user-supplied capacity_report_20261215.tar.gz.\n"
                  "Extract it into inputs/ beside these scripts.\n"
                  "1. python analyze_capacity.py --archive /path/to/capacity_report_20261215.tar.gz\n"
                  "   Dependencies: numpy, pandas, matplotlib.\n"
                  "2. python build_report.py (reportlab, Pillow).\n"
                  "No archived experiment code is executed; no training or inference is run.\n"
                  "The report compares only four E2E-VarNet-style U-Net sizes: ~1M/5M/10M/20M.\n"
                  "See outputs/analysis_summary.json for source hashes and the audit.\n"
                  "The HTML file is self-contained and can be opened offline.\n")
bundle = ROOT / "Stanford_Knee_Capacity_Report_Bundle_2026-12-15.zip"
with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED) as z:
    for path in [ROOT / "analyze_capacity.py", ROOT / "plot_capacity.py", ROOT / "report_content.py", ROOT / "build_report.py", readme, pdf_path]:
        z.write(path, path.relative_to(ROOT))
    for path in OUT.rglob("*"):
        if path.is_file():
            z.write(path, path.relative_to(ROOT))
print(json.dumps(dict(pdf=str(pdf_path), html=str(html_path), bundle=str(bundle), intended_pages=len(pages)), indent=2))
