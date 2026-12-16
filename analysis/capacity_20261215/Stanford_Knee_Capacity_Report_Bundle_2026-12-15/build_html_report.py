"""Build only the revised self-contained HTML report; no PDFs or archives."""
from pathlib import Path
import base64
import html
import json
import xml.etree.ElementTree as ET

from report_content_revised import build_pages

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def build():
    summary = json.loads((OUT / "analysis_summary.json").read_text())
    pages = build_pages(summary, ROOT, OUT, 512)
    sections, links = [], []
    for index, page in enumerate(pages, 1):
        anchor = f"section-{index}"
        title = html.escape(page["title"])
        links.append(f'<a href="#{anchor}">{title}</a>')
        section = [f'<section id="{anchor}"><h1>{title}</h1>',
                   f'<p class="subtitle">{html.escape(page["subtitle"])}</p>']
        for block in page["blocks"]:
            kind = block[0]
            if kind in ("p", "h"):
                tag = "p" if kind == "p" else "h2"
                section.append(f"<{tag}>{block[1]}</{tag}>")
            elif kind == "equation":
                markup = (f'<math xmlns="http://www.w3.org/1998/Math/MathML" display="block" '
                          f'aria-label="{html.escape(block[2], quote=True)}">{block[1]}</math>')
                ET.fromstring(markup)
                section.append(f'<div class="equation">{markup}</div>')
            elif kind == "table":
                _, headers, rows, *_ = block
                section.append('<div class="tablewrap"><table><thead><tr>' + ''.join(
                    f'<th scope="col">{html.escape(str(v))}</th>' for v in headers) + '</tr></thead><tbody>')
                for row in rows:
                    section.append('<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in row) + '</tr>')
                section.append('</tbody></table></div>')
            elif kind == "image":
                _, path, caption, _ = block
                encoded = base64.b64encode(path.read_bytes()).decode("ascii")
                section.append(f'<figure><img src="data:image/png;base64,{encoded}" '
                               f'alt="{html.escape(caption, quote=True)}"/>'
                               f'<figcaption>{html.escape(caption)}</figcaption></figure>')
            else:
                raise ValueError(f"Unsupported report block: {kind}")
        section.append('</section>')
        sections.append('\n'.join(section))
    css = """
    *{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:#edf2f5;color:#263a46;font:16px/1.65 system-ui,sans-serif}
    main{max-width:1100px;margin:auto;padding:24px}nav{padding:16px 24px;background:#fff;border-radius:10px;margin:20px 0}
    nav strong{display:block;color:#16384b;margin-bottom:8px}nav a{display:block;color:#176b91;font-size:14px;padding:3px 0}
    section{background:#fff;margin:20px 0;padding:36px;border-radius:10px;scroll-margin-top:20px}
    h1{font-size:29px;line-height:1.25;color:#16384b;margin-top:0}h2{font-size:20px;line-height:1.35;color:#176b91;margin-top:30px}
    .subtitle,figcaption{color:#5e6e78;font-size:13px}.subtitle{margin-top:-6px;margin-bottom:24px}
    p{margin:14px 0}figure{margin:24px 0}img{display:block;max-width:100%;height:auto;margin:auto}
    figcaption{margin-top:10px}table{width:100%;border-collapse:collapse;font-size:13px}
    th{background:#16384b;color:white;text-align:left}td,th{padding:10px;vertical-align:top;border-bottom:1px solid #cdd9df}
    tbody tr:nth-child(odd){background:#edf4f7}.tablewrap,.equation{overflow-x:auto}
    .equation{padding:18px 20px;margin:20px 0;background:#f4f8fa;border-left:3px solid #176b91;border-radius:3px}
    math{font-size:1.1em}sub,sup{line-height:0}
    @media(max-width:640px){main{padding:10px}section{padding:22px 16px}h1{font-size:24px}.equation{padding:14px 10px}math{font-size:1em}}
    @media print{body{background:white}main{padding:0}nav{display:none}section{margin:0;padding:0;border-radius:0;break-before:page}
    section:first-of-type{break-before:auto}table,figure,.equation{break-inside:avoid}}
    """
    document = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                '<title>Stanford knee capacity findings</title><style>' + css + '</style></head><body><main>'
                '<nav aria-label="Report contents"><strong>Contents</strong>' + ''.join(links) + '</nav>'
                + '\n'.join(sections) + '</main></body></html>')
    target = OUT / "Stanford_Knee_Capacity_Findings_2026-12-15.html"
    target.write_text(document)
    print(json.dumps({"html": str(target), "sections": len(pages), "bytes": target.stat().st_size}))


if __name__ == "__main__":
    build()
