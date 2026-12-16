"""Build a focused, self-contained HTML report from the two archived sweeps."""
from pathlib import Path
import base64
import csv
import html

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"


def build():
    with (OUT / "tables/all_models.csv").open() as stream:
        models = list(csv.DictReader(stream))
    lookup = {(r["family"], int(float(r["budget_m"]))): r for r in models}

    def value(family, size, metric):
        return float(lookup[family, size][f"test_{metric}"])

    def reduction(family, size):
        return 100 * (1 - value(family, size, "nmse") / value(family, 1, "nmse"))

    def figure(name, caption):
        image = base64.b64encode((OUT / "figures" / f"{name}.png").read_bytes()).decode("ascii")
        return (f'<figure><img src="data:image/png;base64,{image}" '
                f'alt="{html.escape(caption, quote=True)}"><figcaption>{html.escape(caption)}</figcaption></figure>')

    def table(headers, rows):
        content = '<div class="tablewrap"><table><thead><tr>'
        content += ''.join(f'<th scope="col">{html.escape(str(x))}</th>' for x in headers)
        content += '</tr></thead><tbody>'
        for row in rows:
            content += '<tr>' + ''.join(f'<td>{html.escape(str(x))}</td>' for x in row) + '</tr>'
        return content + '</tbody></table></div>'

    sections = []

    def section(anchor, title, subtitle, content):
        sections.append((anchor, title, f'<section id="{anchor}"><h1>{html.escape(title)}</h1>'
                         f'<p class="subtitle">{html.escape(subtitle)}</p>{content}</section>'))

    u10, c10 = reduction("unet", 10), reduction("cnn", 10)
    section("combined-results", "Local CNN and U-Net: combined capacity results",
            "Stanford knee pilot | Two archived 20,000-update sweeps | December 15, 2026",
        '<p class="lead"><b>The local CNN performs better at each available matched nominal size; '
        'the U-Net benefits more from increasing width.</b> These two findings distinguish '
        'the effect of model size within an architecture from the effect of choosing an architecture.</p>'
        + figure("comparison_capacity_curves",
            "Figure 1. Both experiments on the same axes. Blue circles: E2E-VarNet-style U-Net; orange squares: "
            "ten-layer local CNN. Points are arithmetic means over the same four test volumes, using "
            "validation-selected checkpoints from completed 20,000-update runs. Horizontal axes use actual "
            "parameter counts on a logarithmic scale. The ~20M CNN has no final evaluation in the supplied "
            "export, so its test point is unavailable and is not estimated.")
        + '<p>At the ~1M, ~5M and ~10M budgets, CNN test NMSE is lower than U-Net test NMSE by '
        + ', '.join(f'<b>{100*(1-value("cnn", size, "nmse")/value("unet", size, "nmse")):.2f}%</b>'
                    for size in [1, 5, 10])
        + ', respectively. The CNN also has higher mean SSIM at all three matched sizes. '
        'The numerical results and actual parameter counts appear in Appendix A.</p>'
        '<p><b>Missing comparison:</b> the ~20M CNN export contains history through update 11,550, '
        'but no final training summary or train/validation/test evaluation. Its absence does not establish '
        'training failure or predict its eventual quality.</p>'
        '<p>Both sweeps share the 11/4/4-volume split, 24 sections per volume, fixed 4× masks, '
        'ACS-derived sensitivity maps, two reconstruction cascades, RSS MSE objective and recorded training '
        'settings. There is one initialization seed. Nominally matched parameter counts differ by at most '
        '3.06%; matched update budgets do not imply matched compute or equally optimized recipes.</p>')

    section("width-gains", "How much does increasing width help?",
            "Relative gains separate scaling within a family from absolute performance",
        figure("comparison_width_gains",
            "Figure 2. Gains relative to each family's own ~1M model. Left: percentage reduction in mean "
            "test NMSE. Right: absolute increase in mean test SSIM multiplied by 1,000. Each curve has its "
            "own baseline; these curves measure scaling gains rather than absolute quality. No ~20M CNN "
            "gain can be calculated without its test evaluation.")
        + f'<p>Over the common ~1M-to-~10M range, U-Net test NMSE decreases by <b>{u10:.2f}%</b>, '
        f'whereas CNN test NMSE decreases by <b>{c10:.2f}%</b>. The CNN reaches its best recorded '
        f'mean test NMSE at ~5M, a <b>{reduction("cnn", 5):.2f}%</b> reduction from its ~1M result; '
        'NMSE increases slightly at ~10M. CNN SSIM continues to improve through ~10M. Thus, its '
        'two metrics do not show the same response to width.</p>'
        f'<p>The U-Net improves in both metrics at every tested size through ~20M, where its NMSE '
        f'reduction from ~1M is <b>{reduction("unet", 20):.2f}%</b>. Its steeper scaling curve starts '
        'from a weaker ~1M baseline; a larger relative gain does not imply better absolute reconstruction '
        'at a matched parameter budget.</p>')

    section("interpretation", "Interpretation and next steps",
            "Capacity helps when the added features are useful; architecture influences that usefulness",
        '<h2>What the two experiments establish together</h2>'
        '<p>The U-Net sweep supports the class observation that larger networks can model more complex '
        'relationships and perform better when additional capacity is useful. The CNN sweep qualifies '
        'that explanation: increasing parameter count does not produce the same gain in every family. '
        'A ~1M CNN already performs better than the ~1M, ~5M and ~10M U-Nets in both test metrics. '
        'Within this pilot, the local CNN therefore achieves better reconstruction with fewer parameters '
        'than several tested U-Net configurations.</p>'
        '<p>A direct explanation consistent with these results is that the CNN’s features and training '
        'behavior are better suited to this small-data recipe at lower budgets, while the narrower U-Nets '
        'leave more useful reconstruction relationships uncaptured. Additional width helps the U-Net '
        'close much of the gap. This is a hypothesis about representation, optimization and generalization '
        'together; the measurements do not isolate which mechanism dominates.</p>'
        '<h2>A compact mathematical explanation</h2>'
        '<p>Let <i>e</i> be the remaining prediction error over a fixed set of training outputs. In a '
        'simplified feature model, retain the old prediction and add a nonzero feature direction '
        '<i>h</i> with coefficient <i>a</i>. The loss becomes '
        '<i>L</i>(<i>a</i>) = ½‖<i>e</i> − <i>a h</i>‖². Optimizing that coefficient gives:</p>'
        '<div class="equation"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block" '
        'aria-label="L(0) minus the minimum over a of L(a) equals the squared inner product of e and h '
        'divided by twice the squared norm of h, and is nonnegative.">'
        '<mrow><mi>L</mi><mo>(</mo><mn>0</mn><mo>)</mo><mo>−</mo>'
        '<munder><mo>min</mo><mi>a</mi></munder><mi>L</mi><mo>(</mo><mi>a</mi><mo>)</mo><mo>=</mo>'
        '<mfrac><msup><mrow><mo>⟨</mo><mi>e</mi><mo>,</mo><mi>h</mi><mo>⟩</mo></mrow><mn>2</mn></msup>'
        '<mrow><mn>2</mn><msup><mrow><mo>‖</mo><mi>h</mi><mo>‖</mo></mrow><mn>2</mn></msup></mrow></mfrac>'
        '<mo>≥</mo><mn>0</mn></mrow></math></div>'
        '<p>The gain depends on <b>alignment with the error</b>. An extra feature aligned with an '
        'uncorrected pattern lowers the attainable loss and supplies a gradient direction, since '
        '<i>L</i>′(0) = −⟨<i>e</i>,<i>h</i>⟩. An orthogonal feature adds no improvement in this calculation. '
        'This explains why more useful feature directions can help, while extra parameters alone need '
        'not produce a large gain. It is compatible with the substantial U-Net improvement and much '
        'smaller CNN improvement. The actual U-Nets and CNNs learn features jointly; the equation does '
        'not identify the features learned in these runs or guarantee test NMSE or SSIM improvement.</p>'
        '<h2>Connection to E2E-VarNet</h2>'
        '<p>Sriram et al. attribute the original VN-to-VNU improvement to greater capacity together '
        'with U-Net multiscale modeling. Their comparison increases parameters from roughly 150K to '
        '29.5M while also changing the refiner. Our within-family U-Net sweep supports a capacity '
        'contribution, while the combined experiment shows that a U-Net advantage does not follow '
        'from matching parameter count in this pilot. The local CNN here is a ten-layer convolutional '
        'refiner, not the original VN’s filter/RBF regularizer, so this does not contradict or '
        'reproduce the original paper’s ablation. '
        '<a href="https://arxiv.org/html/2004.06688v2#S4.SS1">E2E-VarNet, Sections 4.1–4.2</a>.</p>'
        '<h2>What remains to be tested</h2>'
        '<p>Repeat both families across seeds, additional volumes and comparably tuned optimization. '
        'Obtain the completed ~20M CNN evaluation before interpreting that size. A focused frozen-feature '
        'experiment can test whether added channels provide directions aligned with the smaller model’s '
        'remaining error. A follow-up that controls normalization and other refiner components would '
        'help distinguish the architectural causes of the CNN’s advantage.</p>'
        '<p class="note">These are exploratory results from four previously inspected test volumes. '
        'Their 96 sections are correlated. The comparison does not establish population significance, '
        'a general architecture ranking, or a fundamental error floor. The local refiner’s 21×21 '
        'receptive field describes its convolutional path; the full unrolled reconstruction also '
        'contains Fourier and data-consistency operations.</p>')

    numeric_rows = []
    for family in ["cnn", "unet"]:
        for size in [1, 5, 10, 20]:
            row = lookup[family, size]
            complete = row["completed_budget"] == "True"
            numeric_rows.append([
                "Local CNN" if family == "cnn" else "U-Net", f"~{size}M", f"{int(row['parameters']):,}",
                f"{float(row['val_nmse']):.6f}" if complete else "Unavailable",
                f"{float(row['test_nmse']):.6f}" if complete else "Unavailable",
                f"{float(row['test_ssim']):.6f}" if complete else "Unavailable",
                "Complete" if complete else "Partial export; history through 11,550",
            ])
    matches = []
    for size in [1, 5, 10]:
        matches.append([f"~{size}M", f"{100*(1-value('cnn',size,'nmse')/value('unet',size,'nmse')):.2f}%",
                        f"{value('cnn',size,'ssim')-value('unet',size,'ssim'):+.6f}"])
    section("appendix-a", "Appendix A. Numerical results", "Values supporting the combined figures",
        table(["Family", "Size", "Parameters", "Val NMSE", "Test NMSE", "Test SSIM", "Status"], numeric_rows)
        + '<h2>Architecture differences at matched nominal sizes</h2>'
        + table(["Size", "CNN NMSE reduction vs U-Net", "CNN SSIM increase vs U-Net"], matches)
        + '<p>Reported NMSE is the arithmetic mean of volume NMSEs, each computed from summed squared '
        'error divided by summed reference energy across 24 sections. SSIM averages section scores '
        'using the reference-volume maximum as the data range, then averages equally over volumes. '
        'Relative changes compare aggregate means.</p>')

    section("appendix-b", "Appendix B. Combined previews: V1 and V2",
            "Matched nominal ~1M and ~10M reconstructions from both experiments",
        '<p>Each panel compares U-Net ~1M, CNN ~1M, U-Net ~10M and CNN ~10M, in that order. '
        'Rows contain reference RSS, zero-filled RSS, prediction and absolute error for source section '
        '130. Row metrics summarize all 24 selected sections of the volume.</p>'
        + ''.join(figure(f"comparison_previews_V{i}",
            f"V{i}. Both families at matched nominal sizes. Original evaluator image rows retain their "
            "display scaling: grayscale capped at the reference section’s 99.5th percentile; error "
            "display capped at 20% of that value. Preview pixels do not provide new quantitative metrics.")
            for i in [1, 2]))

    css = """
    *{box-sizing:border-box}body{margin:0;background:#edf2f5;color:#263a46;font:16px/1.65 system-ui,sans-serif}
    main{max-width:1120px;margin:auto;padding:24px}section,nav{background:white;margin:20px 0;padding:36px;border-radius:10px}
    nav{padding:18px 28px}nav strong{color:#16384b}nav a{display:block;padding:3px 0;font-size:14px}a{color:#176b91}
    h1{font-size:29px;line-height:1.25;color:#16384b;margin-top:0}h2{font-size:20px;line-height:1.35;color:#176b91;margin-top:28px}
    .subtitle,figcaption{color:#5e6e78;font-size:13px}.subtitle{margin-bottom:24px}.lead{font-size:18px}
    figure{margin:24px 0}img{display:block;max-width:100%;height:auto;margin:auto}figcaption{margin-top:10px}
    .tablewrap,.equation{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:13px}
    th{background:#16384b;color:white;text-align:left}td,th{padding:10px;border-bottom:1px solid #cdd9df;vertical-align:top}
    tbody tr:nth-child(odd){background:#edf4f7}.equation,.note{background:#f4f8fa;border-left:3px solid #176b91;padding:18px 22px}
    math{font-size:1.2em}@media(max-width:640px){main{padding:10px}section{padding:22px 16px}h1{font-size:24px}}
    @media print{body{background:white}main{padding:0}nav{display:none}section{break-before:page;padding:0;margin:0}
    section:first-of-type{break-before:auto}figure,table,.equation{break-inside:avoid}}
    """
    nav = '<nav aria-label="Report contents"><strong>Contents</strong>' + ''.join(
        f'<a href="#{anchor}">{html.escape(title)}</a>' for anchor, title, _ in sections) + '</nav>'
    document = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                '<title>Stanford knee: combined CNN and U-Net report</title><style>' + css + '</style></head>'
                '<body><main>' + nav + ''.join(content for _, _, content in sections) + '</main></body></html>')
    target = OUT / "Stanford_Local_CNN_vs_UNet_Combined_Report_2026-12-15.html"
    target.write_text(document)
    print(target)


if __name__ == "__main__":
    build()
