"""Revised HTML narrative; archived numerical analysis and figures stay intact."""
from report_content import build_pages as original_pages


def build_pages(summary, root, out, width):
    input_root = root if (root / "inputs").is_dir() else root.parent
    original = original_pages(summary, input_root, out, width)
    overview = original[0]
    result_table = next(block for block in overview["blocks"] if block[0] == "table")
    overview["blocks"] = [block for block in overview["blocks"] if block is not result_table]
    overview["blocks"].append(("p", "The numerical table accompanying Figure 1 appears in Appendix A."))
    # Retain the original two-cascade/fixed-map qualification after dropping the protocol section.
    overview["blocks"].append(("p", "These pilot models use two cascades, fixed sensitivity maps and RSS MSE supervision. "
                               "They do not reproduce the complete published E2E-VarNet training setup."))

    def p(text):
        return ("p", text)

    def h(text):
        return ("h", text)

    def eq(markup, text):
        return ("equation", markup, text)

    interpretation = dict(title="Interpretation and next steps",
        subtitle="The observed gains support greater feature capacity within the same multiscale refiner family",
        blocks=[
        h("What Figure 1 shows"),
        p("Increasing model size from approximately 1M to 5M, 10M and 20M parameters improves validation "
          "and test performance at every tested size. Mean test NMSE falls from 0.016946 to 0.014253 "
          "(a 15.89% reduction), while mean test SSIM rises from 0.900269 to 0.910009. "
          "The most direct interpretation is that the smaller refiners have insufficient capacity to capture "
          "some of the relationships useful for this reconstruction task, and that additional width helps "
          "the models represent and learn those relationships. The improvement from ~10M to ~20M shows that "
          "the tested range has not reached a performance plateau."),
        h("Connection to class and the E2E-VarNet paper"),
        p("This follows the pattern seen in many examples in class: larger networks can model more complex "
          "relationships and achieve better performance when the extra capacity is useful and successfully "
          "trained. Here, that complexity lies in the mapping from an incomplete, aliased reconstruction "
          "to image corrections that depend on anatomical structure and acquisition artifacts."),
        p('Sriram et al. report approximately 150K parameters for the original VN baseline, approximately '
          '29.5M for the U-Net variants, and 30M for E2E-VarNet including sensitivity estimation. In their '
          'results discussion, they attribute the large VN-to-VNU improvement to greater capacity together '
          'with the multiscale modeling ability of U-Nets. '
          '<a href="https://arxiv.org/html/2004.06688v2#S4.SS1">E2E-VarNet, Sections 4.1–4.2</a>.'),
        p("Our sweep examines the capacity explanation more directly within a single refiner family: "
          "width increases while the four-level multiscale hierarchy stays fixed. Its results support "
          "the view that additional capacity can improve reconstruction even after a multiscale U-Net "
          "has already been adopted. They do not quantify how much of the original paper's VN-to-VNU "
          "gain came from parameter count, since that comparison also changed architecture and training."),
        h("Width gives the model more features to combine"),
        p("Increasing U-Net width adds feature channels at each spatial scale. These features can describe "
          "different edges, textures and aliasing patterns. The spatial hierarchy is unchanged: the proposed "
          "benefit is a richer set of corrections within the same nominal receptive field."),
        p("A simple feature model explains two possible benefits with the same calculation. Stack the target "
          "training outputs into a vector b and the current predictions into a vector f. The remaining error is "
          "e = b − f. Suppose the wider model retains f and can add one nonzero output feature h with an adjustable "
          "coefficient a, giving the prediction f + ah. Hold f and h fixed while adjusting a. "
          "All vectors use the same output coordinates and scaling."),
        h("1. A useful extra feature can represent a missing correction"),
        p("The squared-error loss after adding the feature is a quadratic in just one number, a:"),
        eq('<mrow><mi>L</mi><mo>(</mo><mi>a</mi><mo>)</mo><mo>=</mo><mfrac><mn>1</mn><mn>2</mn></mfrac>'
           '<msup><mrow><mo>‖</mo><mi>e</mi><mo>−</mo><mi>a</mi><mi>h</mi><mo>‖</mo></mrow><mn>2</mn></msup>'
           '<mo>=</mo><mi>L</mi><mo>(</mo><mn>0</mn><mo>)</mo><mo>−</mo><mi>a</mi><mo>⟨</mo><mi>e</mi><mo>,</mo><mi>h</mi><mo>⟩</mo>'
           '<mo>+</mo><mfrac><msup><mi>a</mi><mn>2</mn></msup><mn>2</mn></mfrac>'
           '<msup><mrow><mo>‖</mo><mi>h</mi><mo>‖</mo></mrow><mn>2</mn></msup></mrow>',
           'L(a) = ½‖e − ah‖² = L(0) − a⟨e,h⟩ + ½a²‖h‖².'),
        p("Here ⟨e,h⟩ = e<sup>⊤</sup>h measures alignment with the remaining error, and ‖h‖² = h<sup>⊤</sup>h. "
          "Setting the derivative to zero gives the best coefficient and its exact reduction in loss:"),
        eq('<mrow><msup><mi>a</mi><mo>*</mo></msup><mo>=</mo>'
           '<mfrac><mrow><mo>⟨</mo><mi>e</mi><mo>,</mo><mi>h</mi><mo>⟩</mo></mrow>'
           '<msup><mrow><mo>‖</mo><mi>h</mi><mo>‖</mo></mrow><mn>2</mn></msup></mfrac>'
           '<mo>,</mo><mspace width="1em"/><mi>L</mi><mo>(</mo><mn>0</mn><mo>)</mo><mo>−</mo><mi>L</mi><mo>(</mo><msup><mi>a</mi><mo>*</mo></msup><mo>)</mo><mo>=</mo>'
           '<mfrac><msup><mrow><mo>⟨</mo><mi>e</mi><mo>,</mo><mi>h</mi><mo>⟩</mo></mrow><mn>2</mn></msup>'
           '<mrow><mn>2</mn><msup><mrow><mo>‖</mo><mi>h</mi><mo>‖</mo></mrow><mn>2</mn></msup></mrow></mfrac><mo>≥</mo><mn>0</mn></mrow>',
           'a* = ⟨e,h⟩/‖h‖², L(0) − L(a*) = ⟨e,h⟩²/(2‖h‖²) ≥ 0.'),
        p("The model can always choose a = 0, so keeping the old features and adding a new one cannot worsen "
          "the best attainable fit in this model. It strictly improves that fit when h has nonzero alignment "
          "with the error. More channels can therefore supply corrections that a smaller feature set misses; "
          "the benefit depends on useful features, not parameter count alone."),
        h("2. The same feature provides a direction that gradient descent can use"),
        p("At a = 0, before the extra feature contributes anything, the loss slope is:"),
        eq('<mrow><msup><mi>L</mi><mo>′</mo></msup><mo>(</mo><mn>0</mn><mo>)</mo><mo>=</mo><mo>−</mo>'
           '<mo>⟨</mo><mi>e</mi><mo>,</mo><mi>h</mi><mo>⟩</mo></mrow>',
           "L′(0) = −⟨e,h⟩."),
        p("If h aligns with the error, this derivative is nonzero: a sufficiently small gradient-descent step "
          "reduces the loss. Existing coefficients can already have nearly zero gradients because their "
          "features do not align with the remaining error, while a new feature still supplies a useful direction. "
          "This is a concrete way extra features can make further progress possible. It does not imply "
          "that every wider network trains faster."),
        h("A two-coordinate example"),
        p("Suppose the remaining error is e = (0, 1). An existing feature h₁ = (1, 0) cannot correct it: "
          "their inner product is zero, so changing its coefficient gives no first-order improvement. "
          "An added feature h₂ = (0, 1) has inner product one with the error. Its initial loss slope is −1, "
          "and choosing a = 1 removes the error completely. The loss falls from ½ to 0. "
          "The same new direction improves both what can be represented and how the remaining error can be reduced."),
        h("Why this accounts for the direction of the observed results"),
        p("The calculation identifies what would make extra width valuable: additional features that align "
          "with errors left by the smaller models. Wider U-Nets can learn more feature combinations at each "
          "scale, providing more ways to correct structure-dependent aliasing and recover image detail. "
          "This gives a mathematical basis for the capacity interpretation of the decreasing NMSE curve. "
          "The accompanying SSIM increase shows an improvement in the measured structural similarity as well. "
          "Because both validation and test metrics improve, the observed benefit extends to held-out "
          "volumes in this pilot."),
        p("The supported conclusion is that increasing width improves reconstruction under this recipe, "
          "with richer learned features providing a plausible explanation. The calculation is exact for "
          "the simplified feature model; the experiment does not establish which features the U-Nets learned "
          "or separate representation from optimization. Jointly learned features, Adam training and finite "
          "data prevent a guarantee of faster optimization or improved test performance at every width. "
          "There is one seed and four previously inspected test volumes; the squared-error calculation "
          "does not itself prove an SSIM gain."),
        h("Next steps"),
        p("Repeat the sweep across seeds and new held-out volumes. To test the feature explanation directly, "
          "freeze a trained feature extractor and compare fitted readouts with and without extra features on "
          "the same examples. Measure whether the added features align with the old residual, then check whether "
          "the resulting improvement transfers to held-out data."),
    ])

    appendix_table = dict(title="Appendix A. Numerical results for Figure 1",
        subtitle="Validation-selected results for the four U-Net sizes", blocks=[
        result_table,
        p("Volume NMSE is summed squared error divided by summed reference energy over its selected sections. "
          "Reported test NMSE is the arithmetic mean of four volume NMSEs. Volume SSIM averages section SSIM "
          "using the reference-volume maximum as data range, then averages equally over volumes. Relative NMSE "
          "reductions compare aggregate means, rather than averaging per-volume percentage reductions."),
    ])
    previews = next(page for page in original if page["title"] == "Size comparison previews: V1 and V2")
    previews["title"] = "Appendix B. Size comparison previews: V1 and V2"
    previews["blocks"][0] = p("V1 and V2 compare ~1M and ~20M at the same middle selected section (source section 130). "
        "Each supplied PNG contains reference RSS, zero-filled RSS, prediction and absolute error. "
        "The metrics in captions use all 24 sections of the corresponding volume.")
    return [overview, interpretation, appendix_table, previews]
