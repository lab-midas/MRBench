import { el, svgEl } from "./dom.mjs";
import { paragraph, setupSubsection, setupTable } from "./experiments/details.mjs";

// These display equations describe the published evaluation. Metric calculation lives in Python.
export const PROTOCOL = Object.freeze([
  {
    id: "normalization",
    title: "Magnitude conversion and subject-level normalization",
    description:
      "Before metric calculation, the reference, reconstructed, and zero-filled images are converted to magnitude images and independently normalized by their respective 99.5th percentile intensities.",
    note:
      "The normalization factor is calculated over the complete image volume of each subject, including all slices, cardiac phases, and spatial pixels. No framewise normalization or intensity clipping is applied. Values above 1 are retained.",
    equations: [
      {
        label: "a sub U equals the 99.5th percentile of the magnitude of U",
        math: '<msub><mi>a</mi><mi>U</mi></msub><mo>=</mo><msub><mi mathvariant="normal">P</mi><mn>99.5</mn></msub><mo>(</mo><mo>|</mo><mi>U</mi><mo>|</mo><mo>)</mo>',
      },
      {
        label: "Normalized U equals magnitude U divided by its own a sub U",
        math: "<mover><mi>U</mi><mo>~</mo></mover><mo>=</mo><mfrac><mrow><mo>|</mo><mi>U</mi><mo>|</mo></mrow><msub><mi>a</mi><mi>U</mi></msub></mfrac>",
      },
    ],
  },
  {
    id: "nrmse",
    title: "NRMSE ↓",
    name: "Normalized root mean squared error",
    direction: "Lower is better · Ideal value: 0",
    description: "Measures the reconstruction error relative to the L2 norm of the reference image.",
    equations: [
      {
        label: "NRMSE equals L2 norm of x minus r divided by L2 norm of r",
        math: '<mi mathvariant="normal">NRMSE</mi><mo>=</mo><mfrac><mrow><mo>‖</mo><mi>x</mi><mo>−</mo><mi>r</mi><msub><mo>‖</mo><mn>2</mn></msub></mrow><mrow><mo>‖</mo><mi>r</mi><msub><mo>‖</mo><mn>2</mn></msub></mrow></mfrac>',
      },
    ],
  },
  {
    id: "psnr",
    title: "PSNR ↑",
    name: "Peak signal-to-noise ratio",
    direction: "Higher is better · Unit: dB",
    description: "Quantifies reconstruction quality based on the mean squared error and a fixed data range.",
    note: "A fixed data range of L = 1 is used, including when normalized image intensities exceed 1.",
    equations: [
      {
        label: "MSE equals one over N times the sum of squared pixel differences",
        math: '<mi mathvariant="normal">MSE</mi><mo>=</mo><mfrac><mn>1</mn><mi>N</mi></mfrac><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>N</mi></munderover><msup><mrow><mo>(</mo><msub><mi>x</mi><mi>i</mi></msub><mo>−</mo><msub><mi>r</mi><mi>i</mi></msub><mo>)</mo></mrow><mn>2</mn></msup>',
      },
      {
        label: "PSNR equals ten times log base ten of L squared over MSE",
        math: '<mi mathvariant="normal">PSNR</mi><mo>=</mo><mn>10</mn><msub><mi mathvariant="normal">log</mi><mn>10</mn></msub><mo>(</mo><mfrac><msup><mi>L</mi><mn>2</mn></msup><mi mathvariant="normal">MSE</mi></mfrac><mo>)</mo>',
      },
    ],
  },
  {
    id: "ssim",
    title: "SSIM ↑",
    name: "Structural similarity index measure",
    direction: "Higher is better · Ideal value: 1",
    description: "Measures structural similarity between the reference and reconstructed images based on local intensity statistics.",
    equations: [
      {
        label: "Local SSIM equals the product of the luminance and covariance numerators divided by the product of their denominators",
        math: `
          <mi>S</mi><mo stretchy="false">(</mo><mi>p</mi><mo stretchy="false">)</mo><mo>=</mo>
          <mfrac>
            <mrow>
              <mo>(</mo><mn>2</mn><msub><mi>μ</mi><mi>r</mi></msub><msub><mi>μ</mi><mi>x</mi></msub><mo>+</mo><msub><mi>C</mi><mn>1</mn></msub><mo>)</mo>
              <mo>(</mo><mn>2</mn><msub><mi>σ</mi><mrow><mi>r</mi><mi>x</mi></mrow></msub><mo>+</mo><msub><mi>C</mi><mn>2</mn></msub><mo>)</mo>
            </mrow>
            <mrow>
              <mo>(</mo><msubsup><mi>μ</mi><mi>r</mi><mn>2</mn></msubsup><mo>+</mo><msubsup><mi>μ</mi><mi>x</mi><mn>2</mn></msubsup><mo>+</mo><msub><mi>C</mi><mn>1</mn></msub><mo>)</mo>
              <mo>(</mo><msubsup><mi>σ</mi><mi>r</mi><mn>2</mn></msubsup><mo>+</mo><msubsup><mi>σ</mi><mi>x</mi><mn>2</mn></msubsup><mo>+</mo><msub><mi>C</mi><mn>2</mn></msub><mo>)</mo>
            </mrow>
          </mfrac>`,
      },
      {
        label: "Frame SSIM is the arithmetic mean of local S of p over valid window centers Omega",
        math: '<mi mathvariant="normal">SSIM</mi><mo>=</mo><mfrac><mn>1</mn><mrow><mo>|</mo><mi>Ω</mi><mo>|</mo></mrow></mfrac><munder><mo>∑</mo><mrow><mi>p</mi><mo>∈</mo><mi>Ω</mi></mrow></munder><mi>S</mi><mo stretchy="false">(</mo><mi>p</mi><mo stretchy="false">)</mo>',
      },
    ],
    settings: [
      { label: "Window size", text: "7 × 7" },
      { label: "Window weighting", text: "Uniform" },
      { label: "Data range", text: "1" },
      { label: "Covariance", text: "Sample covariance" },
      { label: "Constants", text: "K₁ = 0.01, K₂ = 0.03" },
    ],
    constants: {
      label: "C one equals K one times L squared, and C two equals K two times L squared",
      math: `
        <msub><mi>C</mi><mn>1</mn></msub><mo>=</mo><msup><mrow><mo>(</mo><msub><mi>K</mi><mn>1</mn></msub><mi>L</mi><mo>)</mo></mrow><mn>2</mn></msup>
        <mo>,</mo><mspace width="1em"/>
        <msub><mi>C</mi><mn>2</mn></msub><mo>=</mo><msup><mrow><mo>(</mo><msub><mi>K</mi><mn>2</mn></msub><mi>L</mi><mo>)</mo></mrow><mn>2</mn></msup>`,
    },
  },
]);

const SUBJECT_MEAN = {
  label: "Subject metric m sub i is the mean over the subject's S slices and T cardiac phases",
  math: `
    <msub><mi>m</mi><mi>i</mi></msub><mo>=</mo>
    <mfrac><mn>1</mn><mrow><msub><mi>S</mi><mi>i</mi></msub><msub><mi>T</mi><mi>i</mi></msub></mrow></mfrac>
    <munderover><mo>∑</mo><mrow><mi>s</mi><mo>=</mo><mn>1</mn></mrow><msub><mi>S</mi><mi>i</mi></msub></munderover>
    <munderover><mo>∑</mo><mrow><mi>t</mi><mo>=</mo><mn>1</mn></mrow><msub><mi>T</mi><mi>i</mi></msub></munderover>
    <msub><mi>m</mi><mrow><mi>i</mi><mo>,</mo><mi>s</mi><mo>,</mo><mi>t</mi></mrow></msub>`,
};
const COHORT_STATISTICS = [
  {
    label: "Cohort mean mu equals one over n times the sum of subject metrics",
    math: "<mi>μ</mi><mo>=</mo><mfrac><mn>1</mn><mi>n</mi></mfrac><munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover><msub><mi>m</mi><mi>i</mi></msub>",
  },
  {
    label: "Sample standard deviation equals the square root of the sum of squared subject deviations divided by n minus one",
    math: `
      <mi>s</mi><mo>=</mo><msqrt><mrow>
        <mfrac><mn>1</mn><mrow><mi>n</mi><mo>−</mo><mn>1</mn></mrow></mfrac>
        <munderover><mo>∑</mo><mrow><mi>i</mi><mo>=</mo><mn>1</mn></mrow><mi>n</mi></munderover>
        <msup><mrow><mo>(</mo><msub><mi>m</mi><mi>i</mi></msub><mo>−</mo><mi>μ</mi><mo>)</mo></mrow><mn>2</mn></msup>
      </mrow></msqrt>`,
  },
];
const NET_ACCELERATION = {
  label: "Net acceleration equals the number of grid locations divided by the number of acquired locations",
  math: `
    <msub><mi>R</mi><mtext>net</mtext></msub><mo>=</mo>
    <mfrac><msub><mi>N</mi><mtext>full</mtext></msub><msub><mi>N</mi><mtext>acquired</mtext></msub></mfrac>`,
};

export function equation({ math, parts, label }) {
  const wrapper = el("div", null, { class: "equation", role: "math", "aria-label": label });
  for (const markup of parts || [math]) {
    // The markup is a static, authored MathML constant, never registry/user input.
    const template = document.createElement("template");
    template.innerHTML = `<math xmlns="http://www.w3.org/1998/Math/MathML" display="block" aria-hidden="true"><mrow>${markup}</mrow></math>`;
    wrapper.append(template.content);
  }
  return wrapper;
}

function formulaGroup(formulas, inline = false) {
  const group = el("div", null, { class: inline ? "equations protocol-equations-inline" : "equations" });
  group.append(...formulas.map(equation));
  return group;
}

function section(title, id, ...content) {
  const node = el("section", null, {
    class: "protocol-section",
    id,
    tabindex: "-1",
    "aria-labelledby": `${id}-heading`,
  });
  node.append(el("h2", title, { id: `${id}-heading` }), ...content);
  return node;
}

function aggregationGraphic(compact) {
  const svg = svgEl("svg", {
    viewBox: compact ? "0 0 276 478" : "0 0 844 158",
    class: compact ? "protocol-schematic-compact" : "protocol-schematic-wide",
    role: "img",
    "aria-label":
      "Three example subjects have different numbers of frames. Each contributes one subject mean, with equal weight in the cohort summary.",
  });
  const panels = ["Frame-level metrics", "Subject-level mean", "Cohort-level statistics"].map((title, index) => {
    const x = compact ? 8 : 8 + index * 284;
    const y = compact ? 8 + index * 164 : 12;
    const panel = svgEl("g", { transform: `translate(${x} ${y})` });
    panel.append(
      svgEl("rect", { width: 260, height: 134, rx: 8, class: "protocol-schematic-panel" }),
      svgEl("text", { x: 130, y: 29, "text-anchor": "middle", class: "protocol-schematic-title" }, title),
    );
    svg.append(panel);
    if (index < 2) {
      svg.append(svgEl("path", {
        class: "protocol-schematic-arrow",
        transform: compact ? `translate(138 ${y + 139})` : `translate(${x + 264} 79)`,
        d: compact ? "M0 0v19m-4-4 4 4 4-4" : "M0 0h16m-4-4 4 4-4 4",
      }));
    }
    return panel;
  });
  const [frames, means, cohort] = panels;
  for (const [index, label] of ["1", "2", "n"].entries()) {
    const y = 55 + index * 28;
    frames.append(svgEl("text", { x: 22, y: y + 5 }, `Subject ${label}`));
    const count = [3, 5, 4][index];
    for (let frame = 0; frame < count; frame++) {
      frames.append(svgEl("rect", {
        x: 114 + 19 * frame, y: y - 6, width: 13, height: 13, rx: 2, class: "protocol-schematic-frame",
      }));
    }
    means.append(
      svgEl("rect", { x: 96, y: y - 11, width: 68, height: 22, rx: 5, class: "protocol-schematic-frame" }),
      svgEl("text", { x: 130, y: y + 5, "text-anchor": "middle" }, ["m₁", "m₂", "mₙ"][index]),
    );
  }
  cohort.append(
    svgEl("text", { x: 130, y: 68, "text-anchor": "middle" }, "Mean ± SD"),
    svgEl("text", { x: 130, y: 98, "text-anchor": "middle" }, "Median · IQR"),
  );
  return svg;
}

function aggregationSchematic() {
  const figure = el("figure", null, { class: "protocol-schematic" });
  figure.append(
    aggregationGraphic(false),
    aggregationGraphic(true),
    el("figcaption", "Illustrative frame counts. Each subject contributes one mean with equal weight."),
  );
  return figure;
}

export function renderProtocol(root, pageHeading) {
  const [normalization, ...qualityMetrics] = PROTOCOL;
  root.append(
    el("a", "← Back to overview", { href: "#/overview", class: "back-link" }),
    pageHeading(
      "Evaluation Metrics & Protocol",
      "Reconstruction quality metrics, statistical aggregation, and standardized evaluation procedures used in MRBench.",
    ),
    section(
      "Image preprocessing",
      "image-preprocessing",
      setupSubsection(
        normalization.title,
        paragraph(normalization.description),
        formulaGroup(normalization.equations, true),
        paragraph(normalization.note),
      ),
      setupSubsection(
        "Frame-level metric calculation",
        paragraph(
          "All quantitative metrics are calculated in the magnitude image domain for each 2D frame. In the following equations, ",
          el("var", "r"), " and ", el("var", "x"),
          " denote the normalized reference and reconstructed frames, respectively.",
        ),
      ),
    ),
  );

  const metrics = el("div", null, { class: "protocol-metrics" });
  for (const metric of qualityMetrics) {
    const card = el("article", null, { class: `metric-card metric-${metric.id}`, id: `protocol-${metric.id}` });
    const heading = el("div", null, { class: "metric-heading" });
    heading.append(
      el("h3", metric.title),
      el("span", metric.direction, { class: "metric-direction" }),
    );
    card.append(
      heading,
      el("p", metric.name, { class: "metric-full-name" }),
      paragraph(metric.description),
      formulaGroup(metric.equations),
    );
    if (metric.id === "psnr") {
      card.append(
        paragraph(el("var", "N"), " denotes the number of spatial pixels in a frame."),
        el("p", metric.note, { class: "metric-note" }),
      );
    }
    if (metric.id === "ssim") {
      card.append(
        paragraph(
          "The local means (μᵣ and μₓ), variances (σᵣ² and σₓ²), and covariance (σᵣₓ) are computed within each window. Frame-level SSIM averages the local scores over Ω, the set of valid window centers.",
        ),
        setupTable(metric.settings, { caption: "SSIM settings", descriptionHeading: "Setting" }),
        formulaGroup([metric.constants]),
      );
    }
    metrics.append(card);
  }
  root.append(
    section("Quantitative metrics", "metric-definitions", metrics),
    section(
      "Statistical aggregation",
      "statistical-aggregation",
      paragraph(
        "Metrics are first calculated for individual 2D frames, averaged within each subject, and then summarized across the evaluation cohort. Each subject receives equal weight regardless of the number of slices and cardiac phases.",
      ),
      aggregationSchematic(),
      setupSubsection(
        "Subject-level aggregation",
        formulaGroup([SUBJECT_MEAN]),
        paragraph("Sᵢ and Tᵢ denote the numbers of slices and cardiac phases for subject i, respectively."),
      ),
      setupSubsection(
        "Cohort-level statistics",
        formulaGroup(COHORT_STATISTICS, true),
        paragraph(
          "The mean and sample standard deviation summarize reconstruction performance and between-subject variability, respectively. A confidence interval would describe uncertainty in the estimated mean.",
        ),
        paragraph(
          "In the dashboard boxplots, the center line is the median and the box covers the 25th to 75th percentiles (the interquartile range). The whiskers extend to the observed minimum and maximum.",
        ),
      ),
    ),
    section(
      "Evaluation protocol",
      "evaluation-protocol",
      setupSubsection(
        "Nominal and net acceleration",
        paragraph(
          "The nominal acceleration factor R specifies the acceleration setting used for mask generation and model conditioning where required. The net acceleration factor R", el("sub", "net"),
          " is calculated from the realized sampling mask, including all acquired ACS samples.",
        ),
        formulaGroup([NET_ACCELERATION]),
        paragraph(
          "N", el("sub", "full"), " is the number of locations in the fully sampled grid, and N", el("sub", "acquired"), " is the number of acquired locations.",
        ),
        paragraph("The same nominal acceleration factor may result in different net acceleration factors across sampling patterns and ACS configurations."),
      ),
      setupSubsection(
        "Matched measurements and model-specific conditioning",
        paragraph(
          "For each subject and evaluation condition, models are evaluated using matched input measurements, sampling masks, and reference images. Model-specific preprocessing, sensitivity estimation, and conditioning procedures are retained according to their respective inference pipelines.",
        ),
        paragraph("Physical sampling patterns and model-conditioning labels are recorded separately."),
      ),
      setupSubsection(
        "Interpretation of image quality metrics",
        paragraph(
          "Independent magnitude normalization removes differences in global positive intensity scale. The reported metrics therefore assess normalized magnitude reconstruction quality rather than absolute signal amplitude or phase fidelity.",
        ),
        paragraph("This distinction matters when interpreting the Global scaling and Magnitude-derived synthetic k-space experiments."),
      ),
      setupSubsection(
        "Validity and coverage",
        paragraph(
          "The published leaderboard includes only valid, finite quantitative results. Invalid results, inference failures, and missing results are excluded from the reported means.",
        ),
        paragraph(
          "The number of valid subjects is reported alongside each metric. The leaderboard flags comparisons that use different subsets of subjects.",
        ),
        paragraph("Runtime is not ranked because hardware and timing protocols are not standardized across models."),
      ),
    ),
  );
}
