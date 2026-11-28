import { el } from "../dom.mjs";
import { equation } from "../protocol.mjs";

export function targetSNRs(rows) {
  return [...new Set(rows.map((row) => row.noise_snr_db))].sort((a, b) => b - a);
}

export const noise = Object.freeze({
  title: "Across target SNRs",
  container: "noise-comparison",
  caption: "Mean ± SD at each target SNR. Lower SNR means higher measurement noise.",
  draw(charts, { acquisitionRows, snr, metric }) {
    charts.comparisonLineChart({
      container: this.container,
      labelText: `${metric} mean and subject SD across target SNRs`,
      axisTitle: "Target SNR (dB)",
      ticks: targetSNRs(acquisitionRows).map((level) => ({ position: -level, label: `${level} dB` })),
      selected: -snr,
      rows: acquisitionRows,
      positionOf: (row) => -row.noise_snr_db,
    });
  },
});

const NOISE_STANDARD_DEVIATION = {
  label:
    "Sigma sub c equals the square root of the mean squared magnitude of the acquired measurement, multiplied by ten to the power of negative s over twenty.",
  math: `
    <msub><mi>σ</mi><mi>c</mi></msub><mo>=</mo>
    <msqrt><mrow>
      <mfrac><mn>1</mn><mi>N</mi></mfrac>
      <munder><mo>∑</mo><mrow><mi>i</mi><mo>∈</mo><mi>Ω</mi></mrow></munder>
      <msup><mrow><mo>|</mo><msub><mi>y</mi><mrow><mn>0</mn><mo>,</mo><mi>i</mi></mrow></msub><mo>|</mo></mrow><mn>2</mn></msup>
    </mrow></msqrt>
    <msup><mn>10</mn><mrow><mo>−</mo><mi>s</mi><mo>/</mo><mn>20</mn></mrow></msup>
  `,
};

const COMPLEX_NOISE = {
  label:
    "The noise at sample i is sigma sub c divided by the square root of two, times u sub i plus the imaginary unit j times v sub i.",
  math: `
    <msub><mi>n</mi><mi>i</mi></msub><mo>=</mo>
    <mfrac><msub><mi>σ</mi><mi>c</mi></msub><msqrt><mn>2</mn></msqrt></mfrac>
    <mo>(</mo><msub><mi>u</mi><mi>i</mi></msub><mo>+</mo>
    <mi mathvariant="normal">j</mi><msub><mi>v</mi><mi>i</mi></msub><mo>)</mo><mo>,</mo>
  `,
};

const STANDARD_NORMAL_DRAWS = {
  label: "U sub i and v sub i are independent and identically distributed standard normal variables.",
  math: `
    <msub><mi>u</mi><mi>i</mi></msub><mo>,</mo><msub><mi>v</mi><mi>i</mi></msub>
    <mover><mo>∼</mo><mtext>iid</mtext></mover>
    <mi>𝒩</mi><mo>(</mo><mn>0</mn><mo>,</mo><mn>1</mn><mo>)</mo>
  `,
};

function paragraph(...content) {
  const node = el("p");
  node.append(...content);
  return node;
}

export function renderNoiseDetails(root, experiment) {
  const setup = el("section", null, {
    class: "setup noise-setup",
    "aria-labelledby": "setup-heading",
  });
  const drawEquations = el("div", null, { class: "equations" });
  drawEquations.append(equation(COMPLEX_NOISE), equation(STANDARD_NORMAL_DRAWS));

  const noiseLevel = el("div", null, { class: "noise-subsection" });
  noiseLevel.append(
    el("h3", "Noise level"),
    paragraph(
      "Given an undersampled measurement ",
      el("var", "y₀"),
      " and a target measurement SNR ",
      el("var", "s"),
      " in dB, the noise standard deviation is calculated as:",
    ),
    equation(NOISE_STANDARD_DEVIATION),
    paragraph(
      "where ",
      el("var", "Ω"),
      " denotes the set of acquired k-space locations across all dimensions, and ",
      el("var", "N = |Ω|"),
      " is the total number of acquired samples.",
    ),
  );

  const expectedPower = el("var", "𝔼|nᵢ|² = σ");
  expectedPower.append(el("sub", "c"), el("sup", "2"));
  const noiseGeneration = el("div", null, { class: "noise-subsection" });
  noiseGeneration.append(
    el("h3", "Noise generation and application"),
    el("p", "Independent complex Gaussian noise is generated for each acquired k-space sample:"),
    drawEquations,
    paragraph(
      "where ",
      el("var", "i ∈ Ω"),
      ", and ",
      el("var", "uᵢ"),
      " and ",
      el("var", "vᵢ"),
      " are independent standard normal random variables representing the real and imaginary noise components, respectively. The expected noise power is ",
      expectedPower,
      ".",
    ),
    el("p", "Noise is added only to the sampled k-space locations. Unsampled locations remain unchanged."),
  );
  setup.append(
    el("h2", "Experiment setup", { id: "setup-heading" }),
    el(
      "p",
      "During MRI acquisition, thermal noise corrupts the measured k-space signal. In MRBench, measurement noise is simulated by adding zero-mean, white complex Gaussian noise to retrospectively undersampled multi-coil k-space data.",
    ),
    noiseLevel,
    noiseGeneration,
  );

  const evaluation = el("section", null, {
    class: "setup noise-evaluation",
    "aria-labelledby": "noise-evaluation-heading",
  });
  const levels = el("ul", null, { class: "noise-levels", "aria-label": "Target measurement SNRs" });
  for (const { snr_db, label } of experiment.noise_levels) {
    const level = el("li");
    level.append(el("strong", `${snr_db} dB`), el("span", label));
    levels.append(level);
  }
  const scale = el("div", null, { class: "noise-scale" });
  scale.append(el("span", "Lower noise level"), el("span", "Higher noise level →"));
  const facts = el("dl", null, { class: "setup-list" });
  for (const { label, text } of experiment.setup) {
    const fact = el("div");
    fact.append(el("dt", label), el("dd", text));
    facts.append(fact);
  }
  evaluation.append(
    el("h2", "Evaluation settings", { id: "noise-evaluation-heading" }),
    el(
      "p",
      "MRBench supports user-defined measurement SNR levels. The current evaluation uses the following target SNRs:",
    ),
    levels,
    scale,
    facts,
  );
  root.append(setup, evaluation);
}
