import { el, svgEl } from "../dom.mjs";
import { equation } from "../protocol.mjs";
import { evaluationSettings, paragraph, setupSubsection } from "./details.mjs";

const RESPIRATORY_CYCLES = 4;
const DEFAULT_AMPLITUDE = 5;

const DISPLACEMENT = {
  label: "Displacement at line i equals amplitude A times sine of two pi q times i divided by N sub y.",
  math: `
    <mi>Δ</mi><mi>x</mi><mo>(</mo><mi>i</mi><mo>)</mo><mo>=</mo>
    <mi>A</mi><mi>sin</mi><mo>(</mo><mn>2</mn><mi>π</mi><mi>q</mi>
    <mfrac><mi>i</mi><msub><mi>N</mi><mi>y</mi></msub></mfrac><mo>)</mo>
  `,
};

const PHASE_MODULATION = {
  label:
    "The simulated k-space value equals the original value multiplied by e to the power of negative two pi j times nu sub x times the displacement at line i.",
  math: `
    <msub><mover accent="true"><mi>K</mi><mo>~</mo></mover><mrow><mi>z</mi><mo>,</mo><mi>t</mi></mrow></msub>
    <mo>(</mo><msub><mi>ν</mi><mi>x</mi></msub><mo>,</mo><mi>i</mi><mo>,</mo><mi>c</mi><mo>)</mo>
    <mo>=</mo><msub><mi>K</mi><mrow><mi>z</mi><mo>,</mo><mi>t</mi></mrow></msub>
    <mo>(</mo><msub><mi>ν</mi><mi>x</mi></msub><mo>,</mo><mi>i</mi><mo>,</mo><mi>c</mi><mo>)</mo>
    <msup><mi>e</mi><mrow>
      <mo>−</mo><mn>2</mn><mi>π</mi><mi mathvariant="normal">j</mi>
      <msub><mi>ν</mi><mi>x</mi></msub><mi>Δ</mi><mi>x</mi><mo>(</mo><mi>i</mi><mo>)</mo>
    </mrow></msup>
  `,
};

function displacementPlot() {
  const figure = el("figure", null, { class: "respiratory-displacement" });
  const chart = el("div", null, { class: "displacement-chart", role: "img" });
  const amplitudeReadout = el("output");
  const yLabel = el("span", "Displacement Δx (px)", { class: "displacement-y-label" });
  const xLabel = el("span", "Normalized phase-encoding line index (i/N", {
    class: "displacement-x-label",
  });
  xLabel.append(el("sub", "y"), ")");
  const yTicks = el("div", null, { class: "displacement-y-ticks" });
  const xTicks = el("div", null, { class: "displacement-x-ticks" });
  const plot = svgEl("svg", {
    viewBox: "0 0 256 200",
    preserveAspectRatio: "none",
    class: "displacement-plot",
    "aria-hidden": "true",
  });
  for (let tick = 0; tick <= 4; tick += 1) {
    const x = tick * 64;
    const y = tick * 50;
    yTicks.append(el("span", String(10 - tick * 5).replace("-", "−")));
    xTicks.append(el("span", (tick / 4).toFixed(2)));
    plot.append(
      svgEl("line", { x1: x, x2: x, y1: 0, y2: 200, class: tick === 0 ? "displacement-axis" : "displacement-grid" }),
      svgEl("line", { x1: 0, x2: 256, y1: y, y2: y, class: tick === 2 || tick === 4 ? "displacement-axis" : "displacement-grid" }),
    );
  }
  const curve = svgEl("polyline", { class: "displacement-curve" });
  plot.append(curve);
  chart.append(yLabel, yTicks, plot, xTicks, xLabel);
  const caption = el("figcaption");
  caption.append(
    amplitudeReadout,
    el("span", `Simulated displacement across phase-encoding lines. q = ${RESPIRATORY_CYCLES} cycles across the grid.`),
  );
  figure.append(chart, caption);

  function setAmplitude(amplitude) {
    const points = Array.from({ length: 257 }, (_, index) => {
      const normalizedIndex = index / 256;
      const displacement = amplitude * Math.sin(2 * Math.PI * RESPIRATORY_CYCLES * normalizedIndex);
      return `${index},${(100 - 10 * displacement).toFixed(4)}`;
    });
    curve.setAttribute("points", points.join(" "));
    amplitudeReadout.textContent = `A = ${amplitude} px`;
    chart.setAttribute(
      "aria-label",
      `Simulated displacement across phase-encoding lines at ${amplitude} px amplitude, ${RESPIRATORY_CYCLES} cycles. Horizontal axis: normalized line index, 0 to 1. Vertical axis: displacement, −10 to 10 pixels.`,
    );
  }
  setAmplitude(DEFAULT_AMPLITUDE);
  return { figure, setAmplitude };
}

function subscripted(symbol, index) {
  const variable = el("var", symbol);
  variable.append(el("sub", index));
  return variable;
}

export function renderRespiratoryDetails(root, experiment) {
  const setup = el("section", null, {
    class: "setup setup-prose respiratory-setup",
    "aria-labelledby": "setup-heading",
  });
  setup.append(
    el("h2", "Experiment setup", { id: "setup-heading" }),
    paragraph(
      "Cardiac cine MRI is commonly acquired under multiple breath-holds. Imperfect breath-holding or diaphragmatic drift may cause different k-space lines to be acquired at different respiratory positions. In MRBench, this effect is simulated by introducing spatial translations that vary across phase-encoding lines.",
    ),
    setupSubsection(
      "Respiratory motion model",
      paragraph(
        "Respiratory motion is modeled as an in-plane translation along the frequency-encoding direction (",
        el("var", "x"),
        "), with the displacement varying sinusoidally across the phase-encoding lines (",
        subscripted("k", "y"),
        ").",
      ),
      paragraph(
        "The displacement assigned to the ",
        el("var", "i"),
        "-th phase-encoding line is defined as:",
      ),
      equation(DISPLACEMENT),
      paragraph(
        "Here, ",
        el("var", "i"),
        " is the zero-based phase-encoding line index, ",
        subscripted("N", "y"),
        " is the total number of phase-encoding lines, ",
        el("var", "A"),
        " is the maximum displacement in pixels, and ",
        el("var", `q = ${RESPIRATORY_CYCLES}`),
        " specifies the number of sinusoidal cycles across the full ",
        subscripted("k", "y"),
        " grid.",
      ),
    ),
    setupSubsection(
      "Motion simulation in k-space",
      paragraph(
        "The spatial translation is implemented directly in k-space through the corresponding phase modulation along the frequency-encoding direction:",
      ),
      equation(PHASE_MODULATION),
      paragraph(
        "Here, ",
        el("var", "z"),
        ", ",
        el("var", "t"),
        ", and ",
        el("var", "c"),
        " denote the slice, cardiac phase, and coil, respectively. ",
        subscripted("ν", "x"),
        " denotes the centered spatial frequency along ",
        subscripted("k", "x"),
        ", expressed in cycles per pixel.",
      ),
      paragraph(
        "The line-dependent phase modulation introduces inconsistencies between k-space lines, simulating data acquired at different respiratory positions.",
      ),
    ),
  );

  const { figure, setAmplitude } = displacementPlot();
  root.append(
    setup,
    evaluationSettings({
      intro: "MRBench supports user-defined respiratory motion amplitudes. The evaluation uses the maximum displacements shown below, including 0 px as the baseline for the cine comparison.",
      listLabel: "Respiratory motion amplitudes",
      levels: experiment.respiratory_levels.map(({ amplitude_px, label }) => ({
        key: amplitude_px,
        value: `${amplitude_px} px`,
        label,
      })),
      selection: {
        name: "respiratory-displacement-amplitude",
        initialValue: DEFAULT_AMPLITUDE,
        onChange: setAmplitude,
      },
      visualization: figure,
      scaleLabels: ["No added motion", "Increasing motion amplitude →"],
      facts: experiment.setup,
      factsAsTable: true,
    }),
  );
}
