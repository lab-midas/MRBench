import { el } from "../dom.mjs";
import { evaluationSettings, paragraph, setupSubsection } from "./details.mjs";

const sampledLines = [6, 25, 44, 50, 56, 76, 94];
const replacedLines = [25, 76];

function phaseDiagram() {
  const figure = el("figure", null, { class: "phase-figure" });
  const diagram = el("div", null, {
    class: "phase-diagram",
    role: "img",
    "aria-label":
      "Example of cardiac phase reassignment. Two sampled phase-encoding lines in the target phase are replaced by lines at the same k-y positions from another phase. All other lines stay in place.",
  });
  const phases = [
    { title: "Target cardiac phase", label: "Phase t", column: 1, reassigned: [] },
    { title: "Other cardiac phase", label: "Phase t′ ≠ t", column: 3, reassigned: sampledLines },
    { title: "Corrupted cardiac phase", label: "Phase t after replacement", column: 5, reassigned: replacedLines },
  ];
  for (const { title, label, column, reassigned } of phases) {
    const phase = el("div", null, { class: "phase-column" });
    phase.style.setProperty("--phase-column", column);
    const panel = el("div", null, { class: "phase-panel" });
    for (const position of sampledLines) {
      const line = el("span", null, {
        class: reassigned.includes(position) ? "phase-line phase-line-reassigned" : "phase-line",
      });
      line.style.setProperty("--phase-position", `${position}%`);
      panel.append(line);
    }
    if (column === 1) {
      const axis = el("var", "k", { class: "phase-axis" });
      axis.append(el("sub", "y"));
      panel.append(axis);
    }
    phase.append(
      el("strong", title, { class: "phase-title" }),
      panel,
      el("span", label, { class: "phase-label" }),
    );
    diagram.append(phase);
  }

  const arrows = el("div", null, { class: "phase-arrows" });
  for (const position of replacedLines) {
    const arrow = el("span", null, { class: "phase-arrow" });
    arrow.style.setProperty("--phase-position", `${position}%`);
    arrows.append(arrow);
  }
  diagram.append(el("div", null, { class: "phase-connector" }), arrows);

  const legend = el("ul", null, { class: "phase-legend" });
  legend.append(
    el("li", "Original sampled lines"),
    el("li", "Reassigned lines", { class: "reassigned" }),
  );
  figure.append(
    diagram,
    legend,
    el("figcaption", "Schematic illustration of k-space line replacement across cardiac phases."),
  );
  return figure;
}

export function renderMistriggeringDetails(root, experiment) {
  const setup = el("section", null, {
    class: "setup setup-prose mistriggering-setup",
    "aria-labelledby": "setup-heading",
  });
  const ky = el("var", "k");
  ky.append(el("sub", "y"));
  setup.append(
    el("h2", "Experiment setup", { id: "setup-heading" }),
    el(
      "p",
      "In ECG-gated cardiac cine MRI, erroneous trigger detection may cause k-space data acquired at one cardiac phase to be assigned to another phase. In MRBench, this temporal inconsistency is simulated by replacing a fraction of sampled k-space lines with the corresponding lines from other cardiac phases.",
    ),
    setupSubsection(
      "Selection of corrupted k-space lines",
      paragraph(
        "For each slice and cardiac phase, a fraction ",
        el("var", "f"),
        " of the sampled phase-encoding lines is randomly selected for corruption.",
      ),
      paragraph(
        "The parameter ",
        el("var", "f"),
        " controls the fraction of sampled lines affected by mistriggering.",
      ),
    ),
    setupSubsection(
      "Cardiac phase reassignment",
      paragraph(
        "For each selected line, the corresponding ",
        ky,
        " line from a randomly selected cardiac phase other than the target phase is substituted.",
      ),
      el("p", "The remaining sampled lines and the original undersampling mask are preserved."),
      phaseDiagram(),
    ),
  );

  const fractionText = new Intl.NumberFormat("en", { minimumFractionDigits: 1, maximumFractionDigits: 3 });
  const percentage = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
  root.append(
    setup,
    evaluationSettings({
      intro: "MRBench supports user-defined mistriggering fractions. The current evaluation uses the following fractions of corrupted k-space lines:",
      listLabel: "Mistriggering fraction levels",
      levels: experiment.mistriggering_levels.map(({ fraction, label }) => ({
        value: percentage.format(fraction),
        detail: `f = ${fractionText.format(fraction)}`,
        label,
      })),
      scaleLabels: ["No added motion", "Increasing mistriggering fraction →"],
      facts: experiment.setup,
    }),
  );
}
