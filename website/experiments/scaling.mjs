import { el } from "../dom.mjs";
import { equation } from "../protocol.mjs";
import { paragraph, setupSubsection, setupTable } from "./details.mjs";

const SCALING = {
  label: "Scaled k-space y tilde equals the global scaling factor alpha times the original k-space y.",
  math: `
    <mover accent="true"><mi mathvariant="normal">y</mi><mo>~</mo></mover>
    <mo>=</mo><mi mathvariant="normal">α</mi><mi mathvariant="normal">y</mi>
  `,
};

export function renderScalingDetails(root, experiment) {
  const setup = el("section", null, {
    class: "setup setup-prose scaling-setup",
    "aria-labelledby": "setup-heading",
  });
  setup.append(
    el("h2", "Experiment setup", { id: "setup-heading" }),
    paragraph(
      "The numerical scale of MRI measurements may vary across datasets and preprocessing pipelines. Such variations can affect reconstruction models, depending on how input normalization is handled during inference.",
    ),
    setupSubsection(
      "Global signal scaling",
      paragraph(
        "To investigate model sensitivity to the input signal scale, the k-space data are globally scaled by a constant factor:",
      ),
      equation(SCALING),
      paragraph(
        "Here, ",
        el("var", "y"),
        " denotes the original k-space data, ",
        el("var", "ỹ"),
        " denotes the scaled k-space data, and ",
        el("var", "α"),
        " is the global scaling factor.",
      ),
      paragraph(
        "The same scaling factor is applied to all k-space values. Positive scaling factors preserve the relative signal distribution and phase information.",
      ),
    ),
  );

  const evaluation = el("section", null, {
    class: "setup evaluation-settings",
    "aria-labelledby": "evaluation-settings-heading",
  });
  evaluation.append(
    el("h2", "Evaluation settings", { id: "evaluation-settings-heading" }),
    setupTable(experiment.setup, { caption: "Evaluation settings parameters" }),
  );

  const additional = el("section", null, {
    class: "setup evaluation-settings",
    "aria-labelledby": "additional-experiment-heading",
  });
  additional.append(
    el("h2", "Additional experiment", { id: "additional-experiment-heading" }),
    paragraph(experiment.additional_experiment.intro),
    setupTable(experiment.additional_experiment.setup, { caption: "Additional experiment parameters" }),
  );
  root.append(setup, evaluation, additional);
}
