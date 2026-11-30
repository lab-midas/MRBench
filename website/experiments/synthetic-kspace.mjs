import { el } from "../dom.mjs";
import { paragraph, setupSubsection, setupTable } from "./details.mjs";

function workflowComparison() {
  const figure = el("figure", null, { class: "kspace-workflow" });
  const commonSteps = ["Retrospective undersampling", "Model reconstruction"];
  const workflows = [
    ["(a) Original acquired k-space", ["Original acquired k-space", ...commonSteps]],
    ["(b) Magnitude-derived synthetic k-space", ["Reference magnitude image", "Synthetic k-space", ...commonSteps]],
  ];
  for (const [title, steps] of workflows) {
    const path = el("div", null, { class: "kspace-workflow-path" });
    const sequence = el("ol", null, { class: "kspace-workflow-steps", role: "list" });
    for (const step of steps) {
      sequence.append(
        el("li", step, step === "Synthetic k-space" ? { class: "kspace-workflow-synthetic" } : {}),
      );
    }
    path.append(el("h3", title), sequence);
    figure.append(path);
  }
  figure.append(
    el(
      "figcaption",
      "Comparison of reconstruction workflows using original acquired k-space and magnitude-derived synthetic k-space. Same sampling and evaluation settings are applied.",
    ),
  );
  return figure;
}

export function renderSyntheticKspaceDetails(root, experiment) {
  const setup = el("section", null, {
    class: "setup setup-prose synthetic-kspace-setup",
    "aria-labelledby": "setup-heading",
  });
  setup.append(
    el("h2", "Experiment setup", { id: "setup-heading" }),
    paragraph(
      "Some MRI datasets are available only as magnitude images. Synthetic k-space can be generated from these images under a zero image-phase assumption. MRBench compares reconstructions from original and magnitude-derived k-space to assess how the input representation affects reconstruction performance.",
    ),
    setupSubsection(
      "Original acquired k-space",
      paragraph(
        "The originally acquired multi-coil k-space data are used directly for retrospective undersampling, retaining the original complex-valued signal information.",
      ),
    ),
    setupSubsection(
      "Magnitude-derived synthetic k-space",
      paragraph(
        "Synthetic k-space is generated from the magnitude of the reference image under a zero image-phase assumption. The construction discards the reference image phase and retains phase from the complex coil sensitivity maps.",
      ),
    ),
    workflowComparison(),
    paragraph(
      "Both types of k-space data are retrospectively undersampled and reconstructed using the same pretrained models. Reconstruction performance is evaluated in the magnitude image domain.",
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
  root.append(setup, evaluation);
}
