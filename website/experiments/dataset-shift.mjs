import { el } from "../dom.mjs";
import { paragraph, setupSubsection, setupTable } from "./details.mjs";

const MODELS = ["RAM", "SDUM", "CardioMM"];
const RELATIONSHIPS = {
  training: "Training dataset source",
  familiar: "Familiar anatomy",
  unseen: "Unseen anatomy",
};
const DATASETS = [
  {
    dataset: "In-house cardiac cine", anatomy: "Cardiac", sequence: "bSSFP cine, SAX", field: "1.5 T",
    domains: { RAM: "unseen", SDUM: "familiar", CardioMM: "familiar" },
  },
  {
    dataset: "CMRxRecon 2024 (SAX)", anatomy: "Cardiac", sequence: "bSSFP cine, SAX", field: "3 T",
    domains: { RAM: "unseen", SDUM: "training", CardioMM: "training" },
  },
  {
    dataset: "CMRxRecon 2024 (LAX)", anatomy: "Cardiac", sequence: "bSSFP cine, 2CH,\n3CH, 4CH", field: "3 T",
    domains: { RAM: "unseen", SDUM: "training", CardioMM: "training" },
  },
  {
    dataset: "fastMRI brain", anatomy: "Brain", sequence: "Axial FLAIR TSE", field: "3 T",
    domains: { RAM: "familiar", SDUM: "unseen", CardioMM: "unseen" },
    ramDetail: "different coil setting",
  },
  {
    dataset: "fastMRI knee", anatomy: "Knee", sequence: "Coronal fat-suppressed PD-weighted TSE", field: "3 T",
    domains: { RAM: "unseen", SDUM: "unseen", CardioMM: "unseen" },
  },
];

function scrollableTable(table, label) {
  const wrapper = el("div", null, {
    class: "dataset-shift-table-scroll",
    role: "region",
    "aria-label": label,
    tabindex: "0",
  });
  wrapper.append(table);
  return wrapper;
}

function domainTable() {
  const table = el("table", null, { class: "setup-table dataset-domain-table" });
  table.append(el("caption", "Evaluation datasets and model development domains", { class: "sr-only" }));
  for (const widths of [[16, 9, 18, 12], [18, 14, 13]]) {
    const group = el("colgroup");
    for (const width of widths) {
      const column = el("col");
      column.style.width = `${width}%`;
      group.append(column);
    }
    table.append(group);
  }
  const headings = table.createTHead();
  headings.insertRow().append(
    el("th", "Dataset characteristics", { scope: "colgroup", colspan: "4" }),
    el("th", "Relationship to model development domains", {
      scope: "colgroup", colspan: "3", class: "dataset-domain-relationship",
    }),
  );
  headings.insertRow().append(
    ...["Dataset", "Anatomy", "Sequence / View", "Field strength", ...MODELS].map(
      (label) => el("th", label, { scope: "col" }),
    ),
  );

  const body = table.createTBody();
  for (const { dataset, anatomy, sequence, field, domains, ramDetail } of DATASETS) {
    const row = body.insertRow();
    row.append(
      el("th", dataset, { scope: "row" }),
      el("td", anatomy),
      el("td", sequence, { class: "dataset-domain-sequence" }),
      el("td", field),
    );
    for (const model of MODELS) {
      const domain = domains[model];
      const badge = el("span", RELATIONSHIPS[domain], {
        class: "dataset-domain-badge", "data-domain": domain,
      });
      if (model === "RAM" && ramDetail) badge.append(",", el("br"), ramDetail);
      row.insertCell().append(badge);
    }
  }
  return scrollableTable(table, "Dataset and model development domain comparison");
}

export function renderDatasetShiftDetails(root, experiment) {
  const setup = el("section", null, {
    class: "setup setup-prose dataset-shift-setup",
    "aria-labelledby": "setup-heading",
  });
  setup.append(
    el("h2", "Experiment setup", { id: "setup-heading" }),
    paragraph(
      "MRI reconstruction foundation models are developed using different training datasets, anatomical regions, and acquisition protocols. MRBench evaluates pretrained models on datasets with different degrees of domain shift to assess how well they generalize beyond their development domains.",
    ),
    setupSubsection(
      "Data source shift",
      paragraph(
        "Reconstruction performance is evaluated on cardiac cine MRI from the in-house dataset and the public CMRxRecon 2024 dataset, which represent different data sources and acquisition settings.",
      ),
    ),
    setupSubsection(
      "Cardiac view variation",
      paragraph(
        "Within cardiac imaging, reconstruction performance is evaluated across short-axis and long-axis cine images, including 2-chamber, 3-chamber, and 4-chamber views.",
      ),
    ),
    setupSubsection(
      "Anatomical domain shift",
      paragraph(
        "To evaluate generalization across anatomical regions, the models are also applied to multi-coil brain and knee MRI from fastMRI.",
      ),
    ),
  );

  const comparison = el("section", null, {
    class: "setup setup-prose dataset-shift-domains",
    "aria-labelledby": "dataset-domains-heading",
  });
  const legend = el("ul", null, { class: "dataset-domain-legend", "aria-label": "Development domain legend" });
  for (const [domain, label] of Object.entries(RELATIONSHIPS))
    legend.append(el("li", label, { "data-domain": domain }));
  const notes = el("ul", null, { class: "dataset-domain-notes" });
  notes.append(
    el("li", "The acquisition characteristics refer to the data selected for the current evaluation."),
    el("li", "Training dataset source indicates that the dataset was used during model development. Training overlap for individual evaluation samples is unspecified."),
    el("li", "RAM training used virtual coil-combined single-coil brain MRI. The current evaluation uses the original multi-coil data."),
    el("li", "The evaluation uses SDUM Base. The separately trained brain-specific SDUM model is outside the scope of this evaluation."),
  );
  comparison.append(
    el("h2", "Evaluation datasets and model development domains", { id: "dataset-domains-heading" }),
    paragraph(
      "The table summarizes the acquisition characteristics of the selected evaluation data and their relationship to the development domains of the evaluated models.",
    ),
    domainTable(),
    legend,
    notes,
  );

  const evaluation = el("section", null, {
    class: "setup evaluation-settings dataset-shift-settings",
    "aria-labelledby": "evaluation-settings-heading",
  });
  evaluation.append(
    el("h2", "Evaluation settings", { id: "evaluation-settings-heading" }),
    scrollableTable(
      setupTable(experiment.setup, { caption: "Evaluation settings parameters" }),
      "Dataset shift evaluation settings table",
    ),
  );
  root.append(setup, comparison, evaluation);
}
