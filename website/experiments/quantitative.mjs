import { el } from "../dom.mjs";
import { describe } from "../stats.mjs";
import { modelColor, modelLabel, modelNames } from "../models.mjs";
import { createCharts } from "../charts.mjs";
import { acceleration } from "./acceleration.mjs";
import { noise, targetSNRs } from "./noise.mjs";
import { sampling } from "./sampling.mjs";
import {
  METRICS,
  patterns,
  resultPatternLabel,
  accelerations,
  selectCondition,
  initialSelection,
} from "./conditions.mjs";

// Each entry owns its comparison module; future experiments can register other renderers.
export const QUANTITATIVE_MODULES = Object.freeze({ acceleration, sampling, noise });

function filter(id, label, choices, selected) {
  const wrapper = el("label", label, { for: id });
  const select = el("select", null, { id });
  for (const [value, text] of choices) select.append(el("option", text, { value }));
  select.value = String(selected);
  wrapper.append(select);
  return wrapper;
}
function chartCard(title, container, caption) {
  const card = el("article", null, { class: "chart-card" });
  card.append(
    el("h3", title),
    el("div", null, { id: container, class: "chart" }),
    el("p", caption, { class: "chart-caption" }),
  );
  return card;
}

export function mountQuantitative(root, { module, source, rows, params, onSelection }) {
  const definition = QUANTITATIVE_MODULES[module.type];
  if (!definition) throw new Error(`Unsupported quantitative module: ${module.type}`);
  const usesTargetSNR = module.type === "noise";
  const selection = initialSelection(rows, params, definition.defaultAcceleration);
  const state = { rows, metric: selection.metric, subject: null };
  const section = el("section", null, {
    id: "quantitative",
    class: "experiment-results-panel",
    "aria-labelledby": "quantitative-title",
  });
  const heading = el("div", null, { class: "section-heading" });
  heading.append(el("h2", "Quantitative results", { id: "quantitative-title" }));
  const downloads = el("div", null, { class: "data-links" });
  downloads.append(el("a", "Download data (CSV)", { href: source.csv_path, download: "" }));
  heading.append(downloads);
  section.append(heading);
  const controls = el("div", null, { class: usesTargetSNR ? "controls controls-noise" : "controls" });
  const { id, label } = source.dataset;
  if (!usesTargetSNR) controls.append(filter("results-dataset", "Dataset", [[id, label]], id));
  const samplingFilter = filter(
    "sampling",
    "Sampling pattern",
    patterns(rows).map((p) => [p, resultPatternLabel(p)]),
    selection.sampling,
  );
  const rFilter = filter(
    "acceleration",
    "Nominal acceleration",
    accelerations(rows, selection.sampling).map((r) => [r, `R = ${r}`]),
    selection.acceleration,
  );
  const metricFilter = filter(
    "metric",
    "Quality metric",
    METRICS.map((m) => [m, m === "PSNR" ? "PSNR (dB)" : m]),
    selection.metric,
  );
  controls.append(samplingFilter, rFilter);
  const snrFilter = usesTargetSNR ? filter("target-snr", "Target SNR", [], "") : null;
  if (snrFilter) {
    samplingFilter.hidden = patterns(rows).length === 1;
    rFilter.hidden = accelerations(rows).length === 1;
    controls.append(snrFilter);
  }
  controls.append(metricFilter);
  const context = el("div", null, { class: "condition-context" });
  const actual = el("p", null, { id: "condition-detail" });
  const direction = el("span", null, { id: "direction" });
  context.append(actual, direction);
  const legend = el("div", null, { class: "legend", "aria-label": "Models" });
  for (const model of modelNames(rows)) {
    const entry = el("span", null, { "data-model": model });
    entry.append(
      el("i", null, { class: "swatch", style: `background:${modelColor(model)}` }),
      document.createTextNode(modelLabel(model, rows)),
    );
    legend.append(entry);
  }
  const chartsRoot = el("div", null, { class: "charts" });
  const distributionCard = chartCard(
    "Subject distribution",
    "distribution",
    "Dots: subjects. Box: median and interquartile range; whiskers: observed range.\nSelect a dot to highlight that subject across models.",
  );
  const comparisonCard = chartCard(definition.title, definition.container, definition.caption);
  chartsRoot.append(distributionCard, comparisonCard);
  const subjectNote = el("div", null, { class: "subject-note" });
  const selected = el("span", "No subject selected.");
  const clear = el("button", "Clear selection", { type: "button", class: "text-button" });
  clear.hidden = true;
  subjectNote.append(selected, clear);
  const mobileNote = el("p", "Swipe horizontally within a plot to inspect it.", {
    class: "mobile-note",
  });
  section.append(controls, context, legend, chartsRoot, mobileNote, subjectNote);
  root.append(section);
  const samplingSelect = samplingFilter.querySelector("select");
  const rSelect = rFilter.querySelector("select");
  const metricSelect = metricFilter.querySelector("select");
  const snrSelect = snrFilter?.querySelector("select");
  const charts = createCharts(state, render);
  if (snrSelect) updateTargetSNRs(params.get("snr"));

  function acquisitionRows() {
    return selectCondition(rows, samplingSelect.value, rSelect.value);
  }

  function updateTargetSNRs(preferred) {
    if (!snrSelect) return;
    const levels = targetSNRs(acquisitionRows());
    snrSelect.replaceChildren(...levels.map((snr) => el("option", `${snr} dB`, { value: snr })));
    if (preferred != null && levels.includes(Number(preferred)))
      snrSelect.value = String(Number(preferred));
  }

  function render() {
    const acquisition = acquisitionRows();
    const snr = snrSelect ? Number(snrSelect.value) : null;
    const current = snrSelect ? acquisition.filter((row) => row.noise_snr_db === snr) : acquisition;
    if (!current.length) throw new Error("No results for the selected condition");
    const actualStats = describe([
      ...new Map(current.map((r) => [r.subject, r.actual_R])).values(),
    ]);
    const first = current[0];
    const median = actualStats.median.toFixed(2);
    const min = actualStats.min.toFixed(2);
    const max = actualStats.max.toFixed(2);
    const actualR = `Actual R: median ${median} (range ${min}~${max}), ACS=${first.ncalib}`;
    actual.textContent = usesTargetSNR
      ? [
          label,
          samplingFilter.hidden && resultPatternLabel(samplingSelect.value),
          rFilter.hidden && `Nominal R = ${rSelect.value}`,
          actualR,
        ].filter(Boolean).join(", ")
      : actualR;
    direction.textContent = `${state.metric}${state.metric === "PSNR" ? " (dB)" : ""}, ${state.metric === "NRMSE" ? "Lower" : "Higher"} is better`;
    charts.distribution(current);
    definition.draw(charts, { acquisitionRows: acquisition, snr, metric: state.metric });
    selected.textContent = state.subject
      ? `Highlighted subject: ${state.subject}`
      : "No subject selected.";
    clear.hidden = !state.subject;
    onSelection({
      sampling: samplingSelect.value,
      R: rSelect.value,
      metric: state.metric,
      ...(snrSelect ? { snr: snrSelect.value } : {}),
    });
  }
  samplingSelect.addEventListener("change", () => {
    const oldR = Number(rSelect.value);
    const rs = accelerations(rows, samplingSelect.value);
    rSelect.replaceChildren(...rs.map((r) => el("option", `R = ${r}`, { value: r })));
    if (rs.includes(oldR)) rSelect.value = String(oldR);
    updateTargetSNRs(snrSelect?.value);
    state.subject = null;
    render();
  });
  rSelect.addEventListener("change", () => {
    updateTargetSNRs(snrSelect?.value);
    state.subject = null;
    render();
  });
  snrSelect?.addEventListener("change", () => {
    state.subject = null;
    render();
  });
  metricSelect.addEventListener("change", () => {
    state.metric = metricSelect.value;
    render();
  });
  clear.addEventListener("click", () => {
    state.subject = null;
    render();
  });
  render();
}
