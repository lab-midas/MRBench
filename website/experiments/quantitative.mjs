import { el } from "../dom.mjs";
import { describe, pairRepresentations } from "../stats.mjs";
import { modelColor, modelLabel, modelNames } from "../models.mjs";
import { createCharts } from "../charts.mjs";
import { acceleration } from "./acceleration.mjs";
import { noise } from "./noise.mjs";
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
export const QUANTITATIVE_MODULES = Object.freeze({
  acceleration,
  sampling,
  noise,
  representation: {
    title: "Paired change",
    container: "paired-change",
    caption: "Synthetic minus original for each subject and model. Negative NRMSE changes and positive PSNR or SSIM changes favor synthetic k-space.",
    paired: true,
  },
  mistriggering: {
    title: "Across mistriggering fractions",
    container: "mistriggering-comparison",
    caption: "Mean ± SD at each fraction of sampled k-space lines affected by mistriggering.",
    level: {
      param: "fraction",
      label: "Mistriggering fraction",
      axisTitle: "Mistriggering fraction (%)",
      format: (value) => `${Number((100 * value).toFixed(4))}%`,
    },
  },
  respiratory: {
    title: "Across respiratory amplitudes",
    container: "respiratory-comparison",
    caption: "Mean ± SD at each simulated respiratory motion amplitude.",
    level: {
      param: "amplitude",
      label: "Respiratory amplitude",
      axisTitle: "Respiratory amplitude (px)",
      format: (value) => `${value} px`,
    },
    context: (row) => `Respiratory cycles = ${row.respiratory_cycles}`,
  },
});

export function sweepLevels(rows, field, { descending = false } = {}) {
  return [...new Set(rows.map((row) => row[field]))].sort(
    (a, b) => descending ? b - a : a - b,
  );
}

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

export function mountQuantitative(root, { module, source, rows, baselineRows, params, onSelection }) {
  const definition = QUANTITATIVE_MODULES[module.type];
  if (!definition) throw new Error(`Unsupported quantitative module: ${module.type}`);
  const level = definition.level;
  const paired = definition.paired ? pairRepresentations(baselineRows, rows) : null;
  const levelField = source.condition_field;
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
  downloads.append(el("a", paired ? "Download paired data (CSV)" : "Download data (CSV)", {
    href: source.csv_path, download: "",
  }));
  heading.append(downloads);
  section.append(heading);
  const controls = el("div", null, { class: level || paired ? "controls controls-sweep" : "controls" });
  const { id, label } = source.dataset;
  if (!level && !paired) controls.append(filter("results-dataset", "Dataset", [[id, label]], id));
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
  const levelFilter = level ? filter(`sweep-${level.param}`, level.label, [], "") : null;
  if (levelFilter) {
    samplingFilter.hidden = patterns(rows).length === 1;
    rFilter.hidden = accelerations(rows).length === 1;
    controls.append(levelFilter);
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
    paired ? "Original vs. magnitude-derived" : "Subject distribution",
    "distribution",
    paired
      ? "Both inputs use the same subjects. Boxes show medians and interquartile ranges. Select a dot to highlight that subject across both plots."
      : "Dots: subjects. Box: median and interquartile range; whiskers: observed range.\nSelect a dot to highlight that subject across models.",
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
  const levelSelect = levelFilter?.querySelector("select");
  const charts = createCharts(state, render);
  if (levelSelect) updateLevels(params.get(level.param));

  function acquisitionRows() {
    return selectCondition(rows, samplingSelect.value, rSelect.value);
  }

  function updateLevels(preferred) {
    if (!levelSelect) return;
    const levels = sweepLevels(acquisitionRows(), levelField, level);
    levelSelect.replaceChildren(...levels.map((value) => el("option", level.format(value), { value })));
    if (preferred != null && levels.includes(Number(preferred)))
      levelSelect.value = String(Number(preferred));
  }

  function render() {
    const acquisition = acquisitionRows();
    const value = levelSelect ? Number(levelSelect.value) : null;
    const current = levelSelect ? acquisition.filter((row) => row[levelField] === value) : acquisition;
    if (!current.length) throw new Error("No results for the selected condition");
    const actualStats = describe([
      ...new Map(current.map((r) => [r.subject, r.actual_R])).values(),
    ]);
    const first = current[0];
    const median = actualStats.median.toFixed(2);
    const min = actualStats.min.toFixed(2);
    const max = actualStats.max.toFixed(2);
    const actualR = `Actual R: median ${median} (range ${min}~${max}), ACS=${first.ncalib}`;
    actual.textContent = level
      ? [
          label,
          samplingFilter.hidden && resultPatternLabel(samplingSelect.value),
          rFilter.hidden && `Nominal R = ${rSelect.value}`,
          actualR,
          definition.context?.(first),
        ].filter(Boolean).join(", ")
      : actualR;
    if (paired) {
      const matched = actualStats.n;
      const original = selectCondition(baselineRows, samplingSelect.value, rSelect.value);
      const total = new Set(original.map((row) => row.subject)).size;
      const coverage = matched === total ? `${matched} matched subjects`
        : `${matched} of ${total} matched subjects (${total - matched} without eligible synthetic results)`;
      actual.textContent = `${label}, ${actualR}, ${coverage}`;
    }
    direction.textContent = `${state.metric}${state.metric === "PSNR" ? " (dB)" : ""}, ${state.metric === "NRMSE" ? "Lower" : "Higher"} is better`;
    if (paired) {
      charts.representationComparison(current, paired, definition.container);
    } else {
      charts.distribution(current);
    }
    if (level) {
      const position = (value) => level.descending ? -value : value;
      charts.comparisonLineChart({
        container: definition.container,
        labelText: `${state.metric} mean and subject SD ${definition.title.replace(/^Across /, "across ")}`,
        axisTitle: level.axisTitle,
        ticks: sweepLevels(acquisition, levelField, level).map((value) => ({
          position: position(value),
          label: level.format(value),
        })),
        selected: position(value),
        rows: acquisition,
        positionOf: (row) => position(row[levelField]),
      });
    } else if (!paired) {
      definition.draw(charts);
    }
    selected.textContent = state.subject
      ? `Highlighted subject: ${state.subject}`
      : "No subject selected.";
    clear.hidden = !state.subject;
    onSelection({
      sampling: samplingSelect.value,
      R: rSelect.value,
      metric: state.metric,
      ...(levelSelect ? { [level.param]: levelSelect.value } : {}),
    });
  }
  samplingSelect.addEventListener("change", () => {
    const oldR = Number(rSelect.value);
    const rs = accelerations(rows, samplingSelect.value);
    rSelect.replaceChildren(...rs.map((r) => el("option", `R = ${r}`, { value: r })));
    if (rs.includes(oldR)) rSelect.value = String(oldR);
    updateLevels(levelSelect?.value);
    state.subject = null;
    render();
  });
  rSelect.addEventListener("change", () => {
    updateLevels(levelSelect?.value);
    state.subject = null;
    render();
  });
  levelSelect?.addEventListener("change", () => {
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
