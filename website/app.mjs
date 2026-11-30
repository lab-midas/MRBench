import { el, fetchJSON, svgEl } from "./dom.mjs";
import {
  experimentURL,
  parseRoute,
  validateRegistry,
  hasResults,
  resolveExperimentView,
  routeAnchorId,
} from "./registry.mjs";
import { validateRows } from "./stats.mjs";
import { mountQuantitative, QUANTITATIVE_MODULES } from "./experiments/quantitative.mjs";
import { renderNoiseDetails } from "./experiments/noise.mjs";
import { renderMistriggeringDetails } from "./experiments/mistriggering.mjs";
import { renderRespiratoryDetails } from "./experiments/respiratory.mjs";
import { renderScalingDetails } from "./experiments/scaling.mjs";
import { renderSyntheticKspaceDetails } from "./experiments/synthetic-kspace.mjs";
import { renderDatasetShiftDetails } from "./experiments/dataset-shift.mjs";
import { setupFacts, setupTable } from "./experiments/details.mjs";
import { mountMedia, validateMedia } from "./media.mjs";
import { renderProtocol } from "./protocol.mjs";
import { mountFramework } from "./framework.mjs";
import { mountLeaderboard } from "./leaderboard.mjs";
import { renderReleaseNotes, renderReleaseSummary } from "./releases.mjs";
import { FRAMEWORK, validateFramework } from "./framework-registry.mjs";
import { validateResources, renderResource } from "./resources.mjs";

const main = document.getElementById("application");
const tooltip = document.getElementById("tooltip");
document.querySelector(".skip-link").addEventListener("click", (event) => {
  event.preventDefault();
  main.focus();
  main.scrollIntoView();
});
const cache = new Map();
const OVERVIEW_TITLE = "MRBench: Benchmarking Foundation Models for MRI Reconstruction";
let registry;
let resources;
let renderedPage;
let request = 0;

function pageHeading(title, description, dimension) {
  const header = el("header", null, { class: "page-heading" });
  if (dimension) header.append(el("p", dimension, { class: "eyebrow" }));
  header.append(el("h1", title, { tabindex: "-1" }));
  if (description) header.append(el("p", description, { class: "intro" }));
  return header;
}
function sectionDivider() {
  return el("hr", null, { class: "section-divider" });
}
function renderCitation() {
  const paperURL = "https://arxiv.org/abs/2611.37405";
  const bibtex = String.raw`@misc{xu2026mrbench,
  title = {{MRBench}: Evaluating Robustness and Generalization of {MRI} Reconstruction Foundation Models in Cardiovascular {MR}},
  author = {Xu, Siying and Gatidis, Sergios and K{\"u}stner, Thomas},
  year = {2026},
  eprint = {2611.37405},
  archivePrefix = {arXiv},
  primaryClass = {eess.IV},
  url = {${paperURL}}
}`;
  const section = el("section", null, {
    class: "citation-card",
    "aria-labelledby": "citation-heading",
  });
  const heading = el("div", null, { class: "citation-header" });
  const copy = el("button", null, { type: "button", class: "citation-copy" });
  const icon = svgEl("svg", {
    width: "16", height: "16", viewBox: "0 0 24 24", fill: "none",
    stroke: "currentColor", "stroke-width": "1.8", "stroke-linecap": "round", "aria-hidden": "true",
  });
  icon.append(
    svgEl("rect", { x: "8", y: "8", width: "12", height: "12", rx: "2" }),
    svgEl("path", { d: "M16 4H6a2 2 0 0 0-2 2v10" }),
  );
  copy.append(icon, "Copy BibTeX");
  heading.append(el("h2", "Citation", { id: "citation-heading" }), copy);

  const code = el("pre");
  code.append(el("code", bibtex));
  const feedback = el("p", null, { class: "citation-feedback", role: "status" });
  copy.addEventListener("click", async () => {
    feedback.textContent = "";
    try {
      await navigator.clipboard.writeText(bibtex);
      feedback.textContent = "BibTeX copied to clipboard.";
    } catch {
      feedback.textContent = "Copy failed. Select the BibTeX above to copy it manually.";
    }
  });

  const source = el("p", "Siying Xu, Sergios Gatidis, Thomas Küstner. 2026. ", { class: "citation-source" });
  source.append(el("a", "arXiv:2611.37405 ↗", { href: paperURL, target: "_blank", rel: "noopener noreferrer" }));
  section.append(heading, el("p", "If you use MRBench in your research, please cite our work."), code, feedback, source);
  return section;
}
async function renderOverview() {
  const welcome = pageHeading(OVERVIEW_TITLE);
  welcome.classList.add("overview-heading");
  const message = el("p", null, { class: "intro welcome" });
  message.append(
    el("strong", "Welcome to MRBench!"),
    el("br"),
    "Explore how foundation models for MRI reconstruction perform across different acquisition conditions, signal representations, and imaging domains.",
  );
  welcome.append(message, renderReleaseSummary());
  main.append(welcome, sectionDivider());
  mountFramework(main);
  main.append(sectionDivider());
  const leaderboardReady = mountLeaderboard(main);
  const section = el("section", null, { "aria-labelledby": "experiments-heading" });
  section.append(el("h2", "Explore the experiments", { id: "experiments-heading" }));
  const table = el("table", null, { class: "experiment-table" });
  table.append(
    el("caption", "Evaluation dimensions, experiments and available results", { class: "sr-only" }),
  );
  const head = el("thead");
  const header = el("tr");
  for (const name of ["Experiments", "Description", "Results"])
    header.append(el("th", name, { scope: "col" }));
  head.append(header);
  table.append(head);
  for (const dimension of registry.dimensions) {
    const body = el("tbody", null, { class: `dimension dimension-${dimension.tone}` });
    const groupRow = el("tr", null, { class: "dimension-heading" });
    groupRow.append(
      el("th", dimension.name, {
        colspan: "3",
        scope: "rowgroup",
        id: `category-${dimension.id}`,
        tabindex: "-1",
      }),
    );
    body.append(groupRow);
    for (const entry of registry.experiments.filter((e) => e.dimension === dimension.id)) {
      const row = el("tr", null, { "data-experiment": entry.id });
      const name = el("th", null, { scope: "row" });
      const link = el("a", null, { href: experimentURL(entry.id), class: "experiment-name" });
      link.append(
        el("span", null, { class: "experiment-bullet", "aria-hidden": "true" }),
        document.createTextNode(entry.name),
      );
      name.append(link);
      const description = el("td", null, { class: "experiment-description" });
      if (entry.description || entry.setup.length)
        description.append(
          el("a", "Details →", {
            href: experimentURL(entry.id),
            "aria-label": `${entry.name}: details`,
          }),
        );
      const results = el("td", null, { class: "experiment-results" });
      if (hasResults(entry))
        results.append(
          el("a", "View results →", {
            href: experimentURL(entry.id, true),
            class: "results-link",
            "aria-label": `${entry.name}: view results`,
          }),
        );
      else results.append(el("span", "Coming soon", { class: "coming-soon" }));
      row.append(name, description, results);
      body.append(row);
    }
    table.append(body);
  }
  section.append(table);
  main.append(section, sectionDivider(), renderCitation());
  await leaderboardReady;
}
function renderSetup(root, experiment) {
  const references = experiment.references ?? [];
  function citedText(tag, text) {
    if (!references.length) return el(tag, text);
    const node = el(tag);
    for (const part of text.split(/\b/)) {
      const index = references.findIndex((reference) => reference.term === part);
      if (index === -1) {
        node.append(part);
        continue;
      }
      const reference = references[index];
      const number = index + 1;
      const marker = el("sup");
      marker.append(
        el("a", `[${number}]`, {
          class: "experiment-citation",
          href: experimentURL(experiment.id, "details", { reference: number }),
          "aria-label": `Reference ${number}: ${reference.term}`,
        }),
      );
      node.append(doiLink(part, reference.doi), marker);
    }
    return node;
  }

  const setup = el("section", null, { class: "setup", "aria-labelledby": "setup-heading" });
  setup.append(el("h2", "Experiment setup", { id: "setup-heading" }));
  setup.append(
    experiment.setup_format === "table"
      ? setupTable(experiment.setup, { renderText: citedText })
      : setupFacts(experiment.setup, citedText),
  );
  if (experiment.notes?.length) {
    const notes = el("div", null, { class: "setup-notes" });
    const list = el("ul");
    list.append(...experiment.notes.map((note) => citedText("li", note)));
    notes.append(el("h3", "Notes"), list);
    setup.append(notes);
  }
  root.append(setup);
}
function doiLink(label, doi) {
  return el("a", label, {
    href: `https://doi.org/${doi}`,
    target: "_blank",
    rel: "noopener noreferrer",
  });
}
function renderExperimentReferences(root, references) {
  if (!references?.length) return;
  const section = el("section", null, {
    class: "setup experiment-references",
    "aria-labelledby": "references-heading",
  });
  const list = el("ol", null, { class: "resource-references" });
  references.forEach(({ authors, title, publication, doi }, index) => {
    const item = el("li", `${authors}. `, {
      id: `experiment-reference-${index + 1}`,
      tabindex: "-1",
    });
    item.append(doiLink(title, doi), `. ${publication} DOI ${doi}.`);
    list.append(item);
  });
  section.append(el("h2", "References", { id: "references-heading" }), list);
  root.append(section);
}
async function metrics(sourceId) {
  if (!cache.has(sourceId)) {
    const source = registry.data_sources[sourceId];
    const pending = fetchJSON(source.metrics_path)
      .then((rows) => validateRows(rows, { conditionField: source.condition_field }))
      .then((rows) => {
        if (
          source.metric_protocol !== "cmrbench_recon_metrics_v2_subject_p995" ||
          rows[0].metric_protocol !== source.metric_protocol
        )
          throw new Error(
            "Add protocol-specific labels before publishing a different metrics protocol",
          );
        return rows;
      })
      .catch((error) => {
        cache.delete(sourceId);
        throw error;
      });
    cache.set(sourceId, pending);
  }
  return cache.get(sourceId);
}
async function renderExperiment(route, token) {
  const experiment = registry.experiments.find((e) => e.id === route.id);
  if (!experiment) {
    renderNotFound();
    return;
  }
  const view = resolveExperimentView(experiment, route.view);
  if (view !== route.view) history.replaceState(null, "", experimentURL(experiment.id, view));
  main.append(el("a", "← All experiments", { href: "#/overview", class: "back-link" }));
  const dimension = registry.dimensions.find((d) => d.id === experiment.dimension);
  main.append(pageHeading(experiment.name, null, dimension.name));
  main.dataset.experimentView = view;
  const selector = el("nav", null, { class: "experiment-nav", "aria-label": "Experiment views" });
  for (const [key, label] of [
    ["details", "Experiment details"],
    ["results", "Results"],
  ]) {
    const item =
      key === "results" && !hasResults(experiment)
        ? el("span", label, {
            class: "disabled",
            "aria-disabled": "true",
            title: "Results coming soon",
          })
        : el("a", label, {
            href: experimentURL(experiment.id, key, route.params),
            "data-view": key,
          });
    if (view === key) {
      item.classList.add("active");
      item.setAttribute("aria-current", "page");
    }
    selector.append(item);
  }
  main.append(selector);
  if (view === "details") {
    const objective = el("section", null, {
      class: "objective",
      "aria-labelledby": "objective-heading",
    });
    objective.append(
      el("h2", "Experiment objective", { id: "objective-heading" }),
      el("p", experiment.objective || experiment.description),
    );
    main.append(objective);
    if (experiment.id === "noise") renderNoiseDetails(main, experiment);
    else if (experiment.id === "mistriggering") renderMistriggeringDetails(main, experiment);
    else if (experiment.id === "respiratory") renderRespiratoryDetails(main, experiment);
    else if (experiment.id === "scaling") renderScalingDetails(main, experiment);
    else if (experiment.id === "synthetic-kspace") renderSyntheticKspaceDetails(main, experiment);
    else if (experiment.id === "dataset-shift") renderDatasetShiftDetails(main, experiment);
    else renderSetup(main, experiment);
    mountMedia(main, experiment.illustrations, "Experiment illustration", "illustrations");
    if (route.view === "results")
      main.append(el("p", "Results coming soon.", { class: "unavailable", role: "status" }));
    renderExperimentReferences(main, experiment.references);
    return;
  }
  const qualitative = document.createDocumentFragment();
  const updateQualitative = mountMedia(
    qualitative,
    experiment.qualitative,
    "Qualitative results",
    "qualitative",
    { showEmpty: experiment.quantitative.length > 0 },
  );
  for (const module of experiment.quantitative) {
    const loading = el("p", "Loading quantitative results…", { class: "loading", role: "status" });
    main.append(loading);
    try {
      const [rows, baselineRows] = await Promise.all([
        metrics(module.source),
        module.baseline ? metrics(module.baseline) : null,
      ]);
      if (token !== request) return;
      loading.remove();
      mountQuantitative(main, {
        module,
        source: registry.data_sources[module.source],
        rows,
        baselineRows,
        params: route.params,
        onSelection(selection) {
          updateQualitative?.(selection);
          const params = new URLSearchParams(selection);
          history.replaceState(null, "", experimentURL(experiment.id, "results", params));
          for (const link of selector.querySelectorAll("a[data-view]"))
            link.href = experimentURL(experiment.id, link.dataset.view, params);
        },
      });
    } catch (error) {
      if (token !== request) return;
      loading.remove();
      report(error, main);
    }
  }
  if (token !== request) return;
  main.append(qualitative);
}
function renderNotFound() {
  main.append(
    pageHeading(
      "Page not found",
      "This link does not identify a registered page or experiment category.",
    ),
    el("a", "← All experiments", { href: "#/overview", class: "back-link" }),
  );
}
function report(error, root = main) {
  root.append(
    el(
      "p",
      `Unable to load this view: ${error.message}. Check the data files and serve the website over HTTP.`,
      { class: "error", role: "alert" },
    ),
  );
}
async function navigate({ focus = true } = {}) {
  const token = ++request;
  tooltip.hidden = true;
  let route = parseRoute(location.hash);
  if (route.category && !registry.dimensions.some((d) => d.id === route.category))
    route = { page: "not-found" };
  main.classList.toggle("subpage", route.page !== "overview");
  main.dataset.page = route.page;
  // Keep the figure and matrix in place when only the selected category changes.
  const keepOverview = renderedPage === "overview" && route.page === "overview";
  if (!keepOverview) {
    main.replaceChildren();
    delete main.dataset.experimentView;
    window.scrollTo(0, 0);
  }
  if (route.page === "overview") {
    if (!keepOverview) await renderOverview();
  } else if (route.page === "release-notes") {
    renderReleaseNotes(main, pageHeading);
  } else if (route.page === "protocol") {
    renderProtocol(main, pageHeading);
  } else if (["dataset", "model"].includes(route.page)) {
    if (!renderResource(main, resources, route, pageHeading)) renderNotFound();
  } else if (route.page === "experiment") await renderExperiment(route, token);
  else renderNotFound();
  if (token !== request) return;
  renderedPage = route.page;
  const h1 = main.querySelector("h1");
  document.title =
    route.page === "overview"
      ? OVERVIEW_TITLE
      : `${h1?.textContent}${route.page === "experiment" ? ` — ${main.dataset.experimentView === "results" ? "Results" : "Experiment details"}` : ""} · MRBench`;
  const anchor = document.getElementById(routeAnchorId(route));
  if (focus) (anchor || h1)?.focus({ preventScroll: true });
  if (anchor) anchor.scrollIntoView({ behavior: focus ? "smooth" : "auto", block: "start" });
  else if (keepOverview) window.scrollTo({ top: 0, behavior: focus ? "smooth" : "auto" });
}
try {
  const [experimentsJSON, resourcesJSON] = await Promise.all([
    fetchJSON("data/experiments.json"),
    fetchJSON("data/resources.json"),
  ]);
  registry = validateRegistry(experimentsJSON);
  resources = validateResources(resourcesJSON);
  validateFramework(FRAMEWORK, resources, registry);
  for (const experiment of registry.experiments) {
    for (const module of experiment.quantitative)
      if (!QUANTITATIVE_MODULES[module.type])
        throw new Error(`Unregistered quantitative module: ${module.type}`);
    validateMedia(experiment.illustrations);
    validateMedia(experiment.qualitative);
  }
  await navigate({ focus: false });
  window.addEventListener("hashchange", () => navigate().catch((error) => report(error)));
  main.addEventListener("click", (event) => {
    const link = event.target.closest("a.framework-hotspot, a.experiment-citation");
    if (
      !link ||
      event.defaultPrevented ||
      event.button !== 0 ||
      event.metaKey ||
      event.ctrlKey ||
      event.shiftKey ||
      event.altKey
    )
      return;
    const destination = parseRoute(link.hash);
    // A repeated click has no hashchange event but should still scroll to its destination.
    if (routeAnchorId(destination) && link.hash === location.hash) {
      event.preventDefault();
      navigate().catch((error) => report(error));
    }
  });
  window.addEventListener(
    "scroll",
    () => {
      tooltip.hidden = true;
    },
    { passive: true },
  );
} catch (error) {
  main.replaceChildren();
  report(error);
}
