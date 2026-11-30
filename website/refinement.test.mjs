import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  experimentURL,
  parseRoute,
  resolveExperimentView,
  hasResults,
  routeAnchorId,
} from "./registry.mjs";
import { PROTOCOL } from "./protocol.mjs";
const registry = JSON.parse(readFileSync(new URL("./data/experiments.json", import.meta.url)));

test("Details and Results have independent shareable routes; old experiment URLs open Details", () => {
  for (const experiment of registry.experiments) {
    const details = parseRoute(experimentURL(experiment.id, "details"));
    const results = parseRoute(experimentURL(experiment.id, "results"));
    assert.equal(details.id, results.id);
    assert.equal(details.view, "details");
    assert.equal(results.view, "results");
    assert.notEqual(
      experimentURL(experiment.id, "details"),
      experimentURL(experiment.id, "results"),
    );
    assert.equal(parseRoute(`#/experiments/${experiment.id}`).view, "details");
    for (const view of ["details", "results"])
      assert.equal(
        new URL(experimentURL(experiment.id, view), "https://midas-tum.github.io/CMRBench/")
          .pathname,
        "/CMRBench/",
      );
  }
  assert.equal(parseRoute("#/experiments/acceleration?view=unknown").page, "not-found");
});
test("unpublished experiments cannot resolve a fabricated Results page", () => {
  for (const experiment of registry.experiments) {
    assert.equal(resolveExperimentView(experiment, "details"), "details");
    assert.equal(
      resolveExperimentView(experiment, "results"),
      hasResults(experiment) ? "results" : "details",
    );
  }
});
test("switching views preserves the selected acquisition and metric in the URL", () => {
  const filters = new URLSearchParams({
    view: "results",
    sampling: "kt_radial|cardiomm",
    R: "24",
    metric: "SSIM",
  });
  const details = parseRoute(experimentURL("sampling", "details", filters));
  const results = parseRoute(experimentURL(details.id, "results", details.params));
  assert.equal(details.view, "details");
  assert.equal(results.view, "results");
  for (const key of ["sampling", "R", "metric"])
    assert.equal(results.params.get(key), filters.get(key));
});
test("the VISTA citation links to its reference on the ACS details route", () => {
  const acs = registry.experiments.find((entry) => entry.id === "acs");
  assert.equal(acs.references.length, 1);
  assert.equal(acs.references[0].term, "VISTA");
  assert.equal(acs.references[0].doi, "10.1002/mrm.25507");
  const route = parseRoute(experimentURL(acs.id, "details", { reference: 1 }));
  assert.equal(routeAnchorId(route), "experiment-reference-1");
  assert.equal(routeAnchorId({ ...route, view: "results" }), null);
});
test("public entry branding changes without changing the Pages path or protocol identifiers", () => {
  const html = readFileSync(new URL("./index.html", import.meta.url), "utf8");
  assert.equal(
    html
      .match(/<title>([\s\S]*?)<\/title>/)[1]
      .replace(/\s+/g, " ")
      .trim(),
    "MRBench: Benchmarking Foundation Models for MRI Reconstruction",
  );
  assert.match(html, /aria-label="MRBench overview"/);
  assert.doesNotMatch(html, /CMRBench|<footer/);
  const protocolIds = new Set(Object.values(registry.data_sources).map((s) => s.metric_protocol));
  assert.deepEqual([...protocolIds], ["cmrbench_recon_metrics_v2_subject_p995"]);
});
test("the public scientific reference includes accessible equations without development-version labels", () => {
  assert.deepEqual(
    PROTOCOL.map((section) => section.id),
    ["normalization", "nrmse", "psnr", "ssim"],
  );
  for (const section of PROTOCOL)
    for (const equation of [...section.equations, ...(section.constants ? [section.constants] : [])]) {
      assert.ok(equation.label.length > 20);
      assert.ok(equation.math || equation.parts?.length);
    }
  const prose = PROTOCOL.flatMap(({ description, note }) => [description, note]).join(" ");
  assert.doesNotMatch(prose, /Metrics v[12]|CMRBench/);
  assert.match(prose, /99.5th percentile/);
  assert.match(prose, /data range of L = 1/);
  assert.deepEqual(
    PROTOCOL.find(({ id }) => id === "ssim").settings.map(({ label, text }) => [label, text]),
    [
      ["Window size", "7 × 7"],
      ["Window weighting", "Uniform"],
      ["Data range", "1"],
      ["Covariance", "Sample covariance"],
      ["Constants", "K₁ = 0.01, K₂ = 0.03"],
    ],
  );
});

test("the shared header contains the home logo and secure Paper and GitHub links", () => {
  const html = readFileSync(new URL("./index.html", import.meta.url), "utf8");
  const header = html.match(/<header class="masthead">([\s\S]*?)<\/header>/)[1];
  assert.equal((header.match(/<a\b/g) || []).length, 3);
  assert.match(header, /class="brand" href="#\/overview" aria-label="MRBench overview"/);
  assert.match(
    header,
    /<span class="brand-mark" aria-hidden="true">M<\/span><span>MRBench<\/span>/,
  );
  const github = header.match(/<a\b[^>]*class="github-link"[\s\S]*?<\/a\s*>/)[0];
  assert.match(github, /href="https:\/\/github.com\/lab-midas\/MRBench"/);
  assert.match(github, /target="_blank"/);
  assert.match(github, /rel="noopener noreferrer"/);
  assert.match(github, />GitHub ↗<\/a\s*>/);
  const paper = header.match(/<a\b[^>]*class="paper-link"[\s\S]*?<\/a\s*>/)[0];
  assert.match(paper, /href="https:\/\/arxiv\.org\/abs\/2611\.37405"/);
  assert.match(paper, /target="_blank"/);
  assert.match(paper, /rel="noopener noreferrer"/);
  assert.match(paper, />Paper ↗<\/a\s*>/);
  assert.doesNotMatch(header, /<nav\b|data-page=|>Overview<|>Protocol</);
});

test("Protocol presentation separates preprocessing from metrics and preserves the metrics route", () => {
  const source = readFileSync(new URL("./protocol.mjs", import.meta.url), "utf8");
  assert.match(source, /"Evaluation Metrics & Protocol"/);
  assert.deepEqual(
    [...source.matchAll(/section\(\s*"([^"]+)",\s*"([a-z-]+)"/g)].map((match) => match.slice(1)),
    [
      ["Image preprocessing", "image-preprocessing"],
      ["Quantitative metrics", "metric-definitions"],
      ["Statistical aggregation", "statistical-aggregation"],
      ["Evaluation protocol", "evaluation-protocol"],
    ],
  );
  assert.deepEqual(parseRoute("#/protocol"), { page: "protocol" });
  assert.deepEqual(parseRoute("#/protocol?section=metrics"), {
    page: "protocol",
    section: "metrics",
  });
});
