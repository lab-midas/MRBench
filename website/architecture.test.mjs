import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { availability, experimentURL, parseRoute, validateRegistry } from "./registry.mjs";
import { MODEL_COLORS, modelLabel } from "./models.mjs";
import { initialSelection, selectCondition, patterns } from "./experiments/conditions.mjs";
import { hasPublishedMedia, validateMedia } from "./media.mjs";
import "./refinement.test.mjs";
import "./framework.test.mjs";
import "./leaderboard.test.mjs";
const registry = JSON.parse(readFileSync(new URL("./data/experiments.json", import.meta.url)));
const rows = JSON.parse(readFileSync(new URL("./data/main_metrics.json", import.meta.url)));

test("registry separates published results from planned evaluations", () => {
  validateRegistry(registry);
  assert.equal(registry.dimensions.length, 3);
  assert.equal(registry.experiments.length, 9);
  const acceleration = registry.experiments.find((entry) => entry.id === "acceleration");
  assert.equal(
    acceleration.objective,
    "Evaluate model robustness to increasing acceleration factors.",
  );
  assert.equal(acceleration.setup_format, "table");
  assert.deepEqual(
    acceleration.setup.map((row) => row.label),
    ["Acceleration factors", "Sampling patterns", "Evaluation dataset"],
  );
  assert.equal(acceleration.notes.length, 2);
  assert.match(acceleration.notes[0], /nominal acceleration.*R_net.*receive the nominal R/);
  assert.match(acceleration.notes[1], /ACS width of 20/);
  assert.deepEqual(
    registry.experiments.filter((e) => e.status === "published").map((e) => e.id),
    ["acceleration", "sampling", "acs", "noise", "mistriggering", "respiratory", "scaling", "synthetic-kspace", "dataset-shift"],
  );
  for (const entry of registry.experiments) {
    if (entry.status === "planned") {
      assert.equal(availability(entry), "Planned");
      assert.deepEqual(entry.sources, []);
      assert.deepEqual(entry.quantitative, []);
    }
    assert.equal(hasPublishedMedia(entry.illustrations), false);
    assert.equal(Boolean(entry.quantitative.length || hasPublishedMedia(entry.qualitative)), entry.status === "published");
    assert.equal(parseRoute(experimentURL(entry.id)).id, entry.id);
  }
  for (const source of Object.values(registry.data_sources)) {
    const fields = ["metrics_path", "csv_path"];
    if (source.audit_path !== undefined) fields.push("audit_path");
    for (const field of fields) {
      assert.ok(!source[field].startsWith("/"), "Paths must preserve the Pages project prefix");
      assert.ok(existsSync(new URL(source[field], import.meta.url)));
    }
  }
});
test("registry rejects inconsistent availability, duplicates and unlinked sources", () => {
  const mutate = (fn) => {
    const copy = structuredClone(registry);
    fn(copy);
    return copy;
  };
  assert.throws(
    () =>
      validateRegistry(
        mutate((r) => {
          r.experiments.find((entry) => entry.id === "dataset-shift").status = "planned";
        }),
      ),
    /availability/,
  );
  assert.throws(
    () =>
      validateRegistry(
        mutate((r) => {
          r.experiments[1].id = "acceleration";
        }),
      ),
    /duplicate/,
  );
  assert.throws(
    () =>
      validateRegistry(
        mutate((r) => {
          r.experiments[0].sources = [];
        }),
      ),
    /Unlinked/,
  );
});
test("hash routes and result links work beneath the GitHub Pages project path", () => {
  assert.equal(parseRoute("").page, "overview");
  assert.equal(parseRoute("#/overview").page, "overview");
  assert.equal(parseRoute("#/release-notes").page, "release-notes");
  assert.equal(parseRoute("#/protocol").page, "protocol");
  assert.equal(parseRoute("#/experiments/unknown").page, "experiment");
  assert.equal(parseRoute("#/experiments/acceleration/extra").page, "not-found");
  const route = parseRoute(experimentURL("sampling", true) + "&R=16&metric=SSIM");
  assert.equal(route.id, "sampling");
  assert.equal(route.params.get("view"), "results");
  assert.equal(route.params.get("R"), "16");
  assert.equal(route.params.get("metric"), "SSIM");
  const url = new URL(experimentURL("acceleration", true), "https://midas-tum.github.io/CMRBench/");
  assert.equal(url.pathname, "/CMRBench/");
});
test("filters select existing conditions and restore safe defaults for invalid links", () => {
  const params = new URLSearchParams({ sampling: "kt_gaussian|cardiomm", R: "24", metric: "PSNR" });
  const selected = initialSelection(rows, params);
  const group = selectCondition(rows, selected.sampling, selected.acceleration);
  assert.equal(group.length, 195);
  assert.ok(group.every((r) => r.sampling === "kt_gaussian" && r.requested_R === 24));
  assert.equal(selected.metric, "PSNR");
  assert.equal(patterns(rows).length, 3);
  const fallback = initialSelection(
    rows,
    new URLSearchParams("sampling=vista&R=999&metric=runtime_sec"),
  );
  assert.equal(fallback.metric, "NRMSE");
  assert.equal(fallback.acceleration, 8);
  assert.equal(selectCondition(rows, fallback.sampling, fallback.acceleration).length, 195);
});
test("manuscript model colors and published variant labels are centralized", () => {
  assert.deepEqual(MODEL_COLORS, { SDUM: "#446d9d", CardioMM: "#c77853", RAM: "#208977" });
  assert.equal(modelLabel("SDUM", rows), "SDUM Base");
  assert.equal(modelLabel("RAM", rows), "RAM DeepInv");
  assert.equal(modelLabel("CardioMM", rows), "CardioMM");
});
function assertFrameStrip(panel, { width, height, frames }) {
  const png = readFileSync(new URL(panel.src, import.meta.url));
  assert.equal(png.subarray(0, 8).toString("hex"), "89504e470d0a1a0a");
  assert.equal(png.readUInt32BE(16), width);
  assert.equal(png.readUInt32BE(20), (panel.height ?? height) * frames);
}
test("filter-linked cine panels match published conditions and have complete frame strips", () => {
  for (const experiment of registry.experiments.filter((entry) =>
    entry.qualitative.some((collection) => collection.followFilters),
  )) {
    const [collection] = validateMedia(experiment.qualitative);
    assert.equal(collection.followFilters, true);
    assert.ok(collection.conditions.length > 0);
    for (const condition of collection.conditions) {
      assert.ok(selectCondition(rows, condition.sampling, condition.acceleration).length > 0);
      if (collection.layout !== "paired") {
        assert.deepEqual(
          condition.panels.map((panel) => panel.label),
          ["Reference", "SDUM (Base)", "CardioMM", "RAM"],
        );
      }
      for (const panel of condition.panels) assertFrameStrip(panel, collection.playback);
    }
  }
});
test("Magnitude-derived cine pairs reuse acceleration panels across all nine conditions", () => {
  const magnitude = registry.experiments.find((entry) => entry.id === "synthetic-kspace");
  const acceleration = registry.experiments.find((entry) => entry.id === "acceleration");
  const [comparison] = validateMedia(magnitude.qualitative);
  const [original] = acceleration.qualitative;
  assert.equal(comparison.layout, "paired");
  assert.equal(comparison.followFilters, true);
  assert.equal(comparison.unavailableMessage, "Coming soon");
  assert.deepEqual(comparison.playback, original.playback);
  assert.deepEqual(
    comparison.conditions.map(({ sampling, acceleration }) => [sampling, acceleration]),
    ["kt_uniform", "kt_gaussian", "kt_radial"].flatMap((pattern) =>
      [8, 16, 24].map((factor) => [`${pattern}|cardiomm`, factor]),
    ),
  );
  for (const condition of comparison.conditions) {
    const baseline = original.conditions.find(
      (entry) => entry.sampling === condition.sampling && entry.acceleration === condition.acceleration,
    );
    const originals = baseline.panels.filter((panel) => panel.model);
    assert.equal(condition.panels.length, originals.length * 2);
    for (const [index, panel] of originals.entries()) {
      const [base, synthetic] = condition.panels.slice(index * 2, index * 2 + 2);
      assert.deepEqual([base.model, synthetic.model], [panel.model, panel.model]);
      assert.deepEqual([base.label, synthetic.label], ["Original k-space", "Magnitude-derived k-space"]);
      assert.equal(base.src, panel.src);
      assert.equal(synthetic.src, base.src.replace("/acceleration/", "/magnitude/"));
    }
  }
});
test("ACS publishes both cine comparisons and preserves their recorded inference failures", () => {
  const acs = registry.experiments.find((entry) => entry.id === "acs");
  assert.equal(availability(acs), "Qualitative results");
  assert.deepEqual(acs.quantitative, []);
  assert.equal(acs.qualitative.length, 2);
  const [controlled, vista] = validateMedia(acs.qualitative);
  assert.equal(controlled.title, "Controlled ACS reduction");
  assert.equal(controlled.comparisonTitle, "Cardiac cine comparison");
  assert.equal(controlled.samplingLabel, "kt-uniform");
  assert.equal(controlled.targetNetAcceleration, 6);
  assert.equal(controlled.layout, "matrix");
  assert.equal(controlled.standalone, true);
  assert.equal(controlled.reference.role, "reference");
  assert.ok(!controlled.reference.hidden);
  assertFrameStrip(controlled.reference, controlled.playback);
  assert.deepEqual(
    controlled.conditions.map((condition) => condition.label),
    ["ACS = 20 lines", "ACS = 15 lines", "ACS = 10 lines", "ACS = 5 lines", "ACS = 1 line"],
  );
  assert.deepEqual(
    controlled.conditions.map((condition) => condition.netAcceleration),
    [5.92, 5.95, 5.77, 6.06, 5.94],
  );
  assert.equal(vista.title, "VISTA sampling");
  assert.equal(vista.standalone, true);
  assert.equal(vista.layout, "matrix");
  assert.equal(vista.reference.label, "Reference");
  assert.ok(!vista.reference.hidden);
  assertFrameStrip(vista.reference, vista.playback);
  assert.deepEqual(
    vista.conditions.map(({ label, netAcceleration }) => [label, netAcceleration]),
    [["VISTA", 7.91], ["VISTA+ACS=20", 4.57]],
  );

  const failures = [];
  for (const collection of [controlled, vista]) {
    for (const condition of collection.conditions) {
      assert.deepEqual(
        condition.panels.map((panel) => panel.label),
        ["Sampling mask", "Zero-filled", "SDUM", "CardioMM", "RAM"],
      );
      for (const panel of condition.panels) {
        if (panel.failure) failures.push([collection.id, condition.id, panel.label, panel.failure]);
        else assertFrameStrip(panel, collection.playback);
      }
    }
  }
  assert.deepEqual(failures, [
    ["controlled-acs-reduction", "acs-1", "SDUM", "Inference failed"],
    ["vista-sampling", "no-acs", "SDUM", "Inference failed"],
    ["vista-sampling", "no-acs", "CardioMM", "Inference failed"],
  ]);
});
for (const [id, expectedLabels] of [
  ["noise", ["No added noise", "35 dB", "30 dB", "25 dB"]],
  ["mistriggering", ["0% (No added motion)", "10%", "20%", "30%"]],
  ["respiratory", ["0 px (No added motion)", "2 px", "5 px", "10 px"]],
]) {
  test(`${id} publishes the baseline and three levels in one synchronized comparison`, () => {
    const experiment = registry.experiments.find((entry) => entry.id === id);
    assert.equal(availability(experiment), "Quantitative & qualitative");
    const collections = validateMedia(experiment.qualitative);
    assert.equal(collections.length, 1);
    const [collection] = collections;
    assert.equal(collection.layout, "matrix");
    assert.ok(!collection.followFilters);
    assert.equal(collection.reference.label, "Reference");
    assertFrameStrip(collection.reference, collection.playback);
    assert.deepEqual(
      collection.conditions.map((condition) => condition.label),
      expectedLabels,
    );
    for (const condition of collection.conditions) {
      assert.deepEqual(
        condition.panels.map((panel) => panel.label),
        ["Zero-filled", "SDUM", "CardioMM", "RAM"],
      );
      for (const panel of condition.panels) assertFrameStrip(panel, collection.playback);
    }
  });
}
test("Global scaling publishes a cine matrix with two shared panels followed by one fastMRI figure", () => {
  const scaling = registry.experiments.find((entry) => entry.id === "scaling");
  assert.equal(availability(scaling), "Qualitative results");
  assert.deepEqual(scaling.quantitative, []);
  const collections = validateMedia(scaling.qualitative);
  assert.equal(collections.length, 2);
  const [cine, fastMRI] = collections;
  assert.equal(cine.title, "In-house cardiac cine");
  assert.equal(cine.layout, "matrix");
  assert.equal(cine.standalone, true);
  assert.deepEqual(cine.conditions.map(({ label }) => label), [
    "α = 0.01", "α = 0.1", "α = 1", "α = 10", "α = 100",
  ]);
  assert.deepEqual(cine.sharedPanels.map(({ label }) => label), ["Reference", "Zero-filled"]);
  for (const panel of cine.sharedPanels) assertFrameStrip(panel, cine.playback);
  for (const condition of cine.conditions) {
    assert.deepEqual(condition.panels.map(({ label }) => label), ["SDUM", "CardioMM", "RAM"]);
    for (const panel of condition.panels) assertFrameStrip(panel, cine.playback);
  }
  assert.equal(fastMRI.title, "Additional experiment on fastMRI");
  assert.equal(fastMRI.standalone, true);
  assert.equal(fastMRI.playback, undefined);
  assert.equal(fastMRI.conditions.length, 1);
  assert.equal(fastMRI.conditions[0].panels.length, 1);
  const [panel] = fastMRI.conditions[0].panels;
  assert.match(panel.src, /result_fastMRI_ram_scaling\.png$/);
  assert.ok(existsSync(new URL(panel.src, import.meta.url)));
});
test("Dataset shift groups the cine views by playback control and publishes static fastMRI panels", () => {
  const experiment = registry.experiments.find((entry) => entry.id === "dataset-shift");
  assert.equal(availability(experiment), "Qualitative results");
  assert.deepEqual(experiment.quantitative, []);
  const collections = validateMedia(experiment.qualitative);
  assert.deepEqual(
    collections.map(({ id, playback, conditions }) => [
      id, Boolean(playback), conditions.map(({ label, netAcceleration }) => [label, netAcceleration]),
    ]),
    [
      ["inhouse-sax", true, [["SAX", 4.25]]],
      ["cmrxrecon-sax", true, [["SAX", 4.71]]],
      ["cmrxrecon-lax", true, [["2CH", 4.36], ["3CH", 4.36], ["4CH", 4.36]]],
      ["fastmri-static", false, [["fastMRI knee", 5.25], ["fastMRI brain", 5.25]]],
    ],
  );
  for (const { layout, playback, conditions } of collections) {
    assert.equal(layout, "matrix");
    for (const { panels } of conditions) {
      assert.deepEqual(panels.map(({ label }) => label), ["Reference", "Zero-filled", "SDUM", "CardioMM", "RAM"]);
      for (const panel of panels) {
        if (playback) assertFrameStrip(panel, playback);
        else {
          assert.match(panel.src, /\/fastmri-(knee|brain)\/[a-z-]+\.png$/);
          assert.ok(existsSync(new URL(panel.src, import.meta.url)));
        }
      }
    }
  }
});
test("optional media accept condition-specific PNG comparisons and reject raw arrays", () => {
  assert.equal(hasPublishedMedia([]), false);
  const collection = [
    {
      id: "example",
      title: "Comparison",
      conditions: [
        {
          id: "r8",
          label: "Nominal R8",
          panels: [
            {
              role: "reference",
              label: "Reference",
              src: "assets/experiments/noise/reference.png",
              alt: "Description of the reference frame",
            },
          ],
        },
      ],
    },
  ];
  assert.equal(hasPublishedMedia(collection), true);
  validateMedia(collection);
  const raw = structuredClone(collection);
  raw[0].conditions[0].panels[0].src = "private/coil_data.npy";
  assert.throws(() => validateMedia(raw), /PNG/);
});
