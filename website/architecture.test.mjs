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
    ["acceleration", "sampling", "acs", "noise"],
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
          r.experiments.find((entry) => entry.id === "mistriggering").status = "published";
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
      assert.deepEqual(
        condition.panels.map((panel) => panel.label),
        ["Reference", "SDUM (Base)", "CardioMM", "RAM"],
      );
      for (const panel of condition.panels) assertFrameStrip(panel, collection.playback);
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
test("Noise publishes a synchronized comparison for its three target SNRs", () => {
  const noise = registry.experiments.find((entry) => entry.id === "noise");
  assert.equal(availability(noise), "Quantitative & qualitative");
  const [collection] = validateMedia(noise.qualitative);
  assert.equal(collection.layout, "matrix");
  assert.ok(!collection.followFilters);
  assert.equal(collection.reference.label, "Reference");
  assertFrameStrip(collection.reference, collection.playback);
  assert.deepEqual(
    collection.conditions.map((condition) => condition.label),
    noise.noise_levels.map(({ snr_db }) => `${snr_db} dB`),
  );
  for (const condition of collection.conditions) {
    assert.deepEqual(
      condition.panels.map((panel) => panel.label),
      ["Zero-filled", "SDUM", "CardioMM", "RAM"],
    );
    for (const panel of condition.panels) assertFrameStrip(panel, collection.playback);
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
