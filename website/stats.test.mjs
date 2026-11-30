import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, pairRepresentations, pairRows, validateRows, summarize } from "./stats.mjs";
import { QUANTITATIVE_MODULES, sweepLevels } from "./experiments/quantitative.mjs";
const rows = JSON.parse(readFileSync(new URL("./data/main_metrics.json", import.meta.url)));
test("published main table is finite, unique, paired and mask-matched", () => {
  validateRows(rows);
  assert.equal(rows.length, 1755);
  assert.equal(new Set(rows.map((r) => r.subject)).size, 65);
  const groups = new Map();
  for (const r of rows) {
    const key = `${r.model}|${r.sampling}|${r.requested_R}`;
    if (!groups.has(key)) groups.set(key, new Set());
    groups.get(key).add(r.subject);
  }
  assert.equal(groups.size, 27);
  for (const group of groups.values()) assert.equal(group.size, 65);
});
test("noise endpoints retain all 65 matched cases per model and target SNR", () => {
  const noiseRows = JSON.parse(readFileSync(new URL("./data/noise_metrics.json", import.meta.url)));
  const options = { conditionField: "noise_snr_db" };
  validateRows(noiseRows, options);
  assert.throws(() => validateRows([noiseRows[0], noiseRows[0]], options), /Duplicate/);
  assert.throws(
    () => validateRows([{ ...noiseRows[0], noise_snr_db: null }], options),
    /Invalid noise_snr_db/,
  );
  assert.equal(noiseRows.length, 585);
  const snrs = sweepLevels(noiseRows, options.conditionField, QUANTITATIVE_MODULES.noise.level);
  assert.deepEqual(snrs, [35, 30, 25]);
  assert.ok(noiseRows.every((r) => r.sampling === "kt_uniform" && r.requested_R === 8));
  const cohort = [...new Set(rows.map((row) => row.subject))].sort();
  for (const snr of snrs) {
    for (const model of ["SDUM", "CardioMM", "RAM"]) {
      const group = noiseRows.filter((r) => r.model === model && r.noise_snr_db === snr);
      assert.deepEqual(group.map((r) => r.subject).sort(), cohort);
    }
  }
});
for (const [id, conditionField, expectedLevels, expectedLabels] of [
  ["mistriggering", "mistrigger_fraction", [0.1, 0.2, 0.3], ["10%", "20%", "30%"]],
  ["respiratory", "respiratory_amplitude_px", [2, 5, 10], ["2 px", "5 px", "10 px"]],
]) {
  test(`${id} publishes matching CSV and JSON for all models and 65 cases at each level`, () => {
    const registry = JSON.parse(readFileSync(new URL("./data/experiments.json", import.meta.url)));
    const [module] = registry.experiments.find((experiment) => experiment.id === id).quantitative;
    const source = registry.data_sources[module.source];
    assert.equal(source.condition_field, conditionField);
    const motionRows = JSON.parse(readFileSync(new URL(source.metrics_path, import.meta.url)));
    validateRows(motionRows, { conditionField });
    assert.equal(motionRows.length, 585);
    const { level } = QUANTITATIVE_MODULES[module.type];
    const levels = sweepLevels(motionRows, conditionField, level);
    assert.deepEqual(levels, expectedLevels);
    assert.deepEqual(levels.map(level.format), expectedLabels);
    assert.ok(motionRows.every((row) =>
      row.experiment_id === id && row.sampling === "kt_uniform" && row.requested_R === 8 &&
      row.ncalib === 20 && (id !== "respiratory" || row.respiratory_cycles === 4)
    ));
    const cohort = [...new Set(rows.map((row) => row.subject))].sort();
    for (const value of levels) {
      for (const model of ["SDUM", "CardioMM", "RAM"]) {
        const group = motionRows.filter((row) => row.model === model && row[conditionField] === value);
        assert.deepEqual(group.map((row) => row.subject).sort(), cohort);
      }
    }
    const [header, ...lines] = readFileSync(new URL(source.csv_path, import.meta.url), "utf8")
      .trimEnd().split(/\r?\n/);
    const fields = header.split(",");
    assert.equal(lines.length, motionRows.length);
    for (const [index, line] of lines.entries()) {
      const row = motionRows[index];
      const values = line.split(",");
      assert.equal(values.length, fields.length);
      for (const [column, field] of fields.entries()) {
        const value = typeof row[field] === "number" ? Number(values[column]) : values[column];
        assert.equal(value, row[field], field);
      }
    }
  });
}
test("subject summaries use sample SD and interpolated quantiles", () => {
  const result = describe([1, 2, 3, 4]);
  assert.equal(result.mean, 2.5);
  assert.ok(Math.abs(result.sd - Math.sqrt(5 / 3)) < 1e-12);
  assert.equal(result.median, 2.5);
  assert.equal(result.q1, 1.75);
  assert.equal(result.q3, 3.25);
});
test("magnitude results use the same cases and masks for both inputs and all models", () => {
  const synthetic = JSON.parse(readFileSync(new URL("./data/magnitude_metrics.json", import.meta.url)));
  validateRows(synthetic);
  const baseline = pairRepresentations(rows, synthetic);
  assert.equal(baseline.size, 1695);
  assert.throws(
    () => pairRepresentations(rows, [{ ...synthetic[0], binary_mask_sha256: "different" }]),
    /unmatched conditions/,
  );
  for (const sampling of ["kt_uniform", "kt_gaussian", "kt_radial"]) {
    for (const r of [8, 16, 24]) {
      const selected = synthetic.filter((row) => row.sampling === sampling && row.requested_R === r);
      const matched = new Set(selected.map((row) => row.subject));
      const expected = sampling === "kt_radial" ? (r === 8 ? 59 : 58) : 65;
      assert.equal(matched.size, expected);
      assert.equal(selected.length, 3 * expected);
      for (const model of ["SDUM", "CardioMM", "RAM"]) {
        assert.deepEqual(new Set(selected.filter((row) => row.model === model).map((row) => row.subject)), matched);
      }
    }
  }
  const [header, ...lines] = readFileSync(new URL("./data/magnitude_comparison.csv", import.meta.url), "utf8")
    .trimEnd().split(/\r?\n/);
  const columns = header.split(",");
  assert.equal(lines.length, synthetic.length);
  for (const [index, line] of lines.entries()) {
    const exported = Object.fromEntries(line.split(",").map((value, column) => [columns[column], value]));
    const row = synthetic[index];
    const original = baseline.get(row);
    assert.equal(exported.subject, row.subject);
    assert.equal(exported.model, row.model);
    assert.equal(exported.sampling, row.sampling);
    assert.equal(Number(exported.requested_R), row.requested_R);
    for (const metric of ["NRMSE", "PSNR", "SSIM"]) {
      assert.equal(Number(exported[`original_${metric}`]), original[metric]);
      assert.equal(Number(exported[`synthetic_${metric}`]), row[metric]);
    }
  }
});
test("pairing joins subject identifiers rather than row order", () => {
  const group = rows.filter((r) => r.sampling === "kt_uniform" && r.requested_R === 8);
  const pairs = pairRows([...group].reverse(), "SDUM", "RAM");
  assert.equal(pairs.length, 65);
  for (const pair of pairs) {
    assert.equal(pair.a.subject, pair.b.subject);
    assert.equal(pair.a.binary_mask_sha256, pair.b.binary_mask_sha256);
  }
  const summary = summarize(group);
  assert.equal(summary.length, 3);
  for (const model of summary) assert.equal(model.n, 65);
});
test("duplicate, invalid and unmatched acquisition records fail visibly", () => {
  assert.throws(() => validateRows([rows[0], rows[0]]), /Duplicate/);
  assert.throws(() => validateRows([{ ...rows[0], NRMSE: NaN }]), /Invalid/);
  assert.throws(() => validateRows([{ ...rows[0], status: "failed" }]), /failed/);
  const other = rows.find(
    (r) =>
      r.subject === rows[0].subject &&
      r.sampling === rows[0].sampling &&
      r.requested_R === rows[0].requested_R &&
      r.model !== rows[0].model,
  );
  assert.throws(
    () => validateRows([rows[0], { ...other, binary_mask_sha256: "different" }]),
    /mismatch/,
  );
});
test("mixed datasets/protocols cannot enter one leaderboard", () => {
  assert.throws(
    () => validateRows([rows[0], { ...rows[1], variant_or_implementation: "another_variant" }]),
    /Different model variants/,
  );
  assert.throws(
    () => validateRows([rows[0], { ...rows[1], dataset: "another_dataset" }]),
    /Separate/,
  );
  assert.throws(() => validateRows([rows[0], { ...rows[1], ncalib: 24 }]), /Separate/);
});

// These architecture and integrity checks also run in the existing Pages workflow.
import "./architecture.test.mjs";
import "./data-integrity.test.mjs";
