import { svgEl } from "./dom.mjs";
import { describe } from "./stats.mjs";
import { modelColor, modelLabel, modelNames } from "./models.mjs";
import { patternKey, resultPatternLabel, patterns } from "./experiments/conditions.mjs";
export function createCharts(state, renderResults) {
  const $ = (id) => document.getElementById(id);
  const fmt = (x, m = "NRMSE") => Number(x).toFixed(m === "PSNR" ? 2 : 4);
  const color = modelColor;
  const label = (model) => modelLabel(model, state.rows);
  const models = () => modelNames(state.rows);
  function add(svg, tag, attrs, text) {
    const node = svgEl(tag, attrs, text);
    svg.append(node);
    return node;
  }
  function svgChart(container, labelText) {
    container.replaceChildren();
    const svg = svgEl("svg", { viewBox: "0 0 540 310", role: "img", "aria-label": labelText });
    container.append(svg);
    return svg;
  }
  function range(values, pad = 0.1) {
    let low = Math.min(...values),
      high = Math.max(...values);
    const width = high - low || Math.max(Math.abs(low) * 0.1, 0.01);
    return [low - width * pad, high + width * pad];
  }
  function scale(domain, start, end) {
    return (x) => start + ((x - domain[0]) / (domain[1] - domain[0])) * (end - start);
  }
  function axis(svg, domain, metric, { xAxis = false, lo = 46, hi = 500 } = {}) {
    const y = scale(domain, 255, 25);
    for (let i = 0; i <= 4; i++) {
      const value = domain[0] + ((domain[1] - domain[0]) * i) / 4;
      if (!xAxis) {
        add(svg, "line", { x1: lo, x2: hi, y1: y(value), y2: y(value), stroke: "#e8edf1" });
        add(
          svg,
          "text",
          { x: lo - 10, y: y(value) + 4, "text-anchor": "end", fill: "#798698", "font-size": 10 },
          fmt(value, metric),
        );
      }
    }
    add(svg, "line", { x1: lo, x2: hi, y1: 255, y2: 255, stroke: "#ccd6df" });
    return y;
  }

  function showTip(node, text, accessibleLabel = text) {
    node.setAttribute("aria-label", accessibleLabel);
    const tip = $("tooltip");
    const open = (x, y) => {
      tip.textContent = text;
      tip.hidden = false;
      tip.style.left = Math.max(8, Math.min(x + 12, innerWidth - tip.offsetWidth - 12)) + "px";
      tip.style.top = Math.max(8, Math.min(y + 12, innerHeight - tip.offsetHeight - 10)) + "px";
    };
    node.addEventListener("pointerenter", (e) => open(e.clientX, e.clientY));
    node.addEventListener("pointermove", (e) => open(e.clientX, e.clientY));
    node.addEventListener("pointerleave", () => {
      tip.hidden = true;
    });
    node.addEventListener("focus", () => {
      const r = node.getBoundingClientRect();
      open(r.x, r.y);
    });
    node.addEventListener("blur", () => {
      tip.hidden = true;
    });
    const select = () => {
      if (!node.dataset.subject) return;
      state.subject = node.dataset.subject;
      tip.hidden = true;
      renderResults();
      // Restore focus to the corresponding rebuilt point for keyboard users.
      const restored = node.id
        ? $(node.id) : document.querySelector('#distribution [data-subject="' + state.subject + '"]');
      restored?.focus({ preventScroll: true });
    };
    node.addEventListener("click", select);
    node.addEventListener("keydown", (e) => {
      if ((e.key === "Enter" || e.key === " ") && node.dataset.subject) {
        e.preventDefault();
        select();
      }
    });
  }
  function summaryTip(model, rows, metric, condition, stats) {
    const actual = describe(rows.map((r) => r.actual_R));
    return (
      label(model) +
      " · " +
      condition +
      " · " +
      metric +
      " mean " +
      fmt(stats.mean, metric) +
      " · sample SD " +
      fmt(stats.sd, metric) +
      " · n = " +
      stats.n +
      " · actual R median " +
      actual.median.toFixed(2) +
      " (range " +
      actual.min.toFixed(2) +
      "–" +
      actual.max.toFixed(2) +
      ")"
    );
  }
  function jitter(id) {
    let hash = 2166136261;
    for (const ch of id) hash = Math.imul(hash ^ ch.charCodeAt(0), 16777619);
    return (((hash >>> 0) % 1000) / 999 - 0.5) * 72;
  }
  function samplingRows() {
    const [sampling, implementation] = $("sampling").value.split("|");
    return state.rows.filter(
      (r) => r.sampling === sampling && r.sampling_implementation === implementation,
    );
  }
  function currentRows() {
    return samplingRows().filter((r) => r.requested_R === Number($("acceleration").value));
  }
  function drawBox(svg, y, center, values, shade, { halfWidth = 21, opacity = 1 } = {}) {
    const summary = describe(values);
    const group = add(svg, "g", { opacity });
    add(group, "line", {
      x1: center, x2: center, y1: y(summary.min), y2: y(summary.max),
      stroke: shade, "stroke-width": 1.3,
    });
    for (const value of [summary.min, summary.max])
      add(group, "line", {
        x1: center - 9, x2: center + 9, y1: y(value), y2: y(value), stroke: shade,
      });
    add(group, "rect", {
      x: center - halfWidth, y: y(summary.q3), width: 2 * halfWidth,
      height: Math.max(2, y(summary.q1) - y(summary.q3)),
      fill: shade, "fill-opacity": 0.13, stroke: shade, "stroke-width": 1.2,
    });
    add(group, "line", {
      x1: center - halfWidth, x2: center + halfWidth, y1: y(summary.median), y2: y(summary.median),
      stroke: shade, "stroke-width": 2,
    });
  }
  function distribution(rows) {
    const metric = state.metric;
    const names = models();
    const svg = svgChart(
      $("distribution"),
      `${metric} subject distributions for selected acquisition`,
    );
    const domain = range(rows.map((r) => r[metric]));
    const y = axis(svg, domain, metric);
    names.forEach((model, index) => {
      const group = rows.filter((r) => r.model === model);
      if (!group.length) return;
      const center = 108 + index * (370 / Math.max(1, names.length - 1));
      const shade = color(model, index);
      drawBox(svg, y, center, group.map((row) => row[metric]), shade);
      for (const row of group) {
        const selected = row.subject === state.subject;
        const dot = add(svg, "circle", {
          cx: center + jitter(row.subject),
          cy: y(row[metric]),
          r: selected ? 5 : 2.9,
          fill: shade,
          "data-model": model,
          "fill-opacity": selected ? 1 : 0.58,
          stroke: selected ? "#203149" : "none",
          "stroke-width": 1.5,
          tabindex: 0,
        });
        dot.dataset.subject = row.subject;
        const value = fmt(row[metric], metric);
        const details = `${row.subject} · ${label(model)} · ${metric} ${value} · nominal R${row.requested_R}, actual R ${row.actual_R.toFixed(2)} · ${row.sampling_implementation} · mask ${row.binary_mask_sha256.slice(0, 12)}…`;
        showTip(dot, value, details);
      }
      add(
        svg,
        "text",
        { x: center, y: 280, "text-anchor": "middle", fill: "#203149", "font-size": 11 },
        model === "RAM" ? "RAM" : label(model),
      );
    });
  }

  function representationComparison(rows, paired, deltaContainer) {
    const metric = state.metric;
    const pairs = rows.map((row) => ({
      row, original: paired.get(row)[metric], synthetic: row[metric],
      delta: row[metric] - paired.get(row)[metric],
    }));
    const raw = svgChart($("distribution"), `${metric} by model and k-space input for matched subjects`);
    const change = svgChart($(deltaContainer), `Paired ${metric} change, synthetic minus original`);
    const y = axis(raw, range(pairs.flatMap(({ original, synthetic }) => [original, synthetic])), metric);
    const limit = 1.1 * Math.max(0.0001, ...pairs.map(({ delta }) => Math.abs(delta)));
    const yChange = axis(change, [-limit, limit], metric);
    add(change, "line", {
      x1: 46, x2: 500, y1: yChange(0), y2: yChange(0),
      stroke: "#798698", "stroke-dasharray": "4 4",
    });

    const names = modelNames(rows);
    names.forEach((model, index) => {
      const group = pairs.filter(({ row }) => row.model === model);
      const center = 46 + (index + 0.5) * (454 / names.length);
      const shade = color(model);
      for (const [field, title, svg, yScale, x, opacity] of [
        ["original", "Original", raw, y, center - 31, 0.48],
        ["synthetic", "Synthetic", raw, y, center + 31, 0.8],
        ["delta", "Paired change", change, yChange, center, 0.8],
      ]) {
        drawBox(svg, yScale, x, group.map((pair) => pair[field]), shade, { halfWidth: 14, opacity });
        for (const pair of group) {
          const subject = pair.row.subject;
          const selected = state.subject === subject;
          const value = fmt(pair[field], metric);
          const dot = add(svg, "circle", {
            id: `representation-${field}-${index}-${subject}`,
            cx: x + jitter(subject) * 0.49, cy: yScale(pair[field]), r: selected ? 4.5 : 2.5,
            fill: shade, "fill-opacity": selected ? 1 : opacity,
            stroke: selected ? "#203149" : "none", "stroke-width": 1.5, tabindex: 0,
          });
          dot.dataset.subject = subject;
          showTip(dot, value, `${subject}, ${label(model)}, ${title}, ${metric} ${value}`);
        }
        if (field !== "delta")
          add(svg, "text", { x, y: 274, "text-anchor": "middle", fill: "#61738a", "font-size": 10 }, title);
      }
      for (const [svg, textY] of [[raw, 294], [change, 280]])
        add(svg, "text", {
          x: center, y: textY, "text-anchor": "middle", fill: "#203149", "font-size": 11,
        }, model === "RAM" ? "RAM" : label(model));
    });
  }

  function trend() {
    const rows = samplingRows();
    const rs = [...new Set(rows.map((r) => r.requested_R))].sort((a, b) => a - b);
    comparisonLineChart({
      container: "trend",
      labelText: `${state.metric} mean and subject SD across nominal accelerations`,
      axisTitle: "Nominal acceleration",
      ticks: rs.map((r) => ({ position: r, label: `R = ${r}` })),
      selected: Number($("acceleration").value),
      rows,
      positionOf: (row) => row.requested_R,
    });
  }

  function samplingComparison() {
    const r = Number($("acceleration").value);
    const rows = state.rows.filter((row) => row.requested_R === r);
    const choices = patterns(rows);
    comparisonLineChart({
      container: "sampling-comparison",
      labelText: `${state.metric} mean and subject SD across sampling patterns at nominal R${r}`,
      axisTitle: "Sampling pattern",
      ticks: choices.map((choice, position) => ({ position, label: resultPatternLabel(choice) })),
      selected: choices.indexOf($("sampling").value),
      rows,
      positionOf: (row) => choices.indexOf(patternKey(row)),
    });
  }

  function comparisonLineChart({ container, labelText, axisTitle, ticks, selected, rows, positionOf }) {
    const metric = state.metric;
    const groupSummaries = [];
    models().forEach((model, i) => {
      const points = ticks
        .map((tick) => ({
          ...tick,
          rows: rows.filter((row) => row.model === model && positionOf(row) === tick.position),
        }))
        .filter((p) => p.rows.length)
        .map((p) => ({ ...p, summary: describe(p.rows.map((row) => row[metric])) }));
      groupSummaries.push({ model, i, points });
    });
    const domain = range(
      groupSummaries.flatMap((g) =>
        g.points.flatMap((p) => [p.summary.mean - p.summary.sd, p.summary.mean + p.summary.sd]),
      ),
    );
    const svg = svgChart($(container), labelText);
    const y = axis(svg, domain, metric);
    const x = scale(range(ticks.map((tick) => tick.position), 0.1), 66, 495);
    add(svg, "line", {
      x1: x(selected),
      x2: x(selected),
      y1: 20,
      y2: 255,
      stroke: "#bdcad5",
      "stroke-dasharray": "3 5",
    });
    for (const group of groupSummaries) {
      const shade = color(group.model, group.i);
      add(svg, "polyline", {
        points: group.points
          .map((p) => `${x(p.position) + (group.i - 1) * 4} ${y(p.summary.mean)}`)
          .join(" "),
        stroke: shade,
        "stroke-width": 2,
        fill: "none",
      });
      for (const p of group.points) {
        const px = x(p.position) + (group.i - 1) * 4;
        add(svg, "line", {
          x1: px,
          x2: px,
          y1: y(p.summary.mean - p.summary.sd),
          y2: y(p.summary.mean + p.summary.sd),
          stroke: shade,
          "stroke-opacity": 0.5,
        });
        for (const value of [p.summary.mean - p.summary.sd, p.summary.mean + p.summary.sd])
          add(svg, "line", {
            x1: px - 4,
            x2: px + 4,
            y1: y(value),
            y2: y(value),
            stroke: shade,
            "stroke-opacity": 0.5,
          });
        const dot = add(svg, "circle", {
          cx: px,
          cy: y(p.summary.mean),
          r: 4,
          fill: shade,
          "data-model": group.model,
          tabindex: 0,
        });
        showTip(
          dot,
          `${fmt(p.summary.mean, metric)} ± ${fmt(p.summary.sd, metric)}`,
          summaryTip(group.model, p.rows, metric, p.label, p.summary),
        );
      }
    }
    for (const tick of ticks)
      add(
        svg,
        "text",
        { x: x(tick.position), y: 279, "text-anchor": "middle", fill: "#65758a", "font-size": 11 },
        tick.label,
      );
    add(
      svg,
      "text",
      { x: 280, y: 303, "text-anchor": "middle", fill: "#798698", "font-size": 11 },
      axisTitle,
    );
  }

  return { distribution, representationComparison, trend, samplingComparison, comparisonLineChart };
}
