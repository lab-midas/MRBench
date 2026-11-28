import { el } from "./dom.mjs";
import { modelColor, modelLabel } from "./models.mjs";

// A collection holds comparable image panels for one or more experiment conditions.
export function hasPublishedMedia(collections) {
  return collections.some((c) =>
    c.conditions?.some((condition) => condition.panels?.some((panel) => panel.src)),
  );
}
export function validateMedia(collections) {
  for (const collection of collections) {
    if (!collection.id || !collection.title || !Array.isArray(collection.conditions))
      throw new Error("Incomplete image collection");
    if (!collection.conditions.length) {
      if (collection.standalone && !collection.playback && !collection.followFilters) continue;
      throw new Error("Incomplete image collection");
    }
    if (collection.playback) {
      const { width, height, frames, frameMs } = collection.playback;
      if (
        ![width, height, frames, frameMs].every((n) => Number.isInteger(n) && n > 0) ||
        frames < 2
      )
        throw new Error("Invalid cine playback settings");
    }
    const ids = new Set();
    const selections = new Set();
    const matrix = collection.layout === "matrix";
    if (matrix && (!collection.playback || collection.followFilters))
      throw new Error("Image matrices require cine playback and independent conditions");
    if (matrix && collection.reference) {
      if (collection.reference.role !== "reference")
        throw new Error("Invalid cine matrix reference");
      validatePanel(collection.reference, collection);
    }
    for (const condition of collection.conditions) {
      if (!condition.id || ids.has(condition.id) || !condition.label || !condition.panels?.length)
        throw new Error("Incomplete image condition");
      ids.add(condition.id);
      if (
        matrix &&
        condition.netAcceleration !== undefined &&
        (!Number.isFinite(condition.netAcceleration) || condition.netAcceleration <= 0)
      )
        throw new Error("Invalid net acceleration");
      if (
        matrix &&
        (condition.panels.length !== collection.conditions[0].panels.length ||
          condition.panels.some((panel, index) => {
            const column = collection.conditions[0].panels[index];
            return panel.role !== column.role || panel.label !== column.label;
          }))
      )
        throw new Error("Inconsistent cine matrix columns");
      if (collection.followFilters) {
        const key = JSON.stringify([condition.sampling, condition.acceleration]);
        if (
          !condition.sampling ||
          !Number.isFinite(condition.acceleration) ||
          condition.acceleration <= 0 ||
          selections.has(key)
        )
          throw new Error("Invalid or duplicate image filter condition");
        selections.add(key);
      }
      for (const panel of condition.panels) validatePanel(panel, collection);
    }
  }
  return collections;
}

function validatePanel(panel, collection) {
  if (
    !panel.label ||
    !["reference", "reconstruction", "error", "mask", "input", "zero-filled"].includes(panel.role)
  )
    throw new Error("Incomplete image panel");
  if (panel.height !== undefined && (!Number.isInteger(panel.height) || panel.height < 1))
    throw new Error("Invalid image height");
  if (collection.layout === "matrix" && panel.role !== "reference" && panel.failure) {
    if (typeof panel.failure !== "string" || panel.src)
      throw new Error("Invalid cine failure entry");
    return;
  }
  if (!panel.alt) throw new Error("Incomplete image panel");
  if (collection.followFilters && panel.role === "reference" && panel.src === null) return;
  if (!/^assets\/experiments\/[a-z0-9/_-]+\.(png|gif)$/i.test(panel.src))
    throw new Error("Use experiment-local pre-rendered PNG or GIF assets");
  if (collection.playback && !panel.src.endsWith(".png"))
    throw new Error("Pausable cine panels require PNG frame strips");
}

function configurePlayback(host, { width, height, frames, frameMs }) {
  host.style.setProperty("--cine-aspect", `${width} / ${height}`);
  host.style.setProperty("--cine-frames", frames);
  host.style.setProperty("--cine-duration", `${frames * frameMs}ms`);
  const button = el("button", null, { type: "button", class: "cine-playback" });
  const setPaused = (paused) => {
    host.classList.toggle("cine-paused", paused);
    button.textContent = paused ? "Play all" : "Pause all";
  };
  setPaused(window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  button.addEventListener("click", () => setPaused(!host.classList.contains("cine-paused")));
  return button;
}

function cineFrame(panel, playback) {
  const frame = el("div", null, { class: "cine-frame", role: "img", "aria-label": panel.alt });
  frame.style.backgroundImage = `url("${panel.src}")`;
  if (panel.height) frame.style.setProperty("--cine-aspect", `${playback.width} / ${panel.height}`);
  return frame;
}

function appendNetAcceleration(element, operator, value) {
  element.append("R", el("sub", "net"), ` ${operator} ${value}`);
}

function renderCineMatrix({
  title,
  comparisonTitle,
  samplingLabel,
  targetNetAcceleration,
  conditions,
  playback,
  reference: referencePanel,
}) {
  const reference = referencePanel?.hidden ? null : referencePanel;
  const columns = conditions[0].panels;
  const article = el("article", null, { class: "media-collection cine-matrix cine-grid" });
  article.style.setProperty("--cine-matrix-columns", columns.length + Number(Boolean(reference)));
  const content = el("div", null, { class: "cine-matrix-content" });
  const toolbar = el("div", null, { class: "cine-toolbar" });
  const summary = el("div");
  summary.append(el("h3", comparisonTitle ?? title));
  if (samplingLabel) {
    const context = el("p", samplingLabel, { class: "cine-matrix-context" });
    if (targetNetAcceleration !== undefined) {
      context.append(", ");
      appendNetAcceleration(context, "≈", targetNetAcceleration);
    }
    summary.append(context);
  }
  toolbar.append(summary, configurePlayback(article, playback));
  content.append(toolbar);

  const table = el("table", null, { "aria-label": title });
  const heading = table.createTHead().insertRow();
  heading.append(el("td"));
  for (const { label, model } of columns) {
    const header = el("th", null, { scope: "col", "data-model": model ?? label });
    header.append(el("div", label, { class: "cine-matrix-column-label" }));
    heading.append(header);
  }
  if (reference) {
    const header = el("th", null, { scope: "col", class: "cine-matrix-reference-column" });
    header.append(el("div", reference.label, { class: "cine-matrix-column-label" }));
    heading.append(header);
  }

  const body = table.createTBody();
  for (const { label, netAcceleration, panels } of conditions) {
    const row = body.insertRow();
    const header = el("th", null, { scope: "row" });
    const text = el("div", label, { class: "cine-matrix-row-label" });
    if (netAcceleration !== undefined) {
      const metric = el("span", null, { class: "cine-matrix-metric" });
      appendNetAcceleration(metric, "=", netAcceleration.toFixed(2));
      text.append(metric);
    }
    header.append(text);
    row.append(header);
    for (const panel of panels) {
      const cellContent = panel.failure
        ? el("div", panel.failure, { class: "cine-matrix-failure" })
        : cineFrame(panel, playback);
      row.insertCell().append(cellContent);
    }
  }
  if (reference) {
    const cell = body.rows[0].insertCell();
    cell.classList.add("cine-matrix-reference-column");
    cell.rowSpan = conditions.length;
    cell.append(cineFrame(reference, playback));
  }
  const scroller = el("div", null, {
    class: "cine-matrix-scroll",
    role: "region",
    "aria-label": `${title} comparison grid`,
    tabindex: "0",
  });
  scroller.append(table);
  content.append(
    el("p", "Scroll horizontally to compare all columns.", { class: "cine-matrix-hint" }),
    scroller,
  );
  article.append(content);
  return article;
}

export function mountMedia(root, collections, heading, id, { showEmpty = false } = {}) {
  if (!showEmpty && !hasPublishedMedia(collections)) return;
  validateMedia(collections);
  const section = el("section", null, { class: "media-section" });
  const sharedFilters = [];
  if (id) section.id = id;
  if (!collections.length || collections.some((collection) => !collection.standalone)) {
    section.append(el("h2", heading));
    root.append(section);
  }
  for (const collection of collections) {
    let parent = section;
    if (collection.standalone) {
      const headingId = `${collection.id}-heading`;
      parent = el("section", null, {
        id: collection.id,
        class: "media-section media-result-section",
        "aria-labelledby": headingId,
      });
      parent.append(el("h2", collection.title, { id: headingId }));
      root.append(parent);
    }
    if (!collection.conditions.length) continue;
    if (collection.layout === "matrix") {
      parent.append(renderCineMatrix(collection));
      continue;
    }
    const article = el("article", null, { class: "media-collection" });
    const title = el("h3", collection.title);
    const grid = el("div", null, { class: "media-grid" });
    const playback = collection.playback;
    let playbackButton;
    if (playback) {
      grid.classList.add("cine-grid");
      const toolbar = el("div", null, { class: "cine-toolbar" });
      playbackButton = configurePlayback(grid, playback);
      playbackButton.hidden = true;
      toolbar.append(title, playbackButton);
      article.append(toolbar);
    } else article.append(title);

    const draw = (condition) => {
      if (playbackButton) playbackButton.hidden = !condition.panels.some((panel) => panel.src);
      grid.replaceChildren(
        ...condition.panels.map((panel) => {
          const figure = el("figure", null, {
            class: "media-panel",
            ...(playback ? { "data-model": panel.model ?? panel.role } : {}),
          });
          if (panel.model && !playback) figure.style.borderTopColor = modelColor(panel.model);
          const variantRows = panel.variant
            ? [{ model: panel.model, variant_or_implementation: panel.variant }]
            : [];
          const caption = el(
            "figcaption",
            `${panel.model && !collection.followFilters ? modelLabel(panel.model, variantRows) + " · " : ""}${panel.label}`,
          );
          let image;
          if (!panel.src) {
            image = el("p", "Reference unavailable", { class: "media-unavailable" });
          } else if (playback) {
            image = cineFrame(panel, playback);
          } else {
            image = el("img", null, { src: panel.src, alt: panel.alt, loading: "lazy" });
          }
          if (playback) figure.append(caption, image);
          else figure.append(image, caption);
          return figure;
        }),
      );
    };
    if (collection.followFilters) {
      grid.classList.add("media-grid-linked");
      const status = el("p", "Select a sampling pattern and nominal acceleration above.", {
        class: "media-status",
        role: "status",
      });
      article.append(status);
      let previous;
      sharedFilters.push(({ sampling, R }) => {
        const key = JSON.stringify([sampling, R]);
        if (key === previous) return;
        previous = key;
        const condition = collection.conditions.find(
          (entry) => entry.sampling === sampling && entry.acceleration === Number(R),
        );
        status.textContent = condition
          ? condition.label
          : "Reconstruction images are unavailable for the selected condition.";
        if (condition) draw(condition);
        else {
          grid.replaceChildren();
          if (playbackButton) playbackButton.hidden = true;
        }
      });
    } else if (collection.conditions.length > 1) {
      const label = el("label", "Condition", { class: "media-filter" });
      const select = el("select");
      for (const condition of collection.conditions)
        select.append(el("option", condition.label, { value: condition.id }));
      select.addEventListener("change", () =>
        draw(collection.conditions.find((c) => c.id === select.value)),
      );
      label.append(select);
      article.append(label);
    }
    article.append(grid);
    if (!collection.followFilters) draw(collection.conditions[0]);
    if (collection.caption) article.append(el("p", collection.caption, { class: "chart-caption" }));
    parent.append(article);
  }
  if (sharedFilters.length) return (selection) => sharedFilters.forEach((update) => update(selection));
}
