import { el } from "../dom.mjs";

export function paragraph(...content) {
  const node = el("p");
  node.append(...content);
  return node;
}

export function setupSubsection(title, ...content) {
  const subsection = el("div", null, { class: "setup-subsection" });
  subsection.append(el("h3", title), ...content);
  return subsection;
}

export function setupFacts(facts, renderText = el) {
  const list = el("dl", null, { class: "setup-list" });
  for (const { label, text } of facts) {
    const fact = el("div");
    fact.append(el("dt", label), renderText("dd", text));
    list.append(fact);
  }
  return list;
}

export function setupTable(
  facts,
  { caption = "Experiment setup parameters", renderText = el, descriptionHeading = "Description" } = {},
) {
  const table = el("table", null, { class: "setup-table" });
  table.append(el("caption", caption, { class: "sr-only" }));
  const heading = table.createTHead().insertRow();
  heading.append(...["Parameter", descriptionHeading].map((label) => el("th", label, { scope: "col" })));
  const body = table.createTBody();
  for (const { label, text } of facts) {
    body.insertRow().append(el("th", label, { scope: "row" }), renderText("td", text));
  }
  return table;
}

export function evaluationSettings({ intro, listLabel, levels, scaleLabels, facts, factsAsTable, selection, visualization }) {
  const section = el("section", null, {
    class: "setup evaluation-settings",
    "aria-labelledby": "evaluation-settings-heading",
  });
  const list = el("ul", null, { class: "evaluation-levels", "aria-label": listLabel });
  list.style.setProperty("--evaluation-level-count", levels.length);
  for (const { value, label, detail, key = value } of levels) {
    const level = el("li");
    const content = [el("strong", value)];
    if (detail) content.push(el("small", detail));
    content.push(el("span", label));
    if (selection) {
      const card = el("label", null, { class: "evaluation-level-card" });
      const input = el("input", null, { type: "radio", name: selection.name, value: key });
      input.checked = key === selection.initialValue;
      input.addEventListener("change", () => selection.onChange(key));
      card.append(input, ...content);
      level.append(card);
    } else {
      level.append(...content);
    }
    list.append(level);
  }
  const scale = el("div", null, { class: "evaluation-scale" });
  scale.append(...scaleLabels.map((label) => el("span", label)));
  section.append(
    el("h2", "Evaluation settings", { id: "evaluation-settings-heading" }),
    el("p", intro),
    list,
    scale,
  );
  if (visualization) section.append(visualization);
  section.append(
    factsAsTable ? setupTable(facts, { caption: "Evaluation settings parameters" }) : setupFacts(facts),
  );
  return section;
}
