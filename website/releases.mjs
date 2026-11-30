import { el } from "./dom.mjs";
import { experimentURL, protocolURL, resourceURL } from "./registry.mjs";

// List releases newest first. The first entry also sets the homepage version and date.
const RELEASES = [
  {
    version: "v1.0",
    date: "2026-11-30",
    sections: [
      {
        title: "Integrated models",
        items: [
          { label: "RAM", href: resourceURL("model", "ram") },
          { label: "SDUM", href: resourceURL("model", "sdum") },
          { label: "CardioMM", href: resourceURL("model", "cardiomm") },
        ],
      },
      {
        title: "Evaluation datasets",
        items: [
          { label: "In-house cardiac cine MRI (short-axis)", href: resourceURL("dataset", "inhouse-cine") },
          { label: "CMRxRecon 2024", href: resourceURL("dataset", "cmrxrecon") },
          { label: "fastMRI", href: resourceURL("dataset", "additional-data") },
        ],
      },
      {
        title: "Benchmark experiments",
        items: [
          { label: "Acceleration factor", href: experimentURL("acceleration") },
          { label: "Sampling pattern", href: experimentURL("sampling") },
          { label: "ACS dependence", href: experimentURL("acs") },
          { label: "Noise", href: experimentURL("noise") },
          { label: "Mistriggering motion", href: experimentURL("mistriggering") },
          { label: "Respiratory motion", href: experimentURL("respiratory") },
          { label: "Global scaling", href: experimentURL("scaling") },
          { label: "Magnitude-derived synthetic k-space", href: experimentURL("synthetic-kspace") },
          { label: "Dataset shift", href: experimentURL("dataset-shift") },
        ],
      },
      {
        title: "Interactive dashboard",
        items: [
          {
            before: "Reconstruction leaderboard with configurable sampling patterns, acceleration factors, and ranking metrics (",
            label: "NRMSE, PSNR, and SSIM",
            href: protocolURL("metrics"),
            after: ").",
          },
          "Interactive quantitative and qualitative results.",
          "Animated cardiac cine reconstructions.",
          "Downloadable quantitative evaluation results.",
        ],
      },
    ],
  },
];

const releaseDate = new Intl.DateTimeFormat("en-US", { dateStyle: "medium", timeZone: "UTC" });

function renderUpdateDate(date) {
  const dateLine = el("span", "Last updated: ");
  dateLine.append(el("time", releaseDate.format(new Date(date)), { datetime: date }));
  return dateLine;
}

export function renderReleaseSummary() {
  const { version, date } = RELEASES[0];
  const summary = el("aside", null, {
    class: "benchmark-release-summary",
    "aria-label": "Benchmark version and updates",
  });
  summary.append(
    el("span", version, { class: "benchmark-version" }),
    renderUpdateDate(date),
    el("a", "Release notes →", { href: "#/release-notes" }),
  );
  return summary;
}

export function renderReleaseNotes(root, pageHeading) {
  root.append(
    el("a", "← Back to overview", { href: "#/overview", class: "back-link" }),
    pageHeading(
      "Release notes",
      "We continue to maintain MRBench and record new models, datasets, experiments, and dashboard updates here as they become available.",
    ),
  );
  for (const { version, date, sections } of RELEASES) {
    const release = el("article", null, { class: "benchmark-release" });
    const heading = el("header", null, { class: "benchmark-release-heading" });
    heading.append(el("h2", version, { class: "benchmark-version" }), renderUpdateDate(date));
    const groups = el("div", null, { class: "benchmark-release-sections" });
    for (const { title, items } of sections) {
      const section = el("section");
      const list = el("ul");
      for (const item of items) {
        const bullet = el("li");
        if (typeof item === "string") bullet.textContent = item;
        else {
          const { label, href, before = "", after = "" } = item;
          bullet.append(before, el("a", label, { href }), after);
        }
        list.append(bullet);
      }
      section.append(el("h3", title), list);
      groups.append(section);
    }
    release.append(heading, groups);
    root.append(release);
  }
}
