# Dashboard development

Static source for the [MRBench project](../README.md), with no frontend build step.

## Local preview

From the repository root:

```text
python -m http.server 8895 --bind 127.0.0.1 --directory website
```

Open [the local dashboard](http://127.0.0.1:8895/). Keep the server running while reviewing; use Ctrl+C to stop it.

## Validation

With Node.js 22 or later, run from the repository root:

```text
node --test website/stats.test.mjs
```

The existing Pages workflow validates and publishes `website/` under `/MRBench/`.

## Refresh leaderboard results

These commands apply to the development project, which contains `tools/`.

```text
python tools/prepare_leaderboard.py --input /path/to/all_metrics_long.csv
```

This writes `website/data/leaderboard.json`. The source CSV is read only. Finite metrics from passed records are averaged within each patient, then across patients with equal weight, separately for each model, sampling pattern and nominal R. The inspected source already contains one endpoint per patient and condition, following the evaluator's equal-frame subject aggregation. No images are re-evaluated.

The export includes means, per-metric patient counts, cohort-overlap counts and sampling-match status, without patient identifiers or source paths. Missing/non-finite metrics are excluded, never replaced by zero. The table shows `N/A` and no rank when the ranking metric is unavailable. Different patient subsets are explicitly flagged; missing values do not establish a reconstruction failure.

For another dataset, use its own CSV with `--dataset-id`, `--dataset-label` and `--append`. This replaces the named dataset while retaining other exported datasets. Dropdowns use the exported metadata and conditions; no future-dataset placeholders are shipped. Each input must contain one metric protocol, sampling implementation, ACS setting and seed, and one variant per model.

Run the Python export tests separately in the development project:

```text
python -B -m unittest discover -s tools -p test_prepare_leaderboard.py
```

The public website test suite requires neither Python nor `tools/`. The deployed leaderboard reads only static JSON and requires no Python server.

## Refresh Noise results

From the development project, export the subject-level CSV using the same case aliases as the main results.

```text
python tools/prepare_noise_results.py --input /path/to/noise/all_metrics_long.csv --subject-map /path/to/subject-map.json
```

The exporter writes `website/data/noise_metrics.csv` and `website/data/noise_metrics.json`. It checks that models share the same noisy measurement at each target SNR and that the sampling mask stays fixed across SNR levels. Keep the subject map in the development workspace.

## Refresh Motion results

Use the combined subject-level CSV to export both Motion experiments.

```text
python tools/prepare_motion_results.py --input /path/to/motion/all_metrics_long.csv --subject-map /path/to/subject-map.json
```

The exporter writes a CSV and JSON for each Motion experiment in `website/data/`. It verifies matched cases and masks across levels and matched corrupted measurements across models within each level. The results use the supplied subject-level NRMSE, PSNR, and SSIM values. The current CSV covers mistriggering fractions of 10%, 20%, and 30% and respiratory amplitudes of 2, 5, and 10 px at four cycles. Both experiments use kt-uniform sampling, nominal R = 8, and ACS = 20.

## Refresh magnitude-derived k-space results

```text
python tools/prepare_magnitude_results.py --input-dir /path/to/metrics_magnitude_sweeps/final --subject-map /path/to/subject-map.json
```

The exporter reads the three synthetic CSVs and pairs them with `main_metrics.csv` by public case ID, model, sampling pattern, and nominal R. Each pair must share the sampling mask, actual R, ACS, sampling seed, and metric protocol. The paired CSV retains the source variant labels. CardioMM uses `official_pinned_source` in the original table and `default` in the synthetic table, following the pairing in the manuscript plotting script.

Each condition uses the same eligible cases across all models and both inputs. The radial source marks 6 cases at R = 8 and 7 cases at each of R = 16 and 24 invalid because their run provenance differs. The charts and CSV exclude those cases from both inputs for the affected condition.

## Dataset shift media

The Dataset shift collections in `data/experiments.json` define the row labels, effective acceleration and playback settings. Each cine collection has its own playback control. Convert the GIFs from `outputs/gifs/dataset_generalization` to vertical PNG frame strips, preserving frame order, dimensions and duration. The fastMRI brain and knee panels are static crops from the corresponding columns of the manuscript's `result_dataset_generalization.png` figure.

See the [evaluation protocol](docs/evaluation_protocol.md), [scientific source verification](docs/protocol-verification.md) and [maintenance guide](docs/dashboard-maintenance.md) for methods and extension instructions.
