# Getting started

1. Install the package and run the [quick start](../README.md#quick-start)
   on the shipped cine sample.
2. Choose a [reader and array format](data.md) for your data.
3. For pretrained reconstruction, [install the model](models.md#install-from-mrbench)
   and source the activation file printed by setup. Copy its generated cine YAML
   to use your own dataset and choose a new `output.root`.
4. Use the [experiment guide](experiments.md) to vary one condition at a time.

For example, after RAM setup, run the bundled cine from the repository root.

```bash
source .mrbench/ram/activate.sh
python -m cmrbench.run_experiment --config .mrbench/ram/cine.yaml
```

Core launches reconstruction using the selected model interpreter and runs
evaluation in the configured evaluation interpreter. Both must import this
version of `cmrbench`. The zero-filled CPU example uses the launcher's
Python. See [runtime setup](models.md#runtime-executables) for environment
variables and separate upstream runtimes.

You can also run the two stages separately. Use the selected model Python
for reconstruction and the Core Python for evaluation.

```bash
python -m cmrbench.reconstruct --config examples/prepared_cine.yaml
python -m cmrbench.evaluate --reconstruction-dir outputs/prepared_cine
```

Each example saves `subjects/*_reconstruction.npy`, `results.csv` and an
effective `config.yaml`. Evaluation reloads the configured data and writes
NRMSE, PSNR and SSIM to `evaluation/metrics_v2.csv` and `metrics_v2.json`.
The model-independent evaluator and its normalization are described in the
[evaluation protocol](evaluation_protocol.md).

If a run fails, check `experiment_run_metadata.json` in the output directory.
It records the failing stage. Use a distinct output directory for each
dataset, model and condition so that results do not overwrite each other.
