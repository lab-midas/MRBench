# MRBench: Benchmarking Foundation Models for MRI Reconstruction

> MRBench evaluates MRI reconstruction foundation models across acquisition
conditions, signal fidelities, and imaging domains.

💻 [Interactive Dashboard](https://lab-midas.github.io/MRBench/)

📄 [Paper (arXiv:2611.37405)](https://arxiv.org/abs/2611.37405)

## Framework Overview

![MRBench framework overview](website/assets/framework/Fig_1_Workflow.png)

## Quick start

From the repository root, use Python 3.10 or newer in a virtual environment.
Create an environment with `python -m venv .venv` and activate it with
`source .venv/bin/activate` on Linux/macOS or `.\.venv\Scripts\Activate.ps1` in PowerShell.

The bundled synthetic cardiac cine case runs on CPU with zero-filled
reconstruction and requires no pretrained weights.

```bash
python -m pip install .
python -m zipfile -e examples/samples/prepared_cine.zip outputs/demo_cine
python -m cmrbench.run_experiment --config examples/prepared_cine.yaml
```

Look in `outputs/prepared_cine/subjects/` for the reconstruction and
`outputs/prepared_cine/evaluation/metrics_v2.csv` for NRMSE, PSNR and SSIM.
See [data setup](docs/data.md) to use your own prepared cine inputs or try the
bundled format-compatible CMRxRecon2024 SAX/LAX and fastMRI examples.

## Use a pretrained model

| Model | Runnable configuration template | Runtime and assets |
| --- | --- | --- |
| RAM | [cine_ram.yaml](examples/cine_ram.yaml) | [RAM setup](docs/models.md#ram) |
| SDUM | [cine_sdum.yaml](examples/cine_sdum.yaml) | [SDUM setup](docs/models.md#sdum) |
| CardioMM | [cine_cardiomm.yaml](examples/cine_cardiomm.yaml) | [CardioMM setup](docs/models.md#cardiomm) |

Set up the selected runtime, fill in the model asset paths and pass the
experiment YAML to `python -m cmrbench.run_experiment --config`.
Upstream models and weights are separate assets. CardioMM's author-provided
checkpoint is confidential and requires a separately authorized local copy.

## Experiments and evaluation

The [experiment guide](docs/experiments.md) links to sample configurations
for acceleration, sampling, ACS, noise, motion, scaling, magnitude-derived
k-space and dataset shift. The [evaluation protocol](docs/evaluation_protocol.md)
defines the subject-level metrics and normalization.

The [Dashboard](https://lab-midas.github.io/MRBench/) presents the study
designs, quantitative downloads and representative reconstructions.
The bundled synthetic samples exercise the code and formats. Recreating the
paper's in-house results requires the original cohort and model assets.

Package code is in `cmrbench/`, run templates and synthetic samples in
`examples/`, and reusable model settings in `configs/models/`.
See the [third-party notices](THIRD_PARTY_NOTICES.md) for component terms.

## Citation

If you use this code or find our work helpful, please cite:

```bibtex
@misc{xu2026mrbench,
  title         = {{MRBench}: Evaluating Robustness and Generalization of MRI Reconstruction Foundation Models in Cardiovascular MR},
  author        = {Xu, Siying and Gatidis, Sergios and K{\"u}stner, Thomas},
  year          = {2026},
  eprint        = {2611.37405},
  archivePrefix = {arXiv},
  primaryClass  = {eess.IV},
  doi           = {10.48550/arXiv.2611.37405},
  url           = {https://arxiv.org/abs/2611.37405}
}
```
