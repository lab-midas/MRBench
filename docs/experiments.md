# Reproducing experiment conditions

Start with the small synthetic cine so you can test changes on CPU.
From the repository root, install MRBench and generate this small input once:

```bash
python examples/make_toy_data.py
```

| Experiment | Example YAML | What changes |
| --- | --- | --- |
| Acceleration | [acceleration_r8.yaml](../examples/experiments/acceleration_r8.yaml) | `sampling.acceleration` |
| Sampling pattern | [sampling_kt_uniform.yaml](../examples/experiments/sampling_kt_uniform.yaml) | `sampling.method` and `implementation` |
| User-provided mask | [external_mask.yaml](../examples/experiments/external_mask.yaml) | Set the NumPy file and its axis order. See the [sampling guide](sampling_protocol.md#use-your-own-mask). |
| ACS | [acs_low.yaml](../examples/experiments/acs_low.yaml), [vista_no_acs.yaml](../examples/experiments/vista_no_acs.yaml) | `sampling.parameters.ncalib` or native VISTA without forced ACS |
| Noise | [noise.yaml](../examples/experiments/noise.yaml) | IID circular complex Gaussian noise on acquired entries. Configure target SNR in dB and a seed. Realized SNR is recorded. |
| Cardiac mis-triggering | [mistriggering.yaml](../examples/experiments/mistriggering.yaml) | Replace selected acquired phase-encoding lines with lines from other cardiac phases. Configure the fraction, seed and ACS policy. |
| Respiratory motion | [respiratory.yaml](../examples/experiments/respiratory.yaml) | Apply a sinusoidal translation as a phase ramp in k-space. Configure pixel amplitude, cycles and ACS policy. |
| Global scaling | [scaling.yaml](../examples/experiments/scaling.yaml) | Multiply acquired k-space by `alpha`. Model outputs are saved in their native units. |
| Magnitude-derived k-space | [magnitude.yaml](../examples/experiments/magnitude.yaml) | Remove object phase before coil encoding. Complex coil phases and the original evaluation reference are retained. |
| Dataset shift | [SAX](../examples/cmrxrecon2024_sax.yaml), [LAX](../examples/cmrxrecon2024_lax.yaml), [fastMRI](../examples/fastmri.yaml) | Choose a reader, data source, anatomy or cine view. See [data setup](data.md). |

For acquisition settings use the normal launcher. For perturbation configs
use the public script, which starts the same reconstruction and evaluation stages:

```bash
python -m cmrbench.run_experiment --config examples/experiments/acceleration_r8.yaml
python scripts/run_perturbation.py --config examples/experiments/respiratory.yaml
```

The examples use the zero-filled baseline. To test a pretrained model,
copy the applicable `model.config` entry from the [model example](models.md#reconstruction-examples),
resolve it relative to your new YAML, and keep model outputs in separate
directories. Motion and magnitude require complete prepared cine input.
Perturbation runs use retrospective sampling with an explicit sampling seed.

Keep the reader, sampling implementation, seed, calibration setting, and
perturbation parameters fixed across models. Compare `binary_mask_sha256`
and `measurement_sha256` for the same subject and condition. Subject metadata
records the applied settings and hashes. Evaluation recreates the
perturbed measurement and checks its hash before computing metrics. Use
a consistent NumPy version across runtimes and compare hashes before pairing
runs. A mask's actual acceleration can change with ACS width even at fixed nominal R.

The small examples reproduce the operations, with sample settings for smoke
tests. To match study settings, use the [paper's methods](https://arxiv.org/abs/2611.37405)
and the [Dashboard experiments](https://lab-midas.github.io/MRBench/).
The controlled ACS example in the study used nominal R of 16, 11, 8, 7,
and 6 for widths 20, 15, 10, 5, and 1, respectively. Compare actual R on your
own geometry, and check model eligibility for each condition. Paper runs
using CardioMM-source masks require the [original external sampler](models.md#cardiomm-sampling).

Numerical metrics and reconstruction arrays are available through the
public evaluator. The study's result figures are available in the Dashboard.
