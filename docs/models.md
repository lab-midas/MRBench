# Model runtimes and assets

## Install from MRBench

Start from an activated MRBench Core environment in the checkout root. The installer
targets x86-64 Linux with Git and network access to PyPI, GitHub, the official PyTorch
wheel index and Hugging Face. For GPU inference, install a compatible NVIDIA driver
on the host. RAM uses PyTorch 2.6.0 with CUDA 12.6, SDUM uses 2.6.0 with CUDA 12.4
and BF16, and CardioMM uses 2.0.1 with CUDA 11.7. Install one model at a time.
SDUM Base weights alone are about 3 GB.

```bash
python -m pip install ".[setup]"
python -m zipfile -e examples/samples/prepared_cine.zip outputs/demo_cine
python scripts/setup_models.py sdum
source .mrbench/sdum-base/activate.sh
python -m cmrbench.run_experiment --config .mrbench/sdum-base/cine.yaml
```

| Setup argument | Model and generated directory under `.mrbench/` |
| --- | --- |
| `ram` | Paper's DeepInv RAM backend in `ram/` |
| `ram-official` | Original RAM GitHub backend in `ram-official/` |
| `sdum` | Paper's SDUM Base in `sdum-base/` |
| `sdum --variant small` or `sdum --variant large` | `sdum-small/` or `sdum-large/`, sharing the Base interpreter |
| `cardiomm` | CardioMM source, interpreter and public CLIP in the local setup area |
| `cardiomm --checkpoint /path/to/authorized/local/epochbest.ckpt` | An authorized user's local `cardiomm/cine.yaml`. The checkpoint stays at its original location. |

The installer uses uv to provision the specified CPython releases and sync the
[per-environment dependency lists](../configs/environments/). It verifies upstream
source revisions and public file hashes and checks the actual model imports. RAM
also loads and checks its pretrained state on CPU. Source the printed
`activate.sh` in each new shell before running an experiment. This connects the
existing dispatch mechanism to the selected interpreter and the shared pinned
Core evaluator. The current directory should be the repository root.

Generated configuration and model assets live under the Git-ignored `.mrbench/`.
Repeat setup to verify and reuse existing assets. To customize a run, **copy
`cine.yaml` outside the generated directory**. Its model reference is absolute.
Change `dataset.preprocess_root`, `dataset.manifest`, split, subject and coil count
to match your [data format](data.md), and choose a new `output.root`. For CardioMM,
also set the acquisition metadata to your subject's values. To use RAM on a CPU,
add `parameters: {device: cpu}` inside the copied YAML's `model` section alongside
`config`. Rerunning setup refreshes generated files.

To verify a GPU installation, run the generated RAM and SDUM Base examples on
the same extracted cine. Check each run's `experiment_run_metadata.json` for
`status: complete`, then compare the saved reconstructions and numerical metrics
with a reference **for that model and input**. The public sample is synthetic.
Real CardioMM inference requires an authorized environment and local weights.

### Reproduce a small RAM result on CPU

After installing `ram`, run these commands from the checkout root:

```bash
source .mrbench/ram/activate.sh
.mrbench/envs/core/bin/python examples/make_toy_data.py
cp .mrbench/ram/cine.yaml outputs/toy_ram_cpu.yaml
```

In that copy, set `dataset.preprocess_root` to `outputs/toy_data`,
`dataset.manifest` to `outputs/toy_data/manifest.csv`,
`dataset.selection.subject` to `ToyCine` and `dataset.parameters.sensitivity_map_coils`
to `4`. Under `model`, keep the generated `config` path and add
`parameters: {device: cpu}`. Set `output.root` to `outputs/toy_ram_cpu`.
Keep the example's nominal R8, seed 1 and 20 center lines.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  python -m cmrbench.run_experiment --config outputs/toy_ram_cpu.yaml
```

The Linux x86-64 CPU reference from this setup produced a reconstruction of shape
`[2,24,64,64]`. Its subject-level `metrics_v2.csv` reported NRMSE **0.211364**,
PSNR **28.7812 dB** and SSIM **0.901921**. Small floating-point differences can
occur across hardware. These values apply to this synthetic input and the DeepInv
backend.

## Reconstruction examples

First extract the sample using the [quick start](../README.md#quick-start).
Then choose a template, configure the interpreter described below and fill
the relevant entries in `configs/models/`. `model.config` is relative to the
experiment YAML. You can override a referenced model's settings using
`model.parameters` in your own copy of the experiment YAML.

| Experiment | Settings to configure before running |
| --- | --- |
| [RAM](../examples/cine_ram.yaml) | Uses DeepInv by default. Keep `checkpoint: null` for DeepInv. To use the official backend, select `ram.yaml` and set `ram_source_root`. RAM requires coil maps. |
| [SDUM](../examples/cine_sdum.yaml) | Set `sdum_source_root`, the local `checkpoint`, and the matching upstream `config` JSON. Choose Base, Small or Large using the corresponding model YAML. The template uses cine, nominal R8, and a sampled center. |
| [CardioMM](../examples/cine_cardiomm.yaml) | Set `source_root`, `clip_dir`, an authorized local `checkpoint`, and the acquisition fields in `metadata`. The template uses uniform sampling, nominal R8 and 20 center lines. Replace example acquisition values with your own. |

For example, set the RAM DeepInv executable and then run the template:

```bash
export CMRBENCH_RAM_DEEPINV_PYTHON=/path/to/ram-env/bin/python
python -m cmrbench.run_experiment --config examples/cine_ram.yaml
```

On PowerShell, set the variable with
`$env:CMRBENCH_RAM_DEEPINV_PYTHON = 'C:/path/to/ram-env/Scripts/python.exe'`.
The synthetic case verifies the data path. Pretrained inference depends on
the upstream assets and runtime listed below.

## Runtime executables

| Selection | Environment variable |
| --- | --- |
| RAM `implementation: official_github` | `CMRBENCH_RAM_OFFICIAL_PYTHON` |
| RAM `implementation: deepinv` | `CMRBENCH_RAM_DEEPINV_PYTHON` |
| SDUM `variant: small\|base\|large` | `CMRBENCH_SDUM_PYTHON` |
| CardioMM | `CMRBENCH_CARDIOMM_PYTHON` |
| Evaluation, when enabled | `CMRBENCH_EVALUATION_PYTHON` |

Set each variable to an absolute Python executable path before starting
`cmrbench.run_experiment`. Pass one executable, without embedded quotes,
shell arguments, a Conda environment name or `conda run`. Paths containing spaces
are supported as one argument. Executable strings are not expanded or normalized;
avoid `~` and literal shell-variable expressions.

An unset variable defaults to `sys.executable`, captured at import time.
The fallback does not check installed model dependencies or switch environments.
An explicitly configured `model.environment` must match the selected string
exactly. Prefer leaving this optional field out and configuring executables once
through the variables above.

The orchestrator passes the resolved experiment-config path to
`python -m cmrbench.reconstruct`, then the resolved output directory to
`python -m cmrbench.evaluate`. Both children inherit the working directory
and environment. See [commands and failure handling](getting_started.md).

## Prepare separate model environments

Use the upstream project's requirements at the pinned revision for the chosen
backend. RAM's two DeepInv versions belong in separate environments; all three
SDUM variants use the SDUM runtime. Match PyTorch, CUDA and the GPU to the
upstream stack. Do not install all model stacks into Core.

Every runtime must import this same `cmrbench` checkout and its required core
modules. For compatible Python >=3.10 runtimes, an editable installation is
available; check dependency compatibility before changing a frozen model stack.
A source checkout on `PYTHONPATH` is the existing alternative for legacy
runtimes. Configure that path explicitly in the child process environment.
No model environment is created or installed by the orchestrator.

The historical CardioMM runtime used Python 3.8.20, PyTorch 2.0.1+cu117,
NumPy 1.24.4 and Transformers 4.30.2. It uses the source/PYTHONPATH route because
Core's installation metadata requires Python >=3.10. Keep evaluation in the core
environment. Runtime dispatch tests do not validate these pretrained stacks;
real source/checkpoint/CUDA execution requires a separate validation.

## RAM

Select a backend through the existing model YAML:

| YAML | Backend and assets |
| --- | --- |
| `configs/models/ram_deepinv.yaml` | DeepInv 0.3.5; `deepinv.models.RAM(pretrained=True)` |
| `configs/models/ram.yaml` | Pinned external RAM `0de1617403291e5a28179097795752200e65b82c`; DeepInv 0.3.0; `ram_source_root` and optional local `checkpoint` |

The DeepInv backend does **not** accept a user-specified `checkpoint` argument.
Leave its YAML `checkpoint: null`. Its public constructor resolves pretrained
assets and may download on first use; prepare its expected cache for offline
execution. The adapter verifies the expected artifact and loaded state.

The official-GitHub backend permits a local checkpoint or its existing official
cache/download path. The two backends remain distinct even when checkpoint
identities match. Keep the pinned external source checkout available for revision
verification. Upstream: [RAM](https://github.com/matthieutrs/ram) and
[DeepInv](https://github.com/deepinv/deepinv).

RAM reconstructs independent frames with complex sensitivity maps. Prepared cine
provides maps; static fastMRI can estimate them from acquired ACS. The adapter
adds no external intensity scaling or measurement noise.

## SDUM

Choose `sdum_small.yaml`, `sdum_base.yaml` or `sdum_large.yaml` under
`configs/models/`. Set `sdum_source_root`, the local `checkpoint`, and its
matching JSON `config`. All variants use `CMRBENCH_SDUM_PYTHON`.

The source revision is `99be712b2e9fd34bf6a2f709373d311354fbda96`.
Retain the upstream PyTorch/MONAI and other model dependencies.
Upstream: [NV-Raw2Insights-MRI](https://github.com/NVIDIA-Medtech/NV-Raw2insights-MRI).

The adapter preserves cyclic five-frame windows, internal sensitivity estimation,
CUDA BF16 execution and RSS magnitude output. Base/Large use acquisition and
sampling conditioning. External maps do not replace the internal estimator.
Configure physical sampling and model conditioning separately; runtime acceptance
does not establish training exposure.

## CardioMM

The adapter is available, but its author-provided reconstruction weights are
**confidential and are not provided or redistributed**. Separately authorized
users may point `configs/models/cardiomm.yaml` to their own local checkpoint.
No public checkpoint access is implied.

Configure `source_root` at `abb6f8a4e293426736467c9859a5f5755c38c8aa`,
the authorized local `checkpoint`, and `clip_dir`. The pinned loader expects
CLIP at `<source_root>/clip-vit-base-patch16`; these paths must agree.
Upstream: [CardioMM](https://github.com/wangziblake/CardioMM_MMCMR-427K).

Supply actual `lifespan`, `field_strength`, `vendor`, `scanner`, `modality`
and `view` values. The YAML's acquisition values are examples from the original
study. Preserve batch size 1, cached text conditioning and `no_grad`.
The adapter reconstructs frames independently with internal sensitivity maps,
retaining the released model's preprocessing.

## CardioMM sampling

CardioMM sampling algorithms are not bundled. Obtain the original public
[CardioMM source](https://github.com/wangziblake/CardioMM_MMCMR-427K/tree/abb6f8a4e293426736467c9859a5f5755c38c8aa)
at revision `abb6f8a4e293426736467c9859a5f5755c38c8aa` under its academic-use
terms. For any model using `sampling.implementation: cardiomm`, add both the
upstream repository root and its
`CardioMM_dataundersampling/Python_Reimpl_Version` directory to the reconstruction
and evaluation interpreters' `PYTHONPATH`. Use your platform's path separator (`:` on POSIX,
`;` on Windows). This is separate from selecting the CardioMM model adapter.

If you already ran the Linux CardioMM setup, its pinned checkout is at
`.mrbench/source/cardiomm`. To use only its samplers, you can obtain the public
source directly, without running model setup. From the MRBench checkout root:

```bash
git clone --no-checkout https://github.com/wangziblake/CardioMM_MMCMR-427K.git external/cardiomm
git -C external/cardiomm checkout --detach abb6f8a4e293426736467c9859a5f5755c38c8aa
export SAMPLER_ROOT="$PWD/external/cardiomm"
export PYTHONPATH="$SAMPLER_ROOT:$SAMPLER_ROOT/CardioMM_dataundersampling/Python_Reimpl_Version${PYTHONPATH:+:$PYTHONPATH}"
```

When reusing the checkout from model setup, set `SAMPLER_ROOT="$PWD/.mrbench/source/cardiomm"`
instead. For `random` and `radial`, the pinned checkout also contains the
fastMRI package used by its training sampler. Append that directory if your
environment does not already provide the required fastMRI module:

```bash
export PYTHONPATH="$PYTHONPATH:$SAMPLER_ROOT/CardioMM_reconstruction"
```

These two selectors need a compatible PyTorch installation and fastMRI's import
dependencies, including h5py, pandas and tqdm, in both interpreters when
evaluation is enabled. The other four selectors use NumPy, SciPy and scikit-image.
Run `python -m cmrbench.sampling.preflight --current-runtime` with each
interpreter to see the individual PASS/FAIL results. The check uses synthetic
k-space geometry and requires no reconstruction weights.

MRBench checks the called source files against pinned SHA-256 fingerprints
(normalizing Windows line endings) and fails if the code is missing or differs.
Keep the entire upstream checkout at the pinned revision, including its helpers.
There is no automatic download, copied algorithm or alternative-sampler fallback.
Tests exercising CardioMM sampling require the same external source and dependencies.
The existing canonical layout, ACS validation, radial acceleration scale and
explicit Gaussian/Python random seed policies are retained.

## Evidence and terms

Keep nominal/actual acceleration, physical mask identity, model conditioning,
adapter/source versions, checkpoint identifiers and runtime versions with each
run. Document shifted sampling conditions explicitly. See the
[evaluation protocol](evaluation_protocol.md).

The frozen Dashboard cohort uses RAM DeepInv, SDUM Base and CardioMM.
Other available variants are capabilities, not additional models in that table.
Validate model inference on the intended hardware using the generated cine configuration.
First-party licensing is pending. Preserve [existing notices](../THIRD_PARTY_NOTICES.md) and
[VISTA restrictions](../cmrbench/vista/NOTICE.md).
