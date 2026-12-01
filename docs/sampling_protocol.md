# Sampling and user-provided masks

Choose the physical sampling in the experiment YAML. In retrospective mode,
MRBench takes complete complex k-space `[S,T,Kx,Ky,C]`, builds or loads a binary
mask `[S,T,Kx,Ky]`, and multiplies k-space by `mask[..., None]` across all coils.
The model receives the resulting measurements and mask. Here `S` is slice,
`T` is time and `C` is coil. Model and sampler are selected independently.

## Choose a generator

For example, this section selects the SDUM k-t uniform generator at nominal
R4 with eight central calibration (ACS) lines:

```yaml
sampling:
  mode: retrospective
  method: kt_uniform
  implementation: sdum
  acceleration: 4
  seed: 1
  parameters:
    ncalib: 8
```

From the checkout root, run the [complete configuration](../examples/experiments/sampling_kt_uniform.yaml)
on CPU with the zero-filled baseline. The bundled SDUM sampler works without model weights.

```bash
python -m pip install .
python examples/make_toy_data.py
python -m cmrbench.run_experiment --config examples/experiments/sampling_kt_uniform.yaml
```

| Implementation | Methods | Inputs or dependencies |
| --- | --- | --- |
| `canonical` | `uniform` | Built into Core. For even Ky and an odd ACS width, choose `sdum` or `cardiomm` to specify the centering rule. |
| `sdum` | `uniform`, `kt_uniform`, `kt_gaussian`, `kt_radial`, `random`, `equispaced` | Built into Core. For `random` and `equispaced`, supply `center_fraction` and an integer seed. |
| `cardiomm` | `uniform`, `kt_uniform`, `kt_gaussian`, `kt_radial`, `random`, `radial` | MRBench calls the pinned, externally installed CardioMM code. Make its dependencies importable by both the reconstruction and evaluation interpreters. Sampling needs no reconstruction checkpoint. [Setup](models.md#cardiomm-sampling) |
| `cmrbench` | `vista` | Generates VISTA from the subject geometry, acceleration and seed. [Example](../examples/experiments/vista_no_acs.yaml) |
| `precomputed` | `vista` | Reads an existing VISTA text mask in `[Ky,T]` order. |
| `external` | `external_mask` | Reads your exact binary mask. See the example below. |

Use an explicit implementation and seed in shared configurations. For
generator-specific parameters, including `alpha`, radial settings, ACS and
model conditioning, see the [sampling reference](sampling_subsystem.md#constructor-and-yaml-parameter-source-of-truth).
The [registry](../cmrbench/sampling/registry.py) connects selectors to their
implementation. The [reconstruction entry point](../cmrbench/reconstruct.py)
resolves the YAML and [input preparation](../cmrbench/experiment/prepare.py)
applies the selected mask.

## Use your own mask

Start with the [external mask experiment](../examples/experiments/external_mask.yaml).
After generating the toy data above, run:

```bash
python -m cmrbench.run_experiment --config examples/experiments/external_mask.yaml
```

Its [example mask](../examples/samples/toy_mask_t_ky.npy) contains 24 frames
and 64 phase-encoding positions. Replace `mask_path` and `layout` in a copy
of the YAML to use your own file:

```yaml
sampling:
  mode: retrospective
  method: external_mask
  implementation: external
  acceleration: 4
  parameters:
    mask_path: examples/samples/toy_mask_t_ky.npy
    layout: "T,Ky"
```

Save a NumPy array with `np.save("my_mask.npy", mask)`. Use Boolean values or
exact numeric zeros and ones, with at least one sampled point. A one keeps the
measurement. Relative mask paths resolve from the command's working directory.
The same file is used for every selected subject, so its declared axes must
match each subject. For different files per subject, run separate configs.

| Declared layout | How MRBench uses it |
| --- | --- |
| `S,T,Kx,Ky` (default) | Full mask, one value per k-space location and frame. |
| `T,Ky` or `Ky,T` | Per-frame Ky lines shared across slices and Kx. |
| `Kx,Ky` | One spatial mask shared across slices and frames. |
| `T,Kx,Ky` | One spatial mask per frame, shared across slices. |

External sampling preserves the supplied support exactly, including its ACS.
Set `acceleration` to the intended nominal factor. The file determines what
is sampled. The example retains 22 of 64 Ky lines per frame, so the measured
acceleration is `64/22 ≈ 2.91` at nominal R4. In `results.csv`, check
`requested_acceleration` and `actual_acceleration`. In
`evaluation/evaluation_metadata.json`, `subjects[0].sampling.verified_binary_mask_sha256`
identifies the expanded mask verified during evaluation.

For a conditioned pretrained model, supply an accurate description of your
pattern. SDUM needs a resolvable family or explicit conditioning. CardioMM
also requires `source_identity` and `nominal_acceleration` in the mask's
provenance (`sampling.parameters.parameters`). Set its calibration width to
match your acquired center. See [model-specific rules](sampling_subsystem.md#physical-sampling-versus-model-conditioning).

## Already undersampled measurements

When your reader supplies the measured k-space **and** its acquisition mask,
use just the following sampling section:

```yaml
sampling:
  mode: acquired
```

MRBench passes both through to reconstruction and calculates the actual
acceleration from the mask. The bundled cine, CMRxRecon2024 and fastMRI
examples start from fully sampled data. A prospectively undersampled format
needs a reader that returns its measurements and mask together. [Data setup](data.md#already-acquired-undersampled-data)

## Precomputed VISTA masks

Use `method: vista`, `implementation: precomputed`, a nominal integer
acceleration and a seed. Specify `sampling.parameters.mask_path` for one
comma-delimited `[Ky,T]` text file, or set `sampling.mask_root` to a directory
containing `mask_VISTA_<Ky>x<T>_acc<R>_<seed>.txt`. The seed selects the file.
To add a centered Ky calibration strip, explicitly set `force_acs: true` and
`ncalib` under `sampling.parameters`. By default the stored support is preserved.
[Generator details and attribution](sampling_subsystem.md#upstream-implementations)
