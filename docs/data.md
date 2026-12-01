# Preparing data for CMRBench

The canonical interface describes complete subjects, while permitting different
spatial sizes and coil counts between subjects. Complex k-space is stored as
`[slice,time,kx,ky,coil]`. A physical mask has the same first four dimensions and
contains no coil dimension. A reference is optional for reconstruction and
required for reference-based evaluation.

## Bundled samples

The [sample directory](../examples/samples/) contains synthetic inputs for each
reader. Run the commands from the repository root with the package installed.

```bash
python -m zipfile -e examples/samples/prepared_cine.zip outputs/demo_cine
python -m cmrbench.run_experiment --config examples/prepared_cine.yaml

python -m pip install ".[fastmri]"
python -m cmrbench.run_experiment --config examples/cmrxrecon2024_sax.yaml
python -m cmrbench.run_experiment --config examples/cmrxrecon2024_lax.yaml
python -m cmrbench.run_experiment --config examples/fastmri.yaml
```

Each config writes its own reconstruction, run metadata and numerical metrics
under `outputs/`. The `fastmri` extra supplies HDF5 and SigPy for both external
formats. Dataset and output paths in the YAML are relative to the working
directory. A `model.config` path is relative to that YAML file.

## The prepared cine reader

The bundled analytic case uses `S=12`, `T=25`, `X=192`, `Y=156`, and `C=15`. Your own prepared data can use different dimensions. For a manifest subject `ExampleCase`, prepare:

```text
preprocess/
  norm_img_ExampleCase.txt.npy       # complex [S,T,X,Y,1]
  cc_smap_15_ExampleCase.txt.npy     # complex [S,1,X,Y,15]
```

Use a CSV with at least `filename` and `split`:

```csv
filename,split,cohort_type
ExampleCase,evaluation,example
```

The filename's stem identifies the subject; split names are explicit selections,
not automatically generated partitions. Additional columns are retained as
metadata. Set `sensitivity_map_coils` to match the filename and array. The arrays must be finite and complex. Sensitivity maps may also have shape `[S,T,X,Y,C]` when maps vary over time. The reader
forms `coil_images = reference * sensitivity_maps`, then applies the common
centered orthonormal FFT. This establishes a retrospective benchmark source;
it does not recover raw scanner measurements or prescribe preprocessing for a
new cohort. Do not silently replace the reference with RSS.

Model-specific normalization, padding, coil conversion and inverse transforms
belong inside adapters. Evaluation normalization belongs in the evaluator and
does not change saved scientific arrays.

## CMRxRecon2024 cardiac cine

Obtain the dataset through the [official access portal](https://www.synapse.org/Synapse:syn54951257/wiki/627141).
Use a fully sampled `TrainingSet/FullSample/<subject>/cine_sax.mat` or
`cine_lax.mat`. The reader expects MATLAB v7.3/HDF5 with a `kspace_full` dataset
in `[T,S,C,Ky,Kx]` order for SAX and `[T,View,C,Ky,Kx]` for LAX. It accepts
native complex values or floating `real` and `imag` fields. The reference is
the fully sampled RSS image.

Start with [SAX](../examples/cmrxrecon2024_sax.yaml) or
[LAX](../examples/cmrxrecon2024_lax.yaml). Set `dataset.preprocess_root` to the
data root and `dataset.manifest` to the relative MAT path. Set `dataset.split`
to match the split directory. For LAX, select the zero-based `view_index` after
checking the ordering in your data. A cohort CSV can be used in place of
one MAT path. It must contain `filename` (the MAT path under the data root) and
`split`. The example uses complex temporal averaging of acquired ACS for
ESPIRiT. The synthetic MAT files exercise the reader and contain analytically
generated k-space. See the [official data rules](https://cmrxrecon.github.io/2024/FAQ.html#rules).

## Raw fastMRI

Install the optional preparation dependencies with `python -m pip install ".[fastmri]"`
in the core preparation/evaluation environment. The reader loads raw HDF5
`kspace` and `reconstruction_rss`, performs a centered complex image-domain crop
to reference geometry, and maps static images into the canonical time dimension
`T=1`. It does not use RSS as a complex model input or impose cine temporal
semantics on static data.

Obtain actual data from the [NYU fastMRI portal](https://fastmri.med.nyu.edu/). Start with [fastmri.yaml](../examples/fastmri.yaml) for zero-filled reconstruction or [fastmri_ram.yaml](../examples/fastmri_ram.yaml) for RAM. Set `dataset.preprocess_root` to the folder containing the HDF5 file and `dataset.domain` to `brain` or `knee`. Expected file shapes are `kspace [S,C,H,W]` and `reconstruction_rss [S,Href,Wref]`.
`dataset.manifest` is the selected HDF5 basename for this reader, while
`dataset.selection.slices` is `all` or an integer. This differs from cine's CSV
manifest. Choose valid static QC phase index `[0]` and leave cine GIF output off.

Sensitivity maps for RAM can be provided or estimated with the SigPy ESPIRiT
backend **after** applying the actual acquisition mask. Calibration uses only
acquired ACS; unacquired source samples cannot enter map estimation. See
[the detailed fastMRI input guide](fastmri_multicoil_input.md). A new experiment
must state its reference definition; cine's constructed complex reference and
fastMRI's RSS reference should not be pooled into one leaderboard.

## Already acquired undersampled data

The interfaces support `sampling.mode: acquired`: the reader returns the actual
undersampled measurements and their acquisition mask, which preparation
preserves. The prepared cine, CMRxRecon and fastMRI examples start from complete data. The fastMRI configuration uses the validation split. There is no universal raw
scanner/DICOM loader in this release. Add a reader for your acquired format
rather than discarding its mask or applying a second retrospective mask.

For complete k-space and a separate binary NumPy mask, follow the
[user-provided mask example](sampling_protocol.md#use-your-own-mask).
