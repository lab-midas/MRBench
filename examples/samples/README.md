# Synthetic example data

All files here were generated from analytic shapes and coil maps. Use these
files to verify formats, readers and the numerical pipeline.

| File | Contents |
| --- | --- |
| `prepared_cine.zip` | One prepared cine subject with 12 slices, 25 cardiac phases, a 192 × 156 matrix, and 15 synthetic coil maps. The ZIP contains two NPY arrays and a manifest. |
| [`toy_mask_t_ky.npy`](toy_mask_t_ky.npy) | Binary `[T,Ky] = [24,64]` mask for the toy cine. Try the [external mask configuration](../experiments/external_mask.yaml). |
| `synthetic_fastmri.h5` | One static multi-coil example with `kspace` and `reconstruction_rss`. |
| `cmrxrecon2024/TrainingSet/FullSample/DemoCine/cine_sax.mat` | One synthetic SAX case with an HDF5 `kspace_full` array. |
| `cmrxrecon2024/TrainingSet/FullSample/DemoCine/cine_lax.mat` | Three synthetic LAX views with the same HDF5 layout. |

See [data setup](../../docs/data.md) for array shapes, commands and replacement
fields. To regenerate the fixtures into `outputs/generated_samples/`, install
the `fastmri` extra and run `python examples/make_public_samples.py`.
