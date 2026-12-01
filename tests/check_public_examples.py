"""Run the bundled examples against an installed, non-editable MRBench wheel."""

import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import cmrbench
from cmrbench.experiment.config import ExperimentConfig


ROOT = Path(__file__).resolve().parents[1]
PERTURBATIONS = ("noise", "mistriggering", "respiratory", "scaling", "magnitude")


def check_run(work, config, script=None):
    entry = ["-m", "cmrbench.run_experiment"] if script is None else [str(script)]
    subprocess.run(
        [sys.executable, "-I", *entry, "--config", str(config)],
        cwd=work,
        check=True,
    )
    output = work / ExperimentConfig.load(config).output.root
    with (output / "evaluation/metrics_v2.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows, output
    for row in rows:
        assert all(math.isfinite(float(row[k])) for k in ("reconstruction_nrmse", "reconstruction_psnr", "reconstruction_ssim")), row
    evaluation = output / "evaluation"
    metrics = json.loads((evaluation / "metrics_v2.json").read_text(encoding="utf-8"))
    provenance = json.loads((evaluation / "evaluation_metadata.json").read_text(encoding="utf-8"))
    assert len(metrics["subjects"]) == len(provenance["subjects"]) == 1, output
    return provenance["subjects"][0]


def check_external_mask(work):
    import numpy as np
    from cmrbench.utils.fft import fft2c, ifft2c

    subject = check_run(work, work / "examples/experiments/external_mask.yaml")
    mask_path = work / "examples/samples/toy_mask_t_ky.npy"
    compact = np.load(mask_path, allow_pickle=False)
    assert compact.shape == (24, 64) and compact.dtype == np.bool_
    assert np.all(compact.sum(axis=1) == 22)
    expanded = np.broadcast_to(compact[None, :, None, :], (2, 24, 64, 64))
    digest = hashlib.sha256(expanded.astype(np.uint8).tobytes()).hexdigest()
    sampling = subject["sampling"]
    assert sampling["verified_binary_mask_sha256"] == digest
    assert sampling["sampling_parameters"]["mask_file_sha256"] == hashlib.sha256(mask_path.read_bytes()).hexdigest()
    assert math.isclose(sampling["actual_acceleration"], 64 / 22)

    data = work / "outputs/toy_data"
    reference = np.load(data / "norm_img_ToyCine.txt.npy", allow_pickle=False)
    maps = np.load(data / "cc_smap_4_ToyCine.txt.npy", allow_pickle=False)
    masked = fft2c(reference * maps) * expanded[..., None]
    expected = np.sum(ifft2c(masked) * maps.conj(), axis=-1)
    saved = work / "outputs/external_mask/subjects/ToyCine_reconstruction.npy"
    np.testing.assert_allclose(np.load(saved, allow_pickle=False), expected, rtol=1e-6, atol=1e-7)


def main():
    checkout_package = (ROOT / "cmrbench").resolve()
    assert not Path(cmrbench.__file__).resolve().is_relative_to(checkout_package), "Install MRBench without -e"
    for model in ("ram", "sdum", "cardiomm"):
        assert ExperimentConfig.load(ROOT / f"examples/cine_{model}.yaml").model.name == model

    with TemporaryDirectory(prefix="mrbench-examples-") as directory:
        work = Path(directory)
        shutil.copytree(ROOT / "examples", work / "examples")
        subprocess.run(
            [sys.executable, "-I", "-m", "zipfile", "-e",
             "examples/samples/prepared_cine.zip", "outputs/demo_cine"],
            cwd=work, check=True,
        )
        for name, shape in {
            "cmrxrecon2024_sax": [1, 6, 40, 36],
            "cmrxrecon2024_lax": [1, 6, 40, 36],
            "fastmri": [1, 1, 40, 36],
        }.items():
            subject = check_run(work, work / f"examples/{name}.yaml")
            assert subject["canonical_shape"] == shape, subject["canonical_shape"]

        subprocess.run(
            [sys.executable, "-I", "examples/make_toy_data.py"],
            cwd=work, check=True,
        )
        for name in ("acceleration_r8", "sampling_kt_uniform", "acs_low", "vista_no_acs"):
            check_run(work, work / f"examples/experiments/{name}.yaml")
        check_external_mask(work)
        measurements = set()
        masks = set()
        for name in PERTURBATIONS:
            subject = check_run(
                work, work / f"examples/experiments/{name}.yaml",
                script=ROOT / "scripts/run_perturbation.py",
            )
            condition = subject["perturbation"]
            assert condition["kind"] == name, condition
            measurements.add(condition["measurement_sha256"])
            masks.add(subject["sampling"]["verified_binary_mask_sha256"])
        assert len(measurements) == len(PERTURBATIONS)
        assert len(masks) == 1 and None not in masks, "The perturbations must share the same sampling mask"

        subject = check_run(work, work / "examples/prepared_cine.yaml")
        assert subject["canonical_shape"] == [12, 25, 192, 156], subject["canonical_shape"]


if __name__ == "__main__":
    main()
