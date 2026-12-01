"""Run the bundled examples against an installed, non-editable MRBench wheel."""

import csv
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


def main():
    assert not Path(cmrbench.__file__).resolve().is_relative_to(ROOT), "Install MRBench without -e"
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
