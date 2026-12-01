"""Regenerate MRBench's synthetic samples from analytic objects and coil maps."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np


def phantom(slices, phases, nx, ny, coils):
    x, y = np.meshgrid(
        np.linspace(-1, 1, nx), np.linspace(-1, 1, ny), indexing="ij"
    )
    image = np.empty((slices, phases, nx, ny, 1), dtype="<c8")
    maps = np.empty((slices, 1, nx, ny, coils), dtype="<c8")
    object_phase = np.exp(1j * np.round(12 * (0.25 * x + 0.15 * y)) / 12)
    background = 0.15 * ((x / 0.8)**2 + (y / 0.65)**2 < 1)
    for s in range(slices):
        section = s / max(1, slices - 1)
        for t in range(phases):
            r = 0.27 + 0.04 * np.cos(2 * np.pi * t / phases) - 0.07 * section
            radius = np.hypot(x - 0.12 * section, (y + 0.08) / 0.85)
            wall = (radius >= r) & (radius < r + 0.09)
            cavity = radius < r
            image[s, t, ..., 0] = (background + 0.85 * wall + 0.39 * cavity) * object_phase
    coil_grid = np.empty((nx, ny, coils), dtype=np.complex64)
    for c in range(coils):
        angle = 2 * np.pi * c / coils
        proj = x * np.cos(angle) + y * np.sin(angle)
        transverse = x * np.sin(angle) - y * np.cos(angle)
        amplitude = np.round(12 * (1 + 0.25 * proj)) / 12
        phase = np.round(12 * 0.45 * transverse) / 12
        coil_grid[..., c] = amplitude * np.exp(1j * phase)
    coil_grid /= np.linalg.norm(coil_grid, axis=-1, keepdims=True)
    maps[:, 0] = coil_grid
    return image, maps


def write_cine(root):
    image, maps = phantom(12, 25, 192, 156, 15)
    with ZipFile(root / "prepared_cine.zip", "w", compression=ZIP_DEFLATED) as archive:
        members = {
            "norm_img_DemoCine.txt.npy": image,
            "cc_smap_15_DemoCine.txt.npy": maps,
        }
        for name, array in members.items():
            member = ZipInfo(name)
            member.compress_type = ZIP_DEFLATED
            with archive.open(member, "w") as stream:
                np.save(stream, array, allow_pickle=False)
        archive.writestr(
            ZipInfo("manifest.csv"),
            "filename,split,cohort_type\nDemoCine,development,synthetic\n",
        )


def write_toy_mask(root):
    # Shift the outer lines by one Ky position per frame and retain eight ACS lines.
    frames = np.arange(24)[:, None]
    ky = np.arange(64)[None, :]
    mask = (ky - frames) % 4 == 0
    mask[:, 28:36] = True
    np.save(root / "toy_mask_t_ky.npy", mask, allow_pickle=False)


def write_hdf5(root):
    import h5py
    from cmrbench.utils.fft import fft2c

    image, maps = phantom(1, 6, 40, 36, 4)
    coil_images = image * maps
    kspace = fft2c(coil_images).astype("<c8")
    rss = np.linalg.norm(coil_images, axis=-1).astype("<f4")
    with h5py.File(root / "synthetic_fastmri.h5", "w") as handle:
        handle.create_dataset("kspace", data=kspace[:, 0].transpose(0, 3, 1, 2), compression="gzip")
        handle.create_dataset("reconstruction_rss", data=rss[:, 0], compression="gzip")

    directory = root / "cmrxrecon2024" / "TrainingSet" / "FullSample" / "DemoCine"
    directory.mkdir(parents=True, exist_ok=True)
    sax = kspace.transpose(1, 0, 4, 3, 2)
    # Three analytic views exercise view selection through the real reader.
    views = np.repeat(coil_images, 3, axis=0)
    views[1] = views[1, :, ::-1]
    views[2] = views[2, :, :, ::-1]
    lax = fft2c(views).astype("<c8").transpose(1, 0, 4, 3, 2)
    for series, values in (("sax", sax), ("lax", lax)):
        # Use explicit real/imag fields as in MATLAB v7.3 storage.
        structured = values.view([("real", "<f4"), ("imag", "<f4")])
        with h5py.File(directory / f"cine_{series}.mat", "w") as handle:
            handle.create_dataset("kspace_full", data=structured, compression="gzip")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/generated_samples"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_toy_mask(args.output)
    write_cine(args.output)
    write_hdf5(args.output)


if __name__ == "__main__":
    main()
