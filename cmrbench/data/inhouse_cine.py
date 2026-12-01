"""Manifest-backed reader for established preprocessed in-house cine arrays."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np

from cmrbench.data.base import CineMRIDataset
from cmrbench.data.manifest import CohortManifest, ManifestRecord
from cmrbench.data.sample import CineMRISample
from cmrbench.utils.fft import fft2c

SampleReader = Callable[[ManifestRecord], CineMRISample]


class InHouseCineDataset(CineMRIDataset):
    """Load the established reference/sensitivity products in manifest order.

    This reader does not redesign preprocessing and does not read scanner HDF5.
    It synthesizes complete benchmark k-space from the stored normalized
    reference and coil-compressed sensitivity maps.
    """

    def __init__(
        self,
        manifest: CohortManifest,
        split: str,
        preprocess_root: str | Path | None = None,
        reader: SampleReader | None = None,
        *,
        sensitivity_map_coils: int = 15,
    ):
        if reader is None and preprocess_root is None:
            raise ValueError("preprocess_root is required when no custom reader is supplied")
        self.records = manifest.select(split=split)
        self.split = split
        self.preprocess_root = Path(preprocess_root) if preprocess_root is not None else None
        self.sensitivity_map_coils = sensitivity_map_coils
        self.reader = reader

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> CineMRISample:
        record = self.records[index]
        if self.reader is not None:
            sample = self.reader(record)
        else:
            sample = load_inhouse_cine_sample(
                record.subject_id,
                self.preprocess_root,
                manifest_metadata=record.as_metadata(),
                sensitivity_map_coils=self.sensitivity_map_coils,
            )
        if sample.subject_id != record.subject_id:
            raise ValueError(
                f"reader returned subject_id {sample.subject_id!r} for "
                f"manifest subject {record.subject_id!r}"
            )
        sample.metadata = {**record.as_metadata(), **sample.metadata}
        return sample


def inhouse_array_paths(
    subject: str,
    preprocess_root: str | Path,
    *,
    sensitivity_map_coils: int = 15,
) -> tuple[Path, Path]:
    """Return established filenames using a robust subject stem."""

    subject_id = Path(subject).stem
    root = Path(preprocess_root)
    return (
        root / f"norm_img_{subject_id}.txt.npy",
        root / f"cc_smap_{sensitivity_map_coils}_{subject_id}.txt.npy",
    )


def load_inhouse_arrays(
    subject: str,
    preprocess_root: str | Path,
    *,
    sensitivity_map_coils: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and validate stored ``norm_imgc`` and ``cc_smap`` arrays."""

    image_path, sensitivity_path = inhouse_array_paths(
        subject,
        preprocess_root,
        sensitivity_map_coils=sensitivity_map_coils,
    )
    if not image_path.is_file():
        raise FileNotFoundError(f"in-house normalized image not found: {image_path}")
    if not sensitivity_path.is_file():
        raise FileNotFoundError(f"in-house sensitivity maps not found: {sensitivity_path}")
    norm_imgc = np.load(image_path, allow_pickle=False)
    sensitivity_maps = np.load(sensitivity_path, allow_pickle=False)
    validate_inhouse_arrays(norm_imgc, sensitivity_maps)
    return norm_imgc, sensitivity_maps


def validate_inhouse_arrays(
    norm_imgc: np.ndarray, sensitivity_maps: np.ndarray
) -> None:
    if norm_imgc.ndim != 5 or norm_imgc.shape[-1] != 1:
        raise ValueError(
            "norm_imgc must have [S,T,X,Y,1] shape; "
            f"received {norm_imgc.shape}"
        )
    if sensitivity_maps.ndim != 5:
        raise ValueError(
            "cc_smap must have [S,1,X,Y,C] (or supported [S,T,X,Y,C]) "
            f"shape; received {sensitivity_maps.shape}"
        )
    if sensitivity_maps.shape[1] not in (1, norm_imgc.shape[1]):
        raise ValueError("cc_smap time dimension must be 1 or equal norm_imgc T")
    if sensitivity_maps.shape[0] != norm_imgc.shape[0]:
        raise ValueError("norm_imgc and cc_smap slice dimensions do not match")
    if sensitivity_maps.shape[2:4] != norm_imgc.shape[2:4]:
        raise ValueError("norm_imgc and cc_smap X/Y dimensions do not match")
    if sensitivity_maps.shape[-1] < 1:
        raise ValueError("cc_smap must contain at least one coil")


def build_inhouse_cine_sample(
    subject: str,
    norm_imgc: np.ndarray,
    sensitivity_maps: np.ndarray,
    *,
    manifest_metadata: dict[str, Any] | None = None,
) -> CineMRISample:
    """Construct complete benchmark k-space without altering stored values."""

    validate_inhouse_arrays(norm_imgc, sensitivity_maps)
    subject_id = Path(subject).stem
    coil_images = norm_imgc * sensitivity_maps
    complete_benchmark_kspace = fft2c(coil_images)
    slices, frames, matrix_x, matrix_y, coils = complete_benchmark_kspace.shape
    metadata = {
        **dict(manifest_metadata or {}),
        "subject_id": subject_id,
        "number_of_slices": slices,
        "number_of_frames": frames,
        "matrix_x": matrix_x,
        "matrix_y": matrix_y,
        "number_of_coils": coils,
        "kspace_semantics": "complete_benchmark_kspace",
    }
    return CineMRISample(
        subject_id=subject_id,
        kspace=complete_benchmark_kspace,
        mask=None,
        reference=norm_imgc[..., 0],
        sensitivity_maps=sensitivity_maps,
        metadata=metadata,
    )


def load_inhouse_cine_sample(
    subject: str,
    preprocess_root: str | Path | None,
    *,
    manifest_metadata: dict[str, Any] | None = None,
    sensitivity_map_coils: int = 15,
) -> CineMRISample:
    if preprocess_root is None:
        raise ValueError("preprocess_root is required")
    norm_imgc, sensitivity_maps = load_inhouse_arrays(
        subject,
        preprocess_root,
        sensitivity_map_coils=sensitivity_map_coils,
    )
    return build_inhouse_cine_sample(
        subject,
        norm_imgc,
        sensitivity_maps,
        manifest_metadata=manifest_metadata,
    )
