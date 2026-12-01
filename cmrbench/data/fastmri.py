"""fastMRI multi-coil slice/volume loading and geometry-only input preparation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from cmrbench.data.base import CineMRIDataset
from cmrbench.data.sample import CineMRISample


class FastMRIMulticoilDataset(CineMRIDataset):
    """One HDF5 subject: either its complete volume or a legacy smoke slice."""

    def __init__(
        self,
        root: str | Path,
        *,
        filename: str,
        slice_index: int | str,
        split: str,
        anatomy: str,
        input_prewhitened: bool | None = False,
        input_prewhitening_source: str = "fastmri_multicoil raw-input default",
    ) -> None:
        source_name = Path(filename)
        if source_name.name != filename or source_name.suffix.lower() != ".h5":
            raise ValueError(
                "fastMRI filename must be one HDF5 basename without directories"
            )
        if split not in {"validation", "val"}:
            raise ValueError(
                "the generic fastMRI dataset currently supports only the "
                "validation split"
            )
        normalized_anatomy = str(anatomy).strip().lower()
        if normalized_anatomy not in {"brain", "knee"}:
            raise ValueError("fastMRI anatomy must be 'brain' or 'knee'")
        if input_prewhitened is not None and not isinstance(input_prewhitened, bool):
            raise ValueError("input_prewhitened must be Boolean or null")
        if slice_index != "all":
            if (
                isinstance(slice_index, bool)
                or not isinstance(slice_index, (int, np.integer))
            ):
                raise ValueError("fastMRI slice_index must be an integer or 'all'")
            if int(slice_index) < 0:
                raise ValueError("fastMRI slice_index must be nonnegative")
        self.root = Path(root).expanduser()
        self.filename = filename
        self.slice_index = "all" if slice_index == "all" else int(slice_index)
        self.split = "validation" if split == "val" else split
        self.anatomy = normalized_anatomy
        self.input_prewhitened = input_prewhitened
        self.input_prewhitening_source = input_prewhitening_source

    @property
    def source_path(self) -> Path:
        return self.root / self.filename

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> CineMRISample:
        if index != 0:
            raise IndexError(index)
        sample = (
            load_fastmri_multicoil_volume(self.source_path)
            if self.slice_index == "all"
            else load_fastmri_multicoil_slice(self.source_path, self.slice_index)
        )
        sample.metadata.update(
            {
                "dataset": "fastmri_multicoil",
                "anatomy": self.anatomy,
                "split": self.split,
                "source_slice": None if self.slice_index == "all" else self.slice_index,
                "slice_selection": self.slice_index,
                "input_preprocessing": {
                    "prewhitened": self.input_prewhitened,
                    "source": self.input_prewhitening_source,
                    "prewhitening_applied_by_cmrbench": False,
                },
            }
        )
        return sample


def validate_fastmri_multicoil_kspace(kspace: np.ndarray) -> np.ndarray:
    """Validate one raw fastMRI slice in official ``[C,H,W]`` layout."""

    value = np.asarray(kspace)
    if value.ndim != 3:
        raise ValueError(
            "fastMRI multi-coil k-space must have [C,H,W] shape; "
            f"received {value.shape}"
        )
    if value.shape[0] < 1:
        raise ValueError("fastMRI multi-coil k-space has no coils")
    if not np.iscomplexobj(value):
        raise TypeError("fastMRI multi-coil k-space must be complex")
    if not (
        np.all(np.isfinite(value.real)) and np.all(np.isfinite(value.imag))
    ):
        raise ValueError("fastMRI multi-coil k-space contains NaN or Inf")
    return value


def center_crop_fastmri_kspace_to_reference(
    kspace: np.ndarray, reference_shape: tuple[int, int]
) -> np.ndarray:
    """Image-domain center crop all coils, then return k-space.

    The two transforms are centered and orthonormal.  There is no resize,
    magnitude conversion, RSS/VCC, coil compression, or intensity scaling.
    """

    value = validate_fastmri_multicoil_kspace(kspace)
    if len(reference_shape) != 2:
        raise ValueError("fastMRI reference shape must contain exactly H and W")
    crop_height, crop_width = (int(item) for item in reference_shape)
    _coils, source_height, source_width = value.shape
    if (
        crop_height < 1
        or crop_width < 1
        or crop_height > source_height
        or crop_width > source_width
    ):
        raise ValueError(
            f"reference crop {(crop_height, crop_width)} does not fit raw "
            f"k-space spatial shape {(source_height, source_width)}"
        )

    coil_images = _ifft2c_coil_first(value)
    top = (source_height - crop_height) // 2
    left = (source_width - crop_width) // 2
    cropped_images = coil_images[
        :, top : top + crop_height, left : left + crop_width
    ]
    cropped_kspace = _fft2c_coil_first(cropped_images)
    return cropped_kspace.astype(value.dtype, copy=False)


def fastmri_kspace_to_canonical(kspace: np.ndarray) -> np.ndarray:
    """Map one static fastMRI slice ``[C,H,W]`` to ``[1,1,H,W,C]``."""

    value = validate_fastmri_multicoil_kspace(kspace)
    return np.transpose(value, (1, 2, 0))[None, None]


def fastmri_reference_to_canonical(reference: np.ndarray) -> np.ndarray:
    """Map one fastMRI magnitude reference ``[H,W]`` to ``[1,1,H,W]``."""

    value = np.asarray(reference)
    if value.ndim != 2:
        raise ValueError(
            f"fastMRI reference must have [H,W] shape; received {value.shape}"
        )
    if not np.issubdtype(value.dtype, np.number):
        raise TypeError("fastMRI reference must be numeric")
    if np.iscomplexobj(value):
        raise TypeError("fastMRI reconstruction_rss reference must be real-valued")
    if not np.all(np.isfinite(value)):
        raise ValueError("fastMRI reference contains NaN or Inf")
    return value[None, None]


def build_fastmri_multicoil_slice(
    subject_id: str,
    raw_kspace: np.ndarray,
    reference: np.ndarray,
    *,
    source_file: str | Path | None = None,
    source_slice: int | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> CineMRISample:
    """Build an unsampled canonical sample from one official fastMRI slice."""

    reference_array = np.asarray(reference)
    canonical_reference = fastmri_reference_to_canonical(reference_array)
    cropped_kspace = center_crop_fastmri_kspace_to_reference(
        raw_kspace, tuple(map(int, reference_array.shape))
    )
    canonical_kspace = fastmri_kspace_to_canonical(cropped_kspace)
    details = dict(metadata or {})
    details["fastmri_input_preparation"] = {
        "source_layout": "[C,H,W]",
        "canonical_layout": "[S,T,Kx,Ky,C]",
        "raw_kspace_shape": list(np.asarray(raw_kspace).shape),
        "cropped_kspace_shape": list(cropped_kspace.shape),
        "reference_shape": list(reference_array.shape),
        "crop_domain": "complex_coil_image_domain",
        "fft": "centered_orthonormal",
        "resize": None,
        "magnitude_conversion": False,
        "coil_combination": None,
        "coil_compression": None,
        "normalization": None,
        "source_file": str(source_file) if source_file is not None else None,
        "source_slice": source_slice,
    }
    return CineMRISample(
        subject_id=subject_id,
        kspace=canonical_kspace,
        reference=canonical_reference,
        sensitivity_maps=None,
        metadata=details,
    )


def load_fastmri_multicoil_slice(
    path: str | Path, slice_index: int
) -> CineMRISample:
    """Load only one slice from an official fastMRI multi-coil HDF5 volume."""

    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "loading fastMRI HDF5 files requires h5py; install the fastmri extra"
        ) from exc

    source = Path(path)
    with h5py.File(source, "r") as handle:
        if "kspace" not in handle:
            raise ValueError(f"fastMRI file lacks required kspace dataset: {source}")
        if "reconstruction_rss" not in handle:
            raise ValueError(
                f"fastMRI multi-coil file lacks reconstruction_rss: {source}"
            )
        volume = handle["kspace"]
        reference_volume = handle["reconstruction_rss"]
        if volume.ndim != 4:
            raise ValueError(
                "fastMRI kspace dataset must have [slice,C,H,W] shape; "
                f"received {volume.shape}"
            )
        if reference_volume.ndim != 3 or reference_volume.shape[0] != volume.shape[0]:
            raise ValueError(
                "fastMRI reconstruction_rss must have [slice,H,W] shape and "
                "match the kspace slice count"
            )
        index = int(slice_index)
        if index < 0 or index >= volume.shape[0]:
            raise IndexError(
                f"slice_index={index} is outside volume with {volume.shape[0]} slices"
            )
        raw_kspace = np.asarray(volume[index])
        reference = np.asarray(reference_volume[index])
        attributes = {
            str(key): _metadata_scalar(value) for key, value in handle.attrs.items()
        }

    return build_fastmri_multicoil_slice(
        f"{source.stem}_slice{index:03d}",
        raw_kspace,
        reference,
        source_file=source.resolve(),
        source_slice=index,
        metadata={"fastmri_hdf5_attributes": attributes},
    )


def load_fastmri_multicoil_volume(path: str | Path) -> CineMRISample:
    """Read every slice of one HDF5 subject, applying the validated slice crop.

    The source HDF5 is indexed slice by slice so the raw [S,C,H,W] tensor is
    never materialized a second time in memory.  No cross-slice operation is
    performed on the complex multi-coil data.
    """

    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError(
            "loading fastMRI HDF5 files requires h5py; install the fastmri extra"
        ) from exc

    source = Path(path)
    with h5py.File(source, "r") as handle:
        if "kspace" not in handle or "reconstruction_rss" not in handle:
            raise ValueError("fastMRI volume requires kspace and reconstruction_rss")
        volume = handle["kspace"]
        references = handle["reconstruction_rss"]
        if volume.ndim != 4 or references.ndim != 3:
            raise ValueError("fastMRI volume requires kspace [S,C,H,W] and reconstruction_rss [S,H,W]")
        if volume.shape[0] < 1 or references.shape[0] != volume.shape[0]:
            raise ValueError("fastMRI kspace and reconstruction_rss slice counts must match and be nonempty")
        source_shape = tuple(int(value) for value in volume.shape)
        reference_shape = tuple(int(value) for value in references.shape)
        attributes = {
            str(key): _metadata_scalar(value) for key, value in handle.attrs.items()
        }
        kspace_slices: list[np.ndarray] = []
        reference_slices: list[np.ndarray] = []
        expected_shape: tuple[int, int, int] | None = None
        for index in range(source_shape[0]):
            raw = np.asarray(volume[index])
            reference = np.asarray(references[index])
            prepared = build_fastmri_multicoil_slice(
                source.stem,
                raw,
                reference,
                source_file=source.resolve(),
                source_slice=index,
            )
            current_shape = tuple(int(value) for value in prepared.kspace.shape[2:])
            if expected_shape is None:
                expected_shape = current_shape
            elif current_shape != expected_shape:
                raise ValueError(
                    f"fastMRI slice {index} has canonical shape {current_shape}, "
                    f"expected {expected_shape}; no padding or resize is allowed"
                )
            kspace_slices.append(prepared.kspace[0])
            reference_slices.append(prepared.reference[0])

    canonical_kspace = np.stack(kspace_slices, axis=0)
    canonical_reference = np.stack(reference_slices, axis=0)
    return CineMRISample(
        subject_id=source.stem,
        kspace=canonical_kspace,
        reference=canonical_reference,
        sensitivity_maps=None,
        metadata={
            "fastmri_hdf5_attributes": attributes,
            "fastmri_input_preparation": {
                "source_layout": "[S,C,H,W]",
                "canonical_layout": "[S,T,Kx,Ky,C]",
                "raw_kspace_shape": list(source_shape),
                "cropped_kspace_shape": list(canonical_kspace.shape),
                "reference_shape": list(reference_shape),
                "crop_domain": "complex_coil_image_domain_per_slice",
                "fft": "centered_orthonormal",
                "resize": None,
                "magnitude_conversion": False,
                "coil_combination": None,
                "coil_compression": None,
                "normalization": None,
                "source_file": str(source.resolve()),
                "source_slice": None,
                "slice_selection": "all",
            },
            "number_of_slices": source_shape[0],
            "number_of_frames": 1,
            "number_of_coils": source_shape[1],
        },
    )


def _fft2c_coil_first(image: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(image, axes=(-2, -1)), axes=(-2, -1), norm="ortho"),
        axes=(-2, -1),
    )


def _ifft2c_coil_first(kspace: np.ndarray) -> np.ndarray:
    return np.fft.fftshift(
        np.fft.ifft2(
            np.fft.ifftshift(kspace, axes=(-2, -1)),
            axes=(-2, -1),
            norm="ortho",
        ),
        axes=(-2, -1),
    )


def _metadata_scalar(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


__all__ = [
    "build_fastmri_multicoil_slice",
    "center_crop_fastmri_kspace_to_reference",
    "FastMRIMulticoilDataset",
    "fastmri_kspace_to_canonical",
    "fastmri_reference_to_canonical",
    "load_fastmri_multicoil_slice",
    "load_fastmri_multicoil_volume",
    "validate_fastmri_multicoil_kspace",
]
