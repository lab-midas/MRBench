"""Read released CMRxRecon2024 FullSample Cine SAX and individual LAX views."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from cmrbench.data.base import CineMRIDataset
from cmrbench.data.manifest import CohortManifest, ManifestRecord
from cmrbench.data.sample import CineMRISample
from cmrbench.utils.fft import ifft2c


# Conventional view ordering. The caller should confirm it for their file.
VIEW_MAPPING = {0: "3CH", 1: "2CH", 2: "4CH"}


def _cine_source(path: str | Path, series: str) -> Path:
    source = Path(path).expanduser()
    if source.name != f"cine_{series}.mat" or source.parent.parent.name != "FullSample":
        raise ValueError(
            f"CMRxRecon2024 Cine {series.upper()} requires FullSample/<subject>/cine_{series}.mat"
        )
    return source


def load_cmrxrecon2024_cine_sax_kspace(path: str | Path) -> np.ndarray:
    """Read the complete complex HDF5 dataset in stored [T,S,C,Ky,Kx] order."""

    native, _ = _read_kspace(_cine_source(path, "sax"), view_index=None)
    return native


def _read_kspace(
    source: Path, *, view_index: int | None
) -> tuple[np.ndarray, tuple[int, ...]]:
    try:
        import h5py
    except ImportError as exc:
        raise RuntimeError("reading CMRxRecon2024 MATLAB 7.3 files requires h5py") from exc

    with h5py.File(source, "r") as handle:
        dataset = handle.get("kspace_full")
        axis = "S" if view_index is None else "View"
        if not isinstance(dataset, h5py.Dataset) or dataset.ndim != 5 or min(dataset.shape) < 1:
            raise ValueError(
                f"{source} requires a nonempty kspace_full dataset in [T,{axis},C,Ky,Kx] order"
            )

        raw_shape = dataset.shape
        shape = raw_shape
        selection = None
        if view_index is not None:
            if view_index >= raw_shape[1]:
                raise ValueError(
                    f"{source}: view_index={view_index} is out of range for {raw_shape[1]} views"
                )
            selection = np.s_[:, view_index:view_index + 1, :, :, :]
            shape = (raw_shape[0], 1, *raw_shape[2:])

        dtype = dataset.dtype
        if dtype.kind == "c":
            kspace = np.empty(shape, dtype=dtype.newbyteorder("="))
            dataset.read_direct(kspace, source_sel=selection)
            return kspace, raw_shape

        fields = ("real", "imag")
        if set(dtype.names or ()) != set(fields):
            raise TypeError(f"{source}: kspace_full must be complex or have real/imag fields, got {dtype}")
        components = [dtype.fields[name][0] for name in fields]
        if any(component.kind != "f" for component in components):
            raise TypeError(f"{source}: kspace_full real/imag fields must be floating point, got {dtype}")

        kspace = np.empty(shape, dtype=np.result_type(np.complex64, *components))
        # Let HDF5 fill the complex buffer through its named real/imag view.
        destination = kspace.view([(name, kspace.real.dtype) for name in fields])
        dataset.read_direct(destination, source_sel=selection)
        return kspace, raw_shape


def _validate_view_index(view_index: int) -> int:
    if isinstance(view_index, bool) or not isinstance(view_index, (int, np.integer)) or view_index < 0:
        raise ValueError("Cine LAX requires dataset.selection.view_index as a nonnegative integer")
    return int(view_index)


def _sample_id(patient_id: str, view_index: int | None) -> str:
    return patient_id if view_index is None else f"{patient_id}_lax_view{view_index}"


def _load_sample(
    source: Path,
    manifest_metadata: dict[str, Any] | None = None,
    *,
    view_index: int | None = None,
) -> CineMRISample:
    patient_id = source.parent.name
    sample_id = _sample_id(patient_id, view_index)
    series = "sax" if view_index is None else "lax"
    view_metadata = {}
    if view_index is None:
        native = load_cmrxrecon2024_cine_sax_kspace(source)
        raw_shape = native.shape
        source_layout = "[T,S,C,Ky,Kx]"
    else:
        native, raw_shape = _read_kspace(source, view_index=view_index)
        source_layout = "[T,View,C,Ky,Kx]"
        view_metadata = {
            "patient_id": patient_id,
            "series": "cine_lax",
            "view_index": view_index,
            "view_label": VIEW_MAPPING.get(view_index),
            "view_label_source": "initial_index_mapping" if view_index in VIEW_MAPPING else None,
            "number_of_views": raw_shape[1],
        }

    frames, slices, coils, ky, kx = native.shape
    kspace = native.transpose(1, 0, 4, 3, 2)
    reference = np.empty(kspace.shape[:-1], dtype=kspace.real.dtype)
    # Reconstruct one slice/frame at a time instead of allocating a coil-image volume.
    for section, frame in np.ndindex(slices, frames):
        coil_images = ifft2c(kspace[section, frame])
        reference[section, frame] = np.sqrt(
            np.sum(np.abs(coil_images) ** 2, axis=-1, dtype=np.float64)
        )

    return CineMRISample(
        subject_id=sample_id,
        kspace=kspace,
        reference=reference,
        metadata={
            **(manifest_metadata or {}),
            **view_metadata,
            "subject_id": sample_id,
            "dataset": f"cmrxrecon2024_cine_{series}",
            "split": source.parent.parent.parent.name,
            "source_file": str(source.resolve()),
            "source_key": "kspace_full",
            "source_layout": source_layout,
            "raw_kspace_shape": list(raw_shape),
            "number_of_frames": frames,
            "number_of_slices": slices,
            "number_of_coils": coils,
            "matrix_x": kx,
            "matrix_y": ky,
            "kspace_semantics": "complete_benchmark_kspace",
            "reference_source": "kspace_full",
            "reference_reconstruction": "centered_orthonormal_ifft_rss",
        },
    )


class _CineDataset(CineMRIDataset):
    def __init__(self, path: str | Path, series: str, view_index: int | None) -> None:
        self.source_path = _cine_source(path, series)
        self.patient_id = self.source_path.parent.name
        self.view_index = view_index
        self.subject_id = _sample_id(self.patient_id, view_index)
        self.split = self.source_path.parent.parent.parent.name

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> CineMRISample:
        if index != 0:
            raise IndexError(index)
        return _load_sample(self.source_path, view_index=self.view_index)


class CMRxRecon2024CineSAXDataset(_CineDataset):
    """Expose one explicit FullSample MAT subject."""

    def __init__(self, path: str | Path) -> None:
        super().__init__(path, "sax", None)


class CMRxRecon2024CineLAXDataset(_CineDataset):
    """Expose one explicit FullSample MAT view as a singleton-slice sample."""

    def __init__(self, path: str | Path, *, view_index: int) -> None:
        super().__init__(path, "lax", _validate_view_index(view_index))


class _CineCohort(CineMRIDataset):
    def __init__(
        self,
        manifest: CohortManifest,
        root: Path,
        *,
        split: str,
        subject: str | None,
        series: str,
        view_index: int | None,
    ) -> None:
        self.view_index = view_index
        self._sources: list[tuple[Path, ManifestRecord]] = []
        seen_subjects: set[str] = set()
        for record in manifest.select(split=split):
            path = root / Path(record.filename).expanduser()
            subject_id = path.parent.name
            if subject is not None and subject_id != subject:
                continue
            source = _cine_source(path, series)
            source_split = source.parent.parent.parent.name.casefold()
            manifest_split = split.casefold()
            if source_split.endswith("set"):
                source_split = source_split[:-3]
            if manifest_split.endswith("set"):
                manifest_split = manifest_split[:-3]
            if source_split != manifest_split:
                raise ValueError(
                    f"manifest split {split!r} does not match Cine {series.upper()} source {source}"
                )
            if subject_id in seen_subjects:
                raise ValueError(
                    f"duplicate Cine {series.upper()} subject {subject_id!r} in split {split!r}"
                )
            self._sources.append((source, record))
            seen_subjects.add(subject_id)
        if not self._sources:
            raise ValueError(f"no Cine {series.upper()} entries for split {split!r}, subject={subject!r}")

    def __len__(self) -> int:
        return len(self._sources)

    def __getitem__(self, index: int) -> CineMRISample:
        source, record = self._sources[index]
        return _load_sample(source, record.as_metadata(), view_index=self.view_index)


class CMRxRecon2024CineSAXCohort(_CineCohort):
    """Read selected subjects lazily in cohort manifest order."""

    def __init__(
        self, manifest: CohortManifest, root: Path, *, split: str, subject: str | None = None
    ) -> None:
        super().__init__(manifest, root, split=split, subject=subject, series="sax", view_index=None)


class CMRxRecon2024CineLAXCohort(_CineCohort):
    """Read one selected view per subject lazily in cohort manifest order."""

    def __init__(
        self,
        manifest: CohortManifest,
        root: Path,
        *,
        split: str,
        view_index: int,
        subject: str | None = None,
    ) -> None:
        super().__init__(
            manifest, root, split=split, subject=subject, series="lax",
            view_index=_validate_view_index(view_index),
        )
