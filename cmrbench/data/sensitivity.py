"""Sensitivity-map strategies at the dataset/input-preparation boundary."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib import metadata as importlib_metadata
from typing import Any, Callable, Mapping

import numpy as np


@dataclass(frozen=True)
class SensitivityMapConfig:
    """Configuration for trusted provided maps or direct SigPy ESPIRiT."""

    strategy: str
    backend: str = "sigpy"
    calib_width: int | None = None
    kernel_width: int = 6
    calibration_matrix_threshold: float = 0.02
    eigenvalue_crop_threshold: float = 0.95
    max_iterations: int = 100
    average_acs_over_time: bool = False

    @classmethod
    def from_mapping(
        cls, value: "SensitivityMapConfig | Mapping[str, Any] | str"
    ) -> "SensitivityMapConfig":
        if isinstance(value, cls):
            value.validate()
            return value
        if isinstance(value, str):
            config = cls(strategy=value)
        elif isinstance(value, Mapping):
            parameters = dict(value)
            _resolve_alias(parameters, "source", "strategy")
            _resolve_alias(parameters, "implementation", "backend")
            calibration = parameters.pop("calibration", None)
            if calibration is not None and calibration != "sampling_acs":
                raise ValueError(
                    "ESPIRiT calibration must be 'sampling_acs' so estimation "
                    "uses the realized acquisition"
                )
            allowed = {
                "strategy",
                "backend",
                "calib_width",
                "kernel_width",
                "calibration_matrix_threshold",
                "eigenvalue_crop_threshold",
                "max_iterations",
                "average_acs_over_time",
            }
            unexpected = set(parameters).difference(allowed)
            if unexpected:
                raise ValueError(
                    "unsupported sensitivity-map parameters: "
                    + ", ".join(sorted(unexpected))
                )
            if "strategy" not in parameters:
                raise ValueError("sensitivity-map configuration requires strategy")
            config = cls(**parameters)
        else:
            raise TypeError("sensitivity-map configuration must be a string or mapping")
        config.validate()
        return config

    def validate(self) -> None:
        if self.strategy not in {"provided", "espirit"}:
            raise ValueError("sensitivity-map strategy must be 'provided' or 'espirit'")
        if self.strategy == "espirit" and self.backend != "sigpy":
            raise ValueError("the ESPIRiT strategy currently supports backend='sigpy'")
        if not isinstance(self.average_acs_over_time, bool):
            raise ValueError("average_acs_over_time must be Boolean")
        if self.average_acs_over_time and self.strategy != "espirit":
            raise ValueError("average_acs_over_time requires strategy='espirit'")
        if self.calib_width is not None and (
            isinstance(self.calib_width, bool)
            or int(self.calib_width) != self.calib_width
            or int(self.calib_width) < 1
        ):
            raise ValueError("calib_width must be a positive integer when specified")
        if (
            isinstance(self.kernel_width, bool)
            or int(self.kernel_width) != self.kernel_width
            or int(self.kernel_width) < 1
        ):
            raise ValueError("kernel_width must be a positive integer")
        if not 0 < float(self.calibration_matrix_threshold) < 1:
            raise ValueError("calibration_matrix_threshold must be between 0 and 1")
        if not 0 < float(self.eigenvalue_crop_threshold) <= 1:
            raise ValueError("eigenvalue_crop_threshold must be in (0, 1]")
        if (
            isinstance(self.max_iterations, bool)
            or int(self.max_iterations) != self.max_iterations
            or int(self.max_iterations) < 1
        ):
            raise ValueError("max_iterations must be a positive integer")


@dataclass(frozen=True)
class RealizedACS:
    """Largest contiguous fully sampled central Ky strip."""

    ky_start: int
    ky_stop: int
    extent: int
    center_indices: tuple[int, ...]
    kx_extent: int
    mask_shape: tuple[int, int, int, int]

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["center_indices"] = list(self.center_indices)
        value["mask_shape"] = list(self.mask_shape)
        value["geometry"] = "fully_sampled_centered_ky_strip"
        value["bounds_semantics"] = "[ky_start, ky_stop)"
        return value


@dataclass(frozen=True)
class SensitivityMapPreparation:
    maps: np.ndarray
    provenance: dict[str, Any]


EspiritEstimator = Callable[..., np.ndarray]


def detect_realized_centered_acs(mask: np.ndarray) -> RealizedACS:
    """Detect ACS from a realized canonical mask, not requested parameters.

    A Ky line counts only when it is sampled for every Kx location and for all
    represented slices/time frames.  For even Ky both indices adjacent to the
    center must be present; for odd Ky the single center index must be present.
    """

    value = np.asarray(mask)
    if value.ndim != 4:
        raise ValueError(
            "realized ACS detection requires canonical [S,T,Kx,Ky] mask; "
            f"received {value.shape}"
        )
    if not (
        np.issubdtype(value.dtype, np.bool_)
        or np.issubdtype(value.dtype, np.number)
    ):
        raise TypeError("realized sampling mask must be Boolean or numeric")
    if not np.all(np.isfinite(value)):
        raise ValueError("realized sampling mask contains NaN or Inf")
    if not np.all((value == 0) | (value == 1)):
        raise ValueError("realized sampling mask must contain exact 0/1 values")
    binary = value.astype(bool, copy=False)
    _slices, _frames, kx, ky = binary.shape
    full_ky_lines = np.all(binary, axis=(0, 1, 2))
    centers = tuple(sorted({(ky - 1) // 2, ky // 2}))
    missing_centers = [index for index in centers if not full_ky_lines[index]]
    if missing_centers:
        raise ValueError(
            "realized acquisition has no complete central ACS: fully sampled "
            f"central Ky line(s) missing at {missing_centers}"
        )

    start = centers[0]
    stop = centers[-1] + 1
    while start > 0 and full_ky_lines[start - 1]:
        start -= 1
    while stop < ky and full_ky_lines[stop]:
        stop += 1
    return RealizedACS(
        ky_start=int(start),
        ky_stop=int(stop),
        extent=int(stop - start),
        center_indices=centers,
        kx_extent=int(kx),
        mask_shape=tuple(map(int, binary.shape)),
    )


def prepare_sensitivity_maps(
    *,
    kspace: np.ndarray,
    mask: np.ndarray,
    provided_maps: np.ndarray | None,
    config: SensitivityMapConfig | Mapping[str, Any] | str,
    prewhitened: bool | None = None,
    requested_center_fraction: float | None = None,
    requested_ncalib: int | None = None,
    estimator: EspiritEstimator | None = None,
    backend_version: str | None = None,
) -> SensitivityMapPreparation:
    """Resolve canonical maps without changing measurement values or geometry."""

    resolved = SensitivityMapConfig.from_mapping(config)
    measurement, binary_mask = _validate_measurement(kspace, mask)
    if resolved.strategy == "provided":
        if provided_maps is None:
            raise ValueError("sensitivity-map strategy='provided' requires maps")
        maps = validate_provided_sensitivity_maps(provided_maps, measurement.shape)
        return SensitivityMapPreparation(
            maps=maps,
            provenance={
                "source": "provided",
                "implementation": None,
                "backend": None,
                "backend_version": None,
                "acs": None,
                "actual_acs_width": None,
                "requested_center_fraction": requested_center_fraction,
                "requested_ncalib": requested_ncalib,
                "requested_parameters": {"strategy": "provided"},
                "calibration": None,
                "kernel_width": None,
                "calibration_matrix_threshold": None,
                "eigenvalue_crop_threshold": None,
                "input_kspace_shape": list(measurement.shape),
                "output_shape": list(maps.shape),
                "coil_count": int(measurement.shape[-1]),
                "prewhitened": prewhitened,
                "normalization": "none; values preserved exactly",
                "phase_handling": "none; phase preserved exactly",
                "coil_basis_handling": "none; coil basis and ordering preserved",
            },
        )

    if provided_maps is not None:
        raise ValueError(
            "sensitivity-map strategy='espirit' estimates maps and refuses "
            "simultaneously provided maps"
        )
    slices, frames, kx, ky, coils = measurement.shape
    if frames != 1 and not resolved.average_acs_over_time:
        raise ValueError(
            f"ESPIRiT input preparation requires static T=1 or average_acs_over_time=True; received T={frames}"
        )
    acs = detect_realized_centered_acs(binary_mask)
    if resolved.calib_width is None:
        # Use the largest SigPy-centered window contained in the realized strip.
        center = ky // 2
        calibration_width = min(2 * (center - acs.ky_start) + 1, 2 * (acs.ky_stop - center))
    else:
        calibration_width = int(resolved.calib_width)
    if calibration_width > acs.extent:
        raise ValueError(
            f"requested calib_width={calibration_width} exceeds realized "
            f"central ACS extent={acs.extent}"
        )
    calibration_start, calibration_stop = _centered_bounds(
        ky, calibration_width
    )
    if calibration_start < acs.ky_start or calibration_stop > acs.ky_stop:
        raise ValueError(
            "requested centered calibration window is not entirely contained "
            "in the realized acquisition ACS"
        )

    estimator_fn = estimator or _sigpy_espirit
    maps_per_slice: list[np.ndarray] = []
    for slice_index in range(slices):
        # Mask validation guarantees that this window was acquired at every
        # Kx and frame. Only these samples enter the mean or the estimator.
        acquired_acs = measurement[slice_index, :, :, calibration_start:calibration_stop, :]
        slice_acs = np.mean(acquired_acs, axis=0) if frames > 1 else acquired_acs[0]
        coil_first = np.zeros((coils, kx, ky), dtype=measurement.dtype)
        coil_first[..., calibration_start:calibration_stop] = np.moveaxis(slice_acs, -1, 0)
        estimated = np.asarray(
            estimator_fn(
                coil_first,
                calib_width=calibration_width,
                kernel_width=int(resolved.kernel_width),
                thresh=float(resolved.calibration_matrix_threshold),
                crop=float(resolved.eigenvalue_crop_threshold),
                max_iter=int(resolved.max_iterations),
            )
        )
        expected = coil_first.shape
        if estimated.shape != expected:
            raise ValueError(
                f"ESPIRiT backend returned {estimated.shape}; expected {expected}"
            )
        if not np.iscomplexobj(estimated):
            raise TypeError("ESPIRiT backend must return complex sensitivity maps")
        if not (
            np.all(np.isfinite(estimated.real))
            and np.all(np.isfinite(estimated.imag))
        ):
            raise ValueError("ESPIRiT backend returned NaN or Inf")
        maps_per_slice.append(np.transpose(estimated, (1, 2, 0)))
    maps = np.stack(maps_per_slice, axis=0)[:, None]
    maps = maps.astype(measurement.dtype, copy=False)

    version = backend_version
    if version is None and estimator is None:
        version = _distribution_version("sigpy")
    if version is None:
        version = "injected-estimator"
    return SensitivityMapPreparation(
        maps=maps,
        provenance={
            "source": "espirit",
            "implementation": resolved.backend,
            "backend": resolved.backend,
            "backend_version": version,
            "acs": acs.as_dict(),
            "actual_acs_width": acs.extent,
            "requested_center_fraction": requested_center_fraction,
            "requested_ncalib": requested_ncalib,
            "requested_parameters": {
                "strategy": resolved.strategy,
                "backend": resolved.backend,
                "calib_width": resolved.calib_width,
                "kernel_width": int(resolved.kernel_width),
                "calibration_matrix_threshold": float(
                    resolved.calibration_matrix_threshold
                ),
                "eigenvalue_crop_threshold": float(
                    resolved.eigenvalue_crop_threshold
                ),
                "max_iterations": int(resolved.max_iterations),
                "average_acs_over_time": resolved.average_acs_over_time,
            },
            "calibration": {
                "source": "realized mask and masked/acquired k-space only",
                "geometry": "fully_sampled_centered_ky_strip",
                "ky_start": calibration_start,
                "ky_stop": calibration_stop,
                "width": calibration_width,
                "size": [int(kx), calibration_width],
                "sigpy_calibration_size": [calibration_width, calibration_width],
                "outside_selected_acs_zeroed": True,
                "temporal_aggregation": "complex_mean" if frames > 1 else "none",
                "frames_averaged": int(frames),
            },
            "kernel_width": int(resolved.kernel_width),
            "calibration_matrix_threshold": float(
                resolved.calibration_matrix_threshold
            ),
            "eigenvalue_crop_threshold": float(
                resolved.eigenvalue_crop_threshold
            ),
            "input_kspace_shape": list(measurement.shape),
            "output_shape": list(maps.shape),
            "coil_count": int(measurement.shape[-1]),
            "prewhitened": prewhitened,
            "normalization": (
                "SigPy ESPIRiT backend-native eigenvector normalization; "
                "no CMRBench post-normalization"
            ),
            "phase_handling": "SigPy backend-native; no CMRBench phase alignment",
            "coil_basis_handling": "input coil basis and ordering preserved",
        },
    )


def validate_provided_sensitivity_maps(
    maps: np.ndarray, kspace_shape: tuple[int, ...]
) -> np.ndarray:
    """Validate provided canonical maps and return their values unchanged."""

    value = np.asarray(maps)
    if len(kspace_shape) != 5:
        raise ValueError("kspace shape must be canonical [S,T,Kx,Ky,C]")
    if value.ndim != 5:
        raise ValueError(
            "provided sensitivity maps must have [S,1,X,Y,C] or [S,T,X,Y,C] shape"
        )
    slices, frames, kx, ky, coils = map(int, kspace_shape)
    if value.shape[0] != slices:
        raise ValueError("provided sensitivity-map slice dimension does not match k-space")
    if value.shape[1] not in (1, frames):
        raise ValueError("provided sensitivity-map time dimension must be 1 or T")
    if value.shape[2:4] != (kx, ky):
        raise ValueError("provided sensitivity-map spatial dimensions do not match k-space")
    if value.shape[-1] != coils:
        raise ValueError("provided sensitivity-map coil dimension does not match k-space")
    if not np.iscomplexobj(value):
        raise TypeError("provided sensitivity maps must be complex")
    if not (
        np.all(np.isfinite(value.real)) and np.all(np.isfinite(value.imag))
    ):
        raise ValueError("provided sensitivity maps contain NaN or Inf")
    return value


def _validate_measurement(
    kspace: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    measurement = np.asarray(kspace)
    binary_mask = np.asarray(mask)
    if measurement.ndim != 5 or min(measurement.shape) < 1:
        raise ValueError("kspace must have nonempty canonical [S,T,Kx,Ky,C] shape")
    if binary_mask.ndim != 4 or binary_mask.shape != measurement.shape[:4]:
        raise ValueError("mask must have canonical [S,T,Kx,Ky] shape matching k-space")
    if not np.iscomplexobj(measurement):
        raise TypeError("kspace must be complex")
    if not (
        np.all(np.isfinite(measurement.real))
        and np.all(np.isfinite(measurement.imag))
    ):
        raise ValueError("kspace contains NaN or Inf")
    if not np.all(np.isfinite(binary_mask)) or not np.all(
        (binary_mask == 0) | (binary_mask == 1)
    ):
        raise ValueError("mask must contain finite exact 0/1 values")
    return measurement, binary_mask.astype(bool, copy=False)


def _centered_bounds(length: int, width: int) -> tuple[int, int]:
    # Match SigPy's resize crop, including even grids with odd window widths.
    start = int(length) // 2 - int(width) // 2
    return start, start + int(width)


def _resolve_alias(parameters: dict[str, Any], alias: str, canonical: str) -> None:
    if alias not in parameters:
        return
    if canonical in parameters and parameters[canonical] != parameters[alias]:
        raise ValueError(
            f"sensitivity-map parameters {alias!r} and {canonical!r} disagree"
        )
    parameters[canonical] = parameters.pop(alias)


def _sigpy_espirit(kspace: np.ndarray, **parameters: Any) -> np.ndarray:
    try:
        import sigpy as sp
        from sigpy.mri.app import EspiritCalib
    except ImportError as exc:
        raise RuntimeError(
            "ESPIRiT sensitivity estimation requires sigpy==0.1.27; "
            "install the project's fastmri extra in the input-preparation runtime"
        ) from exc
    application = EspiritCalib(
        kspace,
        device=sp.cpu_device,
        show_pbar=False,
        **parameters,
    )
    return np.asarray(application.run())


def _distribution_version(distribution: str) -> str:
    try:
        return importlib_metadata.version(distribution)
    except importlib_metadata.PackageNotFoundError:
        return "unknown"


__all__ = [
    "RealizedACS",
    "SensitivityMapConfig",
    "SensitivityMapPreparation",
    "detect_realized_centered_acs",
    "prepare_sensitivity_maps",
    "validate_provided_sensitivity_maps",
]
