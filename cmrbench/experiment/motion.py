"""Small model-agnostic cine k-space motion simulations.

Canonical inputs are complex ``[S,T,Kx,Ky,C]`` k-space and binary
``[S,T,Kx,Ky]`` masks. Every function works on a copy and returns the final
undersampled physical measurement; the caller's fully sampled data are never
modified.
"""

from __future__ import annotations

import numpy as np


def central_acs_support(
    mask: np.ndarray,
    *,
    ncalib: int,
    geometry: str,
) -> np.ndarray:
    """Return the ACS support declared by the existing sampling result."""

    binary = np.asarray(mask).astype(bool, copy=False)
    if binary.ndim != 4:
        raise ValueError("mask must have canonical [S,T,Kx,Ky] shape")
    _slices, _frames, kx, ky = binary.shape
    if ncalib < 1:
        raise ValueError("ncalib must be positive")
    support = np.zeros_like(binary)
    start_y = (ky - ncalib + 1) // 2
    if geometry == "centered_ky_strip":
        if ncalib > ky:
            raise ValueError("ncalib does not fit Ky")
        support[..., start_y : start_y + ncalib] = True
    elif geometry == "centered_square":
        if ncalib > min(kx, ky):
            raise ValueError("ncalib does not fit centered square")
        start_x = (kx - ncalib + 1) // 2
        support[
            ...,
            start_x : start_x + ncalib,
            start_y : start_y + ncalib,
        ] = True
    else:
        raise ValueError(f"unsupported declared ACS geometry: {geometry!r}")
    if np.any(support & ~binary):
        raise ValueError("declared ACS support is not fully sampled by the mask")
    return support


def _validated_inputs(
    kspace: np.ndarray,
    mask: np.ndarray,
    acs_support: np.ndarray | None,
    preserve_acs: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source = np.asarray(kspace)
    binary = np.asarray(mask).astype(bool, copy=False)
    if source.ndim != 5 or not np.iscomplexobj(source):
        raise ValueError("kspace must be complex canonical [S,T,Kx,Ky,C]")
    if binary.shape != source.shape[:4]:
        raise ValueError("mask must match kspace [S,T,Kx,Ky]")
    if not np.all(np.isfinite(source.real)) or not np.all(np.isfinite(source.imag)):
        raise ValueError("kspace contains NaN or Inf")
    if preserve_acs and acs_support is None:
        raise ValueError("PRESERVE_ACS=True requires explicit ACS support")
    acs = (
        np.zeros_like(binary)
        if acs_support is None
        else np.asarray(acs_support).astype(bool, copy=False)
    )
    if acs.shape != binary.shape or np.any(acs & ~binary):
        raise ValueError("ACS support must match and be contained in the sampling mask")
    return source, binary, acs


def simulate_mistriggering(
    kspace: np.ndarray,
    mask: np.ndarray,
    *,
    fraction: float,
    seed: int,
    preserve_acs: bool = True,
    acs_support: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Replace acquired non-ACS PE lines with lines from other cardiac phases."""

    source, binary, acs = _validated_inputs(
        kspace, mask, acs_support, preserve_acs
    )
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("mistrigger fraction must be in [0,1]")
    slices, phases, _kx, _ky, _coils = source.shape
    if phases < 2 and fraction > 0.0:
        raise ValueError("mistriggering requires at least two cardiac phases")

    corrupted = source.copy()
    rng = np.random.default_rng(seed)
    replaced_lines = 0
    eligible_lines = 0
    for slice_index in range(slices):
        for target_phase in range(phases):
            acquired = np.any(binary[slice_index, target_phase], axis=0)
            if preserve_acs:
                acquired &= ~np.any(acs[slice_index, target_phase], axis=0)
            candidates = np.flatnonzero(acquired)
            eligible_lines += int(candidates.size)
            count = min(candidates.size, int(np.rint(fraction * candidates.size)))
            if count == 0:
                continue
            selected = rng.choice(candidates, size=count, replace=False)
            source_choices = rng.integers(0, phases - 1, size=count)
            source_choices += source_choices >= target_phase
            for ky_index, source_phase in zip(selected, source_choices):
                corrupted[slice_index, target_phase, :, ky_index, :] = source[
                    slice_index, int(source_phase), :, ky_index, :
                ]
            replaced_lines += count

    if preserve_acs:
        corrupted[acs] = source[acs]
    corrupted *= binary[..., None]
    return np.asarray(corrupted), {
        "motion_type": "mistriggering",
        "mistrigger_fraction": float(fraction),
        "motion_seed": int(seed),
        "eligible_acquired_non_acs_lines": eligible_lines,
        "replaced_pe_lines": replaced_lines,
        "preserve_acs": bool(preserve_acs),
    }


def simulate_respiratory_motion(
    kspace: np.ndarray,
    mask: np.ndarray,
    *,
    amplitude_px: float,
    cycles: float,
    preserve_acs: bool = True,
    acs_support: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply sinusoidal in-plane translation states line-by-line in k-space."""

    source, binary, acs = _validated_inputs(
        kspace, mask, acs_support, preserve_acs
    )
    if not np.isfinite(amplitude_px) or amplitude_px < 0.0:
        raise ValueError("respiratory amplitude must be finite and non-negative")
    if not np.isfinite(cycles) or cycles < 0.0:
        raise ValueError("respiratory cycles must be finite and non-negative")

    kx, ky = source.shape[2:4]
    acquisition_index = np.arange(ky, dtype=np.float64)
    displacement = amplitude_px * np.sin(
        2.0 * np.pi * cycles * acquisition_index / float(ky)
    )
    centered_kx_frequency = np.fft.fftshift(np.fft.fftfreq(kx))
    phase_ramp = np.exp(
        -2j * np.pi * centered_kx_frequency[:, None] * displacement[None, :]
    ).astype(np.complex64, copy=False)
    corrupted = source.copy()
    corrupted *= phase_ramp[None, None, :, :, None]
    if preserve_acs:
        corrupted[acs] = source[acs]
    corrupted *= binary[..., None]
    return np.asarray(corrupted), {
        "motion_type": "respiratory",
        "respiratory_amplitude_px": float(amplitude_px),
        "respiratory_cycles": float(cycles),
        "respiratory_phase_rad": 0.0,
        "translation_axis": "canonical X / Kx phase ramp",
        "preserve_acs": bool(preserve_acs),
    }
