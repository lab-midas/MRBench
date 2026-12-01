"""Deterministic MRI stress tests applied before a model sees the measurement."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping

import numpy as np

from cmrbench.data.inhouse_cine import build_inhouse_cine_sample
from cmrbench.data.sample import CineMRISample
from cmrbench.evaluation.anatomical_cine import array_sha256
from cmrbench.experiment.motion import (
    central_acs_support,
    simulate_mistriggering,
    simulate_respiratory_motion,
)
from cmrbench.models.input import ReconstructionInput

SNR_DEFINITION = "20*log10(l2(clean_acquired_entries)/l2(added_noise_acquired_entries))"
REQUIRED = {
    "noise": {"snr_db", "seed"},
    "mistriggering": {"fraction", "seed", "preserve_acs"},
    "respiratory": {"amplitude_px", "cycles", "preserve_acs"},
    "scaling": {"alpha"},
    "magnitude": set(),
}


def validate_perturbation(options: Mapping[str, Any]) -> str:
    """Check all settings explicitly so run configurations are reproducible."""
    kind = options.get("kind")
    if not isinstance(kind, str) or kind not in REQUIRED:
        raise ValueError(f"perturbation.kind must be one of {', '.join(REQUIRED)}")
    if set(options) != (REQUIRED[kind] | {"kind"}):
        raise ValueError(f"perturbation {kind!r} requires exactly {sorted(REQUIRED[kind])}")
    for key in REQUIRED[kind]:
        value = options[key]
        if key == "seed":
            if type(value) is not int or value < 0:
                raise ValueError("perturbation.seed must be a nonnegative integer")
        elif key == "preserve_acs":
            if not isinstance(value, bool):
                raise ValueError("perturbation.preserve_acs must be Boolean")
        elif type(value) not in (int, float) or not np.isfinite(value):
            raise ValueError(f"perturbation.{key} must be a finite number")
    if kind == "scaling" and options["alpha"] <= 0:
        raise ValueError("perturbation.alpha must be positive")
    if kind == "mistriggering" and not 0 <= options["fraction"] <= 1:
        raise ValueError("perturbation.fraction must be between zero and one")
    if kind == "respiratory" and (options["amplitude_px"] < 0 or options["cycles"] < 0):
        raise ValueError("respiratory amplitude and cycles must be nonnegative")
    return kind


def magnitude_sample(sample: CineMRISample) -> CineMRISample:
    """Remove only object phase before coil encoding, preserving complex maps."""
    if sample.mask is not None or sample.metadata.get("kspace_semantics") != "complete_benchmark_kspace":
        raise ValueError("magnitude construction requires complete starting data")
    if sample.reference is None or sample.sensitivity_maps is None:
        raise ValueError("magnitude construction requires a complex reference and coil maps")
    if not np.iscomplexobj(sample.reference):
        raise ValueError("magnitude construction requires a complex object reference")
    return build_inhouse_cine_sample(
        sample.subject_id,
        np.abs(sample.reference)[..., None],
        sample.sensitivity_maps,
        manifest_metadata=dict(sample.metadata),
    )


def _add_measurement_noise(prepared: ReconstructionInput, snr_db: float, seed: int):
    """Add IID CN(0,sigma_complex**2) on mask support, without exact-SNR rescaling.

    With N = sampled spatial/time/slice locations * coils and Ey = sum(abs(y)^2),
    sigma_complex = sqrt(Ey/N) * 10**(-SNR_dB/20). Each real/imag component has
    std sigma_complex/sqrt(2), so E[sum(abs(n)^2)] = N*sigma_complex**2.
    The target is an expected-power SNR. A finite Gaussian draw fluctuates;
    do NOT normalize the draw to force an exact norm (that would cease to be
    IID Gaussian). Record the realized SNR and RMS in preserved input units.
    """
    from cmrbench.sampling.result import validate_physical_mask

    y = np.asarray(prepared.kspace)
    mask = validate_physical_mask(prepared.mask)
    if y.ndim != 5 or mask.shape != y.shape[:-1] or not np.iscomplexobj(y):
        raise ValueError("Noise requires canonical complex [S,T,Kx,Ky,C] measurements")
    if not np.isfinite(y).all() or np.any(y[~mask] != 0):
        raise ValueError("Clean measurement must be finite and zero outside acquired mask")
    if not np.isfinite(snr_db) or isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Require finite target SNR and non-negative integer noise seed")
    acquired = y[mask]  # [sampled locations,C], including sampled zero-valued entries.
    signal_energy = float(np.sum(np.abs(acquired).astype(np.float64) ** 2))
    if not np.isfinite(signal_energy) or signal_energy <= 0:
        raise ValueError("Sampled measurement energy must be positive and finite")
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        sigma = float(np.sqrt(signal_energy / acquired.size) * np.power(10.0, -snr_db / 20.0))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Target SNR yields a non-positive/nonfinite noise sigma")
    rng = np.random.Generator(np.random.PCG64(seed))
    noise = ((rng.standard_normal(acquired.shape) + 1j * rng.standard_normal(acquired.shape))
             * (sigma / np.sqrt(2.0))).astype(y.dtype)
    noisy = y.copy()
    noisy[mask] = acquired + noise
    if not np.isfinite(noisy).all():
        raise ValueError("Noise addition produced nonfinite measurements")
    # Account for cast/addition rounding in the actually passed measurement.
    realized = noisy[mask] - acquired
    noise_energy = float(np.sum(np.abs(realized).astype(np.float64) ** 2))
    if not np.isfinite(noise_energy) or noise_energy <= 0:
        raise ValueError("Added noise is unrepresentable at the measurement dtype/SNR")
    record = {
        "noise_type": "complex_gaussian", "circular": True,
        "target_snr_db": float(snr_db), "noise_seed": seed,
        "sigma_complex": sigma, "sigma_real_imag": sigma / np.sqrt(2.0),
        "sigma_definition": "E[abs(n)**2]=sigma_complex**2",
        "acquired_complex_entries": int(acquired.size), "signal_energy": signal_energy,
        "realized_noise_energy": noise_energy,
        "realized_sigma_complex_rms": float(np.sqrt(noise_energy / acquired.size)),
        "realized_snr_db": float(10.0 * np.log10(signal_energy / noise_energy)),
        "snr_definition": SNR_DEFINITION, "exact_snr_rescaling": False,
        "same_sigma_all_coils": True, "added_only_on_sampled_entries": True,
        "rng": "numpy.random.Generator(PCG64)", "numpy_version": np.__version__,
        "measurement_dtype": str(y.dtype),
    }
    return noisy, record


def perturb_measurement(
    prepared: ReconstructionInput,
    sample: CineMRISample,
    options: Mapping[str, Any],
) -> ReconstructionInput:
    """Preserve mask, external maps and the reference while changing measurements."""
    kind = validate_perturbation(options)
    mask = np.asarray(prepared.mask, dtype=bool)
    measurement = np.asarray(prepared.kspace)
    details: dict[str, Any] = {}
    if kind == "noise":
        measurement, details = _add_measurement_noise(prepared, options["snr_db"], options["seed"])
    elif kind == "scaling":
        measurement = np.multiply(measurement, options["alpha"], dtype=measurement.dtype)
    elif kind in {"mistriggering", "respiratory"}:
        acs = None
        if options["preserve_acs"]:
            if prepared.sampling is None:
                raise ValueError("preserving ACS requires sampling provenance")
            parameters = prepared.sampling.parameters
            ncalib = parameters.get("ncalib")
            if ncalib is None:
                raise ValueError("preserving ACS requires the sampler to declare ncalib")
            acs = central_acs_support(
                mask, ncalib=int(ncalib), geometry=str(parameters.get("acs_geometry"))
            )
        common = {"acs_support": acs, "preserve_acs": options["preserve_acs"]}
        if kind == "mistriggering":
            measurement, details = simulate_mistriggering(
                sample.kspace, mask, fraction=options["fraction"], seed=options["seed"], **common
            )
        else:
            measurement, details = simulate_respiratory_motion(
                sample.kspace, mask, amplitude_px=options["amplitude_px"], cycles=options["cycles"], **common
            )
    else:
        details = {
            "construction": "fft2c(complex_coil_maps * abs(fully_sampled_object_reference))",
            "coil_sensitivity_phase_preserved": True,
        }
    if not np.isfinite(measurement).all() or np.any(measurement[~mask] != 0):
        raise ValueError("perturbed k-space must be finite and zero outside acquired support")
    metadata = {
        **prepared.metadata,
        "cmrbench_perturbation": {
            **options, **details, "measurement_sha256": array_sha256(measurement),
        },
    }
    return replace(prepared, kspace=measurement, metadata=metadata)
