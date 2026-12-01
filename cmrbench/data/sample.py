"""Canonical representation of one cine MRI dataset sample."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Tensor = Any


def _shape(value: Tensor, field_name: str) -> tuple[int, ...]:
    try:
        return tuple(int(dimension) for dimension in value.shape)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a tensor-like object with a shape") from exc


@dataclass
class CineMRISample:
    """Dataset output in the fixed canonical geometry.

    ``kspace`` has shape ``[S, T, Kx, Ky, C]`` and may contain either complete
    starting k-space or prospectively undersampled acquired measurements.
    ``mask``, when present, has shape ``[S, T, Kx, Ky]``.

    Sensitivity maps use ``[S,1,X,Y,C]`` for the current in-house data. A time
    dimension matching T is also accepted for future datasets.
    """

    subject_id: str
    kspace: Tensor
    mask: Tensor | None = None
    reference: Tensor | None = None
    sensitivity_maps: Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.subject_id:
            raise ValueError("subject_id must be a non-empty string")

        kspace_shape = _shape(self.kspace, "kspace")
        if len(kspace_shape) != 5:
            raise ValueError(
                "kspace must have exactly 5 dimensions in canonical "
                f"[S,T,Kx,Ky,C] order; received shape {kspace_shape}"
            )
        if kspace_shape[-1] < 1:
            raise ValueError("kspace coil dimension C must be present and non-empty")

        if self.mask is not None:
            mask_shape = _shape(self.mask, "mask")
            if len(mask_shape) != 4:
                raise ValueError(
                    "mask must have exactly 4 dimensions [S,T,Kx,Ky] with no "
                    f"coil dimension; received shape {mask_shape}"
                )
            if mask_shape != kspace_shape[:4]:
                raise ValueError(
                    f"mask shape {mask_shape} is incompatible with kspace "
                    f"sampling dimensions {kspace_shape[:4]}"
                )

        if self.reference is not None:
            reference_shape = _shape(self.reference, "reference")
            if len(reference_shape) != 4:
                raise ValueError(
                    "reference must have exactly 4 dimensions [S,T,X,Y]; "
                    f"received shape {reference_shape}"
                )
            if reference_shape[:2] != kspace_shape[:2]:
                raise ValueError(
                    "reference slice/time dimensions must match kspace: "
                    f"received {reference_shape[:2]} versus {kspace_shape[:2]}"
                )

        if self.sensitivity_maps is not None:
            sensitivity_shape = _shape(self.sensitivity_maps, "sensitivity_maps")
            if len(sensitivity_shape) != 5:
                raise ValueError(
                    "sensitivity_maps must use [S,1,X,Y,C] or [S,T,X,Y,C]; "
                    f"received shape {sensitivity_shape}"
                )
            if sensitivity_shape[0] != kspace_shape[0]:
                raise ValueError("sensitivity-map slice dimension must match kspace")
            if sensitivity_shape[1] not in (1, kspace_shape[1]):
                raise ValueError(
                    "sensitivity-map time dimension must be 1 or match kspace T"
                )
            if sensitivity_shape[2:4] != kspace_shape[2:4]:
                raise ValueError(
                    "sensitivity-map X/Y dimensions must match kspace Kx/Ky"
                )
            if sensitivity_shape[-1] != kspace_shape[-1]:
                raise ValueError("sensitivity-map coil dimension must match kspace")
