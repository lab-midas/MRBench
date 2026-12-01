"""Ordered CSV cohort manifest handling without automatic splitting."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ManifestRecord:
    """One manifest row, preserving every source column."""

    filename: str
    split: str
    cohort_type: str | None
    fields: dict[str, Any]

    @property
    def subject_id(self) -> str:
        return Path(self.filename).stem

    def as_metadata(self) -> dict[str, Any]:
        return dict(self.fields)


class CohortManifest:
    """Load and filter an existing manually assigned cohort manifest."""

    def __init__(self, records: list[ManifestRecord], source: Path | None = None):
        self._records = list(records)
        self.source = source

    @classmethod
    def load(cls, path: str | Path) -> "CohortManifest":
        source = Path(path)
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or []
            missing = {"filename", "split"}.difference(fieldnames)
            if missing:
                raise ValueError(
                    f"manifest {source} is missing required columns: "
                    + ", ".join(sorted(missing))
                )
            records = []
            for line_number, row in enumerate(reader, start=2):
                filename = (row.get("filename") or "").strip()
                split = (row.get("split") or "").strip()
                if not filename or not split:
                    raise ValueError(
                        f"manifest {source} line {line_number} requires filename and split"
                    )
                fields = {key: _parse_value(value) for key, value in row.items()}
                records.append(
                    ManifestRecord(
                        filename=filename,
                        split=split,
                        cohort_type=(row.get("cohort_type") or "").strip() or None,
                        fields=fields,
                    )
                )
        return cls(records, source=source)

    @property
    def records(self) -> tuple[ManifestRecord, ...]:
        return tuple(self._records)

    def select(self, *, split: str) -> list[ManifestRecord]:
        """Return matching records in their original manifest order."""

        return [record for record in self._records if record.split == split]


def _parse_value(value: str | None) -> Any:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        return ""
    try:
        return int(stripped)
    except ValueError:
        try:
            return float(stripped)
        except ValueError:
            return stripped
