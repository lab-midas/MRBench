"""Minimal dataset adapter boundary."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

from cmrbench.data.sample import CineMRISample


class CineMRIDataset(ABC):
    """A selected, ordered collection of canonical cine MRI samples."""

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of selected subjects."""

    @abstractmethod
    def __getitem__(self, index: int) -> CineMRISample:
        """Load one subject without model-specific transformations."""

    def __iter__(self) -> Iterator[CineMRISample]:
        for index in range(len(self)):
            yield self[index]
