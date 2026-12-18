"""Shared weight grouping and signed block rotation for D overlays."""
from dataclasses import dataclass

BLOCKS = (32, 128, 512, 1024, 2048, 4096)
GROUPS = (4, 8, 16, 32, 64, 128, 256)


@dataclass(frozen=True)
class Geometry:
    block: int = 4096
    group: int = 32
    widths: tuple = (4096, 12288)

    def __post_init__(self):
        if self.block not in BLOCKS or self.group not in GROUPS:
            raise ValueError("unsupported D geometry")

    def signs(self, width):
        from openbonsai.core.hadamard import seeded_signs

        return seeded_signs(width, width)

    def metadata(self, revision):
        return dict(revision=revision, block=str(self.block), group=str(self.group))

    @property
    def name(self):
        return f"g{self.group}_b{self.block}"
