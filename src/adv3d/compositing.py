from abc import ABC, abstractmethod

from adv3d.scene import CompositedBatch, RenderOutput


class Compositor(ABC):
    """Combines rendered foreground with backgrounds and synchronizes annotations."""

    @abstractmethod
    def composite(self, render: RenderOutput) -> CompositedBatch:
        """Prefer external scene masks when present, otherwise derive masks from alpha."""
