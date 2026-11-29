"""Shared trajectory contract and source adapters."""
from .sources import open_dataset
from .trajectory import Trajectory

__all__ = ["Trajectory", "open_dataset"]
