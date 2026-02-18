"""RAMSES HDF5 backend.

This module provides a self-contained HDF5 representation of RAMSES outputs,
plus a yt Dataset implementation to read it.

At runtime, loading a path ending in `.hdf5` that matches the expected layout
will use `RAMSESHDF5Dataset`.
"""

from .converter import convert_ramses_output_to_hdf5
from .data_structures import RAMSESHDF5Dataset

__all__ = [
    "RAMSESHDF5Dataset",
    "convert_ramses_output_to_hdf5",
]
