from __future__ import annotations

import warnings

from yt.fields.field_detector import FieldDetector
from yt.frontends.ramses.fields import (
    RAMSESFieldInfo,
    boltzmann_constant_cgs,
    known_species_names,
    mass_hydrogen_cgs,
)


class RAMSESHDF5FieldInfo(RAMSESFieldInfo):
    """FieldInfoContainer for RAMSES-HDF5 datasets.

    This is a thin wrapper around RAMSESFieldInfo that disables creation of
    optional fields that depend on auxiliary RAMSES sidecar files (e.g. cooling
    tables) because the HDF5 format is self-contained.
    """

    def create_cooling_fields(self) -> bool:  # noqa: D401
        # HDF5 outputs are self-contained; if users want cooling tables,
        # they should be embedded explicitly in a future format revision.
        return False

    def setup_fluid_fields(self):
        """Set up RAMSES fluid fields for self-contained HDF5 outputs.

        This relies on the base RAMSES frontend for known field aliases and
        derived fields (including magnetic fields). Cooling-table-dependent
        fields are disabled via `create_cooling_fields()`.
        """

        super().setup_fluid_fields()
