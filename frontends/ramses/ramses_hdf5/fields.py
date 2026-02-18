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
        """Set up derived fluid fields without relying on sidecar files."""

        def _temperature_over_mu(field, data):
            rv = data["gas", "pressure"] / data["gas", "density"]
            rv *= mass_hydrogen_cgs / boltzmann_constant_cgs
            return rv

        self.add_field(
            ("gas", "temperature_over_mu"),
            sampling_type="cell",
            function=_temperature_over_mu,
            units=self.ds.unit_system["temperature"],
        )

        # Cooling tables are not embedded in the self-contained format (yet).
        found_cooling_fields = False

        if found_cooling_fields:

            def _temperature(field, data):
                return data["gas", "temperature_over_mu"] * data["gas", "mu"]

        else:

            def _temperature(field, data):
                if not isinstance(data, FieldDetector):
                    warnings.warn(
                        "Trying to calculate temperature but cooling tables are not "
                        "available in RAMSES-HDF5 outputs. yt will return T/µ instead "
                        "of T — this is equivalent to assuming µ=1.0.",
                        category=RuntimeWarning,
                        stacklevel=1,
                    )
                return data["gas", "temperature_over_mu"]

        self.add_field(
            ("gas", "temperature"),
            sampling_type="cell",
            function=_temperature,
            units=self.ds.unit_system["temperature"],
        )

        self.species_names = [
            known_species_names[fn]
            for ft, fn in self.field_list
            if fn in known_species_names
        ]

        # Magnetic/gravity derived fields are safe to construct based on field presence.
        if ("gas", "magnetic_field_x_left") in self:
            self.create_magnetic_fields()
        if ("gravity", "Potential") in self:
            self.create_gravity_fields()
