from __future__ import annotations

import numpy as np

from yt.utilities.io_handler import BaseIOHandler
from yt.utilities.logger import ytLogger as mylog
from yt.utilities.on_demand_imports import _h5py as h5py

from .const import HYDRO_LEVELS_GROUP, PARTICLES_GROUP


class IOHandlerRAMSESHDF5(BaseIOHandler):
    _dataset_type = "ramses_hdf5"

    def _read_particle_coords(self, chunks, ptf):
        chunks = list(chunks)
        subsets = [obj for chunk in chunks for obj in chunk.objs]
        if len(subsets) == 0:
            return

        with h5py.File(self.ds.parameter_filename, mode="r") as hf:
            if PARTICLES_GROUP.strip("/") not in hf:
                return
            pg = hf[PARTICLES_GROUP]

            for subset in subsets:
                cpu = int(subset.domain_id)
                cpu_key = f"cpu_{cpu:05d}"
                if cpu_key not in pg:
                    continue
                gcpu = pg[cpu_key]

                for ptype in sorted(ptf):
                    if ptype not in gcpu:
                        continue
                    gptype = gcpu[ptype]

                    # Prefer scalar position components.
                    if (
                        "particle_position_x" in gptype
                        and "particle_position_y" in gptype
                        and "particle_position_z" in gptype
                    ):
                        x = np.asarray(gptype["particle_position_x"], dtype="float64")
                        y = np.asarray(gptype["particle_position_y"], dtype="float64")
                        z = np.asarray(gptype["particle_position_z"], dtype="float64")
                    else:
                        # No positions -> cannot yield coords
                        continue

                    yield ptype, (x, y, z), 0.0

    def _read_particle_fields(self, chunks, ptf, selector):
        chunks = list(chunks)
        subsets = [obj for chunk in chunks for obj in chunk.objs]
        if len(subsets) == 0:
            return

        with h5py.File(self.ds.parameter_filename, mode="r") as hf:
            if PARTICLES_GROUP.strip("/") not in hf:
                return
            pg = hf[PARTICLES_GROUP]

            for subset in subsets:
                cpu = int(subset.domain_id)
                cpu_key = f"cpu_{cpu:05d}"
                if cpu_key not in pg:
                    continue
                gcpu = pg[cpu_key]

                for ptype, field_list in sorted(ptf.items()):
                    if ptype not in gcpu:
                        continue
                    gptype = gcpu[ptype]

                    if (
                        "particle_position_x" not in gptype
                        or "particle_position_y" not in gptype
                        or "particle_position_z" not in gptype
                    ):
                        continue

                    x = np.asarray(gptype["particle_position_x"], dtype="float64")
                    y = np.asarray(gptype["particle_position_y"], dtype="float64")
                    z = np.asarray(gptype["particle_position_z"], dtype="float64")

                    mask = selector.select_points(x, y, z, 0.0)
                    if mask is None:
                        continue

                    for field in field_list:
                        if field not in gptype:
                            continue
                        data = np.asarray(gptype[field])
                        yield (ptype, field), data[mask]

    def _read_fluid_selection(self, chunks, selector, fields, size):
        chunks = list(chunks)
        subsets = [obj for chunk in chunks for obj in chunk.objs]
        if len(subsets) == 0:
            return {field: np.empty(0, dtype="float64") for field in fields}

        # yt may pass size=None (e.g. for octree datasets). In that case, we
        # compute the exact selection size from the selector.
        if size is None:
            size = 0
            for subset in subsets:
                size += selector.count_oct_cells(subset.oct_handler, subset.domain_id)
        else:
            size = int(size)

        rv = {field: np.empty(size, dtype="float64") for field in fields}

        ind = 0
        with h5py.File(self.ds.parameter_filename, mode="r") as hf:
            hg = hf[HYDRO_LEVELS_GROUP]

            for subset in subsets:
                oh = subset.oct_handler
                cpu = int(subset.domain_id)
                cpu_key = f"cpu_{cpu:05d}"

                cell_count = selector.count_oct_cells(oh, subset.domain_id)
                if cell_count == 0:
                    continue

                level_inds, cell_inds, file_inds = oh.file_index_octs(
                    selector, subset.domain_id, cell_count
                )

                # Destination views
                dest = {field: rv[field][ind : ind + cell_count] for field in fields}
                # Initialize with NaNs to make missing data obvious
                for field in fields:
                    dest[field][:] = np.nan

                # Fill per level (file_ind is local to (cpu, level) in RAMSES)
                for lvl in np.unique(level_inds):
                    lvl_i = int(lvl)
                    lvl_key = f"{lvl_i:04d}"
                    if lvl_key not in hg:
                        continue
                    glvl = hg[lvl_key]
                    if cpu_key not in glvl:
                        continue

                    mask = (level_inds == lvl_i) & (file_inds >= 0)
                    if not mask.any():
                        continue

                    fi = file_inds[mask].astype("int64", copy=False)
                    ci = cell_inds[mask].astype("int64", copy=False)

                    for field in fields:
                        ftype, fname = field
                        try:
                            dset = glvl[cpu_key][str(ftype)][str(fname)]
                        except Exception as e:
                            raise KeyError(
                                f"Missing hydro block for {field} at level {lvl_key}, {cpu_key}"
                            ) from e

                        # h5py requires fancy indices to be increasing; RAMSES
                        # selectors can produce arbitrary ordering.
                        unique_fi, inv = np.unique(fi, return_inverse=True)
                        rows = dset[unique_fi, :]
                        dest[field][mask] = rows[inv, ci].astype("float64", copy=False)

                ind += cell_count

        # Trim down to the actual number of written cells.
        if ind != size:
            for field in fields:
                rv[field] = rv[field][:ind]

        return rv
