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

        ndim = int(getattr(self.ds, "dimensionality", 3))

        # yt may pass size=None (e.g. for octree datasets). In that case, we
        # compute the exact selection size from the selector.
        if size is None:
            size = 0
            for subset in subsets:
                if getattr(subset, "_num_ghost_zones", 0) > 0:
                    size += selector.count_octs(subset.oct_handler, subset.domain_id) * (
                        subset.nz**ndim
                    )
                else:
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

                if getattr(subset, "_num_ghost_zones", 0) > 0:
                    cell_count = selector.count_octs(oh, subset.domain_id) * (subset.nz**ndim)
                else:
                    cell_count = selector.count_oct_cells(oh, subset.domain_id)
                if cell_count == 0:
                    continue

                if getattr(subset, "_num_ghost_zones", 0) > 0:
                    # Cache ghost-zone indexing like the native RAMSES frontend.
                    sel_id = hash(selector)
                    gz_cache = getattr(subset, "_ghost_zone_cache", None)
                    if gz_cache is not None and getattr(subset, "_ghost_zone_cache_id", None) == sel_id and getattr(subset, "_ghost_zone_cache_count", None) == cell_count:
                        level_inds, cell_inds, file_inds, domain_inds = gz_cache
                    else:
                        level_inds, cell_inds, file_inds, domain_inds = oh.file_index_octs_with_ghost_zones(
                            selector, subset.domain_id, cell_count, subset._num_ghost_zones
                        )
                        # domain_inds are 0-based cpu indices in RAMSES (see native frontend)
                        domain_inds = np.asarray(domain_inds, dtype="int64", order="C")
                        subset._ghost_zone_cache = (level_inds, cell_inds, file_inds, domain_inds)
                        subset._ghost_zone_cache_id = sel_id
                        subset._ghost_zone_cache_count = cell_count
                else:
                    sel_id = hash(selector)
                    idx_cache = getattr(subset, "_file_index_cache", None)
                    if idx_cache is not None and getattr(subset, "_file_index_cache_id", None) == sel_id and getattr(subset, "_file_index_cache_count", None) == cell_count:
                        level_inds, cell_inds, file_inds = idx_cache
                    else:
                        level_inds, cell_inds, file_inds = oh.file_index_octs(
                            selector, subset.domain_id, cell_count
                        )
                        subset._file_index_cache = (level_inds, cell_inds, file_inds)
                        subset._file_index_cache_id = sel_id
                        subset._file_index_cache_count = cell_count
                    domain_inds = None

                # Destination views
                dest = {field: rv[field][ind : ind + cell_count] for field in fields}
                # Match native RAMSES behaviour: initialize with zeros.
                for field in fields:
                    dest[field][:] = 0.0

                # Fill per level (file_ind is local to (cpu, level) in RAMSES).
                # With ghost zones, we may need to read from neighboring CPUs.
                # Normalize domain indices to 1-based CPU ids for HDF5 group lookup.
                if domain_inds is None:
                    # No ghost zones: all cells come from this subset's CPU.
                    domain_vals = np.full_like(level_inds, cpu, dtype="int64")
                else:
                    domain_vals = np.asarray(domain_inds, dtype="int64")
                    # `file_index_octs_with_ghost_zones` may return either 0-based
                    # domain indices (0..ncpu-1) or 1-based CPU ids (1..ncpu).
                    # Detect convention from the returned values.
                    valid = domain_vals[(domain_vals >= 0) & (file_inds >= 0)]
                    if valid.size:
                        ncpu = int(self.ds.parameters.get("ncpu", 1))
                        is_zero_based = (valid.min() == 0) and (valid.max() <= ncpu - 1)
                        is_one_based = (valid.min() >= 1) and (valid.max() <= ncpu)
                        if is_zero_based and not is_one_based:
                            domain_vals = np.where(domain_vals >= 0, domain_vals + 1, domain_vals)
                        elif not is_one_based and not is_zero_based:
                            # Fallback: prefer 0-based if it looks like it.
                            if valid.max() == ncpu - 1:
                                domain_vals = np.where(domain_vals >= 0, domain_vals + 1, domain_vals)

                for lvl in np.unique(level_inds):
                    lvl_i = int(lvl)
                    lvl_key = f"{lvl_i:04d}"
                    if lvl_key not in hg:
                        continue
                    glvl = hg[lvl_key]

                    for dom0 in np.unique(domain_vals):
                        dom_cpu = int(dom0)
                        if dom_cpu <= 0:
                            continue
                        dom_cpu_key = f"cpu_{dom_cpu:05d}"
                        if dom_cpu_key not in glvl:
                            continue

                        mask = (level_inds == lvl_i) & (domain_vals == dom0) & (file_inds >= 0)
                        if not mask.any():
                            continue

                        fi = file_inds[mask].astype("int64", copy=False)
                        ci = cell_inds[mask].astype("int64", copy=False)

                        for field in fields:
                            ftype, fname = field
                            try:
                                dset = glvl[dom_cpu_key][str(ftype)][str(fname)]
                            except Exception as e:
                                raise KeyError(
                                    f"Missing hydro block for {field} at level {lvl_key}, {dom_cpu_key}"
                                ) from e

                            # h5py requires fancy indices to be increasing; RAMSES
                            # selectors can produce arbitrary ordering.
                            if fi.size == 0:
                                continue

                            # Fast path: already sorted AND strictly increasing.
                            # Note: h5py fancy indexing requires indices to be in
                            # increasing order; duplicates are not allowed.
                            if np.all(fi[1:] > fi[:-1]):
                                rows = dset[fi, :]
                                dest[field][mask] = rows[np.arange(fi.size), ci].astype(
                                    "float64", copy=False
                                )
                            else:
                                unique_fi, inv = np.unique(fi, return_inverse=True)
                                rows = dset[unique_fi, :]
                                dest[field][mask] = rows[inv, ci].astype(
                                    "float64", copy=False
                                )

                ind += cell_count

        # Trim down to the actual number of written cells.
        if ind != size:
            for field in fields:
                rv[field] = rv[field][:ind]

        return rv
