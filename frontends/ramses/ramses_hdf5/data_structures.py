from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from yt.data_objects.static_output import Dataset
from yt.data_objects.particle_filters import add_particle_filter
from yt.data_objects.index_subobjects.octree_subset import OctreeSubset
from yt.data_objects.field_data import YTFieldData
from yt.funcs import mylog, setdefaultattr
from yt.geometry.geometry_handler import YTDataChunk
from yt.geometry.oct_container import RAMSESOctreeContainer
from yt.geometry.oct_geometry_handler import OctreeIndex
from yt.utilities.on_demand_imports import _h5py as h5py

from yt.frontends.ramses.fields import _X
from yt.utilities.physical_constants import kb, mp

from .fields import RAMSESHDF5FieldInfo

from .const import (
    AMR_LEVELS_GROUP,
    DOMAIN_DIMS_DS,
    DOMAIN_LE_DS,
    DOMAIN_RE_DS,
    HYDRO_LEVELS_GROUP,
    FORMAT_NAME,
    META_GROUP,
    NUM_ZONES_DS,
    OCTREE_GROUP,
    PARAMETERS_GROUP,
    PARTICLES_GROUP,
    PARTIAL_COVERAGE_DS,
)

from yt.frontends.ramses.definitions import particle_families


class RAMSESHDF5Domain:
    """Minimal domain object for OctreeSubset initialization.

    OctreeSubset expects a `domain` object with `domain_id` and `ds`.
    """

    def __init__(self, ds, domain_id: int):
        self.ds = ds
        self.domain_id = int(domain_id)


class RAMSESHDF5Subset(OctreeSubset):
    """OctreeSubset implementation for RAMSES-HDF5 datasets.

    This closely follows `yt.frontends.stream.data_structures.StreamOctreeSubset`,
    but is kept local to the RAMSES frontend.
    """

    _domain_offset = 1
    _block_order = "F"

    def __init__(
        self,
        base_region,
        domain,
        ds,
        oct_handler,
        num_zones=2,
        num_ghost_zones=0,
        base_grid=None,
    ):
        super().__init__(base_region, domain, ds, num_zones=num_zones, num_ghost_zones=num_ghost_zones)
        self.field_data = YTFieldData()
        self.field_parameters = {}
        self._oct_handler = oct_handler
        self._current_particle_type = "io"
        self._current_fluid_type = self.ds.default_fluid_type

        if num_ghost_zones > 0:
            if not all(ds.periodicity):
                mylog.warning("Ghost zones will wrongly assume the domain to be periodic.")
            # For octree raytracing, yt expects ghost-zone subsets to expose a
            # non-ghosted base grid via `_base_grid`.
            if base_grid is None:
                base_grid = RAMSESHDF5Subset(
                    base_region,
                    domain,
                    ds,
                    oct_handler,
                    num_zones=num_zones,
                    num_ghost_zones=0,
                )
            self._base_grid = base_grid

    @property
    def oct_handler(self):
        return self._oct_handler

    @property
    def nz(self):
        return self._num_zones + 2 * self._num_ghost_zones

    def retrieve_ghost_zones(self, ngz, fields, smoothed=False):
        if smoothed:
            mylog.warning(
                "RAMSESHDF5Subset.retrieve_ghost_zones was called with smoothed=True; ignoring."
            )
            smoothed = False

        _subset_with_gz = getattr(self, "_subset_with_gz", {})
        try:
            new_subset = _subset_with_gz[ngz]
            mylog.debug(
                "Reusing previous subset with %s ghost zones for domain %s",
                ngz,
                self.domain_id,
            )
        except KeyError:
            new_subset = RAMSESHDF5Subset(
                self.base_region,
                self.domain,
                self.ds,
                self.oct_handler,
                num_zones=self._num_zones,
                num_ghost_zones=ngz,
                base_grid=self,
            )
            _subset_with_gz[ngz] = new_subset

        # Cache the fields (mirrors native RAMSES behavior)
        new_subset.get_data(fields)
        self._subset_with_gz = _subset_with_gz
        return new_subset

    @property
    def fwidth(self):
        fwidth = super().fwidth
        if self._num_ghost_zones > 0:
            fwidth = fwidth.reshape(-1, 8, 3)
            n_oct = fwidth.shape[0]
            new_fwidth = np.zeros((n_oct, self.nz**3, 3), dtype=fwidth.dtype)
            new_fwidth[:, :, :] = fwidth[:, 0:1, :]
            fwidth = new_fwidth.reshape(-1, 3)
        return fwidth

    @property
    def fcoords(self):
        num_ghost_zones = self._num_ghost_zones
        if num_ghost_zones == 0:
            return super().fcoords

        oh = self.oct_handler
        indices = oh.fill_index(self.selector).reshape(-1, 8)
        oct_inds, cell_inds = oh.fill_octcellindex_neighbours(
            self.selector, self._num_ghost_zones
        )

        n_per_oct = self.nz**3
        oct_inds = oct_inds.reshape(-1, n_per_oct)
        cell_inds = cell_inds.reshape(-1, n_per_oct)

        inds = indices[oct_inds, cell_inds]
        fcoords = self.ds.arr(oh.fcoords(self.selector)[inds].reshape(-1, 3), "unitary")
        return fcoords


class RAMSESHDF5Index(OctreeIndex):
    def __init__(self, ds, dataset_type="ramses_hdf5"):
        self.dataset_type = dataset_type
        super().__init__(ds, dataset_type)

    def _initialize_oct_handler(self):
        ncpu = int(self.ds.parameters.get("ncpu", 1))
        self.domains = [RAMSESHDF5Domain(self.ds, i + 1) for i in range(ncpu)]
        # Rebuild a sparse RAMSES octree from stored AMR grid centers.
        oh = RAMSESOctreeContainer(
            self.ds.domain_dimensions / 2,
            self.ds.domain_left_edge,
            self.ds.domain_right_edge,
        )

        with h5py.File(self.ds.parameter_filename, mode="r") as hf:
            levels_g = hf[AMR_LEVELS_GROUP]

            # Compute per-cpu grid counts and root node count.
            domain_counts = np.zeros(ncpu, dtype="int64")
            root_nodes = 0

            for lvl_key in sorted(levels_g.keys()):
                glvl = levels_g[lvl_key]
                for cpu in range(1, ncpu + 1):
                    cpu_key = f"cpu_{cpu:05d}"
                    if cpu_key not in glvl:
                        continue
                    ngrid = int(glvl[cpu_key]["pos"].shape[0])
                    domain_counts[cpu - 1] += ngrid
                    if lvl_key == "0000":
                        root_nodes += ngrid

            oh.allocate_domains(domain_counts, int(root_nodes))

            for lvl_key in sorted(levels_g.keys()):
                glvl = levels_g[lvl_key]
                lvl_rel = int(lvl_key)
                for cpu in range(1, ncpu + 1):
                    cpu_key = f"cpu_{cpu:05d}"
                    if cpu_key not in glvl:
                        continue
                    pos = np.array(
                        glvl[cpu_key]["pos"], dtype="float64", order="F", copy=True
                    )
                    if pos.size == 0:
                        continue
                    oh.add(cpu, lvl_rel, pos, count_boundary=1)

        oh.finalize()
        self.oct_handler = oh
        # NOTE: For RAMSES sparse octrees, `oct_handler.max_level` is not a
        # reliable indicator of refinement depth (it is 0 in the native
        # frontend too). yt's selectors rely on the dataset's min/max level
        # attributes to decide how deep to recurse in the octree.
        self.max_level = getattr(self.ds, "max_level", 0)

    def _identify_base_chunk(self, dobj):
        if getattr(dobj, "_chunk_info", None) is None:
            base_region = getattr(dobj, "base_region", dobj)
            ncpu = int(self.ds.parameters.get("ncpu", 1))
            touched_ids = None
            try:
                touched = self.oct_handler.domain_identify(dobj.selector)
                touched_ids = {int(x) for x in np.asarray(touched).ravel()}
            except Exception:
                touched_ids = None
            subsets = []
            for cpu in range(1, ncpu + 1):
                if touched_ids is not None and cpu not in touched_ids:
                    continue
                subsets.append(
                    RAMSESHDF5Subset(
                        base_region,
                        self.domains[cpu - 1],
                        self.dataset,
                        self.oct_handler,
                        num_zones=self.ds.num_zones,
                        num_ghost_zones=dobj._num_ghost_zones,
                    )
                )
            dobj._chunk_info = subsets
        dobj._current_chunk = list(self._chunk_all(dobj))[0]

    def _chunk_all(self, dobj):
        oobjs = getattr(dobj._current_chunk, "objs", dobj._chunk_info)
        yield YTDataChunk(dobj, "all", oobjs, None)

    def _chunk_spatial(self, dobj, ngz, sort=None, preload_fields=None):
        sobjs = getattr(dobj._current_chunk, "objs", dobj._chunk_info)
        for og in sobjs:
            if ngz > 0:
                g = og.retrieve_ghost_zones(ngz, [], smoothed=True)
            else:
                g = og
            yield YTDataChunk(dobj, "spatial", [g], None)

    def _chunk_io(self, dobj, cache=True, local_only=False):
        oobjs = getattr(dobj._current_chunk, "objs", dobj._chunk_info)
        for subset in oobjs:
            yield YTDataChunk(dobj, "io", [subset], None, cache=cache)

    def _detect_output_fields(self):
        fluid_fl = []
        part_fl = []
        with h5py.File(self.ds.parameter_filename, mode="r") as hf:
            # Fluid fields
            if HYDRO_LEVELS_GROUP.strip("/") in hf:
                hg = hf[HYDRO_LEVELS_GROUP]
                # RAMSES outputs can have field handlers that are absent for a
                # given (level, cpu) pair; scan all stored blocks to build a
                # complete field list.
                for lvl_key in sorted(hg.keys()):
                    glvl = hg[lvl_key]
                    for cpu_key in sorted(glvl.keys()):
                        gcpu = glvl[cpu_key]
                        for ftype in gcpu.keys():
                            for fname in gcpu[ftype].keys():
                                fluid_fl.append((str(ftype), str(fname)))

            # Particle fields are stored under /particles/cpu_XXXXX/<ptype>/<field>
            if PARTICLES_GROUP.strip("/") in hf:
                pg = hf[PARTICLES_GROUP]
                for cpu_key in pg.keys():
                    gcpu_p = pg[cpu_key]
                    for ptype in gcpu_p.keys():
                        gptype = gcpu_p[ptype]
                        for fname in gptype.keys():
                            part_fl.append((str(ptype), str(fname)))

        # Particle fields can appear for only a subset of CPUs (e.g. sinks), so
        # de-duplicate here.
        part_fl = sorted(set(part_fl))
        fluid_fl = sorted(set(fluid_fl))

        self.fluid_field_list = fluid_fl
        self.particle_field_list = part_fl
        self.field_list = self.particle_field_list + self.fluid_field_list

    def _get_particle_type_counts(self):
        npart: dict[str, int] = {k: 0 for k in getattr(self.ds, "particle_types", ())}
        with h5py.File(self.ds.parameter_filename, mode="r") as hf:
            if PARTICLES_GROUP.strip("/") not in hf:
                return npart
            pg = hf[PARTICLES_GROUP]
            for cpu_key in pg.keys():
                gcpu = pg[cpu_key]
                for ptype in gcpu.keys():
                    # Count based on particle_position_x if present, else first dataset.
                    gptype = gcpu[ptype]
                    if "particle_position_x" in gptype:
                        npart[str(ptype)] = npart.get(str(ptype), 0) + int(
                            gptype["particle_position_x"].shape[0]
                        )
                    else:
                        first = next(iter(gptype.keys()), None)
                        if first is None:
                            continue
                        npart[str(ptype)] = npart.get(str(ptype), 0) + int(
                            gptype[first].shape[0]
                        )
        return npart


class RAMSESHDF5Dataset(Dataset):
    _index_class = RAMSESHDF5Index
    _field_info_class = RAMSESHDF5FieldInfo
    _dataset_type = "ramses_hdf5"

    # Mirror the native RAMSES frontend: on-disk fields live under the 'ramses'
    # fluid type, with aliases exposed under 'gas'.
    fluid_types = ("gas", "deposit", "index", "ramses")

    # RAMSES-like defaults
    gamma = 1.4

    def __init__(
        self,
        filename,
        dataset_type="ramses_hdf5",
        units_override=None,
        unit_system="cgs",
        default_species_fields=None,
    ):
        super().__init__(
            filename,
            dataset_type,
            units_override=units_override,
            unit_system=unit_system,
            default_species_fields=default_species_fields,
        )

    @classmethod
    def _is_valid(cls, filename, *args, **kwargs):
        try:
            filename = str(filename)
            if not filename.endswith(".hdf5") and not filename.endswith(".h5"):
                return False
            with h5py.File(filename, mode="r") as hf:
                if META_GROUP.strip("/") not in hf:
                    return False
                meta = hf[META_GROUP]
                return meta.attrs.get("format", "") == FORMAT_NAME
        except Exception:
            return False

    def _parse_parameter_file(self):
        self.dimensionality = 3
        self.refine_by = 2

        # Match RAMSESDataset's attribute surface area as closely as practical.
        # For a single-file format, the "root folder" is the file's directory.
        self.root_folder = str(Path(self.parameter_filename).parent)

        with h5py.File(self.parameter_filename, mode="r") as hf:
            meta = hf[META_GROUP]
            og = hf[OCTREE_GROUP]
            pg = hf[PARAMETERS_GROUP]

            self.domain_dimensions = og[DOMAIN_DIMS_DS][:].astype("int32")
            self.domain_left_edge = og[DOMAIN_LE_DS][:].astype("float64")
            self.domain_right_edge = og[DOMAIN_RE_DS][:].astype("float64")
            self.num_zones = int(np.asarray(og[NUM_ZONES_DS]))
            self.partial_coverage = int(np.asarray(og[PARTIAL_COVERAGE_DS]))

            # parameters
            params_json = pg["parameters_json"][()].decode("utf-8")
            self.parameters.update(json.loads(params_json))

            # RAMSES compat: min_level is levelmin - 1
            levelmin = int(self.parameters.get("levelmin", 1))
            self.min_level = levelmin - 1

            # Match the native RAMSES frontend: `max_level` is stored as a
            # *relative* value (levelmax - levelmin). yt selectors use this
            # (together with `min_level`) to decide recursion depth when
            # traversing sparse octrees.
            levelmax = int(self.parameters.get("levelmax", levelmin))
            self.max_level = max(0, levelmax - levelmin)

            # yt expects this attribute to exist for some RAMSES-derived fields.
            self.cosmological_simulation = int(self.parameters.get("cosmological_simulation", 0))

            # current_time
            time = float(self.parameters.get("time", self.parameters.get("Time", 0.0)))
            self.current_time = self.quan(time, "code_time")

            # store units values used by _set_code_unit_attributes
            self.parameters.setdefault("unit_l", float(meta.attrs.get("unit_l", 1.0)))
            self.parameters.setdefault("unit_d", float(meta.attrs.get("unit_d", 1.0)))
            self.parameters.setdefault("unit_t", float(meta.attrs.get("unit_t", 1.0)))
            self.parameters.setdefault("boxlen", float(meta.attrs.get("boxlen", 1.0)))

            self._default_fluid_type = str(meta.attrs.get("default_fluid_type", "gas"))

            # Particle types present in this file
            ptypes: list[str] = []
            if PARTICLES_GROUP.strip("/") in hf:
                pg = hf[PARTICLES_GROUP]
                found: set[str] = set()
                for cpu_key in pg.keys():
                    for ptype in pg[cpu_key].keys():
                        found.add(str(ptype))
                ptypes = sorted(found)

        self.particle_types = self.particle_types_raw = tuple(ptypes)

        # periodicity: assume periodic unless specified
        self._periodicity = (True, True, True)

    def _set_code_unit_attributes(self):
        # Match RAMSESDataset behaviour
        boxlen = float(self.parameters["boxlen"])
        length_unit = float(self.parameters["unit_l"])
        density_unit = float(self.parameters["unit_d"])
        time_unit = float(self.parameters["unit_t"])

        mass_unit = density_unit * length_unit**3
        magnetic_unit = np.sqrt(4 * np.pi * mass_unit / (time_unit**2 * length_unit))
        pressure_unit = density_unit * (length_unit / time_unit) ** 2

        mean_molecular_weight_factor = _X**-1

        setdefaultattr(self, "density_unit", self.quan(density_unit, "g/cm**3"))
        setdefaultattr(self, "magnetic_unit", self.quan(magnetic_unit, "gauss"))
        setdefaultattr(self, "pressure_unit", self.quan(pressure_unit, "dyne/cm**2"))
        setdefaultattr(self, "time_unit", self.quan(time_unit, "s"))
        setdefaultattr(self, "mass_unit", self.quan(mass_unit, "g"))
        setdefaultattr(
            self, "velocity_unit", self.quan(length_unit, "cm") / self.time_unit
        )
        temperature_unit = self.velocity_unit**2 * mp * mean_molecular_weight_factor / kb
        setdefaultattr(self, "temperature_unit", temperature_unit.in_units("K"))

        setdefaultattr(self, "length_unit", self.quan(length_unit * boxlen, "cm"))

    @property
    def default_fluid_type(self):
        return getattr(self, "_default_fluid_type", "gas")

    def _setup_domain(self):
        # Required by base class; domain edges already set.
        pass

    def create_field_info(self, *args, **kwargs):
        """Extend create_field_info to add RAMSES particle-family filters.

        This mirrors `yt.frontends.ramses.data_structures.RAMSESDataset.create_field_info`.
        """

        super().create_field_info(*args, **kwargs)

        # Register particle filters (DM/star/cloud/dust/tracers...) if the
        # underlying "io" particle_family field is available.
        if ("io", "particle_family") in getattr(self, "field_list", []):
            for fname, value in particle_families.items():

                def loc(val):
                    def closure(pfilter, data):
                        return data[pfilter.filtered_type, "particle_family"] == val

                    return closure

                add_particle_filter(
                    fname,
                    loc(value),
                    filtered_type="io",
                    requires=["particle_family"],
                )

            for k in particle_families.keys():
                mylog.info("Adding particle_type: %s", k)
                self.add_particle_filter(f"{k}")
