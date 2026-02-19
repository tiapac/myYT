from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from yt.funcs import mylog
from yt.utilities.cython_fortran_utils import FortranFile
from yt.utilities.on_demand_imports import _h5py as h5py

from .const import (
    AMR_LEVELS_GROUP,
    AMR_POS_DS,
    DOMAIN_DIMS_DS,
    DOMAIN_LE_DS,
    DOMAIN_RE_DS,
    FORMAT_NAME,
    FORMAT_VERSION,
    HYDRO_LEVELS_GROUP,
    META_GROUP,
    NUM_ZONES_DS,
    OCTREE_GROUP,
    PARAMETERS_GROUP,
    PARTICLES_GROUP,
    PARTIAL_COVERAGE_DS,
)


def _json_default(obj):
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    return str(obj)


def convert_ramses_output_to_hdf5(
    output_path: str | Path,
    out_hdf5: str | Path | None = None,
    *,
    overwrite: bool = False,
    fields: Iterable[tuple[str, str]] | None = None,
    compression: str | None = "gzip",
    compression_opts: int | None = 4,
    dtype: str = "f4",
) -> Path:
    """Convert a RAMSES output directory to a single self-contained HDF5 file.

    Parameters
    ----------
    output_path
        Path to a RAMSES output directory (e.g. output_00080) or any file inside it.
    out_hdf5
        Path to the output HDF5 file. Defaults to `<output_dir>.hdf5`.
    overwrite
        If True, overwrite an existing HDF5 file.
    fields
        Optional iterable of field tuples to export. Defaults to all native fluid
        fields detected by yt for this output.
    compression, compression_opts
        Passed to h5py datasets for field storage.
    dtype
        Numpy dtype string for stored field arrays. Use 'f8' for double precision.

    Notes
    -----
    Runtime loading of the produced file does not depend on any of the original
    RAMSES per-CPU files.
    """

    import yt

    output_path = Path(output_path)

    # Let yt sanitize/resolve the directory structure.
    ds = yt.load(str(output_path))

    # Decide output file name.
    if out_hdf5 is None:
        # Prefer output_XXXXX.hdf5 next to the output directory.
        root = Path(ds.root_folder)
        # ds.root_folder points to output_XXXXX
        out_hdf5 = root.with_suffix(".hdf5")

    out_hdf5 = Path(out_hdf5)

    if out_hdf5.exists():
        if overwrite:
            out_hdf5.unlink()
        else:
            raise FileExistsError(f"Refusing to overwrite existing file: {out_hdf5}")

    mylog.info("Converting RAMSES output %s -> %s", ds.root_folder, out_hdf5)

    # Determine fields to export.
    if fields is None:
        # Export only fluid fields that are actually on disk (native fields).
        fields = list(ds.index.fluid_field_list)

    fields = list(fields)

    # Field handlers exist per CPU domain. We'll use the handler definitions
    # from CPU=1 to determine the file ordering and available variables.
    ncpu = int(ds.parameters.get("ncpu", 1))
    min_level = int(getattr(ds, "min_level", 0))
    nlevelmax = int(ds.parameters.get("nlevelmax", ds.parameters.get("levelmax", 0)))
    n_levels = int(nlevelmax - min_level)

    mylog.info("Exporting AMR positions for %s CPUs and %s levels", ncpu, n_levels)

    # Create HDF5 file and write metadata.
    with h5py.File(out_hdf5, mode="w") as hf:
        meta = hf.require_group(META_GROUP)
        meta.attrs["format"] = FORMAT_NAME
        meta.attrs["version"] = FORMAT_VERSION
        meta.attrs["source_dataset_type"] = getattr(ds, "dataset_type", "ramses")
        meta.attrs["default_fluid_type"] = str(getattr(ds, "default_fluid_type", "gas"))

        # Parameters: store a JSON dump, plus a few key scalars as attrs.
        pg = hf.require_group(PARAMETERS_GROUP)
        params_json = json.dumps(ds.parameters, default=_json_default)
        pg.create_dataset("parameters_json", data=np.string_(params_json))

        # Octree geometry
        og = hf.require_group(OCTREE_GROUP)
        og.create_dataset(DOMAIN_DIMS_DS, data=np.asarray(ds.domain_dimensions, "int32"))
        og.create_dataset(DOMAIN_LE_DS, data=np.asarray(ds.domain_left_edge.to_value(), "f8"))
        og.create_dataset(DOMAIN_RE_DS, data=np.asarray(ds.domain_right_edge.to_value(), "f8"))
        og.create_dataset(NUM_ZONES_DS, data=np.int32(2))
        og.create_dataset(PARTIAL_COVERAGE_DS, data=np.int32(1))

        # Store code unit scalars for unit reconstruction
        meta.attrs["unit_l"] = float(ds.parameters.get("unit_l", 1.0))
        meta.attrs["unit_d"] = float(ds.parameters.get("unit_d", 1.0))
        meta.attrs["unit_t"] = float(ds.parameters.get("unit_t", 1.0))
        meta.attrs["boxlen"] = float(ds.parameters.get("boxlen", 1.0))

        # AMR grid-center positions (per level, per cpu)
        amr_levels = hf.require_group(AMR_LEVELS_GROUP)

        dom0 = ds.index.domains[0]
        headers = dom0.amr_header
        numbl = headers["numbl"]
        nboundary = int(headers["nboundary"])
        ncpu_and_bound = int(ncpu + nboundary)
        ndim = int(headers["ndim"])
        # shift constants
        nx, ny, nz = (((i - 1.0) / 2.0) for i in headers["nx"])
        jump_len = 1 + 2 * ndim + 2**ndim + 2**ndim + 2**ndim
        ngridbound = getattr(
            dom0, "ngridbound", np.zeros(headers["nlevelmax"], dtype="int64")
        )

        mylog.info(
            "Exporting AMR positions for %s CPUs and %s levels", ncpu, n_levels
        )

        # Mirror yt.frontends.ramses.io_utils.read_amr: parse one AMR file with
        # byte-based seeks and export grid-center positions for all CPUs.
        INT32_SIZE = np.dtype("i4").itemsize
        INT64_SIZE = np.dtype("i8").itemsize
        DOUBLE_SIZE = np.dtype("f8").itemsize

        # Parse each per-CPU AMR file and record positions for that CPU only.
        for domain in ds.index.domains:
            cpu = int(domain.domain_id)
            if cpu < 1 or cpu > ncpu:
                continue

            headers = domain.amr_header
            numbl = headers["numbl"]
            nboundary = int(headers["nboundary"])
            ncpu_and_bound = int(ncpu + nboundary)
            ndim = int(headers["ndim"])
            nx, ny, nz = (((i - 1.0) / 2.0) for i in headers["nx"])
            jump_len = 1 + 2 * ndim + 2**ndim + 2**ndim + 2**ndim
            ngridbound = getattr(domain, "ngridbound", np.zeros(0, dtype="int64"))

            with domain.amr_file as f:
                f.seek(domain.amr_offset)
                for ilevel in range(int(headers["nlevelmax"])):
                    for icpu in range(ncpu_and_bound):
                        if icpu < ncpu:
                            ng = int(numbl[ilevel, icpu])
                        else:
                            ng = int(ngridbound[icpu - ncpu + nboundary * ilevel])

                        if ng == 0:
                            continue

                        record_len_int = ng * INT32_SIZE + INT64_SIZE
                        record_len_dbl = ng * DOUBLE_SIZE + INT64_SIZE

                        # Skip grid index, 'next' and 'prev' arrays
                        f.seek(record_len_int * 3, os.SEEK_CUR)

                        want = (icpu == cpu - 1) and (icpu < ncpu) and (ilevel >= min_level)
                        if want:
                            x = np.asarray(f.read_vector("d"), dtype="f8")
                            y = np.asarray(f.read_vector("d"), dtype="f8")
                            z = np.asarray(f.read_vector("d"), dtype="f8")
                        else:
                            f.seek(record_len_dbl * 3, os.SEEK_CUR)

                        # Skip father, neighbor, son, cpu map and refinement map
                        f.seek(record_len_int * jump_len, os.SEEK_CUR)

                        if not want:
                            continue

                        lvl_rel = ilevel - min_level
                        glvl = amr_levels.require_group(f"{lvl_rel:04d}")
                        gcpu = glvl.require_group(f"cpu_{cpu:05d}")

                        pos = np.column_stack((x - nx, y - ny, z - nz)).astype(
                            "f8", copy=False
                        )
                        gcpu.create_dataset(
                            AMR_POS_DS,
                            data=pos,
                            compression=compression,
                            compression_opts=compression_opts,
                            shuffle=True,
                            chunks=True,
                        )

        # Hydro-like field blocks (per level, per cpu)
        hydro_levels = hf.require_group(HYDRO_LEVELS_GROUP)
        requested = set(fields)

        for domain in ds.index.domains:
            cpu = int(domain.domain_id)
            if cpu < 1 or cpu > ncpu:
                continue

            for fh in domain.field_handlers:
                ftype = fh.ftype
                if ftype is None:
                    continue

                all_fields = list(fh.field_list)
                # Only store requested fields that belong to this handler
                store_fields = [ff for ff in all_fields if ff in requested]

                if len(store_fields) == 0:
                    continue

                # Map field name -> index in file order
                all_names = [name for _, name in all_fields]
                store_names = [name for _, name in store_fields]
                store_mask = {name: True for name in store_names}

                offsets = np.asarray(fh.offset)
                level_count = np.asarray(fh.level_count)

                # yt's RAMSES HydroFieldFileHandler bookkeeping arrays are not
                # consistent across outputs/versions: sometimes they are indexed
                # by absolute RAMSES level (shape[1] ~= nlevelmax/levelmax), and
                # sometimes they are already relative to ds.min_level
                # (shape[1] == n_levels). Handle both.
                if level_count.ndim != 2 or offsets.ndim != 2:
                    raise RuntimeError(
                        f"Unexpected hydro handler array shapes: level_count={level_count.shape} offset={offsets.shape}"
                    )

                with FortranFile(fh.fname) as fd:
                    # Skip headers
                    fd.skip(len(fh.attrs))

                    for lvl_rel in range(n_levels):
                        if level_count.shape[1] == n_levels:
                            lvl_idx = lvl_rel
                        else:
                            lvl_idx = int(lvl_rel + min_level)
                            if lvl_idx < 0 or lvl_idx >= level_count.shape[1]:
                                continue

                        nc = int(level_count[cpu - 1, lvl_idx])
                        off = int(offsets[cpu - 1, lvl_idx])
                        if nc == 0 or off < 0:
                            continue

                        fd.seek(off)

                        # Allocate output arrays for stored fields
                        out = {
                            name: np.empty((nc, 8), dtype=np.dtype(dtype))
                            for name in store_names
                        }

                        # Read data in file order: octant-major, then variable
                        for octant in range(8):
                            for name in all_names:
                                vec = np.asarray(fd.read_vector("d"), dtype=np.dtype(dtype))
                                if name in store_mask:
                                    out[name][:, octant] = vec

                        glvl = hydro_levels.require_group(f"{lvl_rel:04d}")
                        gcpu = glvl.require_group(f"cpu_{cpu:05d}")
                        gft = gcpu.require_group(str(ftype))

                        for name in store_names:
                            dset = gft.create_dataset(
                                str(name),
                                data=out[name],
                                compression=compression,
                                compression_opts=compression_opts,
                                shuffle=True,
                                chunks=True,
                            )
                            try:
                                units = ds.field_info[(ftype, name)].units
                            except Exception:
                                units = ""
                            dset.attrs["units"] = str(units)

        # Particle data (per cpu, per particle handler type)
        #
        # Native RAMSES stores all particles in the "io" ptype, with a
        # `particle_family` integer field used to define derived particle types
        # (DM, star, cloud, tracers, ...). To mirror this, we export all
        # on-disk particle fields detected by yt for each particle handler.
        particles_g = hf.require_group(PARTICLES_GROUP)

        class _SubsetStub:
            __slots__ = ("domain",)

            def __init__(self, domain):
                self.domain = domain

        # Export per cpu so runtime chunking stays cheap.
        # Ensure deterministic CPU ordering (important for sink handlers, which
        # guard against duplicate reads using a dataset-level flag).
        if hasattr(ds, "_sink_file_flag"):
            ds._sink_file_flag = False

        for domain in sorted(ds.index.domains, key=lambda d: int(d.domain_id)):
            cpu = int(domain.domain_id)
            if cpu < 1 or cpu > ncpu:
                continue

            if not getattr(domain, "particle_handlers", None):
                continue

            gcpu = particles_g.require_group(f"cpu_{cpu:05d}")
            subset = _SubsetStub(domain)

            for ph in domain.particle_handlers:
                ptype = str(ph.ptype)
                count = int(ph.local_particle_count)
                if count == 0:
                    continue

                # Field list is encoded in the header/descriptor.
                pfields = list(ph.field_offsets.keys())
                if not pfields:
                    continue

                # Read the fields from disk using yt's native handler.
                # This already normalizes particle positions to boxlen.
                data = ph.reader(subset, pfields, count)

                gptype = gcpu.require_group(ptype)
                for (ft, name), arr in data.items():
                    # Sanity: only store fields belonging to this ptype.
                    if str(ft) != ptype:
                        continue

                    dset = gptype.create_dataset(
                        str(name),
                        data=np.asarray(arr),
                        compression=compression,
                        compression_opts=compression_opts,
                        shuffle=True,
                        chunks=True,
                    )
                    try:
                        units = ds.field_info[(ptype, str(name))].units
                    except Exception:
                        units = ""
                    dset.attrs["units"] = str(units)

        hf.flush()

    mylog.info("Wrote RAMSES HDF5 file %s", out_hdf5)
    return out_hdf5
