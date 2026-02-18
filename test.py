#!/usr/bin/env python3

# Very simple yt smoke-test script.
#
# Usage:
#   python test.py /path/to/dataset_or_output_dir
#
# If you pass a RAMSES output directory (e.g. output_00019), you can convert it
# first by setting CONVERT=1 in the environment.

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import yt  # noqa: E402

print("yt version:", yt.__version__)

if len(sys.argv) < 2:
    print("Usage: python test.py /path/to/dataset_or_output_dir")
    raise SystemExit(2)

in_path = Path(sys.argv[1]).expanduser().resolve()
if not in_path.exists():
    raise FileNotFoundError(in_path)

outdir = Path("./yt_test_output").resolve()
outdir.mkdir(parents=True, exist_ok=True)

convert = os.environ.get("CONVERT", "0") == "1"
if convert:
    from yt.frontends.ramses.ramses_hdf5.converter import convert_ramses_output_to_hdf5

    out_hdf5 = in_path.with_suffix(".hdf5") if in_path.is_dir() else Path(f"{in_path}.hdf5")
    print("Converting ->", out_hdf5)
    convert_ramses_output_to_hdf5(in_path, out_hdf5, overwrite=True)
    path = out_hdf5
else:
    path = in_path

ds = yt.load(str(path))
print("dataset_type:", ds.dataset_type)
print("parameter_filename:", ds.parameter_filename)
print("domain_dimensions:", ds.domain_dimensions)
print("domain_left_edge:", ds.domain_left_edge)
print("domain_right_edge:", ds.domain_right_edge)
print("fluid_types:", getattr(ds, "fluid_types", None))

full = os.environ.get("FULL", "0") == "1"

fields = [("gas", "density")]
if ("gas", "pressure") in ds.derived_field_list or ("gas", "pressure") in ds.field_list:
    fields.append(("gas", "pressure"))
if ("gas", "velocity_x") in ds.derived_field_list or ("gas", "velocity_x") in ds.field_list:
    fields.append(("gas", "velocity_x"))
if ("gas", "temperature") in ds.derived_field_list:
    fields.append(("gas", "temperature"))

if full:
    ad = ds.all_data()
    print("Reading fields from all_data() (FULL=1)")
    ad.get_data(fields)
    for f in fields:
        print(f"{f[1]}:", ad[f].shape)

print("Testing a sphere selection")
c = ds.domain_center
sp = ds.sphere(c, (0.1, "code_length"))
sp.get_data(fields)
print("sphere density mean:", float(sp[("gas", "density")].mean()))

# Optional particle-family smoke test (set PART=1)
if os.environ.get("PART", "0") == "1":
    ad = ds.all_data()
    if ("io", "particle_family") in ds.field_list:
        for ptype in ("DM", "star", "cloud", "dust"):
            if ptype not in ds.particle_types:
                continue
            n = ad[ptype, "particle_position_x"].size
            print(ptype, "count:", n)
            if n:
                v = ad[ptype, "particle_velocity_x"]
                print(ptype, "vx min/max:", float(v.min()), float(v.max()))
    else:
        print("No ('io','particle_family') field; skipping DM/star/cloud filters")

print("Making SlicePlot")
slc = yt.SlicePlot(ds, "z", ("gas", "density"))
slc.set_log(("gas", "density"), True)
slc_path = str(outdir / "slice_z_density.png")
slc.save(slc_path)
print("saved:", slc_path)

print("ALL TESTS PASSED")
