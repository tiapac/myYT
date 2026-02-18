FORMAT_NAME = "yt_ramses_hdf5"
FORMAT_VERSION = 2

# HDF5 layout
META_GROUP = "/meta"
PARAMETERS_GROUP = "/parameters"
OCTREE_GROUP = "/octree"
FIELDS_GROUP = "/fields"

# New layout (v1 compatible additions)
AMR_GROUP = "/amr"
AMR_LEVELS_GROUP = "/amr/levels"  # contains groups per level index (relative to ds.min_level)

HYDRO_GROUP = "/hydro"  # stores on-disk fluid fields as (ncache, 8) blocks per cpu+level
HYDRO_LEVELS_GROUP = "/hydro/levels"  # contains groups per level index

# Particle storage
PARTICLES_GROUP = "/particles"  # contains groups per cpu then particle type

# Dataset names under /amr
AMR_POS_DS = "pos"  # float64, (ngrid, 3) for each cpu within each level group

# Dataset names under /hydro/levels/<lvl>/cpu_<icpu>
# Each dataset is named as "{ftype}/{field}" and stores float32/float64 (ncache, 8)

# Dataset names under /octree
OCTREE_MASK_DS = "octree_mask"  # uint8, 1D
DOMAIN_DIMS_DS = "domain_dimensions"  # int32, (3,)
DOMAIN_LE_DS = "domain_left_edge"  # float64, (3,)
DOMAIN_RE_DS = "domain_right_edge"  # float64, (3,)
NUM_ZONES_DS = "num_zones"  # int32 scalar
PARTIAL_COVERAGE_DS = "partial_coverage"  # int32 scalar
