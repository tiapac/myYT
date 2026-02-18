# cython: language_level=3

from __future__ import annotations

import numpy as np
cimport numpy as np

from yt.geometry.oct_container cimport OctreeContainer, SparseOctreeContainer
from yt.geometry.oct_visitors cimport StoreOctree, Oct
from yt.geometry.selection_routines cimport AlwaysSelector, SelectorObject


def build_depth_first_octree_mask(object octree):
    """Return a depth-first octree refinement mask for `OctreeContainer.load_octree`.

    This is equivalent to what `OctreeContainer.save_octree()` would return for
    non-sparse octrees, but works for RAMSES' sparse octree containers.

    Notes
    -----
    - The returned mask is a 1D uint8 array.
    - This function must be called with an object implementing the
      `OctreeContainer` interface (e.g. `RAMSESOctreeContainer`).
    """

    cdef OctreeContainer oc = <OctreeContainer> octree
    cdef SparseOctreeContainer soc = <SparseOctreeContainer> octree
    cdef SelectorObject selector = AlwaysSelector(None)
    cdef StoreOctree visitor = StoreOctree(oc, -1)
    # Generate a refinement mask over *oct nodes* (not oct-cells).
    # This must match `OctreeContainer.load_octree()`, which sets
    # `visitor.nz = visitor.nzones = 1`.
    visitor.nz = 1
    visitor.nzones = 1

    cdef np.ndarray[np.uint8_t, ndim=1] ref_mask
    ref_mask = np.zeros(oc.nocts, dtype=np.uint8)
    visitor.ref_mask = ref_mask

    # Sparse octree roots are not guaranteed to be stored in scan order.
    # Build a stable depth-first mask by sorting roots by their integer key.
    cdef np.ndarray[np.int64_t, ndim=1] keys
    keys = np.empty(soc.num_root, dtype=np.int64)
    cdef np.int64_t i
    for i in range(soc.num_root):
      keys[i] = soc.root_nodes[i].key
    cdef np.ndarray[np.int64_t, ndim=1] order
    order = np.argsort(keys).astype(np.int64, copy=False)

    visitor.global_index = -1
    visitor.level = 0

    cdef np.float64_t pos[3]
    cdef np.float64_t dds[3]
    cdef int j
    for j in range(3):
      dds[j] = (oc.DRE[j] - oc.DLE[j]) / oc.nn[j]

    cdef np.int64_t key
    cdef Oct *o
    for i in order:
      key = soc.root_nodes[i].key
      o = soc.root_nodes[i].node
      soc.key_to_ipos(key, visitor.pos)
      for j in range(3):
        pos[j] = oc.DLE[j] + (visitor.pos[j] + 0.5) * dds[j]
      selector.recursively_visit_octs(
        o, pos, dds, 0, visitor, 1
      )

    return ref_mask
