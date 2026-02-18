from __future__ import annotations

import importlib
import os


def _yt_c_include_dirs():
    # Ensure Cython extensions can find yt's bundled C headers (e.g. tsearch.h).
    import yt

    yt_root = os.path.dirname(yt.__file__)
    return [os.path.join(yt_root, "utilities", "lib")]


def build_depth_first_octree_mask(octree):
    """Build a depth-first octree mask for `OctreeContainer.load_octree`.

    This is implemented in a tiny Cython helper compiled on-demand the first
    time this function is called.
    """

    # Local import to keep import-time side effects minimal.
    try:
        mod = importlib.import_module(
            "yt.frontends.ramses.ramses_hdf5._octree_mask_cy"
        )
    except Exception:
        import numpy as np
        import pyximport

        pyximport.install(
            language_level=3,
            setup_args={"include_dirs": [np.get_include(), *_yt_c_include_dirs()]},
        )
        mod = importlib.import_module(
            "yt.frontends.ramses.ramses_hdf5._octree_mask_cy"
        )

    return mod.build_depth_first_octree_mask(octree)
