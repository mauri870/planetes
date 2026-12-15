"""planetes: shift-and-stack search for faint moving sources in a series of images.

Give it images of one field at many times, the point spread function and which frames to take as the reference of each, and it scores every start pixel against every track of a grid of motions (and, if given, curved shapes such as a parallax), then removes the strongest source and searches again.
"""
from importlib.metadata import PackageNotFoundError, version

from .compare import compare_track
from .completeness import Completeness, completeness
from .frames import Frames, Prepared, farthest, prepare, same_group, time_window
from .inject import plant
from .link import link, link_calibrate, radius, shifted_counts
from .null import null_maxima, scrambled
from .search import Result, peaks, search
from .sources import fit_peak, frame_shares, refine, remove
from .tracks import Trials

try:
    __version__ = version("planetes")
except PackageNotFoundError:  # the source tree on PYTHONPATH, not installed
    __version__ = "0+unknown"

__all__ = ["__version__", "Completeness", "Frames", "compare_track", "completeness", "farthest", "link", "link_calibrate", "null_maxima", "Prepared", "Result", "Trials", "fit_peak", "frame_shares", "peaks", "plant", "prepare", "radius", "refine", "remove", "same_group", "scrambled", "search", "shifted_counts", "time_window"]
