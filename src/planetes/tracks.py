"""Tracks: where a moving source is in each frame, and the grid of tracks a search tries.

Pixels are (x, y) = (column, row), 0-based pixel centres. A track is the displacement of the source from its start pixel (its position at `reference_time`) in each frame: a straight line, motion * (time - reference_time), plus an optional curve, one of several shapes given as pixel offsets per frame. A shape is how a parallax, a distance-dependent curvature or any other known path enters the search.
"""
import numpy as np


class Trials:
    """The tracks of a search: `motion` (n, 2) in pixels per unit of time, and for each the index `shape` (n,) into `shape_offsets` (shapes, frames, 2), pixel offsets added to the straight line. With no shapes every track is a straight line."""

    def __init__(self, motion, shape=None, shape_offsets=None):
        self.motion = np.asarray(motion, float).reshape(-1, 2)
        self.shape = np.zeros(len(self.motion), np.int64) if shape is None else np.asarray(shape, np.int64)
        self.shape_offsets = None if shape_offsets is None else np.asarray(shape_offsets, float)
        if len(self.shape) != len(self.motion):
            raise ValueError(f"{len(self.shape)} shape indices for {len(self.motion)} motions")
        if self.shape_offsets is None and self.shape.any():
            raise ValueError("a shape index other than 0 needs shape_offsets")
        if self.shape_offsets is not None and self.shape.size and not 0 <= self.shape.min() <= self.shape.max() < len(self.shape_offsets):
            raise ValueError(f"shape indices must lie in 0 to {len(self.shape_offsets) - 1}")

    def __len__(self):
        return len(self.motion)

    @classmethod
    def grid(cls, limit, step, floor=0.0, shape_offsets=None):
        """Every motion on a square grid of `step` with floor <= |motion| <= limit (the units of time given to the search), repeated for each shape."""
        count = int(round(limit / step))
        axis = np.arange(-count, count + 1) * step
        x, y = np.meshgrid(axis, axis)
        speed = np.hypot(x, y)
        inside = (speed >= floor - 1e-9) & (speed <= limit + 1e-9)
        motion = np.stack([x[inside], y[inside]], axis=1)
        shapes = 1 if shape_offsets is None else len(shape_offsets)
        return cls(np.tile(motion, (shapes, 1)), np.repeat(np.arange(shapes), len(motion)), shape_offsets)

    def reach(self, times, reference_time):
        """The largest displacement of any track along either axis, in pixels."""
        lever = np.abs(np.asarray(times, float) - reference_time).max()
        reach = np.abs(self.motion).max() * lever if len(self) else 0.0
        if self.shape_offsets is not None:
            reach += np.abs(self.shape_offsets).max()
        return float(reach)

    def offsets(self, times, reference_time, index=slice(None)):
        """(tracks, frames, 2) displacements of the selected tracks."""
        dt = np.asarray(times, float) - reference_time
        out = self.motion[index, None, :] * dt[None, :, None]
        if self.shape_offsets is not None:
            out = out + self.shape_offsets[self.shape[index]]
        return out

    def path(self, vx, vy, shape, times, reference_time):
        """(frames, 2) displacements of a track that is not on the grid: the straight line of (vx, vy) plus shape `shape`."""
        dt = np.asarray(times, float) - reference_time
        out = np.stack([vx * dt, vy * dt], axis=1)
        if self.shape_offsets is not None:
            out = out + self.shape_offsets[shape]
        return out

    def describe(self, index):
        """The motion, and the shape index, of track `index`."""
        return {"vx": float(self.motion[index, 0]), "vy": float(self.motion[index, 1]), "shape": int(self.shape[index])}
