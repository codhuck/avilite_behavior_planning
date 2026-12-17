"""Project a moving path prediction onto an open, surveyed maneuver."""

import numpy as np
from shapely.geometry import LineString, Point


def correct_path(reference, active, position, prediction):
    """Fit a tapered residual along route normals without editing the driven prefix."""
    ref, path, xy = (np.asarray(v, dtype=float) for v in (reference, active, prediction))
    if (
        ref.ndim != 2
        or ref.shape[1] != 2
        or len(ref) < 4
        or path.shape != ref.shape
        or xy.shape != (80, 2)
        or np.shape(position) != (2,)
        or not all(np.isfinite(x).all() for x in (ref, path, xy, position))
    ):
        raise ValueError("invalid_prediction")
    delta = np.diff(ref, axis=0)
    length = np.linalg.norm(delta, axis=1)
    line = LineString(ref)
    if np.min(length) < 1e-5 or not line.is_simple:
        raise ValueError("invalid_reference")
    arc = np.r_[0.0, np.cumsum(length)]
    tangent = np.gradient(ref, arc, axis=0)
    normals = np.c_[-tangent[:, 1], tangent[:, 0]]
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    start = line.project(Point(position))
    progress = np.array([line.project(Point(p)) for p in xy])
    if np.min(np.diff(progress)) < -0.15 or progress[0] > start + 1.5:
        raise ValueError("discontinuous_prediction")
    # Use only the first 16 m, or the contiguous in-corridor portion.
    cross = np.array([line.distance(Point(p)) for p in xy])
    n = next((i for i, d in enumerate(cross) if d > 1.8), len(xy))
    px = progress[:n]
    if not n or min(px[-1], arc[-1] - 5.0) - start < 7:
        raise ValueError("short_corridor")
    end = min(px[-1], start + 16.0, arc[-1] - 5.0)
    keep = np.r_[True, np.diff(np.maximum.accumulate(px)) > 1e-5]
    grid = np.linspace(start, end, 25)
    world = np.column_stack([np.interp(grid, px[keep], z[keep]) for z in xy[:n].T])

    def sample(values):
        return np.column_stack([np.interp(grid, arc, z) for z in values.T])

    error = np.sum((world - sample(path)) * sample(normals), axis=1)

    def basis(s):
        t = np.clip((s - start) / (end - start), 0, 1)
        b = np.where((s > start) & (s < end), np.sin(np.pi * t) ** 2, 0.0)
        return np.c_[b, b * (2 * t - 1)]

    step = basis(arc) @ np.linalg.lstsq(basis(grid), error, rcond=None)[0]
    step *= min(1.0, 0.35 / max(1.0e-9, np.max(abs(step))))
    for scale in (1.0, 0.5, 0.25, 0.125):
        trial = path + normals * (step * scale)[:, None]
        if np.max(np.linalg.norm(trial - ref, axis=1)) > 0.45 + 1e-8:
            continue
        headings = np.unwrap(np.arctan2(*np.diff(trial, axis=0).T[::-1]))
        if np.max(abs(np.diff(headings)) / length[1:]) > 0.15:
            continue
        if np.max(abs(step)) * scale < 1e-4:
            break
        return trial, float(np.max(abs(step)) * scale)
    raise ValueError("curvature_or_offset")
