"""CPU depth and attribute rasterization, independent of OpenCV and SciPy."""
import math

import numpy as np


def _raster_impl(screen, triangles, attributes, width, height, perspective):
    """Depth maxima and perspective-correct per-vertex attributes at pixel centres."""
    depth = np.full((height, width), -np.inf, dtype=np.float32)
    result = np.zeros((height, width, attributes.shape[1]), dtype=np.float32)
    for i in range(len(triangles)):
        a, b, c = triangles[i]
        x0, y0, z0 = screen[a]
        x1, y1, z1 = screen[b]
        x2, y2, z2 = screen[c]
        left = max(0, math.ceil(min(x0, x1, x2)))
        right = min(width - 1, math.floor(max(x0, x1, x2)))
        top = max(0, math.ceil(min(y0, y1, y2)))
        bottom = min(height - 1, math.floor(max(y0, y1, y2)))
        if left > right or top > bottom:
            continue
        dx1, dy1 = x1 - x0, y1 - y0
        dx2, dy2 = x2 - x0, y2 - y0
        determinant = dx1 * dy2 - dy1 * dx2
        if abs(determinant) < 1e-12:
            continue
        for y in range(top, bottom + 1):
            for x in range(left, right + 1):
                u = ((x - x0) * dy2 - (y - y0) * dx2) / determinant
                v = (dx1 * (y - y0) - dy1 * (x - x0)) / determinant
                w = 1 - u - v
                if min(u, v, w) < -1e-7:
                    continue
                value = w * z0 + u * z1 + v * z2
                if value <= depth[y, x]:
                    continue
                depth[y, x] = value
                if perspective:
                    w, u, v = w * z0 / value, u * z1 / value, v * z2 / value
                for column in range(attributes.shape[1]):
                    result[y, x, column] = (
                        w * attributes[a, column] + u * attributes[b, column] + v * attributes[c, column])
    return depth, result

_raster_compiled = None


def _raster(screen, faces, attributes, size, perspective):
    """Use the optional CPU compiler without importing texture-finishing backends."""
    global _raster_compiled
    if _raster_compiled is None:
        try:
            from numba import njit
        except ImportError as error:
            raise RuntimeError('Install the Studio CPU geometry dependencies for mesh previews.') from error
        _raster_compiled = njit(_raster_impl)
    return _raster_compiled(screen, faces, attributes, *size, perspective)
