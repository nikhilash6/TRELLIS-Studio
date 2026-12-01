"""Small, optional images from the real outputs of the generation stages."""

import os
from contextlib import suppress
from tempfile import NamedTemporaryFile
from pathlib import Path


GEOMETRY_FILE = 'workflow-geometry.png'
BASE_COLOR_FILE = 'workflow-base-color.png'
PREVIEWS = (
    dict(stage='pixal3d', file=GEOMETRY_FILE, label='Decoded surface'),
    dict(stage='texture', file=BASE_COLOR_FILE, label='Baked base color atlas'),
)
FILES = tuple(preview['file'] for preview in PREVIEWS)
SIZE = 384


def available_previews(folder):
    return [preview for preview in PREVIEWS if (folder / preview['file']).is_file()]


def save_preview(job, filename, render, *args):
    """Publish the complete image atomically. A preview failure cannot fail a model."""
    temporary = None
    try:
        image = render(*args)
        with NamedTemporaryFile(dir=job, suffix='.png', delete=False) as stream:
            temporary = Path(stream.name)
            image.save(stream, format='PNG')
        os.replace(temporary, job / filename)
    except Exception as error:
        print(f'Could not create {filename} ({type(error).__name__}).', flush=True)
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def decoded_surface(vertices, triangles):
    import numpy as np
    from PIL import Image
    from multiview_texture_fusion import _raster

    yaw, pitch = np.deg2rad([28, 17])
    right = np.array([np.cos(yaw), 0, -np.sin(yaw)], dtype=np.float32)
    outward = np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)], dtype=np.float32)
    basis = np.stack((right, np.cross(outward, right), outward))
    screen = np.einsum('ij,kj->ik', vertices, basis)
    screen[:, 1] *= -1
    low, high = screen[:, :2].min(axis=0), screen[:, :2].max(axis=0)
    extent = (high - low).max()
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError('Decoded surface is empty.')
    scale = (SIZE - 38) / extent
    screen[:, :2] = (screen[:, :2] - (low + high) / 2) * scale + (SIZE - 1) / 2
    screen[:, 2] *= scale
    depth, _ = _raster(screen, triangles, np.empty((len(vertices), 0), dtype=np.float32), (SIZE, SIZE), False)
    covered = np.isfinite(depth)
    depth[~covered] = 0

    gradients = []
    for axis in (1, 0):
        previous = np.where(np.roll(covered, 1, axis), np.roll(depth, 1, axis), depth)
        following = np.where(np.roll(covered, -1, axis), np.roll(depth, -1, axis), depth)
        gradients.append((following - previous) / 2)
    dx, dy = gradients
    light = ((.78 + .35 * dx + .52 * dy) / np.sqrt(1 + dx * dx + dy * dy)).clip(0, 1)
    clay = (70 + 155 * light)[..., None] * np.array([.88, .95, 1.0])
    pixels = np.dstack((clay, covered * 255)).astype(np.uint8)
    return Image.fromarray(pixels)


def baked_color_atlas(glb):
    from PIL import Image
    from glb_data import image, read

    document, binary = read(glb)
    texture = document['materials'][0]['pbrMetallicRoughness']['baseColorTexture']['index']
    atlas = image(document, binary, document['textures'][texture]['source']).convert('RGBA')
    atlas.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
    return atlas
