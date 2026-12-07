"""Small, optional images from the real outputs of the generation stages."""

import os
from contextlib import suppress
from tempfile import NamedTemporaryFile
from pathlib import Path


GEOMETRY_FILE = 'workflow-geometry.png'
BASE_COLOR_FILE = 'workflow-base-color.png'
FIRST_REPAIR_FILE = 'workflow-repair-first.png'
REFINED_SURFACE_FILE = 'workflow-refined-surface.png'
UV_CHECKER_FILE = 'workflow-uv-checker.png'
ULTRATEX_VIEWS = {0: 'Front', 2: 'Back', 4: 'Top'}
ULTRATEX_GROUPS = {'albedo': 'Base color', 'mr': 'Metallic & roughness'}


def _view_file(task, index):
    return f'workflow-ultratex-{task}-{ULTRATEX_VIEWS[index].lower()}.png'


PREVIEWS = (
    dict(stage='reference', file='workflow-reference-cutout.png', label='Foreground cutout', group='Foreground cutout'),
    dict(stage='reference', file='workflow-reference-conditioning.png', label='Model input', group='Model input'),
    dict(stage='17', file='workflow-decoded-surface.png', label='Decoded surface before repair', group='Geometry'),
    dict(stage='ultratex', file='workflow-ultratex-reference-cutout.png', label='Reference cutout · preview', group='Reference preparation'),
    dict(stage='ultratex', file='workflow-ultratex-reference-conditioning.png', label='Aligned conditioning · actual input', group='Reference preparation'),
    dict(stage='pixal3d', file=GEOMETRY_FILE, label='Decoded surface'),
    dict(stage='texture', file=BASE_COLOR_FILE, label='Baked base color atlas'),
    dict(stage='14', file=FIRST_REPAIR_FILE, label='Repaired surface · First pass'),
    dict(stage='23', file=REFINED_SURFACE_FILE, label='Refined surface · Second repair'),
    dict(stage='25', file=UV_CHECKER_FILE, label='UV checker on surface'),
    *(dict(stage='ultratex', file=_view_file(task, index), label=label, group=group)
      for task, group in ULTRATEX_GROUPS.items() for index, label in ULTRATEX_VIEWS.items()),
)
# These images describe actual saved operators in the Hi3D graph.  They are
# separate from PREVIEWS so older workflows keep their existing stage mapping.
HI3D_PREVIEWS = (
    dict(stage='5', file='workflow-hi3d-reference-coarse.png', label='Coarse geometry input', group='Model input'),
    dict(stage='39', file='workflow-hi3d-reference-hi3d.png', label='Hi3D refinement input', group='Model input'),
    dict(stage='33', file='workflow-hi3d-coarse.png', label='Coarse geometry · clay', group='Geometry'),
    dict(stage='44', file='workflow-hi3d-512.png', label='Hi3D 512 · clay', group='Geometry'),
    dict(stage='48', file='workflow-hi3d-1024.png', label='Hi3D 1024 · clay', group='Geometry'),
    dict(stage='52', file='workflow-hi3d-1536.png', label='Hi3D 1536 · clay', group='Geometry'),
    dict(stage='335', file='workflow-hi3d-lowpoly.png', label='Reduced mesh - clay', group='Geometry'),
    dict(stage='337', file='workflow-hi3d-uv.png', label='Unwrapped surface · UV checker', group='UV checker'),
    dict(stage='374', file='workflow-hi3d-uv-prepared.png', label='Prepared texture surface · UV checker', group='UV checker'),
    dict(stage='375', file='workflow-ultratex-reference-cutout.png', label='Reference cutout · preview', group='Reference preparation'),
    dict(stage='375', file='workflow-ultratex-reference-conditioning.png', label='Aligned conditioning · actual input', group='Reference preparation'),
    *(dict(stage='358' if task == 'albedo' else '364', file=_view_file(task, index), label=label, group=group)
      for task, group in ULTRATEX_GROUPS.items() for index, label in ULTRATEX_VIEWS.items()),
    dict(stage='377', file=BASE_COLOR_FILE, label='Baked base color atlas', group='Baked atlas'),
)
FILES = tuple(dict.fromkeys(preview['file'] for preview in (*PREVIEWS, *HI3D_PREVIEWS)))
SIZE = 384


def available_previews(folder):
    return [preview for preview in PREVIEWS
            if (path := folder / preview['file']).is_file() and not path.is_symlink()]


def hi3d_available_previews(folder, workflow_id):
    """List only completed images, including failed jobs; never infer readiness."""
    if workflow_id not in ('hi3d_comfy_1024', 'hi3d_comfy_1536', 'hi3d_comfy_lowpoly_1024'):
        return []
    return [preview for preview in HI3D_PREVIEWS
            if (preview['stage'] != '52' or workflow_id == 'hi3d_comfy_1536')
            and (preview['stage'] != '335' or workflow_id == 'hi3d_comfy_lowpoly_1024')
            and (path := folder / preview['file']).is_file() and not path.is_symlink()]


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


def decoded_surface(vertices, triangles, *, uvs=None):
    import numpy as np
    from PIL import Image
    from cpu_raster import _raster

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
    attributes = np.empty((len(vertices), 0), dtype=np.float32) if uvs is None else uvs
    depth, mapped = _raster(screen, triangles, attributes, (SIZE, SIZE), False)
    covered = np.isfinite(depth)
    depth[~covered] = 0

    gradients = []
    for axis in (1, 0):
        previous = np.where(np.roll(covered, 1, axis), np.roll(depth, 1, axis), depth)
        following = np.where(np.roll(covered, -1, axis), np.roll(depth, -1, axis), depth)
        gradients.append((following - previous) / 2)
    dx, dy = gradients
    light = ((.78 + .35 * dx + .52 * dy) / np.sqrt(1 + dx * dx + dy * dy)).clip(0, 1)
    if uvs is None:
        colors = (70 + 155 * light)[..., None] * np.array([.88, .95, 1.0])
    else:
        checker = np.floor(mapped * 16).sum(axis=-1).astype(np.int32) % 2
        palette = np.array([[77, 119, 158], [218, 231, 238]], dtype=np.uint8)
        colors = palette[checker] * (.45 + .55 * light[..., None])
    pixels = np.dstack((colors, covered * 255)).astype(np.uint8)
    return Image.fromarray(pixels)


def uv_checker(vertices, triangles, uvs):
    """Project a checker onto the real surface using the generated UVs."""
    import numpy as np

    uvs = np.asarray(uvs, dtype=np.float32)
    if uvs.shape != (len(vertices), 2) or not np.isfinite(uvs).all():
        raise ValueError('UVs do not match the preview surface.')
    return decoded_surface(vertices, triangles, uvs=uvs)


def _view_thumbnail(view_image):
    from PIL import Image

    thumbnail = Image.fromarray(view_image.read())
    thumbnail.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
    return thumbnail


def save_ultratex_view_previews(job, view_set):
    """Read and publish up to three real UltraTex views, one at a time."""
    if view_set.task in ULTRATEX_GROUPS:
        for index in ULTRATEX_VIEWS:
            if index in view_set.plan.active_indices:
                save_preview(job, _view_file(view_set.task, index), _view_thumbnail, view_set.images[index])


def baked_color_atlas(glb):
    from PIL import Image
    from glb_data import image, read

    document, binary = read(glb)
    for primitive in (primitive for mesh in document.get('meshes', ()) for primitive in mesh['primitives']):
        material = primitive.get('material')
        if material is None:
            continue
        pbr = document['materials'][material].get('pbrMetallicRoughness', {})
        if base_color := pbr.get('baseColorTexture'):
            source = document['textures'][base_color['index']]['source']
            atlas = image(document, binary, source).convert('RGBA')
            atlas.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
            return atlas
    raise ValueError('No mesh primitive uses a base color atlas.')
