"""Optional CPU thumbnails of actual Hi3D/UltraTex operator outputs."""
from pathlib import Path

MAX_ARRAY_BYTES = 256 * 1024 * 1024


def _array(value):
    import numpy as np
    if callable(getattr(value, 'read', None)):
        value = value.read()
    if callable(getattr(value, 'detach', None)):
        if value.numel() * value.element_size() > MAX_ARRAY_BYTES:
            raise ValueError('Preview tensor exceeds the CPU copy budget.')
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    if array.dtype.kind not in 'fiu' or array.nbytes > MAX_ARRAY_BYTES:
        raise ValueError('Unsupported preview array.')
    return array


def _publish(job, filename, render, *args):
    from workflow_previews import FILES, save_preview
    try:
        folder = Path(job)
        if filename not in FILES or not folder.is_dir() or folder.is_symlink():
            return False
        save_preview(folder, filename, render, *args)
        path = folder / filename
        return path.is_file() and not path.is_symlink()
    except Exception as error:
        print(f'Optional stage preview skipped ({type(error).__name__}).', flush=True)
        return False


def capture_mesh(job, filename, mesh, uv=False):
    """Render the complete saved mesh; no simplification or model imports."""
    try:
        import numpy as np
        from workflow_previews import decoded_surface, uv_checker
        vertices, faces = _array(mesh.vertices), _array(mesh.faces)
        if vertices.ndim == 3 and vertices.shape[0] == 1:
            vertices = vertices[0]
        if faces.ndim == 3 and faces.shape[0] == 1:
            faces = faces[0]
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
                or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
                or faces.dtype.kind not in 'iu' or not np.isfinite(vertices).all()
                or faces.min() < 0 or faces.max() >= len(vertices)):
            return False
        if not uv:
            return _publish(job, filename, decoded_surface, vertices, faces)
        uvs = _array(mesh.uvs)
        if uvs.ndim == 3 and uvs.shape[0] == 1:
            uvs = uvs[0]
        if uvs.shape != (len(vertices), 2) or not np.isfinite(uvs).all():
            return False
        return _publish(job, filename, uv_checker, vertices, faces, uvs)
    except Exception as error:
        print(f'Optional mesh preview skipped ({type(error).__name__}).', flush=True)
        return False


def _thumbnail(value):
    import numpy as np
    from PIL import Image
    from workflow_previews import SIZE
    if isinstance(value, Image.Image):
        if value.width * value.height * len(value.getbands()) > MAX_ARRAY_BYTES:
            raise ValueError('Preview image exceeds the CPU copy budget.')
        image = value.copy()
    else:
        array = _array(value)
        if array.ndim == 4 and len(array):
            array = array[0]
        if (array.ndim not in (2, 3) or min(array.shape[:2]) < 1
                or array.ndim == 3 and array.shape[2] not in (1, 3, 4)):
            raise ValueError('Unsupported preview image.')
        if array.dtype.kind == 'f':
            if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
                raise ValueError('Preview IMAGE must have finite unit-range pixels.')
            array = (array * 255).astype(np.uint8)
        elif array.dtype != np.uint8:
            raise ValueError('Preview pixels must be uint8 or unit-range floats.')
        if array.ndim == 3 and array.shape[2] == 1:
            array = array[..., 0]
        image = Image.fromarray(array)
    if image.mode not in ('L', 'RGB', 'RGBA'):
        raise ValueError('Unsupported preview image mode.')
    image.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
    return image


def capture_image(job, filename, tensor):
    """Save the first actual IMAGE batch element, PIL image or ArrayRef."""
    return _publish(job, filename, _thumbnail, tensor)


def capture_views(job, views, task):
    """Read front/back/top from the first actual six-view UltraTex set."""
    if task not in ('albedo', 'mr'):
        return False
    try:
        for view_set in views.sets:
            plan = view_set.plan
            if (view_set.task != task or len(view_set.images) != 6
                    or tuple(plan.names) != ('front', 'left', 'back', 'right', 'top', 'bottom')
                    or tuple(plan.active_indices) != (0, 1, 2, 3, 4, 5)):
                continue
            results = [capture_image(job, f'workflow-ultratex-{task}-{name}.png', view_set.images[index])
                       for index, name in ((0, 'front'), (2, 'back'), (4, 'top'))]
            return all(results)
    except Exception as error:
        print(f'Optional view previews skipped ({type(error).__name__}).', flush=True)
    return False


def capture_prepared(job, source):
    """Capture a real aligned Reference.rgba; unknown PreparedSource skips.

    UTXPrepareTextureV25's PreparedSource only retains the original inputs.
    Its aligned IMAGE is output 3, captured separately by capture_image.
    TextureSetup.reference (Generate output 3) has the actual disk-backed RGBA.
    """
    try:
        reference = getattr(source, 'reference', source)
        rgba = getattr(reference, 'rgba', None)
        if rgba is None or not callable(getattr(rgba, 'read', None)):
            return False
        pixels = _array(rgba)
        if pixels.ndim != 3 or pixels.shape[2] != 4:
            return False
        return capture_image(job, 'workflow-ultratex-reference-cutout.png', pixels)
    except Exception as error:
        print(f'Optional reference preview skipped ({type(error).__name__}).', flush=True)
        return False
