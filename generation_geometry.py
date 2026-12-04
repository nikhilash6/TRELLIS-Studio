"""Small measurements at existing CPU mesh handoffs; no repair or acceptance gate."""

import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


FILE = 'geometry-stages.json'
STAGES = {'decoded', 'first_repair', 'refined_surface', 'textured', 'studio_output'}
FRAMES = {'stage_local', 'gltf_y_up'}


def measure(vertices, triangle_count):
    import numpy as np

    points = np.asarray(vertices)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError('Expected non-empty CPU vertex positions.')
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for start in range(0, len(points), 65536):
        chunk = points[start:start + 65536]
        if not np.isfinite(chunk).all():
            raise ValueError('Non-finite vertex positions.')
        low = np.minimum(low, chunk.min(axis=0))
        high = np.maximum(high, chunk.max(axis=0))
    dimensions = high - low
    ordered = np.sort(dimensions)
    ratio = float(ordered[0] / ordered[-1]) if ordered[-1] > 0 else 0.
    return dict(vertices=len(points), triangles=int(triangle_count), bounds_min=low.tolist(),
                bounds_max=high.tolist(), dimensions=dimensions.tolist(),
                min_to_max_extent=ratio,
                near_planar=bool(ordered[-1] > 0 and ratio < .005
                                 and ordered[1] / ordered[-1] >= .05))


def read_stages(folder):
    """Only return measured fields; never echo arbitrary strings from a job file."""
    path = Path(folder) / FILE
    try:
        if not path.is_file() or path.is_symlink() or path.stat().st_size > 32768:
            return []
        content = json.loads(path.read_text(encoding='utf-8'))
        if content.get('version') != 1:
            return []
        result = []
        for item in content.get('stages', []):
            if item.get('stage') not in STAGES or item.get('frame') not in FRAMES:
                continue
            numeric = ('vertices', 'triangles', 'min_to_max_extent')
            vectors = ('bounds_min', 'bounds_max', 'dimensions')
            if not all(type(item.get(key)) in (int, float) and math.isfinite(item[key]) for key in numeric):
                continue
            if not all(isinstance(item.get(key), list) and len(item[key]) == 3
                       and all(type(value) in (int, float) and math.isfinite(value) for value in item[key])
                       for key in vectors):
                continue
            result.append({key: item[key] for key in ('stage', 'frame', *numeric, *vectors)}
                          | {'near_planar': item.get('near_planar') is True})
        return result
    except (OSError, ValueError, TypeError, AttributeError):
        return []


def record(folder, stage, vertices, faces, *, frame):
    """A measurement failure must not discard a model or change its recipe."""
    temporary = None
    try:
        if stage not in STAGES or frame not in FRAMES:
            raise ValueError('Unknown geometry handoff.')
        folder = Path(folder)
        target = folder / FILE
        if target.is_symlink():
            raise ValueError('Geometry measurement must be a regular file.')
        item = dict(stage=stage, frame=frame, **measure(vertices, len(faces)))
        stages = [old for old in read_stages(folder) if old['stage'] != stage] + [item]
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=folder, suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(dict(version=1, stages=stages), stream, allow_nan=False, indent=2)
        os.replace(temporary, target)
    except Exception as error:
        print(f'Geometry measurement unavailable at {stage} ({type(error).__name__}).', flush=True)
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def generation_context(settings):
    """Compact support context without names, paths, prompts, accounts or logs."""
    fields = {
        'workflow_id': {'high_detail_native', 'game_asset_native'},
        'engine': {'trellis2', 'pixal3d', 'comfyui'},
        'view_mode': {'single', 'multi'},
        'texture_method': {'native', 'trellis', 'multiview', 'ultratex'},
    }
    context = {key: value for key, choices in fields.items()
               if isinstance(value := settings.get(key), str) and value in choices}
    for key in ('seed', 'resolution', 'triangles', 'texture_size'):
        if type(value := settings.get(key)) is int and 0 <= value <= 2**64 - 1:
            context[key] = value
    if type(settings.get('remove_bg')) is bool:
        context['remove_bg'] = settings['remove_bg']
    return context
