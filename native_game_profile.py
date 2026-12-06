"""Compose the native Character 05 generation stages for Studio."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import hashlib
import math
import os
import re
import subprocess

from native_game_geometry import finish_geometry, runtime_status as finishing_status
from native_pixal3d import generate_pixal3d_geometry, runtime_status as geometry_status
from studio_model_assets import model_asset_path


ROOT = Path(__file__).resolve().parent
TEXTURE = ROOT / 'runtime/native-game-texture'
TEXTURE_MODELS = ROOT / 'models/native-game-texture'
VERIFIED = ROOT / 'config/native-game-asset-verified.json'
TEXTURE_RUNNER = ROOT / 'native_ultratex/run_character05_texture.py'
TEXTURE_PYTHON = ROOT / '.tools/wtivo/runtime/Scripts/python.exe'


def texture_runtime_status():
    if not all(path.is_file() for path in (TEXTURE_RUNNER, TEXTURE_PYTHON, TEXTURE / 'source-manifest.json')):
        return {'available': False, 'reason': 'The standalone UltraTex runtime is still being prepared.'}
    try:
        models = json.loads((TEXTURE / 'model-manifest.json').read_text(encoding='utf-8'))
        if len(models) != 6 or not all(
            model_asset_path(ROOT, 'native-ultratex', entry['path']).stat().st_size == entry['bytes'] for entry in models
        ):
            raise ValueError
    except (OSError, KeyError, ValueError, TypeError):
        return {'available': False, 'reason': 'Install the verified local UltraTex model files.'}
    return {'available': True, 'reason': ''}


def multiview_recipe_sha256(options=None):
    from native_workflow_options import settings
    recipe = settings('game_asset_native', options, view_mode='multi')
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def valid_multiview_qualification(record):
    """Accept only the complete technical receipt written by the qualifier."""
    def sha256(value):
        return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None

    def positive_integer(value):
        return type(value) is int and value > 0

    if (not isinstance(record, dict) or type(record.get('schema')) is not int or record['schema'] != 1
            or record.get('recipe_sha256') != multiview_recipe_sha256()
            or record.get('visual_acceptance') is not False or record.get('experimental') is not True):
        return False
    elapsed = record.get('elapsed_seconds')
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        return False
    output = record.get('output')
    if (not isinstance(output, dict) or not sha256(output.get('sha256'))
            or not positive_integer(output.get('bytes')) or not positive_integer(output.get('triangles'))):
        return False
    references = record.get('references')
    if (not isinstance(references, list) or len(references) != 2
            or any(not isinstance(item, dict) or item.get('role') != role
                   or not sha256(item.get('sha256')) or not sha256(item.get('prepared_sha256'))
                   for item, role in zip(references, ('front', 'left')))):
        return False
    result = record.get('result')
    if (not isinstance(result, dict) or result.get('geometry_backend') != 'pixal3d'
            or result.get('texture_method') != 'ultratex' or result.get('geometry_resolution') != 1024
            or result.get('materials_reference') != 'front' or result.get('experimental') is not True
            or not positive_integer(result.get('decoded_triangles'))):
        return False
    finishing, texture, geometry = (result.get(key) for key in ('finishing', 'texture', 'pixal3d_multiview'))
    if (not isinstance(finishing, dict) or finishing.get('triangles') != output['triangles']
            or not isinstance(texture, dict) or texture.get('output_sha256') != output['sha256']
            or texture.get('atlas_size') != 2048 or not isinstance(geometry, dict)
            or geometry.get('raw_triangles') != result['decoded_triangles']):
        return False
    views = geometry.get('views')
    return (isinstance(views, list) and len(views) == 2
            and all(isinstance(view, dict) and view.get('role') == role
                    for view, role in zip(views, ('front', 'left'))))


def multiview_components_status():
    """Installed prerequisites only; this does not qualify the complete workflow."""
    from pixal3d_runtime import runtime_status as multiview_status
    from native_pixal3d import texture_mask_status
    texture = texture_runtime_status()
    if not texture['available']:
        return texture
    multiview = multiview_status(ROOT)
    if not multiview['ready']:
        return {'available': False, 'reason': multiview['message']}
    for check in (texture_mask_status(), finishing_status()):
        if not check['available']:
            return check
    return {'available': True, 'reason': ''}


def runtime_status(backend='pixal3d', *, view_mode='single'):
    texture = texture_runtime_status()
    if not texture['available']:
        return texture
    if view_mode == 'multi':
        if backend != 'pixal3d':
            return {'available': False, 'reason': 'Game Asset multi-view requires Pixal3D geometry.'}
        geometry = multiview_components_status()
    else:
        geometry = geometry_status(backend)
    for check in (geometry, finishing_status()):
        if not check['available']:
            return check
    try:
        results = json.loads(VERIFIED.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        results = {}
    verification_key = 'pixal3d_multiview' if view_mode == 'multi' else backend
    qualification = results.get('pixal3d_multiview_qualification', {}) if isinstance(results, dict) else {}
    qualified_multi = valid_multiview_qualification(qualification)
    qualified = (isinstance(results, dict) and results.get(verification_key) is True
                 and (view_mode != 'multi' or qualified_multi))
    from native_experimental import opt_in_status
    choice = opt_in_status(ROOT, backend=backend, view_mode=view_mode)
    enabled = choice['experimental_enabled']
    return {'available': qualified or enabled, 'prerequisites_ready': True, 'qualified': qualified,
            'experimental': not qualified or view_mode == 'multi', 'opt_in_required': not qualified and not enabled,
            'reason': ('' if qualified and view_mode != 'multi' else
                       'Experimental workflow. Review geometry, normals and materials before keeping the result.'
                       if qualified or enabled else
                       'Components are ready. Run a local GPU qualification or explicitly enable this experimental workflow in Components.'),
            **choice}


def texture_mesh(source, image, mask, output, work, progress=None, *, options=None, preview_job=None):
    """Generate the configured UltraTex albedo and metal/roughness views and bake them."""
    work = Path(work).resolve()
    # UltraTex's atomic cache writes append a hash and a UUID to nested job paths.
    # Use the same private directory with Win32 long-path semantics, including on shares.
    if os.name == 'nt' and not str(work).startswith('\\\\?\\'):
        path = str(work)
        work = Path('\\\\?\\UNC\\' + path[2:] if path.startswith('\\\\') else '\\\\?\\' + path)
    command = [str(TEXTURE_PYTHON), '-I', '-B', '-u', str(TEXTURE_RUNNER), '--source-glb', str(source),
               '--reference', str(image), '--foreground-mask', str(mask), '--output', str(output),
               '--work', str(work), '--models', str(TEXTURE_MODELS)]
    if preview_job is not None:
        command.extend(('--preview-job', str(Path(preview_job).resolve())))
    if options is not None:
        work.mkdir(parents=True, exist_ok=True)
        recipe = work / 'studio-texture-options.json'
        recipe.write_text(json.dumps(options), encoding='utf-8')
        command.extend(('--options', str(recipe)))
    # Keep Triton's hashed compilation paths out of the deeply nested Server job directory.
    env = os.environ.copy()
    env.setdefault('TRITON_CACHE_DIR', str(TEXTURE / 'triton-cache'))
    if progress is not None:
        progress('Starting the UltraTex runtime')
    with subprocess.Popen(command, cwd=TEXTURE, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding='utf-8', errors='replace',
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
        try:
            for line in process.stdout:
                if line.startswith('STAGE ') and progress is not None:
                    progress(line[6:].strip())
                else:
                    print(line, end='', flush=True)
            receipt = work / 'texture-result.json'
            if process.wait() or not output.is_file() or not receipt.is_file():
                raise RuntimeError('Standalone UltraTex failed. See the generation log.')
        finally:
            if process.poll() is None:
                process.terminate()
    return json.loads(receipt.read_text(encoding='utf-8'))


def run_profile(image_path, output_path, job_dir, options=None, progress=None, *, pixal_multiview=None):
    from generation_geometry import record as record_geometry
    from native_workflow_options import geometry_backend, settings
    import numpy as np

    reference, output, work = (Path(value).resolve() for value in (image_path, output_path, job_dir))
    if not output.is_relative_to(work) or output.suffix.lower() != '.glb' or reference == output:
        raise ValueError('Write the Game Asset GLB inside the job directory.')
    options = settings('game_asset_native', options, view_mode='multi' if pixal_multiview is not None else 'single')
    backend = geometry_backend('game_asset_native', options)
    started = perf_counter()
    progress = progress or (lambda _label, _percent: None)
    with TemporaryDirectory(prefix='.native-game-', dir=work) as directory:
        scratch = Path(directory)
        mask = scratch / 'foreground.npy'
        if pixal_multiview is None:
            vertices, faces = generate_pixal3d_geometry(
                reference, options, lambda label, percent: progress(label, int(percent * 0.68)),
                backend=backend, job_dir=scratch, texture_mask=mask,
            )
        else:
            from native_workflow_options import validate_multiview_options
            validate_multiview_options('game_asset_native', options)
            from native_high_detail import _generate_pixal_multiview
            from native_pixal3d import prepare_texture_mask
            (vertices, faces), multiview_receipt = _generate_pixal_multiview(
                work, pixal_multiview, progress, start=0, span=51)
            progress('Preparing the UltraTex front reference mask', 52)
            prepare_texture_mask(reference, mask)
        geometry_triangles = len(faces)
        record_geometry(work, 'decoded', vertices, faces, frame='gltf_y_up')
        raw_mesh = scratch / 'decoded.npz'
        np.savez(raw_mesh, vertices=vertices, faces=faces)
        del vertices, faces
        quad_percent = 55
        wtivo_percent = 61
        milestones = iter((quad_percent, wtivo_percent, 67, 70, 74, 76, 78, 81))
        normal_mesh, finish = finish_geometry(raw_mesh, scratch / 'finishing',
                                              lambda label: progress(label, next(milestones, 81)), options=options,
                                              quad_progress=lambda label: progress(label, quad_percent),
                                              wtivo_progress=lambda label: progress(label, wtivo_percent))
        texture = texture_mesh(normal_mesh, reference, mask, output, scratch / 'texture',
                               lambda label: progress(label, 84), options=options)
    name = 'PiXal3D' if backend == 'pixal3d' else 'TRELLIS.2'
    result = dict(engine=name, geometry_backend=backend, texture_method='ultratex',
                decoded_triangles=geometry_triangles, finishing=finish, texture=texture,
                elapsed_seconds=round(perf_counter() - started, 2))
    if pixal_multiview is not None:
        result.update(pixal3d_multiview=multiview_receipt, geometry_resolution=1024,
                      materials_reference='front', experimental=True)
    return result
