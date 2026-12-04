"""Private, verified checkpoints for interrupted opaque High Detail UltraTex jobs."""

from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import shutil
import re
from tempfile import NamedTemporaryFile
import time
from uuid import uuid4
from zipfile import ZipFile

from studio_workspace import read, write

DIRECTORY = 'native-recovery'
MAX_BYTES = 512 * 1024**2
BINDING_FIELDS = ('workflow_id', 'workflow_options', 'workflow_input', 'preset', 'view_mode', 'views',
                  'seed', 'settings_version', 'generation_options', 'reference_edits', 'height_m')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def binding(settings):
    value = {key: settings[key] for key in BINDING_FIELDS if key in settings}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def reason(settings):
    if settings.get('workflow_id') != 'high_detail_native':
        return 'Checkpoint recovery currently supports High Detail with opaque UltraTex materials.'
    from native_workflow_options import settings as workflow_settings
    material = workflow_settings('high_detail_native', settings.get('workflow_options'))['25']
    if material['texture_method'] != 'ultratex' or material['texture_alpha_mode'] != 'OPAQUE' or material['bake_on_vertices']:
        return 'Checkpoint recovery requires UltraTex, an opaque surface and a UV atlas.'
    return ''


def _directory(job, *, create=False):
    job = Path(job).resolve()
    target = job / DIRECTORY
    if target.is_symlink() or target.resolve() != target:
        raise ValueError('The recovery directory cannot be a link.')
    if create:
        target.mkdir(exist_ok=True)
    return target


def _file(directory, filename):
    if filename != 'manifest.json' and not re.fullmatch(r'(pre-uv-[a-f0-9]{32}\.npz|uv-ready-[a-f0-9]{32}\.glb)', filename):
        raise ValueError('Unknown native recovery file.')
    path = directory / filename
    if path.is_symlink() or path.resolve().parent != directory:
        raise ValueError('The recovery file cannot be a link.')
    return path


def _entry(path):
    size = path.stat().st_size
    if not 0 < size <= MAX_BYTES:
        raise ValueError('The recovery file exceeds its size budget.')
    return dict(file=path.name, bytes=size, sha256=digest(path))


def _references(job, settings):
    names = {settings.get('workflow_input', 'input.png')}
    names.update(view['file'] for view in settings.get('views', []))
    if settings.get('view_mode') != 'multi':
        names.add('input.png')
    if 'reference_edits' in settings and settings.get('views'):
        from reference_preparation import PREPARED_VIEWS
        names.update(PREPARED_VIEWS[view['role']] for view in settings['views'])
    result = []
    for name in sorted(names):
        if not isinstance(name, str) or Path(name).name != name or '/' in name or '\\' in name:
            raise ValueError('Invalid recovery reference name.')
        path = job / name
        if not path.is_file() or path.is_symlink():
            raise ValueError('A saved recovery reference is missing.')
        result.append(_entry(path))
    return result


def inspect(job, settings, *, verify=True):
    """Validate without Torch/CUDA, returning only local paths to trusted callers."""
    job = Path(job).resolve()
    if error := reason(settings):
        raise ValueError(error)
    directory = _directory(job)
    manifest_path = _file(directory, 'manifest.json')
    manifest = read(manifest_path, {})
    if (not isinstance(manifest, dict) or manifest.get('schema') != 1 or manifest.get('stage') not in {'pre_uv', 'uv_ready'}
            or manifest.get('binding') != binding(settings)):
        raise ValueError('No matching native UV checkpoint is available for this recipe.')
    if not isinstance(manifest.get('recipe'), dict) or not isinstance(manifest.get('result'), dict):
        raise ValueError('The recovery manifest has an invalid recipe or result.')
    entry = manifest.get('payload', {})
    pattern = r'pre-uv-[a-f0-9]{32}\.npz' if manifest['stage'] == 'pre_uv' else r'uv-ready-[a-f0-9]{32}\.glb'
    if not isinstance(entry, dict) or not re.fullmatch(pattern, str(entry.get('file', ''))):
        raise ValueError('The recovery manifest has an invalid payload.')
    payload = _file(directory, entry['file'])
    if not payload.is_file() or payload.stat().st_size != entry.get('bytes') or not 0 < entry['bytes'] <= MAX_BYTES:
        raise ValueError('The native recovery payload is missing or incomplete.')
    if verify and digest(payload) != entry.get('sha256'):
        raise ValueError('The native recovery payload failed its integrity check.')
    references = manifest.get('references')
    if not isinstance(references, list) or not references or references != _references(job, settings):
        raise ValueError('The saved references no longer match this native checkpoint.')
    from native_high_detail import recovery_signature
    if manifest.get('signature') != recovery_signature():
        raise ValueError('This checkpoint needs the High Detail pipeline version that created it.')
    return manifest, payload


def availability(job, settings):
    try:
        manifest, payload = inspect(job, settings)
        return dict(available=True, stage=manifest['stage'], bytes=payload.stat().st_size,
                    label='Resume materials' if manifest['stage'] == 'uv_ready' else 'Resume UV and materials')
    except (OSError, ValueError, TypeError, KeyError) as error:
        return dict(available=False, reason=str(error))


def _publish(job, stage, write_payload, recipe, result):
    job = Path(job).resolve()
    settings = read(job / 'settings.json', {})
    if reason(settings):
        return False
    from native_high_detail import recovery_signature
    directory = _directory(job, create=True)
    target = _file(directory, f'pre-uv-{uuid4().hex}.npz' if stage == 'pre_uv' else f'uv-ready-{uuid4().hex}.glb')
    pending = None
    try:
        with NamedTemporaryFile(dir=directory, suffix='.pending', delete=False) as stream:
            pending = Path(stream.name)
            write_payload(stream)
            stream.flush()
            os.fsync(stream.fileno())
        entry = _entry(pending)
        os.replace(pending, target)
        entry['file'] = target.name
        manifest = dict(schema=1, stage=stage, created=time.time(), payload=entry, recipe=recipe,
                        result=result, binding=binding(settings), references=_references(job, settings),
                        signature=recovery_signature())
        write(_file(directory, 'manifest.json'), manifest)
        compact(job)
        return True
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def save_mesh(job, vertices, faces, normals, recipe, result):
    import numpy as np
    arrays = dict(vertices=np.asarray(vertices), faces=np.asarray(faces))
    if normals is not None:
        arrays['normals'] = np.asarray(normals)
    return _publish(job, 'pre_uv', lambda stream: np.savez(stream, **arrays), recipe, result)


def save_donor(job, donor, recipe, result):
    def copy(stream):
        with Path(donor).open('rb') as source:
            shutil.copyfileobj(source, stream)
    return _publish(job, 'uv_ready', copy, recipe, result)


def load_mesh(path):
    import numpy as np
    with ZipFile(path) as archive:
        if len(archive.infolist()) > 3 or sum(entry.file_size for entry in archive.infolist()) > MAX_BYTES + 16384:
            raise ValueError('The recovery mesh arrays exceed their memory budget.')
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) not in ({'vertices', 'faces'}, {'vertices', 'faces', 'normals'}):
            raise ValueError('Unexpected recovery mesh arrays.')
        arrays = {key: data[key] for key in data.files}
    vertices, faces = arrays['vertices'], arrays['faces']
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.dtype.kind != 'f'
            or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu'
            or not len(vertices) or not len(faces) or not np.isfinite(vertices).all()
            or faces.min() < 0 or faces.max() >= len(vertices)
            or sum(array.nbytes for array in arrays.values()) > MAX_BYTES):
        raise ValueError('Invalid native recovery mesh.')
    if 'normals' in arrays and (arrays['normals'].shape != vertices.shape or not np.isfinite(arrays['normals']).all()):
        raise ValueError('Invalid native recovery normals.')
    return arrays


def clone(source, target, settings):
    manifest, payload = inspect(source, settings)
    directory = _directory(target, create=True)
    shutil.copy2(payload, directory / payload.name)
    write(directory / 'manifest.json', manifest)
    inspect(target, settings)


def compact(job):
    """Keep the committed payload, removing only this writer's interrupted intermediates."""
    directory = _directory(job)
    manifest = read(_file(directory, 'manifest.json'), {})
    keep = {'manifest.json', manifest.get('payload', {}).get('file')}
    for path in directory.iterdir():
        if path.name not in keep and path.is_file() and not path.is_symlink():
            if path.suffix == '.pending' or re.fullmatch(r'(pre-uv-[a-f0-9]{32}\.npz|uv-ready-[a-f0-9]{32}\.glb)', path.name):
                with suppress(OSError):
                    path.unlink()


def clear(job):
    """Remove only the checkpoint directory this module owns after successful publication."""
    directory = _directory(job)
    if directory.exists():
        shutil.rmtree(directory)


def clear_completed(job):
    """Best-effort cleanup cannot change a successfully published model's state."""
    try:
        clear(job)
    except (OSError, ValueError) as error:
        print(f'Could not remove the completed native recovery checkpoint: {error}', flush=True)
        return False
    return True
