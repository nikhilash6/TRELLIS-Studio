"""Save embedded skeletal clips and reuse their exact tracks on the same rest rig."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import uuid

import numpy as np

from generated_animations import MAX_ENTRIES, digest, list_records, record
from generated_bound_preview import MAX_PREVIEW_BYTES, append_accessor, build_geometry, read_accessor
from generated_creature_motion import _rig, validate_creature_target
from generated_motion import _write_atomic, resolve_target_mapping, verify_preservation, write_glb
from glb_data import read as read_glb
from studio_workspace import read, write


def tracks(document, binary, clip):
    """Validate supported joint TRS tracks without resampling or changing interpolation."""
    _, names, _, _ = _rig(document)
    channels = clip.get('channels', [])
    samplers = clip.get('samplers', [])
    if clip.get('extensions'):
        raise ValueError('Animation extensions are unsupported for reusable clips.')
    if not 0 < len(channels) <= 1536:
        raise ValueError('Choose a clip with skeletal joint tracks.')
    result, occupied = [], set()
    for channel in channels:
        target = channel.get('target', {})
        node, path = target.get('node'), target.get('path')
        if type(node) is not int or node not in names or path not in ('rotation', 'translation', 'scale'):
            raise ValueError('Save joint rotation, translation or scale tracks only. Morph and object tracks are unsupported.')
        if 'matrix' in document['nodes'][node] or (node, path) in occupied:
            raise ValueError('Use unique TRS tracks on joints without matrix transforms.')
        occupied.add((node, path))
        index = channel.get('sampler')
        if type(index) is not int or not 0 <= index < len(samplers):
            raise ValueError('The clip references an invalid sampler.')
        sampler = samplers[index]
        if channel.get('extensions') or target.get('extensions') or sampler.get('extensions'):
            raise ValueError('Animation extensions are unsupported for reusable clips.')
        interpolation = sampler.get('interpolation', 'LINEAR')
        if interpolation not in ('LINEAR', 'STEP', 'CUBICSPLINE'):
            raise ValueError('Unsupported animation interpolation.')
        times = read_accessor(document, binary, sampler['input'], 'SCALAR', (5126,), 100000).ravel()
        if not len(times) or times[0] < 0 or times[-1] > 3600 or np.any(np.diff(times) <= 0):
            raise ValueError('Use increasing non-negative clip times within one hour.')
        shape = 'VEC4' if path == 'rotation' else 'VEC3'
        values = read_accessor(document, binary, sampler['output'], shape, (5126,), 300000)
        factor = 3 if interpolation == 'CUBICSPLINE' else 1
        if len(values) != len(times) * factor:
            raise ValueError('Animation samples do not match their timeline.')
        if path == 'rotation':
            rotations = values[1::3] if factor == 3 else values
            if np.max(abs(np.linalg.norm(rotations, axis=1) - 1)) > 1e-3:
                raise ValueError('Joint rotations must be unit quaternions.')
        if np.max(abs(values)) > 1e6:
            raise ValueError('Animation values exceed the supported range.')
        result.append(dict(joint=names[node], path=path, interpolation=interpolation, times=times, values=values))
    return result


def append_tracks(document, binary, samples, name, extras=None):
    _, names, _, _ = _rig(document)
    joints = {name: index for index, name in names.items()}
    clip = dict(name=name, channels=[], samplers=[])
    if extras is not None:clip['extras']=copy.deepcopy(extras)
    for item in samples:
        timeline = append_accessor(document, binary, item['times'], 'SCALAR', 5126, bounds=True)
        shape = 'VEC4' if item['path'] == 'rotation' else 'VEC3'
        output = append_accessor(document, binary, item['values'], shape, 5126)
        index = len(clip['samplers'])
        clip['samplers'].append(dict(input=timeline, output=output, interpolation=item['interpolation']))
        clip['channels'].append(dict(sampler=index, target=dict(node=joints[item['joint']], path=item['path'])))
    document.setdefault('animations', []).append(clip)


def save_clip(root, source, *, index, expected_name, name, source_model_id):
    root, source = Path(root).resolve(), Path(source)
    if source.resolve() != source or not source.is_file() or source.stat().st_size > 512 * 1024**2:
        raise ValueError('The selected model is unavailable or exceeds the size limit.')
    original_hash = digest(source)
    document, binary = read_glb(source)
    clips = document.get('animations', [])
    if type(index) is not int or not 0 <= index < len(clips) or clips[index].get('name', '') != expected_name:
        raise ValueError('The selected clip changed. Reload the model and choose it again.')
    samples = tracks(document, binary, clips[index])
    signature, names, rig_root, _ = _rig(document)
    preview, payload, geometry = build_geometry(document, binary)
    identifier = uuid.uuid4().hex
    label = 'Imported_' + identifier[:8] + '_' + name[:60]
    append_tracks(preview, payload, samples, label, clips[index].get('extras'))
    family = 'creature'
    try:
        resolve_target_mapping(document, binary)
        family = 'humanoid'
    except ValueError:
        pass
    root.mkdir(parents=True, exist_ok=True)
    if len(list_records(root)) >= MAX_ENTRIES:
        raise ValueError('The personal animation library has reached its limit.')
    end = max(float(item['times'][-1]) for item in samples)
    deltas = np.concatenate([np.diff(item['times']) for item in samples])
    fps = int(round(1 / np.median(deltas))) if len(deltas) and np.allclose(deltas, np.median(deltas), rtol=1e-4) else 0
    with TemporaryDirectory(prefix='.imported-motion-', dir=root) as temporary:
        stage = Path(temporary)
        write_glb(stage/'preview.glb', preview, payload)
        if (stage/'preview.glb').stat().st_size > MAX_PREVIEW_BYTES:
            raise ValueError('The saved animation preview exceeds its size limit.')
        # Validate the completed compact asset before publishing it atomically.
        saved, body = read_glb(stage/'preview.glb')
        validate_creature_target(saved, {'rig_signature': signature})
        saved_samples = tracks(saved, body, saved['animations'][0])
        if any(not np.array_equal(a[key], b[key]) for a, b in zip(samples, saved_samples)
               for key in ('times', 'values')):
            raise ValueError('Saving changed the original animation samples.')
        if digest(source) != original_hash:
            raise ValueError('The model changed while saving. Reload it and try again.')
        manifest = dict(id=identifier, name=name, prompt='', seed=0, duration=end, fps=fps,
                        frames=max(len(item['times']) for item in samples), created=time.time(),
                        clip_name=label, engine='imported', origin='imported', family=family,
                        rig_signature=signature, preview_root=names[rig_root], source_model_id=source_model_id,
                        provenance={'origin': 'imported', 'source_clip_name': expected_name,
                                    'source_model_sha256': original_hash}, preview_geometry=geometry,
                        files={'preview.glb': {'sha256': digest(stage/'preview.glb'),
                                              'bytes': (stage/'preview.glb').stat().st_size}})
        write(stage/'manifest.json', manifest)
        write(stage/'status.json', dict(state='done', stage='Imported clip saved to My animations', progress=100))
        stage.rename(root/identifier)
    return record(root/identifier)


def append_imported_clip(source, destination, *, library, manifest, in_place=False):
    if in_place:
        raise ValueError('Imported clips retain their original root motion. Use in_place=false.')
    source, destination, library = Path(source), Path(destination), Path(library)
    if source.resolve() == destination.resolve() or destination.exists():
        raise ValueError('Apply the saved clip to a separate staged GLB.')
    preview = library/'preview.glb'
    if preview.is_symlink() or digest(preview) != manifest['files']['preview.glb']['sha256']:
        raise ValueError('The saved imported clip changed. Save it again from the original model.')
    donor, payload = read_glb(preview)
    validate_creature_target(donor, manifest)
    if len(donor.get('animations', [])) != 1 or donor['animations'][0].get('name') != manifest['clip_name']:
        raise ValueError('The saved imported clip is invalid.')
    samples = tracks(donor, payload, donor['animations'][0])
    before, original = read_glb(source)
    validate_creature_target(before, manifest)
    updated, binary = copy.deepcopy(before), bytearray(original)
    append_tracks(updated, binary, samples, manifest['clip_name'], donor['animations'][0].get('extras'))
    _write_atomic(destination, updated, binary)
    applied, written = read_glb(destination)
    return dict(clip=manifest['clip_name'], origin='imported',
                preservation=verify_preservation(before, original, applied, written),
                limitations='Same rest skeleton only. Review contacts, clothing and proportions.')
