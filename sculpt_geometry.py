"""Bounded, topology-preserving CPU edits of one static embedded GLB surface."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
from tempfile import NamedTemporaryFile

import numpy as np

from glb_data import accessor
from orientation_copy import OrientationUnavailable, _inspect

MAX_VERTICES = 2_200_000
MAX_TRIANGLES = 2_200_000
MAX_GLB_BYTES = 256 * 1024**2
MAX_DISPLACEMENT_RATIO = .25
BLOCK_ITEMS = 65_536


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _check(condition, reason):
    if not condition:
        raise ValueError(reason)


def _array(binary, layout):
    return np.ndarray((layout.count, layout.width), dtype='<f4', buffer=binary,
                      offset=layout.start, strides=(layout.stride, 4))


def _blocks(count):
    for start in range(0, count, BLOCK_ITEMS):
        yield slice(start, min(start + BLOCK_ITEMS, count))


def _bounds(positions, placement):
    low = positions.min(axis=0).astype(np.float64)
    high = positions.max(axis=0).astype(np.float64)
    scale, translation = placement if placement is not None else (1., (0., 0., 0.))
    world_low, world_high = low * scale + translation, high * scale + translation
    _check(np.isfinite(world_low).all() and np.isfinite(world_high).all()
           and max(np.abs(world_low).max(), np.abs(world_high).max()) <= 1.e12,
           'The placement exceeds the supported coordinate range.')
    return high - low, world_high - world_low


def _load(source):
    source = Path(source)
    _check(source.is_file() and not source.is_symlink() and source.resolve() == source.absolute(),
           'Choose an ordinary static GLB file.')
    _check(0 < source.stat().st_size <= MAX_GLB_BYTES, 'Sculpt supports GLBs up to 256 MB.')
    before = digest(source)
    try:
        with source.open('rb', buffering=0) as stream:
            doc, start, length, placement, layouts, triangles = _inspect(source, stream)
            _check(len(doc['meshes']) == 1 and len(doc['meshes'][0]['primitives']) == 1
                   and sum('mesh' in node for node in doc['nodes']) == 1,
                   'Sculpt needs one static mesh with one triangle surface.')
            primitive = doc['meshes'][0]['primitives'][0]
            attrs = primitive['attributes']
            _check('indices' in primitive and 'NORMAL' in attrs,
                   'Sculpt needs indexed triangles and floating-point normals.')
            _check(not any(name.startswith(('JOINTS_', 'WEIGHTS_')) for name in attrs),
                   'Sculpt needs the static version before skinning.')
            count = doc['accessors'][attrs['POSITION']]['count']
            _check(3 <= count <= MAX_VERTICES and 0 < triangles <= MAX_TRIANGLES,
                   'Sculpt supports up to 2,200,000 vertices and 2,200,000 triangles; create a lighter copy first.')
            stream.seek(start)
            binary = stream.read(length)
        _check(digest(source) == before, 'The source model changed while it was inspected.')
        positions = _array(binary, layouts[attrs['POSITION']][1])
        normals = _array(binary, layouts[attrs['NORMAL']][1])
        faces = accessor(doc, binary, primitive['indices']).reshape(-1, 3)
        _check(faces.dtype.kind in 'ui' and faces.size and faces.min() >= 0 and faces.max() < count,
               'The source contains invalid triangle indices.')
        _check(np.isfinite(positions).all() and np.isfinite(normals).all(), 'The source has non-finite geometry.')
        local_dimensions, _ = _bounds(positions, placement)
        diagonal = float(np.linalg.norm(local_dimensions))
        _check(np.isfinite(diagonal) and diagonal > 0, 'The source has no usable spatial bounds.')
        uv = None
        if 'TEXCOORD_0' in attrs:
            uv = accessor(doc, binary, attrs['TEXCOORD_0'])
            _check(uv.shape == (count, 2) and np.isfinite(uv).all(), 'The source has invalid UV coordinates.')
        if 'TANGENT' in attrs:
            _check(uv is not None, 'Existing tangents require standard UV0 coordinates.')
        material = doc.get('materials', [])[primitive['material']] if 'material' in primitive else {}
        normal_map = material.get('normalTexture')
        _check(not normal_map or (uv is not None and normal_map.get('texCoord', 0) == 0
                                 and not normal_map.get('extensions')),
               'Sculpt normal maps require standard UV0 coordinates without texture transforms.')
        return dict(doc=doc, binary=binary, layouts=layouts, primitive=primitive, positions=positions,
                    normals=normals, faces=faces, uv=uv, diagonal=diagonal, placement=placement, source_sha256=before)
    except OrientationUnavailable as error:
        raise ValueError(str(error)) from None
    except (KeyError, IndexError, TypeError, AttributeError, struct.error) as error:
        raise ValueError('The static GLB layout is not supported for sculpting.') from error


def inspect(source):
    try:
        model = _load(source)
        return dict(supported=True, reason='', source_sha256=model['source_sha256'],
                    vertex_count=len(model['positions']), triangle_count=len(model['faces']),
                    local_diagonal=model['diagonal'], max_displacement_ratio=MAX_DISPLACEMENT_RATIO,
                    max_displacement=model['diagonal'] * MAX_DISPLACEMENT_RATIO,
                    max_vertices=MAX_VERTICES, max_triangles=MAX_TRIANGLES)
    except ValueError as error:
        return dict(supported=False, reason=str(error), source_sha256=None, vertex_count=0,
                    max_vertices=MAX_VERTICES, max_displacement_ratio=MAX_DISPLACEMENT_RATIO,
                    local_diagonal=None, max_displacement=None)
    except OSError:
        return dict(supported=False, reason='The source GLB could not be read.', source_sha256=None, vertex_count=0,
                    max_vertices=MAX_VERTICES, max_displacement_ratio=MAX_DISPLACEMENT_RATIO,
                    local_diagonal=None, max_displacement=None)


def positions_from_source(source):
    return _load(source)['positions'].reshape(-1).tolist()


def _unit(values, fallback):
    lengths = np.linalg.norm(values, axis=1)
    good = np.isfinite(lengths) & (lengths > 1.e-20)
    result = np.array(fallback, dtype=np.float64, copy=True)
    result[good] = values[good] / lengths[good, None]
    return result


def _normals(original, original_normals, positions, faces):
    # Virtual seam groups preserve original hard-normal splits, without welding UVs or indices.
    keys = np.concatenate((original, original_normals), axis=1)
    unique, groups = np.unique(keys, axis=0, return_inverse=True)
    del keys, unique
    sums = np.zeros((int(groups.max()) + 1, 3), dtype=np.float64)
    for block in _blocks(len(faces)):
        selected = faces[block]
        corners = positions[selected].astype(np.float64)
        area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        for column in range(3):
            np.add.at(sums, groups[selected[:, column]], area)
    result = np.empty_like(positions, dtype='<f4')
    for block in _blocks(len(original)):
        fallback = _unit(original_normals[block], np.tile((0., 0., 1.), (len(original[block]), 1)))
        result[block] = _unit(sums[groups[block]], fallback)
    return result


def _tangents(positions, normals, uv, faces):
    t = np.zeros_like(positions, dtype=np.float64); b = np.zeros_like(t)
    for block in _blocks(len(faces)):
        selected = faces[block]
        corners = positions[selected].astype(np.float64); coords = uv[selected].astype(np.float64)
        edges = corners[:, 1:] - corners[:, :1]; delta = coords[:, 1:] - coords[:, :1]
        determinant = delta[:, 0, 0] * delta[:, 1, 1] - delta[:, 0, 1] * delta[:, 1, 0]
        valid = np.abs(determinant) > 1.e-20
        tangent = np.zeros((len(selected), 3)); bitangent = np.zeros_like(tangent)
        tangent[valid] = (edges[valid, 0] * delta[valid, 1, 1, None]
                          - edges[valid, 1] * delta[valid, 0, 1, None]) / determinant[valid, None]
        bitangent[valid] = (edges[valid, 1] * delta[valid, 0, 0, None]
                            - edges[valid, 0] * delta[valid, 1, 0, None]) / determinant[valid, None]
        for column in range(3):
            np.add.at(t, selected[:, column], tangent); np.add.at(b, selected[:, column], bitangent)
    result = np.empty((len(positions), 4), dtype='<f4')
    for block in _blocks(len(positions)):
        n = normals[block]
        values = t[block] - n * np.einsum('ij,ij->i', n, t[block])[:, None]
        axes = np.eye(3)[np.argmin(np.abs(n), axis=1)]
        fallback = _unit(np.cross(n, axes), np.tile((1., 0., 0.), (len(n), 1)))
        values = _unit(values, fallback)
        result[block, :3] = values
        result[block, 3] = np.where(np.einsum('ij,ij->i', np.cross(n, values), b[block]) < 0, -1., 1.)
    return result


def _write(doc, binary, destination):
    descriptor = json.dumps(doc, separators=(',', ':'), allow_nan=False).encode('utf-8')
    descriptor += b' ' * (-len(descriptor) % 4)
    padding = b'\0' * (-len(binary) % 4)
    length = len(binary) + len(padding)
    with destination.open('wb') as stream:
        stream.write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(descriptor) + length, len(descriptor), 0x4e4f534a))
        stream.write(descriptor)
        stream.write(struct.pack('<II', length, 0x004e4942)); stream.write(binary); stream.write(padding)


def _check_faces(original, revised, faces, diagonal):
    for block in _blocks(len(faces)):
        selected = faces[block]
        old_tri = original[selected].astype(np.float64); new_tri = revised[selected].astype(np.float64)
        old_area = np.cross(old_tri[:, 1] - old_tri[:, 0], old_tri[:, 2] - old_tri[:, 0])
        new_area = np.cross(new_tri[:, 1] - new_tri[:, 0], new_tri[:, 2] - new_tri[:, 0])
        meaningful = np.linalg.norm(old_area, axis=1) > diagonal**2 * 1.e-12
        _check(np.all(np.einsum('ij,ij->i', old_area[meaningful], new_area[meaningful]) > 0),
               'The edit would collapse or invert a source triangle.')


def apply_positions(source, destination, positions, source_sha256):
    source, destination = Path(source), Path(destination)
    _check(isinstance(source_sha256, str) and re.fullmatch('[a-f0-9]{64}', source_sha256) is not None,
           'Provide the exact source SHA-256.')
    _check(not destination.exists() and not destination.is_symlink()
           and source.resolve() != destination.resolve(), 'Save sculpting to a new independent file.')
    model = _load(source)
    _check(model['source_sha256'] == source_sha256, 'The source model changed. Reopen Sculpt.')
    original, old_normals, faces = model['positions'], model['normals'], model['faces']
    array_input = (isinstance(positions, np.ndarray) and positions.dtype == np.dtype('<f4')
                   and positions.ndim == 1 and positions.flags.c_contiguous)
    _check((array_input or isinstance(positions, list)) and len(positions) == original.size
           and (array_input or all(type(value) in (float, int) for value in positions)),
           'Provide exactly three numbers per source vertex, or a flat little-endian Float32 buffer.')
    try:
        values = np.asarray(positions, dtype='<f4' if array_input else np.float64).reshape(-1, 3)
    except (ValueError, OverflowError):
        raise ValueError('Sculpt positions must be finite floating-point values.') from None
    _check(np.isfinite(values).all(), 'Sculpt positions must be finite.')
    limit = model['diagonal'] * MAX_DISPLACEMENT_RATIO
    for block in _blocks(len(original)):
        delta = values[block].astype(np.float64) - original[block]
        _check(np.all(np.linalg.norm(delta, axis=1) <= limit + model['diagonal'] * 1.e-7),
               'A sculpt displacement exceeds 25% of the original local diagonal.')
    revised = np.array(values, dtype='<f4', copy=True)
    del values, delta
    unique, first, groups = np.unique(original, axis=0, return_index=True, return_inverse=True)
    del unique
    representatives = revised[first]
    for block in _blocks(len(original)):
        canonical = representatives[groups[block]]
        _check(np.max(np.abs(revised[block] - canonical)) <= model['diagonal'] * 1.e-7,
               'Keep coincident seam vertices together; the edit would tear a UV seam.')
        revised[block] = canonical
    del first, groups, representatives, canonical
    _check(np.isfinite(revised).all(), 'Sculpt positions exceed floating-point limits.')
    _, dimensions = _bounds(revised, model['placement'])
    _check_faces(original, revised, faces, model['diagonal'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=destination.parent, prefix='.sculpt-', suffix='.part', delete=False) as handle:
            temporary = Path(handle.name)
        if np.array_equal(revised, original):
            shutil.copyfile(source, temporary)
        else:
            binary = bytearray(model['binary']); doc = model['doc']; attrs = model['primitive']['attributes']
            normal = _normals(original, old_normals, revised, faces)
            values = {'POSITION': revised, 'NORMAL': normal}
            if 'TANGENT' in attrs:
                values['TANGENT'] = _tangents(revised, normal, model['uv'], faces)
            for name, value in values.items():
                index = attrs[name]
                _array(binary, model['layouts'][index][1])[:] = value
                entry = doc['accessors'][index]
                if name == 'POSITION' or 'min' in entry: entry['min'] = value.min(axis=0).tolist()
                if name == 'POSITION' or 'max' in entry: entry['max'] = value.max(axis=0).tolist()
            _write(doc, binary, temporary)
        _check(digest(source) == source_sha256, 'The source model changed while the copy was prepared.')
        _check(not destination.exists(), 'The output file already exists; it was not replaced.')
        temporary.rename(destination)
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)
    return dict(vertex_count=len(original), vertices=len(original), triangles=len(faces), bones=0,
                height_m=float(dimensions[1]), dimensions_m=dimensions.tolist(), source_sha256=source_sha256,
                output_sha256=digest(destination), max_displacement=limit, topology_preserved=True)
