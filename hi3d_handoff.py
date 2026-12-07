"""Exact, CPU-backed MESH transport between separately owned Hi3D processes.

No numerical libraries are imported until a checkpoint is saved or loaded.
Loaded tensors use private copy-on-write mappings; editing them never edits NPYs.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from uuid import uuid4

TENSOR_FIELDS = ('vertices', 'faces', 'uvs', 'vertex_colors', 'texture',
                 'metallic_roughness', 'vertex_counts', 'face_counts', 'normals',
                 'tangents', 'normal_map', 'emissive')
FLAG_FIELDS = ('unlit', 'occlusion_in_mr')
MAX_BYTES = 4 * 1024**3
MAX_MANIFEST_BYTES = 1024**2


def _ordinary(path, *, directory=False):
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise ValueError('Mesh checkpoint links are not supported.')
    if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)):
        raise ValueError('Expected an ordinary mesh checkpoint file or directory.')
    return info


def _sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _json_value(value):
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for item in value:
            _json_value(item)
        return
    if type(value) is dict and all(type(key) is str for key in value):
        for item in value.values():
            _json_value(item)
        return
    raise ValueError('Mesh material metadata must contain finite JSON values only.')


def _layout(field, shape, dtype):
    if dtype.hasobject or dtype.fields or dtype.kind not in 'biuf' or not dtype.isnative:
        raise ValueError('Unsupported mesh checkpoint tensor dtype.')
    if not shape or any(type(size) is not int or size <= 0 for size in shape):
        raise ValueError('Invalid mesh checkpoint tensor shape.')
    if field in ('vertex_counts', 'face_counts'):
        valid = len(shape) == 1 and dtype.kind in 'iu'
    elif field == 'faces':
        valid = len(shape) == 3 and shape[-1] == 3 and dtype.kind in 'iu'
    elif field in ('vertices', 'normals'):
        valid = len(shape) == 3 and shape[-1] == 3 and dtype.kind == 'f'
    elif field == 'uvs':
        valid = len(shape) == 3 and shape[-1] == 2 and dtype.kind == 'f'
    elif field == 'tangents':
        valid = len(shape) == 3 and shape[-1] == 4 and dtype.kind == 'f'
    elif field == 'vertex_colors':
        valid = len(shape) == 3 and shape[-1] in (3, 4) and dtype.kind == 'f'
    else:
        valid = len(shape) == 4 and shape[-1] in (1, 3, 4) and dtype.kind == 'f'
    if not valid:
        raise ValueError('Invalid shape or dtype for mesh field ' + field + '.')


def _compatible(rows):
    if rows['vertices'] is None or rows['faces'] is None:
        raise ValueError('Mesh positions and faces are required.')
    batch, count, _ = rows['vertices']['shape']
    if rows['faces']['shape'][0] != batch:
        raise ValueError('Mesh batch sizes differ.')
    for field in TENSOR_FIELDS:
        row = rows[field]
        if row is None:
            continue
        if row['shape'][0] != batch:
            raise ValueError('Mesh batch sizes differ.')
        if field in ('uvs', 'normals', 'tangents', 'vertex_colors') and row['shape'][1] != count:
            raise ValueError('Mesh vertex attribute lengths differ.')
    if (rows['vertex_counts'] is None) != (rows['face_counts'] is None):
        raise ValueError('Mesh counts must be supplied together.')


def save_mesh(mesh, folder):
    """Write a new checkpoint; publish manifest.json only after every array is ready."""
    import numpy as np
    import torch

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _ordinary(folder, directory=True)
    if any(folder.iterdir()):
        raise ValueError('Use a new empty mesh checkpoint directory.')
    allowed = set(TENSOR_FIELDS + FLAG_FIELDS + ('material',))
    if set(vars(mesh)) - allowed:
        raise ValueError('Unsupported MESH attributes cannot be discarded during handoff.')
    flags = {name: getattr(mesh, name, False) for name in FLAG_FIELDS}
    if any(type(value) is not bool for value in flags.values()):
        raise ValueError('Mesh flags must be booleans.')
    material = getattr(mesh, 'material', None)
    if material is not None and type(material) is not dict:
        raise ValueError('Mesh material must be a JSON object or null.')
    _json_value(material)
    rows, total, written = {}, 0, []
    try:
        for field in TENSOR_FIELDS:
            value = getattr(mesh, field, None)
            if value is None:
                rows[field] = None
                continue
            if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
                raise ValueError('Mesh fields must be ordinary dense tensors.')
            try:
                array = value.detach().cpu().contiguous().numpy()
            except (TypeError, RuntimeError) as error:
                raise ValueError('Unsupported mesh tensor representation.') from error
            shape = list(array.shape)
            _layout(field, shape, array.dtype)
            total += array.nbytes
            if total > MAX_BYTES:
                raise ValueError('Mesh checkpoint exceeds the transport byte limit.')
            target = folder / (field + '.npy')
            pending = folder / ('.' + field + '-' + uuid4().hex + '.tmp')
            written.append(pending)
            with pending.open('xb') as stream:
                np.save(stream, array, allow_pickle=False)
            os.replace(pending, target)
            written.append(target)
            rows[field] = dict(file=target.name, shape=shape, dtype=array.dtype.str,
                               bytes=target.stat().st_size, data_bytes=array.nbytes, sha256=_sha(target))
            del array
        _compatible(rows)
        manifest = dict(version=1, tensors=rows, flags=flags, material=material, data_bytes=total)
        encoded = json.dumps(manifest, allow_nan=False, separators=(',', ':')).encode('utf-8')
        if len(encoded) > MAX_MANIFEST_BYTES:
            raise ValueError('Mesh checkpoint metadata is too large.')
        pending = folder / ('.manifest-' + uuid4().hex + '.tmp')
        written.append(pending)
        pending.write_bytes(encoded)
        os.replace(pending, folder / 'manifest.json')
        return manifest
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise


def load_mesh(folder, mesh_class):
    """Verify exact arrays, then construct MESH using private writable COW mappings."""
    import numpy as np
    import torch

    folder = Path(folder)
    _ordinary(folder, directory=True)
    manifest_path = folder / 'manifest.json'
    if _ordinary(manifest_path).st_size > MAX_MANIFEST_BYTES:
        raise ValueError('Mesh checkpoint metadata is too large.')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (type(manifest) is not dict or set(manifest) != {'version', 'tensors', 'flags', 'material', 'data_bytes'}
            or type(manifest['version']) is not int or manifest['version'] != 1
            or type(manifest['tensors']) is not dict or set(manifest['tensors']) != set(TENSOR_FIELDS)
            or type(manifest['flags']) is not dict or set(manifest['flags']) != set(FLAG_FIELDS)
            or any(type(value) is not bool for value in manifest['flags'].values())
            or (manifest['material'] is not None and type(manifest['material']) is not dict)):
        raise ValueError('Invalid mesh checkpoint manifest.')
    _json_value(manifest['material'])
    expected, total = {'manifest.json'}, 0
    arrays = {}
    for field, row in manifest['tensors'].items():
        if row is None:
            arrays[field] = None
            continue
        if (type(row) is not dict or set(row) != {'file', 'shape', 'dtype', 'bytes', 'data_bytes', 'sha256'}
                or row['file'] != field + '.npy' or type(row['shape']) is not list
                or type(row['dtype']) is not str or type(row['sha256']) is not str
                or len(row['sha256']) != 64 or any(c not in '0123456789abcdef' for c in row['sha256'])
                or any(type(row[key]) is not int or row[key] <= 0 for key in ('bytes', 'data_bytes'))):
            raise ValueError('Invalid mesh checkpoint array record.')
        dtype = np.dtype(row['dtype'])
        _layout(field, row['shape'], dtype)
        size = math.prod(row['shape']) * dtype.itemsize
        total += size
        if size != row['data_bytes'] or total > MAX_BYTES or not size < row['bytes'] <= size + 65536:
            raise ValueError('Mesh checkpoint array exceeds its declared bounds.')
        path = folder / row['file']
        info = _ordinary(path)
        if info.st_size != row['bytes'] or _sha(path) != row['sha256']:
            raise ValueError('Mesh checkpoint array integrity check failed.')
        with path.open('rb') as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran, actual_dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran, actual_dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError('Unsupported mesh checkpoint NPY version.')
            if fortran or list(shape) != row['shape'] or actual_dtype.str != row['dtype'] or stream.tell() + size != info.st_size:
                raise ValueError('Mesh checkpoint NPY header differs from its manifest.')
        arrays[field] = np.load(path, mmap_mode='c', allow_pickle=False)
        expected.add(path.name)
    if type(manifest['data_bytes']) is not int or manifest['data_bytes'] != total:
        raise ValueError('Mesh checkpoint byte total differs.')
    if {path.name for path in folder.iterdir()} != expected:
        raise ValueError('Mesh checkpoint contains unexpected files.')
    _compatible(manifest['tensors'])
    tensors = {field: None if value is None else torch.from_numpy(value) for field, value in arrays.items()}
    return mesh_class(**tensors, **manifest['flags'], material=manifest['material'])
