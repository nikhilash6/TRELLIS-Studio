"""Lossless, non-pickle CONDITIONING transport between owned Hi3D processes."""
import json
import math
import os
from pathlib import Path
import sys
from uuid import uuid4

from hi3d_handoff import _ordinary, _sha

MAX_ARRAY_BYTES = 512 * 1024**2
MAX_TOTAL_BYTES = 1024**3
MAX_METADATA_BYTES = 1024**2
DTYPES = ('float16', 'bfloat16', 'float32', 'float64', 'int8', 'uint8', 'int16', 'int32', 'int64', 'bool')


def _literal(value):
    return value is None or type(value) in (str, bool, int) or type(value) is float and math.isfinite(value)


def save_conditioning(positive, negative, folder):
    """Publish the manifest last; preserve all tensor bits, including BF16."""
    import numpy as np
    import torch
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _ordinary(folder, directory=True)
    if any(folder.iterdir()): raise ValueError('Use a new empty conditioning checkpoint directory.')
    tensors, seen, written, total, nodes = [], {}, [], 0, 0
    def encode(value, depth=0):
        nonlocal total, nodes
        nodes += 1
        if nodes > 8192 or depth > 32: raise ValueError('Conditioning metadata is too complex.')
        if isinstance(value, torch.Tensor):
            if id(value) in seen: return dict(type='tensor', index=seen[id(value)])
            dtype = str(value.dtype).removeprefix('torch.')
            size = value.numel() * value.element_size()
            if (dtype not in DTYPES or value.layout != torch.strided or value.ndim > 8
                    or size > MAX_ARRAY_BYTES or total + size > MAX_TOTAL_BYTES):
                raise ValueError('Unsupported or oversized conditioning tensor.')
            index = len(tensors)
            filename = f'tensor-{index:04}.npy'
            raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
            pending, target = folder / ('.' + uuid4().hex + '.tmp'), folder / filename
            written.append(pending)
            with pending.open('xb') as stream: np.save(stream, raw, allow_pickle=False)
            os.replace(pending, target)
            written.append(target)
            tensors.append(dict(file=filename, dtype=dtype, shape=list(value.shape), data_bytes=size,
                                bytes=target.stat().st_size, sha256=_sha(target)))
            seen[id(value)] = index
            total += size
            return dict(type='tensor', index=index)
        if _literal(value): return dict(type='value', value=value)
        if type(value) in (list, tuple):
            return dict(type='list' if type(value) is list else 'tuple', items=[encode(v, depth+1) for v in value])
        if type(value) is dict and all(type(key) is str for key in value):
            return dict(type='dict', items=[[key, encode(item, depth+1)] for key, item in value.items()])
        raise ValueError('Conditioning contains unsupported metadata.')
    try:
        encoded_positive, encoded_negative = encode(positive), encode(negative)
        manifest = dict(version=1, byteorder=sys.byteorder, positive=encoded_positive,
                        negative=encoded_negative, tensors=tensors, data_bytes=total)
        encoded = json.dumps(manifest, allow_nan=False, separators=(',', ':')).encode('utf-8')
        if len(encoded) > MAX_METADATA_BYTES: raise ValueError('Conditioning metadata is too large.')
        pending = folder / ('.' + uuid4().hex + '.tmp')
        written.append(pending)
        pending.write_bytes(encoded)
        os.replace(pending, folder / 'manifest.json')
        return manifest
    except BaseException:
        for path in written: path.unlink(missing_ok=True)
        raise


def load_conditioning(folder):
    """Validate byte inventories before creating private COW CPU tensors."""
    import numpy as np
    import torch
    folder = Path(folder)
    _ordinary(folder, directory=True)
    path = folder / 'manifest.json'
    if _ordinary(path).st_size > MAX_METADATA_BYTES: raise ValueError('Oversized conditioning manifest.')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if (type(manifest) is not dict or set(manifest) != {'version', 'byteorder', 'positive', 'negative', 'tensors', 'data_bytes'}
            or type(manifest['version']) is not int or manifest['version'] != 1 or manifest['byteorder'] != sys.byteorder
            or type(manifest['tensors']) is not list or len(manifest['tensors']) > 8192):
        raise ValueError('Invalid conditioning manifest.')
    values, expected, total = [], {'manifest.json'}, 0
    for index, row in enumerate(manifest['tensors']):
        filename = f'tensor-{index:04}.npy'
        if (type(row) is not dict or set(row) != {'file', 'dtype', 'shape', 'data_bytes', 'bytes', 'sha256'}
                or row['file'] != filename or row['dtype'] not in DTYPES or type(row['shape']) is not list
                or len(row['shape']) > 8 or any(type(n) is not int or n < 0 for n in row['shape'])
                or type(row['data_bytes']) is not int or type(row['bytes']) is not int
                or type(row['sha256']) is not str or len(row['sha256']) != 64
                or any(c not in '0123456789abcdef' for c in row['sha256'])):
            raise ValueError('Invalid conditioning tensor record.')
        dtype = getattr(torch, row['dtype'])
        size = math.prod(row['shape']) * torch.empty((), dtype=dtype, device='cpu').element_size()
        total += size
        if (size != row['data_bytes'] or size > MAX_ARRAY_BYTES or total > MAX_TOTAL_BYTES
                or not size < row['bytes'] <= size + 65536):
            raise ValueError('Conditioning tensor exceeds its declared bounds.')
        path = folder / filename
        if _ordinary(path).st_size != row['bytes'] or _sha(path) != row['sha256']:
            raise ValueError('Conditioning tensor integrity check failed.')
        with path.open('rb') as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0): shape, fortran, actual_dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0): shape, fortran, actual_dtype = np.lib.format.read_array_header_2_0(stream)
            else: raise ValueError('Unsupported conditioning NPY version.')
            if fortran or shape != (size,) or actual_dtype != np.dtype('uint8') or stream.tell() + size != row['bytes']:
                raise ValueError('Conditioning NPY header differs from its manifest.')
        raw = np.load(path, mmap_mode='c', allow_pickle=False)
        values.append(torch.from_numpy(raw).view(dtype).reshape(row['shape']))
        expected.add(filename)
    if type(manifest['data_bytes']) is not int or manifest['data_bytes'] != total or {p.name for p in folder.iterdir()} != expected:
        raise ValueError('Conditioning checkpoint inventory differs.')
    nodes = 0
    def decode(node, depth=0):
        nonlocal nodes
        nodes += 1
        if nodes > 8192 or depth > 32 or type(node) is not dict: raise ValueError('Invalid conditioning metadata.')
        kind = node.get('type')
        if kind == 'value' and set(node) == {'type', 'value'} and _literal(node['value']): return node['value']
        if kind == 'tensor' and set(node) == {'type', 'index'} and type(node['index']) is int and 0 <= node['index'] < len(values):
            return values[node['index']]
        if set(node) != {'type', 'items'} or type(node['items']) is not list: raise ValueError('Invalid conditioning metadata node.')
        if kind in ('list', 'tuple'):
            items = [decode(value, depth+1) for value in node['items']]
            return items if kind == 'list' else tuple(items)
        if kind == 'dict':
            result = {}
            for item in node['items']:
                if type(item) is not list or len(item) != 2 or type(item[0]) is not str or item[0] in result:
                    raise ValueError('Invalid conditioning dictionary.')
                result[item[0]] = decode(item[1], depth+1)
            return result
        raise ValueError('Unsupported conditioning metadata type.')
    try:
        return decode(manifest['positive']), decode(manifest['negative'])
    finally:
        # Break the recursive closure cycle, so dropping the returned tensors
        # releases Windows mappings immediately, including on malformed trees.
        decode = None
