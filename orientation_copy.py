"""Reorient a static GLB while preserving its topology and embedded materials."""

from dataclasses import dataclass
import json
import mmap
import os
from pathlib import Path
import shutil
import struct
from tempfile import NamedTemporaryFile

import numpy as np

from glb_data import static_placement
from studio_import import validate_glb


CHUNK_VERTICES = 65_536
JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942
COMPONENT_BYTES = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}
COMPONENTS = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
SPATIAL = {'POSITION': 'VEC3', 'NORMAL': 'VEC3', 'TANGENT': 'VEC4'}


class OrientationUnavailable(ValueError):
    """A model requires the general-purpose GLB preparation path."""


@dataclass(frozen=True)
class Attribute:
    start: int
    count: int
    stride: int
    width: int


def _check(condition, reason):
    if not condition:
        raise OrientationUnavailable(reason)


def _index(items, index):
    _check(type(index) is int and 0 <= index < len(items), 'The GLB contains an invalid reference.')
    return items[index]


def _scalar(value, lo, hi):
    return type(value) is int and lo <= value <= hi


def _layout(accessor, view, view_start, view_end):
    width = COMPONENTS[accessor['type']]
    component_bytes = COMPONENT_BYTES[accessor['componentType']]
    size = width * component_bytes
    offset = accessor.get('byteOffset', 0)
    count = accessor['count']
    stride = view.get('byteStride', size)
    _check(_scalar(offset, 0, view_end - view_start) and _scalar(count, 1, view_end - view_start)
           and _scalar(stride, size, 252) and stride % component_bytes == 0,
           'The GLB contains an unsupported accessor layout.')
    start = view_start + offset
    end = start + (count - 1) * stride + size
    _check(end <= view_end and start % component_bytes == 0, 'An accessor exceeds its embedded buffer view.')
    if 'byteStride' in view:
        _check(offset + size <= stride, 'Interleaved attributes need separate lanes in each vertex.')
        return Attribute(start, count, stride, width), (offset, offset + size)
    return Attribute(start, count, stride, width), (start, end)


def _mesh_instances(document, scene):
    nodes, meshes = document['nodes'], document['meshes']
    pending = list(scene['nodes'])
    seen = set()
    instances = []
    while pending:
        index = pending.pop()
        node = _index(nodes, index)
        _check(index not in seen and not ({'skin', 'camera', 'weights', 'extensions'} & node.keys()),
               'The scene contains a shared node or non-static placement.')
        seen.add(index)
        pending.extend(node.get('children', []))
        if 'mesh' in node:
            mesh = _index(meshes, node['mesh'])
            _check('weights' not in mesh and not mesh.get('extensions'), 'The mesh has unsupported weights or extensions.')
            instances.append(mesh)
    _check(len(seen) == len(nodes) and instances, 'Use a single scene containing all the GLB meshes.')
    return instances


def _geometry_layout(document, instances, declared):
    accessors = document['accessors']
    views = document['bufferViews']
    spatial = {}
    other_accessors = set()
    triangles = 0
    for mesh in instances:
        for primitive in mesh['primitives']:
            _check(primitive.get('mode', 4) == 4 and not ({'targets', 'extensions'} & primitive.keys()),
                   'Use ordinary triangles without morph targets or compressed geometry.')
            attrs = primitive['attributes']
            positions = _index(accessors, attrs['POSITION'])['count']
            for name, index in attrs.items():
                accessor = _index(accessors, index)
                if name in SPATIAL:
                    _check(accessor['type'] == SPATIAL[name] and accessor['componentType'] == 5126
                           and accessor.get('count') == positions and not accessor.get('normalized')
                           and spatial.setdefault(index, name) == name,
                           'Use separate float32 positions, normals and tangents.')
                else:
                    other_accessors.add(index)
            count = positions
            if 'indices' in primitive:
                index = primitive['indices']
                indices = _index(accessors, index)
                _check(indices['type'] == 'SCALAR' and indices['componentType'] in (5121, 5123, 5125),
                       'Expected an ordinary triangle index accessor.')
                other_accessors.add(index)
                count = indices['count']
            _check(_scalar(count, 3, declared) and count % 3 == 0, 'The GLB does not contain complete triangles.')
            triangles += count // 3
    _check(spatial and not (spatial.keys() & other_accessors), 'Spatial attributes must not alias other geometry data.')

    intervals = []
    for view in views:
        start, length = view.get('byteOffset', 0), view['byteLength']
        _check(view.get('buffer', 0) == 0 and _scalar(start, 0, declared)
               and _scalar(length, 1, declared - start) and not view.get('extensions'),
               'Use uncompressed buffer views in the embedded buffer.')
        intervals.append((start, start + length))
    ordered = sorted(intervals)
    _check(all(end <= start for (_, end), (start, _) in zip(ordered, ordered[1:])),
           'Overlapping GLB buffer views cannot be reoriented safely.')

    modified_views = {accessors[index]['bufferView'] for index in spatial}
    _check(not any(image.get('bufferView') in modified_views for image in document.get('images', [])),
           'Mesh data must not share a buffer view with images.')
    lanes = {view: [] for view in modified_views}
    result = {}
    for index, accessor in enumerate(accessors):
        _check('sparse' not in accessor and not accessor.get('extensions'), 'Sparse or extended accessors need the general GLB path.')
        view_id = accessor.get('bufferView')
        if view_id not in modified_views:
            continue
        view = _index(views, view_id)
        layout, lane = _layout(accessor, view, *intervals[view_id])
        lanes[view_id].append(lane)
        if index in spatial:
            result[index] = (spatial[index], layout)
    for slots in lanes.values():
        slots.sort()
        _check(all(end <= start for (_, end), (start, _) in zip(slots, slots[1:])),
               'Spatial attributes must not overlap any other accessor.')
    return result, triangles


def _inspect(source, stream):
    try:
        document = validate_glb(source)
        _, _, file_size, json_size, _ = struct.unpack('<4sIIII', stream.read(20))
        stream.seek(20 + json_size)
        bin_length, kind = struct.unpack('<II', stream.read(8))
        bin_start = stream.tell()
        _check(kind == BIN_CHUNK and bin_length % 4 == 0 and bin_start + bin_length == file_size,
               'Use a GLB with one embedded binary chunk.')
        buffers = document['buffers']
        _check(len(buffers) == 1 and not buffers[0].get('uri'), 'Use one embedded GLB buffer.')
        declared = buffers[0]['byteLength']
        _check(_scalar(declared, max(1, bin_length - 3), bin_length), 'The embedded buffer size is invalid.')
        _check(not any(document.get(key) for key in ('animations', 'skins', 'cameras', 'extensions')),
               'The lightweight orientation path requires a static mesh without scene extensions.')
        scenes = document['scenes']
        _check(len(scenes) == 1 and document.get('scene', 0) == 0, 'Use one GLB scene to reorient the model.')
        instances = _mesh_instances(document, scenes[0])
        placement = static_placement(document, allow_identity=True)
        attributes, triangles = _geometry_layout(document, instances, declared)
        return document, bin_start, bin_length, placement, attributes, triangles
    except OrientationUnavailable:
        raise
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, struct.error) as error:
        raise OrientationUnavailable(f'The GLB layout is not supported for static orientation: {error}') from error


def supports_orientation_copy(source):
    """Preflight the scene and buffer layout without reading the full mesh."""
    source = Path(source)
    try:
        with source.open('rb') as stream:
            _inspect(source, stream)
    except (OSError, OrientationUnavailable):
        return False
    return True


def _rotation(angles):
    x, y, z = np.deg2rad(angles)
    cx, cy, cz = np.cos((x, y, z))
    sx, sy, sz = np.sin((x, y, z))
    rx = np.array(((1, 0, 0), (0, cx, -sx), (0, sx, cx)))
    ry = np.array(((cy, 0, sy), (0, 1, 0), (-sy, 0, cy)))
    rz = np.array(((cz, -sz, 0), (sz, cz, 0), (0, 0, 1)))
    return rz @ ry @ rx


def _transform(stream, bin_start, layout, rotation, *, write=False):
    lo = np.full(layout.width, np.inf)
    hi = np.full(layout.width, -np.inf)
    access = mmap.ACCESS_WRITE if write else mmap.ACCESS_READ
    for vertex in range(0, layout.count, CHUNK_VERTICES):
        count = min(CHUNK_VERTICES, layout.count - vertex)
        start = bin_start + layout.start + vertex * layout.stride
        aligned = start - start % mmap.ALLOCATIONGRANULARITY
        length = start - aligned + (count - 1) * layout.stride + layout.width * 4
        with mmap.mmap(stream.fileno(), length, access=access, offset=aligned) as mapped:
            values = np.ndarray((count, layout.width), dtype='<f4', buffer=mapped,
                                offset=start - aligned, strides=(layout.stride, 4))
            with np.errstate(over='ignore', invalid='ignore'):
                rotated = np.einsum('ij,kj->ik', values[:, :3], rotation, optimize=False).astype('<f4')
            _check(np.isfinite(rotated).all() and (layout.width == 3 or np.isfinite(values[:, 3]).all()),
                   'The model has invalid or unrepresentable spatial coordinates.')
            if write:
                values[:, :3] = rotated
            else:
                lo[:3] = np.minimum(lo[:3], rotated.min(axis=0))
                hi[:3] = np.maximum(hi[:3], rotated.max(axis=0))
                if layout.width == 4:
                    lo[3] = min(lo[3], values[:, 3].min())
                    hi[3] = max(hi[3], values[:, 3].max())
            del values
    return lo, hi


def _place(document, placement, low, high, rotation, options):
    source_scale, source_offset = placement or (1., (0., 0., 0.))
    scale = source_scale * options['scale']
    if options['pivot'] == 'source':
        translation = (rotation @ source_offset) * options['scale'] + options['offset']
    else:
        anchor = (low + high) / 2
        if options['pivot'] == 'ground':
            anchor[1] = low[1]
        translation = np.asarray(options['offset']) - scale * anchor
    dimensions = (high - low) * scale
    _check(np.isfinite(translation).all() and np.isfinite(dimensions).all() and 0 < scale <= 1e12
           and np.max(np.abs(translation)) <= 1e12 and np.max(dimensions) <= 1e12,
           'The requested placement exceeds the supported coordinate range.')
    scene = document['scenes'][0]
    if placement is not None:
        root = document['nodes'][scene['nodes'][0]]
    elif scale != 1 or np.any(translation):
        root = {'name': 'StudioAsset', 'children': scene['nodes']}
        scene['nodes'] = [len(document['nodes'])]
        document['nodes'].append(root)
    else:
        return dimensions
    root.update(scale=[scale] * 3, translation=translation.tolist())
    return dimensions


def orient_static_glb(source, destination, options):
    """Write an independent CPU-oriented copy and return the preparation receipt."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or (destination.exists() and source.samefile(destination)):
        raise ValueError('Write the oriented GLB to a new file.')
    if options['collider'] != 'none':
        raise OrientationUnavailable('Use general preparation to create a collision mesh.')
    rotation = _rotation(options['rotation'])
    rotate = bool(any(options['rotation']))
    temporary = None
    try:
        # Windows mmap can move the native file pointer. An unbuffered
        # handle makes the subsequent seek to the BIN chunk explicit.
        with source.open('rb', buffering=0) as incoming:
            document, bin_start, bin_length, placement, attributes, triangles = _inspect(source, incoming)
            lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
            for index, (name, layout) in attributes.items():
                accessor = document['accessors'][index]
                if name != 'POSITION' and not (rotate and ('min' in accessor or 'max' in accessor)):
                    continue
                low, high = _transform(incoming, bin_start, layout, rotation)
                accessor.update(min=low.tolist(), max=high.tolist())
                if name == 'POSITION':
                    lower, upper = np.minimum(lower, low), np.maximum(upper, high)
            dimensions = _place(document, placement, lower, upper, rotation, options)
            descriptor = json.dumps(document, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')
            descriptor += b' ' * (-len(descriptor) % 4)
            with NamedTemporaryFile(dir=destination.parent, prefix='.orientation-', suffix='.glb', delete=False) as output:
                temporary = Path(output.name)
                output.write(struct.pack('<4sIIII', b'glTF', 2, 28 + len(descriptor) + bin_length,
                                         len(descriptor), JSON_CHUNK))
                output.write(descriptor)
                output.write(struct.pack('<II', bin_length, BIN_CHUNK))
                incoming.seek(bin_start)
                shutil.copyfileobj(incoming, output, length=4 * 1024 * 1024)
                output.flush()
                if rotate:
                    for _, layout in attributes.values():
                        _transform(output, 28 + len(descriptor), layout, rotation, write=True)
        validate_glb(temporary)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    physics = dict(version=1, kind='none', pivot=options['pivot'], rotation_degrees=options['rotation'],
                   scale=options['scale'], offset_m=options['offset'], units='metres', up='Y')
    return dict(height_m=float(dimensions[1]), dimensions_m=dimensions.tolist(), triangles=triangles, bones=0,
                physics=physics, orientation_backend='cpu')
