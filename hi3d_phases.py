"""Exact graph partitioning and internal, job-bound Hi3D checkpoint nodes."""
import copy
import json
import math
import os
from pathlib import Path
from uuid import uuid4

from hi3d_handoff import MAX_BYTES, MAX_MANIFEST_BYTES, _ordinary, _sha, load_mesh, save_mesh

IMAGE_NAMES = {'workflow-hi3d-reference-coarse.png', 'workflow-hi3d-reference-hi3d.png',
               'workflow-ultratex-reference-conditioning.png', 'workflow-base-color.png'}
MESH_NAMES = {'workflow-hi3d-coarse.png', 'workflow-hi3d-512.png', 'workflow-hi3d-1024.png',
              'workflow-hi3d-1536.png', 'workflow-hi3d-lowpoly.png', 'workflow-hi3d-uv.png', 'workflow-hi3d-uv-prepared.png'}


def _node(kind, **inputs):
    return {'class_type': kind, 'inputs': inputs}


def build_phase(full_prompt, phase, job_dir, final_resolution):
    """Copy original nodes/scalars; replace only cross-process dependencies."""
    if final_resolution not in (1024, 1536) or type(final_resolution) is not int:
        raise ValueError('Choose a supported Hi3D cascade.')
    if phase not in ('geometry', 'uv', 'prompts', 'materials') or not isinstance(full_prompt, dict):
        raise ValueError('Choose a Hi3D execution phase.')
    job = Path(job_dir).resolve()
    geometry, uv, reference, conditioning = (str(job / 'hi3d-handoff' / name)
                                            for name in ('geometry', 'uv', 'reference', 'conditioning'))
    last = 48 if final_resolution == 1024 else 52
    decoded = '47' if final_resolution == 1024 else '51'
    if phase == 'geometry':
        graph = {key: copy.deepcopy(value) for key, value in full_prompt.items() if key.isdigit() and int(key) <= last}
        if decoded not in graph or not {'1', '3', '5', '39'} <= graph.keys():
            raise ValueError('Incomplete Hi3D geometry graph.')
        graph['900'] = _node('StudioHi3DSaveMesh', mesh=[decoded, 0], folder=geometry)
        graph['901'] = _node('StudioHi3DSaveReferences', image=['1', 0], mask=['3', 0], folder=reference)
        for offset, (saved, source, name) in enumerate((('33', '32', 'coarse'), ('44', '43', '512'),
                                                       ('48', '47', '1024'), ('52', '51', '1536'))):
            if saved in graph:
                graph[str(1100 + offset)] = _node('StudioHi3DCaptureMesh', mesh=[source, 0],
                    filename='workflow-hi3d-' + name + '.png', uv=False)
        graph['1110'] = _node('StudioHi3DCaptureImage', image=['5', 0], filename='workflow-hi3d-reference-coarse.png')
        graph['1111'] = _node('StudioHi3DCaptureImage', image=['39', 0], filename='workflow-hi3d-reference-hi3d.png')
    elif phase == 'uv':
        graph = {key: copy.deepcopy(full_prompt[key]) for key in ('337', '338')}
        if graph['337']['inputs']['mesh'] != [decoded, 0] or graph['338']['inputs']['mesh'] != ['337', 0]:
            raise ValueError('The Hi3D UV dependencies differ from the supported graph.')
        graph['900'] = _node('StudioHi3DLoadMesh', folder=geometry)
        graph['337']['inputs']['mesh'] = ['900', 0]
        graph['902'] = _node('StudioHi3DSaveMesh', mesh=['338', 0], folder=uv)
        graph['1100'] = _node('StudioHi3DCaptureMesh', mesh=['337', 0], filename='workflow-hi3d-uv.png', uv=True)
    elif phase == 'prompts':
        graph = {key: copy.deepcopy(full_prompt[key]) for key in ('356', '357', '376', '383')}
        expected = {'356': 'CLIPLoaderGGUF', '357': 'UTXTextEncode', '376': 'UTXTextEncode', '383': 'MemoryCleaner'}
        if (any(graph[key]['class_type'] != kind for key, kind in expected.items())
                or graph['383']['inputs']['input_1'] != ['338', 0]
                or graph['383']['inputs']['input_2'] != ['356', 0]
                or graph['357']['inputs']['clip'] != ['383', 1]
                or graph['376']['inputs']['clip'] != ['383', 1]):
            raise ValueError('The UltraTex prompt dependencies differ from the supported graph.')
        graph['900'] = _node('StudioHi3DLoadMesh', folder=uv)
        graph['383']['inputs']['input_1'] = ['900', 0]
        graph['902'] = _node('StudioHi3DSaveConditioning', positive=['357', 0], negative=['376', 0], folder=conditioning)
    else:
        graph = {key: copy.deepcopy(value) for key, value in full_prompt.items()
                 if key.isdigit() and 354 <= int(key) <= 388 and key not in ('356', '357', '376', '383')}
        crosslinks = {('338', 0): ['900', 0], ('383', 0): ['900', 0],
                      ('1', 0): ['901', 0], ('3', 0): ['901', 1],
                      ('357', 0): ['902', 0], ('376', 0): ['902', 1]}
        def replace(value):
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and type(value[1]) is int:
                if value[0] in ('338', '383', '1', '3', '357', '376'):
                    if tuple(value) not in crosslinks:
                        raise ValueError('Unsupported cross-process Hi3D output socket.')
                    return list(crosslinks[tuple(value)])
            return value
        for node in graph.values():
            node['inputs'] = {name: replace(value) for name, value in node['inputs'].items()}
        graph['900'] = _node('StudioHi3DLoadMesh', folder=uv)
        graph['901'] = _node('StudioHi3DLoadReferences', folder=reference)
        graph['902'] = _node('StudioHi3DLoadConditioning', folder=conditioning)
        graph['1100'] = _node('StudioHi3DCaptureMesh', mesh=['374', 0], filename='workflow-hi3d-uv-prepared.png', uv=True)
        graph['1101'] = _node('StudioHi3DCaptureImage', image=['375', 3], filename='workflow-ultratex-reference-conditioning.png')
        graph['1102'] = _node('StudioHi3DCaptureViews', views=['358', 0], task='albedo')
        graph['1103'] = _node('StudioHi3DCaptureViews', views=['364', 0], task='mr')
        graph['1104'] = _node('StudioHi3DCaptureImage', image=['377', 2], filename='workflow-base-color.png')
        graph['1105'] = _node('StudioHi3DCapturePrepared', source=['358', 3])
    for node in graph.values():
        for value in node['inputs'].values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and type(value[1]) is int and value[0] not in graph:
                raise ValueError('A Hi3D phase has an unresolved graph dependency.')
    return graph


def save_references(image, mask, folder):
    """Persist the original loaded IMAGE and computed MASK without PNG quantization."""
    import numpy as np
    import torch
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _ordinary(folder, directory=True)
    if any(folder.iterdir()):
        raise ValueError('Use a new empty reference checkpoint directory.')
    rows, written, total = {}, [], 0
    try:
        for key, value in (('image', image), ('mask', mask)):
            if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
                raise ValueError('Reference checkpoints require dense tensors.')
            array = value.detach().cpu().contiguous().numpy()
            shape = list(array.shape)
            if array.dtype.kind != 'f' or not array.dtype.isnative or len(shape) != (4 if key == 'image' else 3) or min(shape) <= 0:
                raise ValueError('Invalid reference checkpoint shape or dtype.')
            if key == 'image' and shape[-1] not in (3, 4):
                raise ValueError('Reference IMAGE must contain RGB or RGBA channels.')
            total += array.nbytes
            if total > MAX_BYTES:
                raise ValueError('Reference checkpoint exceeds the byte limit.')
            pending = folder / ('.' + key + '-' + uuid4().hex + '.tmp')
            target = folder / (key + '.npy')
            written.append(pending)
            with pending.open('xb') as stream: np.save(stream, array, allow_pickle=False)
            os.replace(pending, target)
            written.append(target)
            rows[key] = dict(file=target.name, shape=shape, dtype=array.dtype.str, bytes=target.stat().st_size,
                             data_bytes=array.nbytes, sha256=_sha(target))
            del array
        if rows['image']['shape'][:3] != rows['mask']['shape']:
            raise ValueError('Reference IMAGE and MASK dimensions differ.')
        manifest = dict(version=1, tensors=rows, data_bytes=total)
        pending = folder / ('.manifest-' + uuid4().hex + '.tmp')
        written.append(pending)
        pending.write_text(json.dumps(manifest), encoding='utf-8')
        os.replace(pending, folder / 'manifest.json')
        return manifest
    except BaseException:
        for path in written: path.unlink(missing_ok=True)
        raise


def load_references(folder):
    import numpy as np
    import torch
    folder = Path(folder)
    _ordinary(folder, directory=True)
    path = folder / 'manifest.json'
    if _ordinary(path).st_size > MAX_MANIFEST_BYTES: raise ValueError('Oversized reference manifest.')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if (type(manifest) is not dict or set(manifest) != {'version', 'tensors', 'data_bytes'}
            or type(manifest['version']) is not int or manifest['version'] != 1
            or type(manifest['tensors']) is not dict or set(manifest['tensors']) != {'image', 'mask'}):
        raise ValueError('Invalid reference checkpoint manifest.')
    arrays, total = {}, 0
    for key in ('image', 'mask'):
        row = manifest['tensors'][key]
        if (type(row) is not dict or set(row) != {'file', 'shape', 'dtype', 'bytes', 'data_bytes', 'sha256'}
                or row['file'] != key + '.npy' or type(row['shape']) is not list
                or any(type(size) is not int or size <= 0 for size in row['shape'])
                or len(row['shape']) != (4 if key == 'image' else 3)
                or type(row['dtype']) is not str or type(row['sha256']) is not str
                or len(row['sha256']) != 64 or any(c not in '0123456789abcdef' for c in row['sha256'])
                or any(type(row[name]) is not int or row[name] <= 0 for name in ('bytes', 'data_bytes'))):
            raise ValueError('Invalid reference checkpoint array record.')
        dtype = np.dtype(row['dtype'])
        size = math.prod(row['shape']) * dtype.itemsize
        total += size
        if (dtype.kind != 'f' or not dtype.isnative or size != row['data_bytes'] or total > MAX_BYTES
                or not size < row['bytes'] <= size + 65536 or (key == 'image' and row['shape'][-1] not in (3, 4))):
            raise ValueError('Invalid reference checkpoint bounds or dtype.')
        path = folder / row['file']
        if _ordinary(path).st_size != row['bytes'] or _sha(path) != row['sha256']:
            raise ValueError('Reference checkpoint integrity check failed.')
        array = np.load(path, mmap_mode='c', allow_pickle=False)
        if list(array.shape) != row['shape'] or array.dtype.str != row['dtype'] or not array.flags.c_contiguous:
            raise ValueError('Reference checkpoint header differs.')
        arrays[key] = array
    if (manifest['tensors']['image']['shape'][:3] != manifest['tensors']['mask']['shape']
            or type(manifest['data_bytes']) is not int or total != manifest['data_bytes']
            or {p.name for p in folder.iterdir()} != {'manifest.json', 'image.npy', 'mask.npy'}):
        raise ValueError('Inconsistent reference checkpoint.')
    return tuple(torch.from_numpy(arrays[key]) for key in ('image', 'mask'))


def register_nodes(nodes_module, job_dir):
    """Register private legacy nodes bound to one generation, never user paths."""
    from comfy_api.latest import Types
    job = Path(job_dir).resolve()
    def bound(folder, names):
        path = Path(folder)
        if path != path.resolve() or path not in {job / 'hi3d-handoff' / name for name in names}:
            raise ValueError('Checkpoint path is outside this Hi3D job.')
        return path
    class SaveMesh:
        RETURN_TYPES = ('MESH',)
        FUNCTION = 'execute'
        OUTPUT_NODE = True
        @classmethod
        def INPUT_TYPES(cls): return {'required': {'mesh': ('MESH',), 'folder': ('STRING',)}}
        def execute(self, mesh, folder):
            save_mesh(mesh, bound(folder, ('geometry', 'uv')))
            return (mesh,)
    class LoadMesh:
        RETURN_TYPES = ('MESH',)
        FUNCTION = 'execute'
        @classmethod
        def INPUT_TYPES(cls): return {'required': {'folder': ('STRING',)}}
        def execute(self, folder): return (load_mesh(bound(folder, ('geometry', 'uv')), Types.MESH),)
    class SaveReferences:
        RETURN_TYPES = ()
        FUNCTION = 'execute'
        OUTPUT_NODE = True
        @classmethod
        def INPUT_TYPES(cls): return {'required': {'image': ('IMAGE',), 'mask': ('MASK',), 'folder': ('STRING',)}}
        def execute(self, image, mask, folder):
            save_references(image, mask, bound(folder, ('reference',)))
            return ()
    class LoadReferences:
        RETURN_TYPES = ('IMAGE', 'MASK')
        FUNCTION = 'execute'
        @classmethod
        def INPUT_TYPES(cls): return {'required': {'folder': ('STRING',)}}
        def execute(self, folder): return load_references(bound(folder, ('reference',)))
    class SaveConditioning:
        RETURN_TYPES = ()
        FUNCTION = 'execute'
        OUTPUT_NODE = True
        @classmethod
        def INPUT_TYPES(cls):
            return {'required': {'positive': ('CONDITIONING',), 'negative': ('CONDITIONING',), 'folder': ('STRING',)}}
        def execute(self, positive, negative, folder):
            from hi3d_conditioning import save_conditioning
            save_conditioning(positive, negative, bound(folder, ('conditioning',)))
            return ()
    class LoadConditioning:
        RETURN_TYPES = ('CONDITIONING', 'CONDITIONING')
        FUNCTION = 'execute'
        @classmethod
        def INPUT_TYPES(cls): return {'required': {'folder': ('STRING',)}}
        def execute(self, folder):
            from hi3d_conditioning import load_conditioning
            return load_conditioning(bound(folder, ('conditioning',)))
    mapping = {'StudioHi3DSaveMesh': SaveMesh, 'StudioHi3DLoadMesh': LoadMesh,
               'StudioHi3DSaveReferences': SaveReferences, 'StudioHi3DLoadReferences': LoadReferences,
               'StudioHi3DSaveConditioning': SaveConditioning, 'StudioHi3DLoadConditioning': LoadConditioning}
    for kind, socket in (('Mesh', 'MESH'), ('Image', 'IMAGE'), ('Views', 'UTX_VIEW_COLLECTION'), ('Prepared', 'UTX_TEXTURE_SETUP')):
        def make_capture(kind=kind, socket=socket):
            argument = {'Mesh': 'mesh', 'Image': 'image', 'Views': 'views', 'Prepared': 'source'}[kind]
            class Capture:
                RETURN_TYPES = ()
                FUNCTION = 'execute'
                OUTPUT_NODE = True
                @classmethod
                def INPUT_TYPES(cls):
                    fields = {argument: (socket,)}
                    if kind in ('Mesh', 'Image'): fields['filename'] = ('STRING',)
                    if kind == 'Mesh': fields['uv'] = ('BOOLEAN', {'default': False})
                    if kind == 'Views': fields['task'] = (['albedo', 'mr'],)
                    return {'required': fields}
                def execute(self, **inputs):
                    import hi3d_stage_previews as previews
                    if kind in ('Mesh', 'Image') and inputs['filename'] not in (MESH_NAMES if kind == 'Mesh' else IMAGE_NAMES):
                        raise ValueError('Unknown internal Hi3D preview filename.')
                    if kind == 'Mesh': previews.capture_mesh(job, inputs['filename'], inputs[argument], uv=inputs['uv'])
                    elif kind == 'Image': previews.capture_image(job, inputs['filename'], inputs[argument])
                    elif kind == 'Views': previews.capture_views(job, inputs[argument], inputs['task'])
                    else: previews.capture_prepared(job, inputs[argument])
                    return ()
            return Capture
        mapping['StudioHi3DCapture' + kind] = make_capture()
    if set(mapping) & nodes_module.NODE_CLASS_MAPPINGS.keys():
        raise ValueError('Internal Hi3D node names are already registered.')
    nodes_module.NODE_CLASS_MAPPINGS.update(mapping)
    return mapping
