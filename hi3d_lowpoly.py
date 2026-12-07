"""Private handoff for Studio's experimental PixelArtistry 04 low-poly profile."""
from copy import deepcopy
from pathlib import Path
import os
import struct

from hi3d_handoff import _ordinary, _sha
from hi3d_phases import _node, build_phase

MAX_LOW_GLB = 128 * 1024**2
LOW_PHASE_NODES = ('324', '326', '333', '335', '337', '338', '339', '340', '341', '342')


def build_low_phase(full, phase, job, blender):
    job = Path(job).resolve()
    handoff = job / 'hi3d-handoff'
    low = str(handoff / 'low.glb')
    if phase == 'geometry':
        return build_phase(full, phase, job, 1024)
    if phase == 'uv':
        g = {k: deepcopy(full[k]) for k in LOW_PHASE_NODES}
        g['324']['inputs']['value'] = blender
        if g['326']['inputs']['input_1'] != ['47', 0]:
            raise ValueError('The LODTailor donor is not the decoded Hi3D 1024 mesh.')
        g['326']['inputs']['input_1'] = ['900', 0]
        g['900'] = _node('StudioHi3DLoadMesh', folder=str(handoff / 'geometry'))
        g['903'] = _node('StudioHi3DSaveLowGLB', file=['342', 0], path=low)
        g['1100'] = _node('StudioHi3DCaptureMesh', mesh=['337', 0], filename='workflow-hi3d-uv.png', uv=True)
        g['1101'] = _node('StudioHi3DCaptureMesh', mesh=['335', 0], filename='workflow-hi3d-lowpoly.png', uv=False)
    elif phase == 'prompts':
        g = {k: deepcopy(full[k]) for k in ('356', '357', '376', '383')}
        if g['383']['inputs']['input_1'] != ['342', 0]:
            raise ValueError('The texture donor is not the baked Low Poly mesh.')
        g['383']['inputs']['input_1'] = ['900', 0]
        g['900'] = _node('StudioHi3DLoadLowGLB', path=low)
        g['902'] = _node('StudioHi3DSaveConditioning', positive=['357', 0], negative=['376', 0],
                         folder=str(handoff / 'conditioning'))
    elif phase == 'materials':
        # Reuse HD's reference, text-encoder and real preview plumbing while
        # keeping the original FileToMesh and material links in this branch.
        adapted = deepcopy(full)
        adapted['374']['inputs']['mesh'] = ['383', 0]
        adapted['384']['inputs']['mesh'] = ['374', 0]
        g = build_phase(adapted, phase, job, 1024)
        g['900'] = _node('StudioHi3DLoadLowGLB', path=low)
        g['353'] = deepcopy(full['353'])
        g['353']['inputs']['file'] = ['900', 0]
        g['374']['inputs']['mesh'] = deepcopy(full['374']['inputs']['mesh'])
        g['384']['inputs']['mesh'] = deepcopy(full['384']['inputs']['mesh'])
    else:
        raise ValueError('Unknown Hi3D Low Poly execution phase.')
    for node in g.values():
        for value in node['inputs'].values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and value[0] not in g:
                raise ValueError('The Hi3D Low Poly phase contains a missing dependency.')
    return g


def register_low_nodes(nodes, job):
    from comfy_api.latest import Types
    job = Path(job).resolve()
    def path_for(path):
        p = Path(path)
        if p != job / 'hi3d-handoff' / 'low.glb' or p != p.resolve():
            raise ValueError('The Low Poly checkpoint must stay in the current job.')
        return p
    def verify(path):
        size = _ordinary(path).st_size
        if not 20 <= size <= MAX_LOW_GLB:
            raise ValueError('Invalid Low Poly checkpoint size.')
        with path.open('rb') as stream:
            magic, version, length = struct.unpack('<4sII', stream.read(12))
        if (magic, version, length) != (b'glTF', 2, size):
            raise ValueError('The Low Poly checkpoint is not a complete GLB.')
    class Save:
        RETURN_TYPES = ()
        OUTPUT_NODE = True
        FUNCTION = 'execute'
        @classmethod
        def INPUT_TYPES(cls): return {'required': {'file': ('FILE_3D_GLB',), 'path': ('STRING',)}}
        def execute(self, file, path):
            p = path_for(path)
            if p.exists(): raise ValueError('Use a new Low Poly generation folder.')
            temporary = p.with_suffix('.tmp')
            signature = p.with_suffix('.sha')
            data = file.get_data()
            if not 20 <= data.getbuffer().nbytes <= MAX_LOW_GLB:
                raise ValueError('The reduced GLB exceeds its checkpoint budget.')
            try:
                with temporary.open('xb') as stream: stream.write(data.getbuffer())
                verify(temporary)
                sha = _sha(temporary)
                os.replace(temporary, p)
                with signature.open('x',encoding='ascii') as stream: stream.write(sha)
            finally:
                temporary.unlink(missing_ok=True)
            return ()
    class Load:
        RETURN_TYPES = ('FILE_3D_GLB',)
        FUNCTION = 'execute'
        @classmethod
        def INPUT_TYPES(cls): return {'required': {'path': ('STRING',)}}
        def execute(self, path):
            p = path_for(path)
            verify(p)
            signature = p.with_suffix('.sha')
            if _ordinary(signature).st_size != 64 or signature.read_text(encoding='ascii') != _sha(p):
                raise ValueError('The Low Poly material handoff failed its checksum.')
            return (Types.File3D(str(p), file_format='glb'),)
    nodes.NODE_CLASS_MAPPINGS.update(StudioHi3DSaveLowGLB=Save, StudioHi3DLoadLowGLB=Load)


def inspect_low_result(path, target, require_normal):
    from studio_import import validate_glb
    doc = validate_glb(Path(path))
    primitives = [p for m in doc.get('meshes', []) for p in m.get('primitives', [])]
    if len(primitives) != 1:
        raise ValueError('The Low Poly output must have one static triangle surface.')
    p = primitives[0]
    if p.get('mode', 4) != 4 or 'indices' not in p or 'TEXCOORD_0' not in p.get('attributes', {}):
        raise ValueError('The Low Poly result is missing indices or UVs.')
    count = doc['accessors'][p['indices']]['count']
    if count <= 0 or count % 3 or count // 3 > max(150000, target * 2):
        raise ValueError('LODTailor did not return a usable reduced triangle mesh.')
    material = doc['materials'][p['material']]
    maps = material.get('pbrMetallicRoughness', {})
    for entry in (maps.get('baseColorTexture'), maps.get('metallicRoughnessTexture'),
                  *([material.get('normalTexture')] if require_normal else [])):
        if not isinstance(entry, dict) or 'index' not in entry:
            raise ValueError('The Low Poly GLB lacks a requested material map.')
        tex = doc['textures'][entry['index']]
        if 'bufferView' not in doc['images'][tex['source']]:
            raise ValueError('The Low Poly GLB must embed its material maps.')
    return {'target_triangles': target, 'actual_triangles': count // 3,
            'normal_map_embedded': 'normalTexture' in material}
