"""CPU sculpt geometry fixtures and preservation/rejection regressions."""
from io import BytesIO
import hashlib
import json
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sculpt_geometry as sculpt
from glb_data import accessor, read


def fixture(path, tangents=True, *, seam=True, placement=False):
    """A closed indexed textured cube; optional coincident UV seam and tangents."""
    points = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                       [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], dtype='<f4')
    faces = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                      [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]], dtype='<u4')
    if seam:
        points = np.concatenate((points, points[:1]))
        faces[0, 0] = 8
    normals = points / np.linalg.norm(points, axis=1)[:,None]
    uv = ((points[:, :2] + 1) / 2).astype('<f4')
    if seam: uv[-1] = (.25, .75)
    blob = bytearray(); views = []; accessors = []
    def add(values, kind, component):
        while len(blob) % 4: blob.append(0)
        view = len(views); views.append(dict(buffer=0, byteOffset=len(blob), byteLength=values.nbytes))
        blob.extend(values.tobytes())
        result = len(accessors)
        entry = dict(bufferView=view, componentType=component, count=len(values), type=kind)
        if result == 0: entry.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        accessors.append(entry)
        return result
    attrs = dict(POSITION=add(points,'VEC3',5126), NORMAL=add(normals.astype('<f4'),'VEC3',5126),
                 TEXCOORD_0=add(uv,'VEC2',5126), COLOR_0=add(np.tile([.2,.4,.6,1.],(len(points),1)).astype('<f4'),'VEC4',5126))
    if tangents: attrs['TANGENT'] = add(np.tile([1.,0.,0.,1.],(len(points),1)).astype('<f4'),'VEC4',5126)
    indices = add(faces.reshape(-1),'SCALAR',5125)
    stream = BytesIO(); Image.new('RGBA',(4,4),(60,110,170,255)).save(stream,format='PNG')
    while len(blob) % 4: blob.append(0)
    image_view = len(views); views.append(dict(buffer=0,byteOffset=len(blob),byteLength=len(stream.getvalue())))
    blob.extend(stream.getvalue())
    nodes = [dict(mesh=0)]
    scene_nodes = [0]
    if placement:
        nodes.append(dict(children=[0],scale=[2.,2.,2.],translation=[3.,4.,5.]))
        scene_nodes = [1]
    doc = dict(asset=dict(version='2.0'),scene=0,scenes=[dict(nodes=scene_nodes)],nodes=nodes,
               meshes=[dict(primitives=[dict(attributes=attrs,indices=indices,material=0)])],
               buffers=[dict(byteLength=len(blob))],bufferViews=views,accessors=accessors,
               materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)),normalTexture=dict(index=0))],
               textures=[dict(source=0)],images=[dict(bufferView=image_view,mimeType='image/png')])
    sculpt._write(doc, blob, Path(path))
    return points


def positions_from_source(path):
    return sculpt.positions_from_source(path)


def dense_fixture(path, rows=1000, columns=1100):
    """2.2M POSITION entries with genuine coincident UV splits, 2,195,802 triangles."""
    count = rows * columns
    points = np.zeros((count * 2, 3), dtype='<f4')
    points[:count, 0] = np.tile(np.linspace(-.5, .5, columns, dtype='<f4'), rows)
    points[:count, 1] = np.repeat(np.linspace(-.5, .5, rows, dtype='<f4'), columns)
    points[count:] = points[:count]
    cells = (np.arange(rows - 1, dtype='<u4')[:, None] * columns
             + np.arange(columns - 1, dtype='<u4')[None, :]).reshape(-1)
    faces = np.empty((len(cells) * 2, 3), dtype='<u4')
    faces[::2] = np.column_stack((cells, cells + 1, cells + columns))
    faces[1::2] = np.column_stack((cells + 1 + count, cells + columns + 1 + count, cells + columns + count))
    blob = bytearray(); views = []; accessors = []
    def add(values, kind, component):
        index = len(accessors)
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=values.nbytes))
        blob.extend(memoryview(values).cast('B'))
        entry = dict(bufferView=len(views)-1, componentType=component, count=len(values), type=kind)
        if index == 0: entry.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        accessors.append(entry)
        return index
    attrs = dict(POSITION=add(points, 'VEC3', 5126))
    values = np.zeros_like(points); values[:, 2] = 1
    attrs['NORMAL'] = add(values, 'VEC3', 5126)
    uv = (points[:, :2] + .5).copy(); uv[count:, 0] += 1
    attrs['TEXCOORD_0'] = add(uv, 'VEC2', 5126)
    tangent = np.zeros((len(points), 4), dtype='<f4'); tangent[:, (0, 3)] = 1
    attrs['TANGENT'] = add(tangent, 'VEC4', 5126)
    indices = add(faces.reshape(-1), 'SCALAR', 5125)
    image = BytesIO(); Image.new('RGBA', (4, 4), (60, 110, 170, 255)).save(image, format='PNG')
    views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(image.getvalue())))
    blob.extend(image.getvalue())
    doc = dict(asset=dict(version='2.0'), scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
               meshes=[dict(primitives=[dict(attributes=attrs, indices=indices, material=0)])],
               buffers=[dict(byteLength=len(blob))], bufferViews=views, accessors=accessors,
               materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0)), normalTexture=dict(index=0))],
               textures=[dict(source=0)], images=[dict(bufferView=len(views)-1, mimeType='image/png')])
    sculpt._write(doc, blob, Path(path))
    points[:, 2] = .02 * np.exp(-12 * (points[:, 0]**2 + points[:, 1]**2))
    return points.reshape(-1)


def protected_channels(path):
    """Hash large protected views in streaming blocks rather than retaining two GLBs."""
    with Path(path).open('rb') as stream:
        doc, start, _, _, _, _ = sculpt._inspect(Path(path), stream)
        primitive = doc['meshes'][0]['primitives'][0]
        views = [doc['accessors'][primitive['indices']]['bufferView'],
                 doc['accessors'][primitive['attributes']['TEXCOORD_0']]['bufferView'],
                 doc['images'][0]['bufferView']]
        hashes = []
        for index in views:
            view = doc['bufferViews'][index]; stream.seek(start + view.get('byteOffset', 0))
            remaining = view['byteLength']; checksum = hashlib.sha256()
            while remaining:
                block = stream.read(min(1024**2, remaining)); assert block
                checksum.update(block); remaining -= len(block)
            hashes.append(checksum.hexdigest())
    return dict(hashes=hashes, nodes=doc['nodes'], materials=doc['materials'], images=doc['images'],
                textures=doc['textures'], scenes=doc['scenes'])


def run_dense():
    with TemporaryDirectory(prefix='trellis-sculpt-dense-') as temporary:
        source = Path(temporary) / 'source.glb'; target = Path(temporary) / 'copy.glb'
        positions = dense_fixture(source); sha = sculpt.digest(source); protected = protected_channels(source)
        support = sculpt.inspect(source)
        assert support['supported'] and support['vertex_count'] == 2_200_000
        started = time.monotonic()
        result = sculpt.apply_positions(source, target, positions, sha)
        elapsed = time.monotonic() - started
        assert result['vertices'] == 2_200_000 and result['triangles'] == 2_195_802
        assert sculpt.digest(source) == sha and result['output_sha256'] == sculpt.digest(target)
        assert protected_channels(target) == protected
        model = sculpt._load(target)
        np.testing.assert_array_equal(model['positions'].reshape(-1), positions)
        tangent = sculpt._array(model['binary'], model['layouts'][model['primitive']['attributes']['TANGENT']][1])
        for block in sculpt._blocks(len(positions)//3):
            normal = model['normals'][block]; t = tangent[block]
            assert np.isfinite(t).all()
            np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1, atol=1.e-6)
            np.testing.assert_allclose(np.linalg.norm(t[:, :3], axis=1), 1, atol=1.e-6)
            np.testing.assert_allclose(np.einsum('ij,ij->i', normal, t[:, :3]), 0, atol=1.e-6)
        print(json.dumps(dict(test='dense-sculpt-save', vertices=result['vertices'], triangles=result['triangles'],
                              source_bytes=source.stat().st_size, upload_bytes=positions.nbytes, seconds=elapsed)))


class SculptGeometryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = self.enterContext(TemporaryDirectory(prefix='trellis-sculpt-geometry-'))
        self.source = Path(self.temporary) / 'source.glb'
        self.target = Path(self.temporary) / 'copy.glb'
        fixture(self.source)
        self.original = self.source.read_bytes()
        self.sha = sculpt.digest(self.source)

    def edit(self, amount=.08):
        points = np.array(positions_from_source(self.source)).reshape(-1,3)
        points[points[:,2]>0,2] += amount
        return points.reshape(-1).tolist()

    def test_source_unchanged_and_indices_uv_images_other_channels_preserved(self):
        old, old_blob = read(self.source)
        result = sculpt.apply_positions(self.source,self.target,self.edit(),self.sha)
        new, new_blob = read(self.target)
        self.assertEqual(self.source.read_bytes(),self.original)
        self.assertTrue(result['topology_preserved'])
        self.assertEqual(result['vertices'],9)
        self.assertEqual(result['bones'],0)
        np.testing.assert_allclose(result['dimensions_m'],[2.,2.,2.08],atol=1.e-6)
        self.assertEqual(result['height_m'],2.)
        self.assertEqual(new['nodes'],old['nodes'])
        for key in ('materials','images','textures','scenes'):
            self.assertEqual(new[key],old[key])
        attrs = old['meshes'][0]['primitives'][0]['attributes']
        indices = old['meshes'][0]['primitives'][0]['indices']
        for index in (indices, attrs['TEXCOORD_0'], attrs['COLOR_0']):
            np.testing.assert_array_equal(accessor(old,old_blob,index),accessor(new,new_blob,index))
        view = old['bufferViews'][old['images'][0]['bufferView']]
        start,end = view['byteOffset'],view['byteOffset']+view['byteLength']
        self.assertEqual(new_blob[start:end],old_blob[start:end])
        normal = accessor(new,new_blob,attrs['NORMAL']); tangent = accessor(new,new_blob,attrs['TANGENT'])
        np.testing.assert_allclose(np.linalg.norm(normal,axis=1),1,atol=1.e-6)
        np.testing.assert_allclose(np.einsum('ij,ij->i',normal,tangent[:,:3]),0,atol=1.e-6)
        np.testing.assert_allclose(normal[0],normal[-1],atol=1.e-6)
        self.assertTrue(np.isfinite(tangent).all())

    def test_noop_preserves_exact_glb_and_existing_output_is_never_replaced(self):
        result=sculpt.apply_positions(self.source,self.target,positions_from_source(self.source),self.sha)
        self.assertEqual(self.target.read_bytes(),self.original)
        self.assertEqual(result['dimensions_m'],[2.,2.,2.])
        with self.assertRaises(ValueError): sculpt.apply_positions(self.source,self.target,self.edit(),self.sha)
        self.assertEqual(self.target.read_bytes(),self.original)
        with self.assertRaises(ValueError): sculpt.apply_positions(self.source,self.source,self.edit(),self.sha)

    def test_float32_binary_and_blocked_math_match_legacy_json(self):
        from unittest.mock import patch
        values=np.asarray(self.edit(),dtype='<f4')
        sculpt.apply_positions(self.source,self.target,values,self.sha)
        reference=self.target.read_bytes();self.target.unlink()
        with patch.object(sculpt,'BLOCK_ITEMS',2):
            sculpt.apply_positions(self.source,self.target,values.tolist(),self.sha)
        self.assertEqual(self.target.read_bytes(),reference)
        self.target.unlink()
        for invalid in (values.astype('<f8'),values.reshape(-1,3),values[::-1],values[:-1]):
            with self.assertRaises(ValueError):sculpt.apply_positions(self.source,self.target,invalid,self.sha)
        nonfinite=values.copy();nonfinite[0]=np.inf
        with self.assertRaises(ValueError):sculpt.apply_positions(self.source,self.target,nonfinite,self.sha)

    def test_invalid_payload_bound_seam_and_stale_hash_rejected(self):
        values = self.edit()
        invalid = [values[:-1], values+[0.], [True]+values[1:], ['0']+values[1:], [float('nan')]+values[1:]]
        too_far = values.copy(); too_far[0] += 10.; invalid.append(too_far)
        torn = values.copy(); torn[-3] += .01; invalid.append(torn)
        for positions in invalid:
            with self.subTest(first=positions[:1]), self.assertRaises(ValueError):
                sculpt.apply_positions(self.source,self.target,positions,self.sha)
            self.assertFalse(self.target.exists())
        with self.assertRaises(ValueError): sculpt.apply_positions(self.source,self.target,values,'0'*64)
        self.assertEqual(self.source.read_bytes(),self.original)

    def test_static_placement_and_optional_tangents_are_preserved(self):
        fixture(self.source,tangents=False,placement=True)
        old,_ = read(self.source)
        result=sculpt.apply_positions(self.source,self.target,self.edit(),sculpt.digest(self.source))
        new,_ = read(self.target)
        self.assertEqual(new['nodes'],old['nodes'])
        self.assertEqual(result['height_m'],4.)
        np.testing.assert_allclose(result['dimensions_m'],[4.,4.,4.16],atol=1.e-6)
        self.assertNotIn('TANGENT',new['meshes'][0]['primitives'][0]['attributes'])

    def test_interleaved_positions_normals_keep_uv_lane_and_colors_exact(self):
        doc, blob = read(self.source)
        attrs = doc['meshes'][0]['primitives'][0]['attributes']
        values = np.column_stack([accessor(doc,blob,attrs[name]) for name in ('POSITION','NORMAL','TEXCOORD_0')]).astype('<f4')
        mutable = bytearray(blob)
        while len(mutable)%4: mutable.append(0)
        view = len(doc['bufferViews'])
        doc['bufferViews'].append(dict(buffer=0,byteOffset=len(mutable),byteLength=values.nbytes,byteStride=32))
        mutable.extend(values.tobytes());doc['buffers'][0]['byteLength']=len(mutable)
        for name,offset in [('POSITION',0),('NORMAL',12),('TEXCOORD_0',24)]:
            doc['accessors'][attrs[name]].update(bufferView=view,byteOffset=offset)
        sculpt._write(doc,mutable,self.source)
        sculpt.apply_positions(self.source,self.target,self.edit(),sculpt.digest(self.source))
        new,new_blob=read(self.target)
        np.testing.assert_array_equal(accessor(doc,mutable,attrs['TEXCOORD_0']),accessor(new,new_blob,attrs['TEXCOORD_0']))
        np.testing.assert_array_equal(accessor(doc,mutable,attrs['COLOR_0']),accessor(new,new_blob,attrs['COLOR_0']))

    def test_hard_normal_split_stays_distinct_without_opening_positional_seam(self):
        doc,blob=read(self.source);mutable=bytearray(blob)
        attrs=doc['meshes'][0]['primitives'][0]['attributes']
        a=doc['accessors'][attrs['NORMAL']];v=doc['bufferViews'][a['bufferView']]
        normals=np.ndarray((a['count'],3),dtype='<f4',buffer=mutable,offset=v['byteOffset'])
        normals[-1]=(0,0,-1)
        sculpt._write(doc,mutable,self.source)
        sculpt.apply_positions(self.source,self.target,self.edit(),sculpt.digest(self.source))
        new,new_blob=read(self.target)
        positions=accessor(new,new_blob,attrs['POSITION']);shading=accessor(new,new_blob,attrs['NORMAL'])
        np.testing.assert_array_equal(positions[0],positions[-1])
        self.assertGreater(float(np.linalg.norm(shading[0]-shading[-1])),.1)

    def test_alias_caps_and_invalid_indices_are_refused_before_output(self):
        from copy import deepcopy
        from unittest.mock import patch
        doc,blob=read(self.source)
        aliased=deepcopy(doc);attrs=aliased['meshes'][0]['primitives'][0]['attributes']
        attrs['TEXCOORD_0']=attrs['POSITION']
        sculpt._write(aliased,blob,self.source)
        self.assertFalse(sculpt.inspect(self.source)['supported'])
        self.source.write_bytes(self.original)
        for name,value in [('MAX_VERTICES',8),('MAX_TRIANGLES',11),('MAX_GLB_BYTES',len(self.original)-1)]:
            with patch.object(sculpt,name,value):
                self.assertFalse(sculpt.inspect(self.source)['supported'])
        index=doc['meshes'][0]['primitives'][0]['indices'];entry=doc['accessors'][index]
        start=doc['bufferViews'][entry['bufferView']]['byteOffset'];mutable=bytearray(blob)
        np.ndarray((entry['count'],),dtype='<u4',buffer=mutable,offset=start)[0]=999
        sculpt._write(doc,mutable,self.source)
        self.assertFalse(sculpt.inspect(self.source)['supported'])

    def test_changed_source_and_racing_output_fail_without_overwrite(self):
        from unittest.mock import patch
        writer=sculpt._write
        def source_changes(doc,binary,path):
            writer(doc,binary,path)
            self.source.write_bytes(self.original[:-1]+bytes([self.original[-1]^1]))
        with patch.object(sculpt,'_write',side_effect=source_changes),self.assertRaisesRegex(ValueError,'source model changed'):
            sculpt.apply_positions(self.source,self.target,self.edit(),self.sha)
        self.assertFalse(self.target.exists())
        self.assertNotEqual(self.source.read_bytes(),self.original,'Do not undo an external source change.')
        self.source.write_bytes(self.original)
        def output_appears(doc,binary,path):
            writer(doc,binary,path);self.target.write_bytes(b'Independent writer output')
        with patch.object(sculpt,'_write',side_effect=output_appears),self.assertRaisesRegex(ValueError,'already exists'):
            sculpt.apply_positions(self.source,self.target,self.edit(),self.sha)
        self.assertEqual(self.target.read_bytes(),b'Independent writer output')
        self.assertEqual(self.source.read_bytes(),self.original)
        self.assertFalse(list(self.source.parent.glob('.sculpt-*.part')))

    def test_triangle_inversion_within_displacement_budget_is_refused(self):
        doc,blob=read(self.source);mutable=bytearray(blob)
        attrs=doc['meshes'][0]['primitives'][0]['attributes'];entry=doc['accessors'][attrs['POSITION']]
        start=doc['bufferViews'][entry['bufferView']]['byteOffset']
        points=np.ndarray((entry['count'],3),dtype='<f4',buffer=mutable,offset=start)
        points[1]=points[0]+np.array([.01,0,0],dtype='<f4')
        sculpt._write(doc,mutable,self.source)
        before=self.source.read_bytes();values=np.array(positions_from_source(self.source)).reshape(-1,3)
        values[1,0]-=.02
        self.assertLess(.02,sculpt.inspect(self.source)['max_displacement'])
        with self.assertRaisesRegex(ValueError,'invert'):
            sculpt.apply_positions(self.source,self.target,values.reshape(-1).tolist(),sculpt.digest(self.source))
        self.assertFalse(self.target.exists())
        self.assertEqual(self.source.read_bytes(),before)

    def test_rig_animation_morph_and_unsupported_transform_are_refused(self):
        doc,blob = read(self.source)
        variants=[]
        from copy import deepcopy
        for key,value in [('skins',[dict(joints=[0])]),('animations',[dict(channels=[],samplers=[])])]:
            changed=deepcopy(doc);changed[key]=value;variants.append(changed)
        changed=deepcopy(doc);changed['meshes'][0]['primitives'][0]['targets']=[{}];variants.append(changed)
        changed=deepcopy(doc);changed['nodes'][0]['rotation']=[0,0,0,1.];changed['nodes'][0]['translation']=[1,0,0];variants.append(changed)
        for changed in variants:
            sculpt._write(changed,blob,self.source)
            self.assertFalse(sculpt.inspect(self.source)['supported'])


if __name__ == '__main__':
    if sys.argv[1:] == ['--dense']:
        run_dense()
    else:
        unittest.main()
