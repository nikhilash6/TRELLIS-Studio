"""Verify binary preservation and true mesh bounds for the CPU game copy."""

import hashlib
import io
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glb_data import accessor, image, placed_vertices, read, static_placement
import orientation_copy as orientation


VERTICES = np.array([[-.7, .2, -.9], [.7, 0, .6], [.27, 1.8, -.1], [-.3, .7, .9]], dtype='<f4')
NORMALS = np.array([[0, 0, 1], [1, 0, 0], [1, 0, 0], [0, 1, 0]], dtype='<f4')
TANGENTS = np.array([[1, 0, 0, 1], [0, 0, 1, -1], [0, 0, 1, 1], [0, 0, 1, -1]], dtype='<f4')
UVS = np.array([[.1, .2], [.4, .5], [.6, .7], [.8, .9]], dtype='<f4')
PLACEMENT = (1.7, [.12, 1.1, -.28])
OPTIONS = dict(collider='none', pivot='ground', rotation=[-11., 6., 23.], offset=[.13, .07, -.2], scale=1.23)
# Reference from the Studio viewer's Three.js Matrix4, using Euler order ZYX.
ROTATION = np.array([[.9154622315512156, -.4019117398109604, .019896130412603658],
                     [.3885906624845369, .8957994655927625, .21573273852976094],
                     [-.10452846326765347, -.18976372373519743, .9762497270273904]])


def fixture(path, *, placed=True, edit=None, invalid_values=False):
    vertex_bytes = np.column_stack((VERTICES, NORMALS, TANGENTS, UVS,
                                    np.full((len(VERTICES), 2), 42., dtype='<f4')))
    if invalid_values:
        vertex_bytes[-1, 3] = np.nan
    with io.BytesIO() as raw:
        Image.new('RGB', (1, 1), (12, 34, 56)).save(raw, format='PNG')
        texture = raw.getvalue()
    indices = np.array([0, 1, 2, 0, 2, 3], dtype='<u2').tobytes()
    binary = vertex_bytes.tobytes() + indices + texture
    document = {
        'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}],
        'nodes': [{'mesh': 0}], 'buffers': [{'byteLength': len(binary)}],
        'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': vertex_bytes.nbytes, 'byteStride': 56},
                        {'buffer': 0, 'byteOffset': vertex_bytes.nbytes, 'byteLength': len(indices)},
                        {'buffer': 0, 'byteOffset': vertex_bytes.nbytes + len(indices), 'byteLength': len(texture)}],
        'accessors': [dict(bufferView=0, byteOffset=offset, type=kind, componentType=5126, count=len(VERTICES))
                      for offset, kind in [(0, 'VEC3'), (12, 'VEC3'), (24, 'VEC4'), (40, 'VEC2')]] +
                     [dict(bufferView=1, type='SCALAR', componentType=5123, count=6)],
        'images': [{'bufferView': 2, 'mimeType': 'image/png'}],
        'textures': [{'source': 0}],
        'materials': [{'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}],
        'meshes': [{'primitives': [
            dict(attributes=dict(POSITION=0, NORMAL=1, TANGENT=2, TEXCOORD_0=3), indices=4, material=0),
        ]}],
    }
    document['accessors'][0].update(min=VERTICES.min(axis=0).tolist(), max=VERTICES.max(axis=0).tolist())
    if placed:
        scale, translation = PLACEMENT
        document['scenes'][0]['nodes'] = [1]
        document['nodes'].append(dict(name='Placement', children=[0], scale=[scale] * 3, translation=translation))
    if edit is not None:
        edit(document)
    binary += bytes(-len(binary) % 4)
    descriptor = json.dumps(document, separators=(',', ':')).encode('utf-8')
    descriptor += b' ' * (-len(descriptor) % 4)
    path.write_bytes(struct.pack('<4sIIII', b'glTF', 2, 28 + len(descriptor) + len(binary),
                                 len(descriptor), orientation.JSON_CHUNK) + descriptor
                     + struct.pack('<II', len(binary), orientation.BIN_CHUNK) + binary)


class OrientationCopyTests(unittest.TestCase):
    def test_interleaved_geometry_preserves_every_other_byte_and_grounds_actual_vertices(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            source, destination = folder / 'source.glb', folder / 'copy.glb'
            fixture(source)
            original_hash = hashlib.sha256(source.read_bytes()).digest()
            self.assertTrue(orientation.supports_orientation_copy(source))
            with patch.object(orientation, 'CHUNK_VERTICES', 2):
                result = orientation.orient_static_glb(source, destination, OPTIONS)
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), original_hash)
            old_doc, old_bin = read(source)
            doc, binary = read(destination)
            self.assertEqual(len(binary), len(old_bin))
            unchanged = np.ones(len(binary), dtype=bool)
            for index in range(len(VERTICES)):
                unchanged[index * 56:index * 56 + 36] = False
            self.assertEqual(np.frombuffer(binary, dtype=np.uint8)[unchanged].tobytes(),
                             np.frombuffer(old_bin, dtype=np.uint8)[unchanged].tobytes())
            for key in ('meshes', 'materials', 'textures', 'images'):
                self.assertEqual(doc[key], old_doc[key])
            self.assertEqual(image(doc, binary, 0).getpixel((0, 0)), (12, 34, 56))
            self.assertEqual(doc['nodes'][1]['name'], 'Placement')
            self.assertNotIn('rotation', doc['nodes'][1])
            vertices = accessor(doc, binary, 0)
            np.testing.assert_allclose(vertices, VERTICES @ ROTATION.T, atol=1e-7)
            np.testing.assert_allclose(accessor(doc, binary, 1), NORMALS @ ROTATION.T, atol=1e-7)
            np.testing.assert_allclose(accessor(doc, binary, 2)[:, :3], TANGENTS[:, :3] @ ROTATION.T, atol=1e-7)
            np.testing.assert_array_equal(accessor(doc, binary, 2)[:, 3], TANGENTS[:, 3])
            np.testing.assert_array_equal(accessor(doc, binary, 3), UVS)
            np.testing.assert_array_equal(doc['accessors'][0]['min'], vertices.min(axis=0))
            np.testing.assert_array_equal(doc['accessors'][0]['max'], vertices.max(axis=0))
            world = placed_vertices(vertices, static_placement(doc))
            self.assertAlmostEqual(world[:, 1].min(), OPTIONS['offset'][1], places=7)
            np.testing.assert_allclose(((world.min(0) + world.max(0)) / 2)[[0, 2]],
                                       [OPTIONS['offset'][0], OPTIONS['offset'][2]], atol=1e-7)
            np.testing.assert_allclose(result['dimensions_m'], np.ptp(world, axis=0), atol=1e-7)
            self.assertEqual(result['triangles'], 2)
            self.assertEqual(result['bones'], 0)
            self.assertEqual(result['physics']['kind'], 'none')
            self.assertEqual(result['physics']['rotation_degrees'], OPTIONS['rotation'])

    def test_source_pivot_keeps_source_transform_and_center_can_wrap_plain_glb(self):
        for placed, pivot in [(True, 'source'), (False, 'center')]:
            with self.subTest(pivot=pivot), TemporaryDirectory() as directory:
                root = Path(directory)
                source, destination = root / 'source.glb', root / 'copy.glb'
                fixture(source, placed=placed)
                options = {**OPTIONS, 'pivot': pivot}
                orientation.orient_static_glb(source, destination, options)
                doc, binary = read(destination)
                actual = placed_vertices(accessor(doc, binary, 0), static_placement(doc))
                if placed:
                    old_scale, old_translation = PLACEMENT
                    source_world = VERTICES.astype(float) * old_scale + old_translation
                else:
                    source_world = VERTICES
                expected = (source_world @ ROTATION.T) * options['scale']
                if pivot == 'center':
                    expected -= (expected.min(0) + expected.max(0)) / 2
                expected += options['offset']
                np.testing.assert_allclose(actual, expected, atol=1e-7)

    def test_unsupported_geometry_has_no_side_effects_and_can_fall_back(self):
        unsupported = {
            'animated': lambda d: d.update(animations=[{}]),
            'skinned': lambda d: d.update(skins=[{}]),
            'morph targets': lambda d: d['meshes'][0]['primitives'][0].update(targets=[{'POSITION': 0}]),
            'rotated source root': lambda d: d['nodes'][1].update(rotation=[0, .5, 0, .866]),
            'nonuniform source root': lambda d: d['nodes'][1].update(scale=[1, 2, 1]),
            'aliasing attributes': lambda d: d['accessors'][3].update(byteOffset=32),
        }
        for label, edit in unsupported.items():
            with self.subTest(label=label), TemporaryDirectory() as directory:
                root = Path(directory)
                source, destination = root / 'source.glb', root / 'copy.glb'
                fixture(source, edit=edit)
                self.assertFalse(orientation.supports_orientation_copy(source))
                with self.assertRaises(orientation.OrientationUnavailable):
                    orientation.orient_static_glb(source, destination, OPTIONS)
                self.assertEqual(list(root.iterdir()), [source])

    def test_invalid_vertex_data_does_not_replace_an_existing_destination(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, destination = root / 'source.glb', root / 'copy.glb'
            fixture(source, invalid_values=True)
            original = b'previous output'
            destination.write_bytes(original)
            with self.assertRaises(orientation.OrientationUnavailable):
                orientation.orient_static_glb(source, destination, OPTIONS)
            self.assertEqual(destination.read_bytes(), original)
            self.assertCountEqual(root.iterdir(), [source, destination])
            with self.assertRaisesRegex(ValueError, 'new file'):
                orientation.orient_static_glb(source, source, OPTIONS)


if __name__ == '__main__':
    unittest.main()
