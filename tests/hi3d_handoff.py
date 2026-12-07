"""CPU-only exact MESH handoff; no model, node initialization or inference."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hi3d_handoff as handoff

try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None


class Mesh:
    """Standard Comfy MESH constructor contract, without importing its runtime."""
    def __init__(self, vertices, faces, **attributes):
        self.vertices, self.faces = vertices, faces
        for field in handoff.TENSOR_FIELDS[2:]:
            setattr(self, field, attributes.pop(field, None))
        self.unlit = attributes.pop('unlit', False)
        self.occlusion_in_mr = attributes.pop('occlusion_in_mr', False)
        self.material = attributes.pop('material', None)
        if attributes:
            raise TypeError('Unknown MESH attributes')


def fixture():
    vertices = torch.tensor([[[-0., 0, 0], [1, 0, 0], [0, 1, 0], [-0., 0, 0]]], dtype=torch.float32)
    return Mesh(vertices, torch.tensor([[[0, 1, 2], [3, 2, 1]]], dtype=torch.int32),
        uvs=torch.tensor([[[0, 0], [1, 0], [0, 1], [.25, .75]]], dtype=torch.float32),
        normals=torch.tensor([[[.7, .8, .9]]*4], dtype=torch.float32),
        tangents=torch.tensor([[[2., 0, 0, -1]]*4], dtype=torch.float32),
        vertex_colors=torch.ones((1, 4, 4), dtype=torch.float16),
        texture=torch.full((1, 2, 2, 3), .25), metallic_roughness=torch.full((1, 2, 2, 3), .75),
        normal_map=torch.full((1, 2, 2, 3), .5), emissive=torch.ones((1, 2, 2, 3)),
        vertex_counts=torch.tensor([4], dtype=torch.int64), face_counts=torch.tensor([2], dtype=torch.int64),
        unlit=True, occlusion_in_mr=True,
        material={'double_sided': True, 'normal_scale': .75, 'base_color_factor': [1., .5, .25, 1.]})


class LazyImport(unittest.TestCase):
    def test_import_needs_no_numerical_packages(self):
        code = "import sys;sys.path.insert(0,sys.argv[1]);import hi3d_handoff;assert 'numpy' not in sys.modules and 'torch' not in sys.modules"
        subprocess.run([sys.executable, '-S', '-B', '-c', code, str(ROOT)], check=True, timeout=10)


@unittest.skipIf(torch is None, 'Requires the existing CPU-capable Torch runtime')
class Handoff(unittest.TestCase):
    def test_every_field_is_bit_exact_and_mutation_is_private(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            source = fixture()
            manifest = handoff.save_mesh(source, folder)
            before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
            with patch.object(np, 'load', wraps=np.load) as load:
                result = handoff.load_mesh(folder, Mesh)
            self.assertTrue(all(call.kwargs == {'mmap_mode': 'c', 'allow_pickle': False}
                                for call in load.call_args_list))
            for field in handoff.TENSOR_FIELDS:
                a, b = getattr(source, field), getattr(result, field)
                self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape), field)
                self.assertEqual(a.numpy().tobytes(), b.numpy().tobytes(), field)
            del a, b
            self.assertEqual(result.material, source.material)
            self.assertTrue(result.unlit and result.occlusion_in_mr)
            self.assertNotEqual(float(result.normals[0, 0].norm()), 1.)
            self.assertEqual(manifest['data_bytes'], sum(getattr(source, f).numel()*getattr(source, f).element_size()
                                                       for f in handoff.TENSOR_FIELDS))
            result.vertices[0, 0, 0] = 9
            result.normals.mul_(3)
            self.assertEqual({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}, before)
            self.assertEqual(float(source.vertices[0, 0, 0]), 0.)
            del result
            again = handoff.load_mesh(folder, Mesh)
            self.assertEqual(again.normals.numpy().tobytes(), source.normals.numpy().tobytes())
            del again

    def test_none_attributes_and_noncontiguous_values(self):
        with TemporaryDirectory() as directory:
            source = Mesh(torch.arange(18, dtype=torch.float32).reshape(1, 3, 6)[..., ::2],
                          torch.tensor([[[0, 1, 2]]], dtype=torch.int64))
            handoff.save_mesh(source, directory)
            result = handoff.load_mesh(directory, Mesh)
            self.assertTrue(torch.equal(result.vertices, source.vertices))
            self.assertIsNone(result.normals)
            del result

    def test_unsupported_values_fail_without_publishing_a_manifest(self):
        for kind in ('extra', 'material', 'flag', 'layout', 'budget'):
            with self.subTest(kind=kind), TemporaryDirectory() as directory:
                source = fixture()
                if kind == 'extra': source.secret_tensor = torch.ones(1)
                if kind == 'material': source.material['unsupported'] = torch.ones(1)
                if kind == 'flag': source.unlit = 1
                if kind == 'layout': source.normals = torch.ones((1, 2, 3))
                with patch.object(handoff, 'MAX_BYTES', 1 if kind == 'budget' else handoff.MAX_BYTES):
                    with self.assertRaises(ValueError):
                        handoff.save_mesh(source, directory)
                self.assertFalse((Path(directory) / 'manifest.json').exists())
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_corruption_and_path_traversal_are_rejected(self):
        for kind in ('bytes', 'path', 'shape', 'dtype', 'header', 'total', 'extra'):
            with self.subTest(kind=kind), TemporaryDirectory() as directory:
                folder = Path(directory)
                handoff.save_mesh(fixture(), folder)
                path = folder / 'manifest.json'
                manifest = json.loads(path.read_text(encoding='utf-8'))
                row = manifest['tensors']['vertices']
                if kind == 'bytes':
                    array = folder / 'vertices.npy'
                    data = bytearray(array.read_bytes()); data[-1] ^= 1; array.write_bytes(data)
                elif kind == 'path': row['file'] = '../vertices.npy'
                elif kind == 'shape': row['shape'] = [1, 400000000000, 3]
                elif kind == 'dtype': row['dtype'] = '|O'
                elif kind == 'header':
                    array = folder / 'vertices.npy'
                    np.save(array, np.zeros((1, 2, 6), dtype=np.float32), allow_pickle=False)
                    row['sha256'] = hashlib.sha256(array.read_bytes()).hexdigest()
                elif kind == 'total': manifest['data_bytes'] += 1
                elif kind == 'extra': (folder / 'unlisted.npy').write_bytes(b'extra')
                path.write_text(json.dumps(manifest), encoding='utf-8')
                with self.assertRaises(ValueError): handoff.load_mesh(folder, Mesh)

    def test_existing_checkpoint_is_never_overwritten(self):
        with TemporaryDirectory() as directory:
            handoff.save_mesh(fixture(), directory)
            path = Path(directory) / 'manifest.json'
            original = path.read_bytes()
            with self.assertRaises(ValueError): handoff.save_mesh(fixture(), directory)
            self.assertEqual(path.read_bytes(), original)

    def test_links_are_rejected(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory) / 'mesh'
            handoff.save_mesh(fixture(), folder)
            original = folder / 'vertices.npy'
            outside = Path(directory) / 'external.npy'
            original.replace(outside)
            try: original.symlink_to(outside)
            except OSError: self.skipTest('Host does not permit symbolic links')
            with self.assertRaises(ValueError): handoff.load_mesh(folder, Mesh)


if __name__ == '__main__':
    unittest.main()
