"""CPU evidence for the native Pixal and Game Asset memory handoffs."""

import ast
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from weakref import ref

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import native_game_finish


class Tensor(np.ndarray):
    def to(self, dtype):
        return self.astype(dtype)

    def unsqueeze(self, axis):
        return np.expand_dims(self, axis).view(Tensor)


class NativeMemoryTests(unittest.TestCase):
    def test_native_sampling_projects_the_same_values_and_releases_dense_maps(self):
        # Isolate the small nested projection adapter from the CUDA worker.
        # The fixture handles real shapes and native dtypes without running NAF.
        source = ROOT / 'native_pixal3d.py'
        tree = ast.parse(source.read_bytes(), filename=str(source))
        worker = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == '_compute')
        adapter = next(node for node in worker.body
                       if isinstance(node, ast.FunctionDef) and node.name == 'sampling_features')
        dense_buffers = []
        calls = []

        def naf(image, patches, size):
            self.assertEqual(size, (512, 512))
            result = patches * image
            dense_buffers.append(ref(result))
            return result

        def project(feature_map, fov, image_size, coord_resolution, *, sparse_xyz):
            self.assertEqual(fov, 20.)
            calls.append((image_size, coord_resolution, None if sparse_xyz is None else sparse_xyz.tolist()))
            return feature_map + np.float32(image_size / coord_resolution)

        library = SimpleNamespace(cat=lambda arrays, dim: np.concatenate(arrays, axis=dim).view(Tensor))
        scope = dict(projected=True, fov=20., naf=naf, project_front_features=project,
                     dtype=np.float16, torch=library)
        exec(compile(ast.Module(body=[adapter], type_ignores=[]), str(source), 'exec'), scope)
        sampling_features = scope['sampling_features']
        low = SimpleNamespace(patches=np.array([[1., 2.], [3., 4.]], dtype=np.float32).view(Tensor))
        high = SimpleNamespace(patches=np.array([[10., 20.], [30., 40.]], dtype=np.float32).view(Tensor))
        coords = np.array([[0, 1, 2, 3], [0, 4, 5, 6]], dtype=np.int32)

        structure = sampling_features(low, 512, 16)
        sparse_low = sampling_features(low, 512, 32, coords, reference_image=2.)
        sparse_high = sampling_features(high, 1024, 64, coords, reference_image=3.)
        np.testing.assert_array_equal(structure, [[[33., 34.], [35., 36.]]])
        np.testing.assert_array_equal(sparse_low, [[17., 18., 18., 20.], [19., 20., 22., 24.]])
        np.testing.assert_array_equal(sparse_high, [[26., 36., 46., 76.], [46., 56., 106., 136.]])
        self.assertTrue(all(result.dtype == np.float16 for result in (structure, sparse_low, sparse_high)))
        self.assertEqual(len(dense_buffers), 2)
        self.assertTrue(all(buffer() is None for buffer in dense_buffers))
        positions = coords[:, 1:].tolist()
        self.assertEqual(calls, [(512, 16, None), (512, 32, positions), (512, 32, positions),
                                 (1024, 64, positions), (1024, 64, positions)])
        scope['projected'] = False
        self.assertIsNone(sampling_features(low, 512, 32, coords, reference_image=2.))
        self.assertEqual(len(dense_buffers), 2)

    def test_game_asset_releases_dense_surface_before_reducing_game_mesh(self):
        spent = []

        def trim(_toolkit, _blender, _work, vertices, faces, *, game_mesh, **_options):
            if not game_mesh:
                spent.extend((ref(vertices), ref(faces)))
            else:
                self.assertEqual(len(spent), 2)
                self.assertTrue(all(buffer() is None for buffer in spent))
            return dict(vertices=vertices.copy(), faces=faces.copy(), vertex_colors=np.ones((len(vertices), 3)))

        def finish(_toolkit, _blender, _source, work, *, donor, low, **_options):
            np.testing.assert_array_equal(donor['vertices'], low['vertices'])
            return work / 'model.glb', {'triangles': len(low['faces'])}

        with (TemporaryDirectory() as directory,
              patch.object(native_game_finish, 'trim_surface', trim),
              patch.object(native_game_finish, 'finish_reduced_character', finish)):
            work = Path(directory) / 'finish'
            _, report = native_game_finish.finish_character_mesh(
                None, None, None, None, None, work,
                np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]), np.array([[0, 1, 2]]),
                input_stage='watertight',
            )
        self.assertEqual(report['triangles'], 1)


if __name__ == '__main__':
    unittest.main()
