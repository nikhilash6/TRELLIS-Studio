"""Depth/attribute semantics and actual rendering without optional image backends."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cpu_raster as raster


class RasterTests(unittest.TestCase):
    def test_depth_maximum_barycentrics_and_outside_pixels(self):
        screen = np.array([[0, 0, 1], [4, 0, 1], [0, 4, 1],
                           [0, 0, 2], [4, 0, 2], [0, 4, 2]], np.float32)
        faces = np.array([[0, 1, 2], [3, 4, 5], [0, 0, 0]], np.int32)
        attributes = np.array([[0], [1], [0], [10], [14], [10]], np.float32)
        before = [value.copy() for value in (screen, faces, attributes)]
        depth, result = raster._raster_impl(screen, faces, attributes, 5, 5, False)
        self.assertEqual(float(depth[1, 1]), 2.)
        self.assertEqual(float(result[1, 1, 0]), 11.)
        self.assertEqual(float(depth[4, 4]), -np.inf)
        np.testing.assert_array_equal(result[4, 4], [0])
        for value, original in zip((screen, faces, attributes), before):
            np.testing.assert_array_equal(value, original)

    def test_perspective_correction_and_zero_attribute_geometry(self):
        screen = np.array([[0, 0, 1], [4, 0, 2], [0, 4, 4]], np.float32)
        faces = np.array([[0, 1, 2]], np.int32)
        attributes = np.array([[0], [1], [0]], np.float32)
        depth, result = raster._raster_impl(screen, faces, attributes, 5, 5, True)
        self.assertEqual(float(depth[1, 1]), 2.)
        self.assertEqual(float(result[1, 1, 0]), .25)
        no_attributes = np.empty((3, 0), np.float32)
        same_depth, empty = raster._raster_impl(screen, faces, no_attributes, 5, 5, True)
        np.testing.assert_array_equal(same_depth, depth)
        self.assertEqual(empty.shape, (5, 5, 0))

    @unittest.skipUnless(importlib.util.find_spec('numba'), 'Optional CPU compiler')
    def test_real_compiled_path_matches_pure_reference(self):
        screen = np.array([[0., 0, 1], [4, 0, 2], [0, 4, 4]], np.float32)
        faces = np.array([[0, 1, 2]], np.int32)
        attributes = np.array([[0., 1], [1, 0], [.5, .25]], np.float32)
        for perspective in (True, False):
            expected = raster._raster_impl(screen, faces, attributes, 5, 5, perspective)
            actual = raster._raster(screen, faces, attributes, (5, 5), perspective)
            for result, reference in zip(actual, expected):
                np.testing.assert_array_equal(result, reference)

    def test_missing_compiler_has_explicit_error_without_loading_backends(self):
        with patch.object(raster, '_raster_compiled', None), patch.dict(sys.modules, {'numba': None}):
            with self.assertRaisesRegex(RuntimeError, 'CPU geometry dependencies'):
                raster._raster(None, None, None, (1, 1), False)

    def test_real_preview_subprocess_blocks_opencv_and_scipy_imports(self):
        code = '''
import importlib.abc,importlib.util,json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
class AbsentBackends(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in ('cv2','scipy'):
            raise ImportError('Deliberately unavailable optional image backend')
sys.meta_path.insert(0,AbsentBackends())
import numpy as np
import cpu_raster
if importlib.util.find_spec('numba') is None:
    cpu_raster._raster_compiled=cpu_raster._raster_impl
from workflow_previews import decoded_surface,uv_checker
vertices=np.array([[-1.,0,0],[1.,0,0],[0.,2,.5]],np.float32)
faces=np.array([[0,1,2]],np.int32)
uv=np.array([[0.,0],[1.,0],[.5,1.]],np.float32)
original=vertices.tobytes(),faces.tobytes(),uv.tobytes()
clay=decoded_surface(vertices,faces)
checker=uv_checker(vertices,faces,uv)
assert clay.size==checker.size==(384,384)
assert np.asarray(clay)[...,3].max()==255
assert clay.tobytes()!=checker.tobytes()
assert original==(vertices.tobytes(),faces.tobytes(),uv.tobytes())
assert not any(k.split('.')[0] in ('cv2','scipy','multiview_texture_fusion','texture_projection') for k in sys.modules)
print(json.dumps({'rendered':True,'clay':clay.size,'checker':checker.size,'blocked':['cv2','scipy']}))
'''
        result = subprocess.run([sys.executable, '-I', '-B', '-c', code, str(ROOT)],
                                text=True, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)['rendered'])


if __name__ == '__main__':
    unittest.main()
