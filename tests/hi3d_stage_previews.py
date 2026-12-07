"""Tiny real CPU arrays/tensors; optional pinned ArrayRef contract, no models."""
import hashlib
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hi3d_stage_previews as preview
import cpu_raster

CONTRACTS = None
if '--contracts' in sys.argv:
    index = sys.argv.index('--contracts')
    filename = Path(sys.argv[index + 1])
    del sys.argv[index:index + 2]
    spec = importlib.util.spec_from_file_location('preview_pinned_contracts', filename)
    CONTRACTS = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = CONTRACTS
    spec.loader.exec_module(CONTRACTS)


class ArrayRefFixture:
    def __init__(self, path):
        self.path = str(path)

    def read(self):
        return np.load(self.path, mmap_mode='r', allow_pickle=False)


def reference(folder, name, array):
    path = folder / (name + '.npy')
    np.save(path, array, allow_pickle=False)
    if CONTRACTS is None:
        return ArrayRefFixture(path)
    return CONTRACTS.ArrayRef(str(path), tuple(array.shape), array.dtype.str,
                              hashlib.sha256(path.read_bytes()).hexdigest())


class StagePreviewTests(unittest.TestCase):
    def test_float_image_arrayref_and_pil_preserve_source_bytes_and_alpha(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            pixels = np.full((1, 2, 3, 4), .5, np.float32)
            pixels[..., 3] = 1
            original = pixels.tobytes()
            self.assertTrue(preview.capture_image(folder, 'workflow-hi3d-reference-coarse.png', pixels))
            image = np.asarray(Image.open(folder / 'workflow-hi3d-reference-coarse.png'))
            np.testing.assert_array_equal(image, (pixels[0] * 255).astype(np.uint8))
            self.assertEqual(pixels.tobytes(), original)
            rgba = np.array([[[12, 34, 56, 78]]], np.uint8)
            ref = reference(folder, 'actual', rgba)
            source = (folder / 'actual.npy').read_bytes()
            self.assertTrue(preview.capture_prepared(folder, SimpleNamespace(reference=SimpleNamespace(rgba=ref))))
            np.testing.assert_array_equal(np.asarray(Image.open(folder / 'workflow-ultratex-reference-cutout.png')), rgba)
            self.assertEqual((folder / 'actual.npy').read_bytes(), source)
            pil = Image.new('RGB', (800, 400), 'red')
            self.assertTrue(preview.capture_image(folder, 'workflow-base-color.png', pil))
            self.assertEqual(pil.size, (800, 400))
            with Image.open(folder / 'workflow-base-color.png') as saved:
                self.assertEqual(saved.size, (384, 192))

    def test_views_read_only_front_back_top_of_first_real_six_view_set(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            refs = tuple(reference(folder, str(i), np.full((2, 2, 3), i * 30, np.uint8)) for i in range(6))
            plan = SimpleNamespace(names=('front', 'left', 'back', 'right', 'top', 'bottom'),
                                   active_indices=(0, 1, 2, 3, 4, 5))
            first = SimpleNamespace(plan=plan, images=refs, task='albedo')
            second = SimpleNamespace(plan=plan, images=tuple(reversed(refs)), task='albedo')
            before = {p.name: p.read_bytes() for p in folder.glob('*.npy')}
            self.assertTrue(preview.capture_views(folder, SimpleNamespace(sets=(first, second)), 'albedo'))
            for name, value in (('front', 0), ('back', 60), ('top', 120)):
                np.testing.assert_array_equal(np.asarray(Image.open(folder / f'workflow-ultratex-albedo-{name}.png')),
                                              np.full((2, 2, 3), value, np.uint8))
            self.assertEqual({p.name: p.read_bytes() for p in folder.glob('*.npy')}, before)
            self.assertFalse((folder / 'workflow-ultratex-albedo-left.png').exists())

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Optional CPU Torch fixture')
    def test_actual_cpu_tensor_mesh_and_uv_render_without_mutation_or_lod(self):
        import torch
        vertices = torch.tensor([[[-1., 0, 0], [1., 0, 0], [0, 2., 0], [0, 1., .5]]])
        faces = torch.tensor([[[0, 1, 3], [1, 2, 3], [2, 0, 3], [0, 2, 1]]])
        uvs = torch.tensor([[[0., 0], [1., 0], [.5, 1], [.5, .5]]])
        originals = [value.clone() for value in (vertices, faces, uvs)]
        mesh = SimpleNamespace(vertices=vertices, faces=faces, uvs=uvs)
        with TemporaryDirectory() as directory, patch.object(cpu_raster, '_raster_compiled', cpu_raster._raster_impl):
            folder = Path(directory)
            self.assertTrue(preview.capture_mesh(folder, 'workflow-hi3d-coarse.png', mesh))
            self.assertTrue(preview.capture_mesh(folder, 'workflow-hi3d-uv.png', mesh, uv=True))
            with Image.open(folder / 'workflow-hi3d-coarse.png') as saved:
                self.assertEqual(saved.size, (384, 384))
            self.assertNotEqual((folder / 'workflow-hi3d-coarse.png').read_bytes(), (folder / 'workflow-hi3d-uv.png').read_bytes())
            self.assertTrue(preview.capture_image(folder, 'workflow-base-color.png', torch.ones((1, 3, 4, 3))))
        for value, original in zip((vertices, faces, uvs), originals):
            self.assertTrue(torch.equal(value, original))

    def test_invalid_images_paths_and_unavailable_preparation_do_not_publish(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for value in (np.array([[[float('nan')]*3]]), np.full((2, 2, 3), 2., np.float32),
                          np.zeros((2, 2, 2)), np.zeros((2, 2, 3), np.uint16)):
                self.assertFalse(preview.capture_image(folder, 'workflow-base-color.png', value))
            self.assertFalse(preview.capture_image(folder, '../outside.png', np.zeros((2, 2, 3), np.uint8)))
            self.assertFalse(preview.capture_image(folder, 'settings.json', Image.new('RGB', (2, 2))))
            with patch.object(preview, 'MAX_ARRAY_BYTES', 1):
                self.assertFalse(preview.capture_image(folder, 'workflow-base-color.png', Image.new('RGB', (2, 2))))
            self.assertFalse(preview.capture_prepared(folder, SimpleNamespace(reference_image=np.ones((1, 2, 2, 3)))))
            self.assertFalse(preview.capture_views(folder, SimpleNamespace(sets=()), 'invented'))
            self.assertFalse(list(folder.glob('*.png')))

    def test_invalid_mesh_and_optional_render_failure_leave_originals_intact(self):
        vertices = np.zeros((3, 3), np.float32)
        mesh = SimpleNamespace(vertices=vertices, faces=np.array([[0, 1, 99]]), uvs=np.zeros((3, 2)))
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            self.assertFalse(preview.capture_mesh(folder, 'workflow-hi3d-coarse.png', mesh))
            mesh.faces = np.array([[0, 1, 2]])
            with patch('workflow_previews.decoded_surface', side_effect=RuntimeError('optional failure')):
                self.assertFalse(preview.capture_mesh(folder, 'workflow-hi3d-coarse.png', mesh))
            self.assertFalse(list(folder.iterdir()))
            np.testing.assert_array_equal(vertices, np.zeros((3, 3)))


if __name__ == '__main__':
    unittest.main()
