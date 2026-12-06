"""CPU evidence tests: exact aligned pixels, bounded cutouts and real call wiring."""

import ast
import json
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
from native_ultratex import reference_evidence as evidence


class ReferenceEvidence(unittest.TestCase):
    def fixture(self, width=8, height=6, side=4):
        image = np.arange(width * height * 3, dtype=np.uint8).reshape(1, height, width, 3) / np.float32(255)
        mask = np.linspace(0, 1, width * height, dtype=np.float32).reshape(1, height, width)
        actual = np.arange(side * side * 4, dtype=np.uint8).reshape(side, side, 4)
        return image, mask, actual, SimpleNamespace(rgba=SimpleNamespace(read=lambda: actual))

    def test_exact_actual_conditioning_and_bounded_cutout_without_input_changes(self):
        image, mask, actual, reference = self.fixture()
        originals = [v.copy() for v in (image, mask, actual)]
        with TemporaryDirectory() as directory:
            self.assertTrue(evidence.save_reference_evidence(directory, image, mask, reference,
                            max_side=4, polarity='foreground'))
            folder = Path(directory)
            with Image.open(folder / evidence.CONDITIONING_FILE) as saved:
                np.testing.assert_array_equal(np.asarray(saved), actual)
            with Image.open(folder / evidence.CUTOUT_FILE) as saved:
                self.assertEqual(saved.size, (4, 3))
                self.assertEqual(saved.mode, 'RGBA')
            metadata = json.loads((folder / evidence.REPORT_FILE).read_text())
            self.assertTrue(metadata['conditioning_exact'])
            self.assertTrue(metadata['cutout_downscaled'])
            self.assertEqual(metadata['source_size'], [8, 6])
            self.assertEqual(set(p.name for p in folder.iterdir()),
                             {evidence.CUTOUT_FILE, evidence.CONDITIONING_FILE, evidence.REPORT_FILE})
            self.assertNotIn(str(folder), json.dumps(metadata))
        for value, before in zip((image, mask, actual), originals):
            np.testing.assert_array_equal(value, before)

    def test_full_size_cutout_matches_upstream_rounding_and_background_polarity(self):
        image, mask, _, reference = self.fixture(width=3, height=2, side=4)
        expected = np.concatenate((np.clip(image[0] * 255 + .5, 0, 255).astype(np.uint8),
            np.clip((1 - mask[0])[..., None] * 255 + .5, 0, 255).astype(np.uint8)), axis=2)
        with TemporaryDirectory() as directory:
            self.assertTrue(evidence.save_reference_evidence(directory, image, mask, reference,
                            max_side=4, polarity='background'))
            with Image.open(Path(directory) / evidence.CUTOUT_FILE) as saved:
                np.testing.assert_array_equal(np.asarray(saved), expected)
            self.assertFalse(json.loads((Path(directory) / evidence.REPORT_FILE).read_text())['cutout_downscaled'])

    def test_preview_write_failure_is_nonfatal_and_cleans_temporary_files(self):
        image, mask, _, reference = self.fixture()
        with TemporaryDirectory() as directory, patch.object(evidence.os, 'replace', side_effect=OSError('private/path')):
            self.assertFalse(evidence.save_reference_evidence(directory, image, mask, reference,
                             max_side=4, polarity='foreground'))
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_invalid_or_nonfinite_evidence_is_not_published(self):
        image, mask, _, reference = self.fixture()
        for size, alpha in [(0, mask), (4097, mask), (4, mask[:, :-1]), (4, mask * float('nan'))]:
            with self.subTest(size=size, shape=alpha.shape), TemporaryDirectory() as directory:
                self.assertFalse(evidence.save_reference_evidence(directory, image, alpha, reference,
                                 max_side=size, polarity='foreground'))
                self.assertEqual(list(Path(directory).iterdir()), [])

    def test_capture_is_forwarded_after_reference_zoom_at_largest_yaw_zero_input(self):
        """Execute the real prepare_textures body with CPU-only graphics stand-ins."""
        from dataclasses import dataclass
        @dataclass(frozen=True)
        class Plan:
            identity: str
            sample_size: int
            render_size: int
            matrices: tuple = ()
        @dataclass(frozen=True)
        class Views:
            plan: object
            masks: tuple = ()
        @dataclass(frozen=True)
        class Ref:
            identity: str
            rgba: object
            transform: dict
        tree = ast.parse((ROOT / 'native_ultratex/prepare_character05.py').read_text(encoding='utf-8'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'prepare_textures')
        from dataclasses import replace
        actual_refs = []
        def prepared(image, mask, first, policy, **kwargs):
            side = first.plan.sample_size
            actual = np.full((side, side, 4), 177, dtype=np.uint8)
            actual_refs.append(actual)
            return Ref('ref'+str(side), SimpleNamespace(read=lambda: actual), {'alignment': kwargs['alignment']})
        modules = {
            'utx_graphics.conditions': SimpleNamespace(prepare_reference=prepared),
            'utx_graphics.contracts': SimpleNamespace(RuntimePolicy=lambda *a, **k: object(),
                TextureSetup=lambda context, views, reference, policy: (views, reference)),
            'utx_graphics.geometry': SimpleNamespace(plan_views=lambda context, r, s, yaw: Plan(str(yaw), s, r),
                prepare_geometry=lambda *a, **k: (SimpleNamespace(vertices=[], geometry_id='geo'), {})),
            'utx_graphics.render': SimpleNamespace(render_gbuffers=lambda context, plan, policy: (Views(plan), {})),
            'utx_graphics.runtime': SimpleNamespace(Store=lambda p: SimpleNamespace(put=lambda value, identity: SimpleNamespace(read=lambda: value)),
                fingerprint=lambda *a: repr(a)),
        }
        namespace = dict(np=np, Image=Image, ImageOps=__import__('PIL.ImageOps', fromlist=['ImageOps']),
                         replace=replace, EDITABLE_TEXTURE_FIELDS={'387': ()}, load_static_mesh=lambda p: object(),
                         fitted_cameras=lambda *a, **k: (np.zeros((6, 4, 4)), 0))
        exec(compile(ast.Module(body=[function], type_ignores=[]), '<prepare_textures>', 'exec'), namespace)
        prompt = {'375': {'inputs': dict(normal_mode='auto_smooth', normal_view_resolution=4,
                  camera_fit='native_mesh_fit', mask_polarity='foreground', alignment='front', reference_zoom=1.5)},
                  '387': {'inputs': {}}, '358': {'inputs': dict(view_resolution=2, view_count=6)},
                  '364': {'inputs': dict(view_resolution=4, view_count=6)}}
        with TemporaryDirectory() as directory, patch.dict(sys.modules, modules), \
             patch.object(evidence, 'save_reference_evidence', return_value=True) as capture:
            path = Path(directory);source = path / 'source.png';Image.new('RGB', (3, 5), 'red').save(source)
            result = namespace['prepare_textures'](None, source, np.ones((5, 3)), path, prompt, preview_job=path)
            capture.assert_called_once()
            args, kwargs = capture.call_args
            self.assertIs(args[3], result['mr'][1])
            self.assertEqual(kwargs, dict(max_side=4, polarity='foreground'))
            self.assertEqual(args[3].transform['utx1_zoom'], 1.5)
            capture.reset_mock()
            without_evidence = namespace['prepare_textures'](None, source, np.ones((5, 3)), path, prompt)
            capture.assert_not_called()
            for task in ('albedo', 'mr'):
                self.assertEqual(result[task][0], without_evidence[task][0])
                self.assertEqual(result[task][1].transform, without_evidence[task][1].transform)
                np.testing.assert_array_equal(result[task][1].rgba.read(), without_evidence[task][1].rgba.read())
        runner = ast.parse((ROOT / 'native_ultratex/run_character05_texture.py').read_text(encoding='utf-8'))
        calls = [n for n in ast.walk(runner) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                 and n.func.id == 'prepare_textures']
        self.assertEqual(len(calls), 1)
        self.assertTrue(any(k.arg == 'preview_job' and isinstance(k.value, ast.Name)
                            and k.value.id == 'preview_job' for k in calls[0].keywords))


if __name__ == '__main__':
    unittest.main()
