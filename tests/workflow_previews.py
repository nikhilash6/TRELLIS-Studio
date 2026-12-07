"""CPU-only catalogue contracts for actual saved workflow images."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import workflow_previews as previews


class WorkflowPreviewTests(unittest.TestCase):
    def test_hi3d_catalogue_maps_only_real_operators_and_existing_files(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            self.assertEqual(previews.hi3d_available_previews(folder, 'hi3d_comfy_1536'), [])
            for entry in previews.HI3D_PREVIEWS:
                (folder / entry['file']).write_bytes(b'complete fixture image')
            actual = previews.hi3d_available_previews(folder, 'hi3d_comfy_1536')
            self.assertEqual(actual, [item for item in previews.HI3D_PREVIEWS if item['stage'] != '335'])
            self.assertIn('335', [item['stage'] for item in previews.hi3d_available_previews(folder, 'hi3d_comfy_lowpoly_1024')])
            self.assertEqual({entry['stage'] for entry in actual},
                             {'5', '39', '33', '44', '48', '52', '337', '374', '375', '358', '364', '377'})
            for entry in actual:
                self.assertIn(entry['file'], previews.FILES)
                self.assertNotIn(entry['stage'], ('386', 'export', 'reference'))
            self.assertNotIn('52', {entry['stage'] for entry in
                                   previews.hi3d_available_previews(folder, 'hi3d_comfy_1024')})
            self.assertEqual(previews.hi3d_available_previews(folder, 'high_detail_native'), [])

    def test_partial_failed_jobs_do_not_require_final_output_or_infer_readiness(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / 'status.json').write_text('{"state":"error","progress":60}')
            (folder / 'workflow-hi3d-1024.png').write_bytes(b'saved geometry fixture')
            (folder / 'workflow-hi3d-uv.png.tmp').write_bytes(b'incomplete UV fixture')
            result = previews.hi3d_available_previews(folder, 'hi3d_comfy_1536')
            self.assertEqual([(item['stage'], item['file']) for item in result],
                             [('48', 'workflow-hi3d-1024.png')])
            self.assertFalse((folder / 'model.glb').exists())
            with patch.object(Path, 'is_symlink', return_value=True):
                self.assertEqual(previews.hi3d_available_previews(folder, 'hi3d_comfy_1536'), [])

    def test_existing_workflows_keep_their_catalogue_and_shared_texture_mapping(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for filename in previews.FILES:
                (folder / filename).write_bytes(b'fixture image')
            self.assertEqual(previews.available_previews(folder), list(previews.PREVIEWS))
            legacy = next(entry for entry in previews.available_previews(folder)
                          if entry['file'] == previews.BASE_COLOR_FILE)
            hi3d = next(entry for entry in previews.hi3d_available_previews(folder, 'hi3d_comfy_1024')
                        if entry['file'] == previews.BASE_COLOR_FILE)
            self.assertEqual(legacy['stage'], 'texture')
            self.assertEqual(hi3d['stage'], '377')
            self.assertEqual(len(previews.FILES), len(set(previews.FILES)))


if __name__ == '__main__':
    unittest.main()
