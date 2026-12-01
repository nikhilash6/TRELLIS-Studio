"""CPU-only regression tests for generation worker ownership and file mappings."""

from contextlib import nullcontext
import gc
import importlib.util
import json
from mmap import mmap
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FixturePipeline:
    def stage(self, value):
        return value

    get_cond = sample_sparse_structure = sample_shape_slat = stage
    sample_shape_slat_cascade = sample_tex_slat = decode_and_cleanup = stage
    preprocess_image = stage


def load_worker(job):
    spec = importlib.util.spec_from_file_location('worker_memory_fixture', ROOT / 'worker.py')
    worker = importlib.util.module_from_spec(spec)
    with (patch.object(sys, 'argv', [str(spec.origin), str(job)]),
          patch.object(sys, 'path', list(sys.path)), patch.dict(os.environ), patch('os.chdir'),
          patch('gpu_runtime.configure_interactive_process'), patch('gpu_runtime.select_gpu')):
        spec.loader.exec_module(worker)
    return worker


class WorkerMemoryTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.job = self.root / 'job'
        self.job.mkdir()
        (self.job / 'settings.json').write_text(json.dumps({'resolution': 1024, 'preset': 'high_detail'}),
                                              encoding='utf-8')
        self.worker = load_worker(self.job)

    def test_restore_progress_and_conditioning_wrappers_after_failure(self):
        pipeline = FixturePipeline()
        pipeline.get_cond = lambda value: value + 1
        previous = vars(pipeline).copy()
        owner = weakref.ref(pipeline)
        seen = []
        torch = SimpleNamespace(manual_seed=seen.append)
        self.worker.status = lambda *event: seen.append(event)
        self.worker.options['texture_seed'] = 17

        with self.assertRaisesRegex(ValueError, 'sampling interrupted'):
            with self.worker.observe_sampling(pipeline, torch, save_conditioning=True):
                reference = SimpleNamespace(save=seen.append)
                self.assertIs(pipeline.preprocess_image(reference), reference)
                self.assertEqual(pipeline.get_cond(1), 2)
                self.assertEqual(pipeline.sample_tex_slat(3), 3)
                raise ValueError('sampling interrupted')

        self.assertEqual(vars(pipeline), previous)
        self.assertEqual(seen, [self.job / 'conditioning.png', ('running', 'Analysing image', 16),
                                ('running', 'Generating materials', 58), 17])
        del pipeline
        self.assertIsNone(owner())

    def test_1024_ownership_releases_sampling_models_before_decode(self):
        class Weight:
            pass

        pipeline = FixturePipeline()
        pipeline.image_cond_model = Weight()
        pipeline.image_cond_model.model = Weight()
        pipeline.models = {key: Weight() for key in (
            'sparse_structure_flow_model', 'shape_slat_flow_model_512', 'shape_slat_flow_model_1024',
            'tex_slat_flow_model_1024', 'sparse_structure_decoder', 'shape_slat_decoder', 'tex_slat_decoder',
        )}
        conditioners = [weakref.ref(pipeline.image_cond_model), weakref.ref(pipeline.image_cond_model.model)]
        with self.worker.observe_sampling(pipeline, None, save_conditioning=False):
            owners = self.worker.retire_sampling_owners(pipeline)
            self.assertEqual(set(pipeline.models), {'shape_slat_decoder', 'tex_slat_decoder'})
            self.assertTrue(all(ref() is None for ref in conditioners))
            self.assertTrue(all(ref() is not None for ref in owners))
        del pipeline
        gc.collect()
        self.assertTrue(all(ref() is None for ref in owners))

    def test_native_bounds_receive_a_file_backed_view(self):
        path = self.job / 'native.glb'
        document = {'asset': {'version': '2.0'}, 'meshes': [{}]}
        descriptor = json.dumps(document).encode()
        descriptor += b' ' * (-len(descriptor) % 4)
        payload = struct.pack('<9f', 0, 0, 0, 2, 0, 0, 0, 3, 1)

        def deposit(bin_length):
            content = (struct.pack('<II', len(descriptor), 0x4e4f534a) + descriptor
                       + struct.pack('<II', bin_length, 0x004e4942) + payload)
            path.write_bytes(struct.pack('<4sII', b'glTF', 2, len(content) + 12) + content)

        def bounds(data, binary):
            self.assertEqual(data, document)
            self.assertIsInstance(binary, memoryview)
            self.assertIsInstance(binary.obj, mmap)
            self.assertEqual(bytes(binary), payload)
            return (0, 0, 0), (2, 3, 1)

        with patch.dict(sys.modules, {'glb_data': SimpleNamespace(posed_bounds=bounds)}):
            deposit(len(payload))
            self.assertEqual(self.worker.native_document_bounds(path), (document, (0, 0, 0), (2, 3, 1)))
            deposit(len(payload) + 4)
            with self.assertRaisesRegex(ValueError, 'Truncated GLB chunk'):
                self.worker.native_document_bounds(path)

    def test_map_zipped_cache_and_keep_legacy_reader(self):
        source = self.root / ('e' * 32)
        source.mkdir()
        cache = source / 'raw_state.pt'

        def load(path, **options):
            self.assertEqual(path, cache)
            return options

        torch = SimpleNamespace(serialization=SimpleNamespace(safe_globals=lambda _: nullcontext()), load=load)
        cache.write_bytes(b'legacy cache fixture')
        self.assertEqual(self.worker.load_finishing_source(torch, source.name),
                         {'map_location': 'cpu', 'weights_only': True, 'mmap': False})
        with ZipFile(cache, 'w') as archive:
            archive.writestr('data.pkl', b'ZIP cache fixture')
        self.assertEqual(self.worker.load_finishing_source(torch, source.name),
                         {'map_location': 'cpu', 'weights_only': True, 'mmap': True})


if __name__ == '__main__':
    unittest.main()
