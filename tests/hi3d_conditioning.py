"""CPU tensor bits, nested metadata, corruption and bounded conditioning transport."""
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
import hi3d_conditioning as transport
try:
    import torch
except ImportError:
    torch = None


class LazyImport(unittest.TestCase):
    def test_import_needs_no_numerical_libraries(self):
        code = "import sys;sys.path.insert(0,sys.argv[1]);import hi3d_conditioning;assert 'numpy' not in sys.modules and 'torch' not in sys.modules"
        subprocess.run([sys.executable, '-S', '-B', '-c', code, str(ROOT)], check=True, timeout=10)


@unittest.skipIf(torch is None, 'Requires the existing CPU-capable Torch runtime')
class Conditioning(unittest.TestCase):
    def test_fp16_fp32_bf16_and_nested_metadata_are_bit_exact(self):
        with TemporaryDirectory() as directory:
            bf16 = torch.tensor([-0., .125, float('nan')], dtype=torch.bfloat16)
            f32 = torch.arange(24, dtype=torch.float32).reshape(1, 3, 8)[..., ::2]
            positive = [[f32, {'pooled_output': torch.tensor([[.123, -.456]], dtype=torch.float16),
                              'extra': (bf16, {'bool': True, 'none': None, 'integer': 42, 'float': .25, 'text': 'fixture'})}]]
            negative = [[bf16, {'shared': f32, 'empty': torch.empty((0, 3)), 'scalar': torch.tensor(-0.)}]]
            transport.save_conditioning(positive, negative, directory)
            restored, negative_restored = transport.load_conditioning(directory)
            for before, after in ((f32, restored[0][0]), (bf16, negative_restored[0][0]),
                                  (positive[0][1]['pooled_output'], restored[0][1]['pooled_output']),
                                  (negative[0][1]['scalar'], negative_restored[0][1]['scalar'])):
                self.assertEqual(before.dtype, after.dtype)
                self.assertEqual(before.shape, after.shape)
                self.assertEqual(before.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes(),
                                 after.reshape(-1).view(torch.uint8).numpy().tobytes())
            del after
            self.assertIsInstance(restored[0][1]['extra'], tuple)
            self.assertEqual(restored[0][1]['extra'][1], positive[0][1]['extra'][1])
            self.assertIs(restored[0][0], negative_restored[0][1]['shared'])
            self.assertIs(restored[0][1]['extra'][0], negative_restored[0][0])
            self.assertEqual(negative_restored[0][1]['empty'].shape, (0, 3))
            del restored, negative_restored

    def test_cow_mutations_cannot_change_checkpoint_or_original(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            source = torch.tensor([[.1, .2]], dtype=torch.bfloat16)
            transport.save_conditioning([[source, {}]], [[source, {}]], folder)
            original = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
            positive, negative = transport.load_conditioning(folder)
            positive[0][0].fill_(9)
            self.assertEqual(float(source[0, 0]), float(torch.tensor(.1, dtype=torch.bfloat16)))
            self.assertEqual({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}, original)
            del positive, negative

    def test_unsupported_metadata_and_budget_fail_atomically(self):
        for value in (float('nan'), object(), {1: 'non-string key'}, {'invalid': set()}, [[[[[]]]]]):
            with self.subTest(value=type(value).__name__), TemporaryDirectory() as directory:
                if isinstance(value, list):
                    with patch.object(transport, 'MAX_ARRAY_BYTES', 1), self.assertRaises(ValueError):
                        transport.save_conditioning(torch.ones(2), value, directory)
                else:
                    with self.assertRaises(ValueError): transport.save_conditioning(torch.ones(2), value, directory)
                self.assertFalse(list(Path(directory).iterdir()))

    def test_hash_paths_headers_metadata_and_totals_are_checked(self):
        for kind in ('hash', 'path', 'shape', 'dtype', 'header', 'total', 'metadata', 'extra'):
            with self.subTest(kind=kind), TemporaryDirectory() as directory:
                folder = Path(directory)
                transport.save_conditioning(torch.ones((2, 3)), None, folder)
                path = folder / 'manifest.json'
                manifest = json.loads(path.read_text(encoding='utf-8'))
                row = manifest['tensors'][0]
                if kind == 'hash': row['sha256'] = '0'*64
                elif kind == 'path': row['file'] = '../tensor-0000.npy'
                elif kind == 'shape': row['shape'] = [9999999999999]
                elif kind == 'dtype': row['dtype'] = 'object'
                elif kind == 'header':
                    import numpy as np
                    array = folder / row['file']
                    np.save(array, np.zeros(24, dtype=np.int8), allow_pickle=False)
                    row['sha256'] = hashlib.sha256(array.read_bytes()).hexdigest()
                elif kind == 'total': manifest['data_bytes'] += 1
                elif kind == 'metadata': manifest['negative'] = {'type': 'tensor', 'index': -1}
                elif kind == 'extra': (folder / 'unknown.npy').write_bytes(b'extra')
                path.write_text(json.dumps(manifest), encoding='utf-8')
                with self.assertRaises(ValueError): transport.load_conditioning(folder)

    def test_existing_checkpoint_is_not_overwritten(self):
        with TemporaryDirectory() as directory:
            transport.save_conditioning([], {}, directory)
            path = Path(directory) / 'manifest.json'
            before = path.read_bytes()
            with self.assertRaises(ValueError): transport.save_conditioning(None, None, directory)
            self.assertEqual(path.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
