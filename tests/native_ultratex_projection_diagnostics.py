"""CPU projection numerics and opt-in allocator tracing; no GPU or checkpoint loading.

Run with the installed native runtime's Torch. The dependency-free runner/CFG
checks live in native_ultratex_memory.py and remain available without Torch.
"""
import ast
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
    from torch import nn
    from torch.nn import functional as F
except ModuleNotFoundError:
    torch = nn = F = None


SOURCE = Path(__file__).resolve().parents[1] / 'native_ultratex/native_ultratex_models.py'


def definitions():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    names = {'ProjectionMemoryTrace', 'PackedLinear', 'load_klein_gguf'}
    nodes = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    assert {node.name for node in nodes} == names
    namespace = dict(torch=torch, nn=nn, F=F, json=json, perf_counter=perf_counter)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return namespace


class Weight:
    def __init__(self, value):
        self.value, self.shape = value, tuple(value.shape)

    def read(self, device, dtype):
        return self.value.clone().to(device=device, dtype=dtype)


@unittest.skipUnless(torch is not None, 'Requires the existing native runtime Torch; installs nothing.')
class ProjectionDiagnostics(unittest.TestCase):
    def setUp(self):
        self.namespace = definitions()
        self.Linear = self.namespace['PackedLinear']
        self.Trace = self.namespace['ProjectionMemoryTrace']
        self.weight = torch.arange(35, device='cpu', dtype=torch.float32).reshape(7, 5) / 17
        self.bias = torch.arange(7, device='cpu', dtype=torch.float32) / 13
        self.values = torch.arange(130, device='cpu', dtype=torch.float32).reshape(2, 13, 5) / 31
        self.adapter = (torch.arange(14, device='cpu', dtype=torch.float32).reshape(7, 2) / 19,
                        torch.arange(10, device='cpu', dtype=torch.float32).reshape(2, 5) / 23, .25)

    def linear(self, chunk, observer=None):
        return self.Linear(Weight(self.weight), Weight(self.bias), self.adapter, chunk, observer=observer)

    def test_default_has_no_observer_hooks_or_allocator_reads(self):
        layer = self.linear(4)
        self.assertIsNone(layer.observer)
        self.assertFalse(layer._forward_hooks or layer._forward_pre_hooks)
        with patch.object(torch.cuda, 'memory_allocated', side_effect=AssertionError('Default allocator read')), \
             patch.object(torch.cuda, 'memory_reserved', side_effect=AssertionError('Default allocator read')), \
             patch.object(torch.cuda, 'max_memory_allocated', side_effect=AssertionError('Default peak read')), \
             patch.object(torch.cuda, 'max_memory_reserved', side_effect=AssertionError('Default peak read')), \
             patch.object(torch.cuda, 'synchronize', side_effect=AssertionError('CUDA synchronization')):
            with torch.inference_mode():
                result = layer(self.values)
        expected = F.linear(self.values, self.weight + self.adapter[2] * (self.adapter[0] @ self.adapter[1]), self.bias)
        torch.testing.assert_close(result, expected)

    def test_observer_preserves_dense_chunked_bias_and_lora_outputs(self):
        for dtype, chunk in ((dtype, chunk) for dtype in (torch.float32, torch.bfloat16) for chunk in (0, 4, 1024, 4096)):
            lines = []
            trace = self.Trace(lines.append, significant_bytes=0)
            observer = trace.observer('albedo.test_projection', self.weight.shape, chunk)
            layer = self.linear(chunk, observer)
            values = self.values.to(dtype=dtype)
            if chunk == 1024:
                values = torch.arange(1030 * 5, device='cpu', dtype=torch.float32).reshape(1, 1030, 5).to(dtype=dtype) / 31
            with patch.object(torch.cuda, 'memory_allocated', return_value=100), \
                 patch.object(torch.cuda, 'memory_reserved', return_value=400), \
                 patch.object(torch.cuda, 'max_memory_allocated', return_value=200), \
                 patch.object(torch.cuda, 'max_memory_reserved', return_value=500), \
                 patch.object(torch.cuda, 'synchronize', side_effect=AssertionError('CUDA synchronization')), \
                 patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('Tensor CPU transfer')), \
                 torch.inference_mode():
                plain = self.linear(chunk)(values)
                observed = layer(values)
            torch.testing.assert_close(observed, plain, rtol=0, atol=0)
            events = [json.loads(line.removeprefix('ULTRATEX_MEMORY ')) for line in lines]
            self.assertEqual([event['phase'] for event in events],
                             ['before_materialize', 'after_materialize', 'before_projection', 'after_projection'])
            for event in events:
                self.assertEqual(event['module'], 'albedo.test_projection')
                self.assertEqual(event['input_shape'], list(values.shape))
                self.assertEqual(event['weight_shape'], [7, 5])
                self.assertEqual(event['output_shape'], [*values.shape[:-1], 7])
                self.assertEqual(event['cached_bytes'], 300)
                self.assertEqual(event['token_chunk'], chunk)

    def test_high_water_filter_is_shared_bounded_and_prints_no_tensor_contents(self):
        lines, counters = [], dict(allocated=100, reserved=500, peak_allocated=200, peak_reserved=500)
        trace = self.Trace(lines.append, significant_bytes=256, max_points=2)
        first = trace.observer('albedo.first', (7, 5), 1024)
        second = trace.observer('albedo.second', (7, 5), 1024)
        with patch.object(torch.cuda, 'memory_allocated', side_effect=lambda _: counters['allocated']), \
             patch.object(torch.cuda, 'memory_reserved', side_effect=lambda _: counters['reserved']), \
             patch.object(torch.cuda, 'max_memory_allocated', side_effect=lambda _: counters['peak_allocated']), \
             patch.object(torch.cuda, 'max_memory_reserved', side_effect=lambda _: counters['peak_reserved']), \
             patch.object(torch.cuda, 'synchronize', side_effect=AssertionError('CUDA synchronization')), \
             patch.object(torch.Tensor, 'cpu', side_effect=AssertionError('Tensor CPU transfer')):
            first('before_materialize', self.values)
            counters.update(allocated=200, reserved=600, peak_allocated=200, peak_reserved=600)
            second('after_materialize', self.values)
            self.assertEqual(len(lines), 1)
            counters.update(allocated=450, reserved=900, peak_allocated=500, peak_reserved=900)
            second('after_projection', self.values)
            counters.update(allocated=800, reserved=1300, peak_allocated=800, peak_reserved=1300)
            for _ in range(10):
                first('after_projection', self.values)
        events = [json.loads(line.removeprefix('ULTRATEX_MEMORY ')) for line in lines]
        self.assertEqual(len(events), 3)
        self.assertEqual(events[1]['module'], 'albedo.second')
        self.assertEqual(events[2], dict(event='point_limit', points=2))
        self.assertEqual(trace.points, 2)
        self.assertNotIn('tensor(', ''.join(lines))

    def test_loader_attaches_only_explicit_instance_observers_with_module_labels(self):
        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = nn.Linear(5, 7, bias=False)

        tensors = [SimpleNamespace(name='projection.weight', value=self.weight)]
        self.namespace.update(GGUFReader=lambda _: SimpleNamespace(tensors=tensors),
                              PackedTensor=lambda tensor, _: Weight(tensor.value), load_lora=lambda _: {})
        source = SimpleNamespace(Flux2=lambda _: Tiny(), Klein9BParams=lambda: None)
        assets = SimpleNamespace(backbone='fixture', adapter=lambda _: 'fixture')
        load = self.namespace['load_klein_gguf']
        plain = load(assets, source, None, 'albedo', device='cpu', dtype=torch.float32, token_chunk=1024)
        self.assertIsNone(plain.projection.observer)
        calls = []
        observer = lambda *_: None
        trace = SimpleNamespace(observer=lambda *args: calls.append(args) or observer)
        traced = load(assets, source, None, 'albedo', device='cpu', dtype=torch.float32,
                      token_chunk=1024, memory_trace=trace)
        self.assertEqual(calls, [('albedo.projection', (7, 5), 1024)])
        self.assertIs(traced.projection.observer, observer)
        self.assertFalse(traced.projection._forward_hooks or traced.projection._forward_pre_hooks)


if __name__ == '__main__':
    unittest.main()
