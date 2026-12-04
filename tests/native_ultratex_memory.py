"""Check UltraTex component ownership and interactive CPU limits without CUDA or checkpoints."""

import ast
import json
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import sys
import unittest
from unittest.mock import patch
import weakref


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'native_ultratex' / 'run_character05_texture.py'


def runner_functions(namespace):
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    names = {'_interactive_cpu_budget', 'runtime_ops', '_vae_phase', 'run_character05_texture'}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    namespace.update(contextmanager=contextmanager, ExitStack=ExitStack, os=os)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(SOURCE), 'exec'), namespace)
    return SimpleNamespace(**{name: namespace[name] for name in names})


class Component:
    def __init__(self, name, events):
        self.name, self.events, self.device = name, events, 'cpu'

    def to(self, device):
        self.device = device
        self.events.append((self.name, device))
        return self


class Value:
    def cpu(self):
        return self


class MemoryPhases(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.vae = SimpleNamespace(**{name: Component(name, self.events) for name in ('encoder', 'decoder', 'bn')})
        cuda = SimpleNamespace(empty_cache=lambda: self.events.append(('cache', 'released')),
                               is_available=lambda: True, init=lambda: None, reset_peak_memory_stats=lambda _: None,
                               max_memory_allocated=lambda _: 10, max_memory_reserved=lambda _: 20)
        self.namespace = dict(torch=SimpleNamespace(cuda=cuda, device=lambda _: 'cuda:0', bfloat16='bf16', float32='fp32'))
        self.runner = runner_functions(self.namespace)

    def test_only_active_half_is_resident_and_free_blocks_retire_first(self):
        for phase in ('encode', 'sample', 'decode', 'sample', 'encode'):
            self.events.clear()
            self.runner._vae_phase(self.vae, phase, 'cuda:0')
            active = {name for name in ('encoder', 'decoder', 'bn') if getattr(self.vae, name).device == 'cuda:0'}
            self.assertEqual(active, {'encoder', 'bn'} if phase == 'encode' else {'decoder', 'bn'} if phase == 'decode' else set())
            release = self.events.index(('cache', 'released'))
            self.assertTrue(all(device == 'cpu' for _, device in self.events[:release]))
            self.assertTrue(all(device == 'cuda:0' for _, device in self.events[release + 1:]))
        before = list(self.events)
        with self.assertRaises(ValueError):
            self.runner._vae_phase(self.vae, 'unknown', 'cuda:0')
        self.assertEqual(self.events, before)

    def test_passes_keep_recipe_and_drop_old_conditions_and_branch_before_next_encode(self):
        old_conditions, old_values, branches, seen = [], [], [], []
        previews = []
        passes = [SimpleNamespace(task=task, yaw=yaw, use_reprojected_init=False, lora_strength=1,
                                  sparse_retention=.8, seed=42, steps=20)
                  for task, yaw in [('albedo', 0), ('albedo', 45), ('mr', 0), ('mr', 45)]]

        def encode(*args):
            self.assertEqual([self.vae.encoder.device, self.vae.decoder.device, self.vae.bn.device], ['cuda:0', 'cpu', 'cuda:0'])
            self.assertTrue(all(ref() is None for ref in old_conditions))
            self.assertTrue(all(ref() is None for ref in old_values))
            if len(seen) == 2:
                self.assertIsNone(branches[0]())
            value = Value()
            old_conditions.append(weakref.ref(value))
            return value

        def load_flux(*args, **kwargs):
            value = Value()
            branches.append(weakref.ref(value))
            return value

        def sample(model, pack, text, negative, view_pass, **kwargs):
            self.assertEqual([self.vae.encoder.device, self.vae.decoder.device, self.vae.bn.device], ['cpu'] * 3)
            seen.append((view_pass.task, view_pass.yaw, view_pass.seed, view_pass.steps))
            value = Value()
            old_values.append(weakref.ref(value))
            return value

        def decode(*args):
            self.assertEqual([self.vae.encoder.device, self.vae.decoder.device, self.vae.bn.device], ['cpu', 'cuda:0', 'cuda:0'])
            return SimpleNamespace(plan=SimpleNamespace(active_indices=tuple(range(6))), view_pass=args[-2])

        def capture(path, view_set):
            self.assertEqual([self.vae.encoder.device, self.vae.decoder.device, self.vae.bn.device], ['cpu'] * 3)
            previews.append((path, view_set.view_pass.task, view_set.view_pass.yaw))

        def load_vae(*args, **kwargs):
            self.assertEqual(kwargs, dict(device='cpu', dtype='bf16'))
            return self.vae

        def bake(*args, **kwargs):
            self.assertTrue(all(ref() is None for ref in branches + old_conditions + old_values))
            self.assertEqual([self.vae.encoder.device, self.vae.decoder.device, self.vae.bn.device], ['cpu'] * 3)
            return {}, None, {}

        modules = {
            'workflow_previews': SimpleNamespace(save_ultratex_view_previews=capture),
            'utx_graphics': SimpleNamespace(),
            'utx_graphics.conditions': SimpleNamespace(build_tokens=lambda c, r: (SimpleNamespace(conditions=c), None)),
            'utx_graphics.contracts': SimpleNamespace(ViewCollection=tuple),
            'utx_graphics.fastbake': SimpleNamespace(bake_surface_maps=bake),
        }
        prompt = {'357': {'inputs': {'text': 'same'}}, '376': {'inputs': {'text': 'same'}},
                  '377': {'inputs': {'texture_size': 2048, 'completion': 'surface_fill'}},
                  '384': {'inputs': {}}, '387': {'inputs': {'max_vram_mb': 0}}}
        setup = SimpleNamespace(gbuffers=(object(), object()), runtime=SimpleNamespace(token_chunk=4096))
        from hashlib import file_digest
        self.namespace.update(Path=Path, perf_counter=lambda: 1., file_digest=file_digest,
            load_texture_recipe=lambda _: prompt, character05_passes=lambda _: passes,
            TextureAssets=lambda p: SimpleNamespace(root=p), verify_model_assets=lambda _: {},
            selected_sources=lambda: (None, SimpleNamespace(), None), NATIVE_RUNTIME=ROOT,
            runtime_ops=lambda _: nullcontext(), prepare_textures=lambda *a: {'albedo': setup, 'mr': setup},
            check_cancel=lambda _: None, text_prompt_tokens=lambda *a: None,
            load_qwen_text=lambda *a, **k: (None, None), encode_qwen_clip=lambda *a, **k: Value(),
            load_flux_texture_vae=load_vae, encode_conditions=encode, load_klein_gguf=load_flux,
            sampling_budget=lambda *a: None, UltraTexAttention=lambda _: None, sample_pass=sample,
            decode_views=decode, assert_native_imports=lambda: None, texture_bake_options=lambda _: {},
            write_texture_copy=lambda source, output, *a: output.write_bytes(b'final'))
        with TemporaryDirectory() as directory, patch.dict(sys.modules, modules):
            folder = Path(directory)
            source, reference, output = (folder / name for name in ('mesh.glb', 'input.png', 'final.glb'))
            source.write_bytes(b'geometry')
            reference.write_bytes(b'image')
            result = self.runner.run_character05_texture(source, reference, None, output, folder / 'scratch',
                                                        assets=folder, preview_job=folder)
            self.assertEqual(output.read_bytes(), b'final')
            self.assertEqual(previews, [(folder.resolve(), 'albedo', 0), (folder.resolve(), 'mr', 0)])
        self.assertEqual(seen, [(p.task, p.yaw, 42, 20) for p in passes])
        self.assertEqual(result['view_counts'], dict(albedo=12, mr=12))


class InteractiveCpuBudget(unittest.TestCase):
    def setUp(self):
        self.configure = lambda: None
        self.workers = lambda: 1 if os.environ.get('UTX_CPU_PARALLEL') == '0' else 24
        self.interrupt = lambda: None
        self.choose_device = lambda: None
        self.cpu = SimpleNamespace(configure_cpu=self.configure, parallel_workers=self.workers)
        self.pools = {'torch_openmp': 8, 'numpy_blas': 24}
        self.thread_count = SimpleNamespace(value=8)

        @contextmanager
        def pool_limits(limits):
            previous = self.pools.copy()
            self.pools.update(dict.fromkeys(previous, limits))
            try:
                yield
            finally:
                self.pools.update(previous)

        def pool_info():
            return [dict(prefix=name, internal_api='test', num_threads=count)
                    for name, count in self.pools.items()]

        self.graphics = SimpleNamespace(cpu=self.cpu)
        for name in ('bake', 'conditions', 'guidance', 'render', 'runtime'):
            setattr(self.graphics, name, SimpleNamespace(interrupt=self.interrupt))
        self.graphics.fastbake = SimpleNamespace(_interrupt=self.interrupt, choose_device=self.choose_device)
        modules = {'utx_graphics': self.graphics,
                   'threadpoolctl': SimpleNamespace(threadpool_info=pool_info, threadpool_limits=pool_limits)}
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch.object(os, 'process_cpu_count', return_value=24, create=True))
        torch = SimpleNamespace(get_num_threads=lambda: self.thread_count.value,
                                set_num_threads=lambda count: setattr(self.thread_count, 'value', count))
        self.runner = runner_functions(dict(torch=torch))

    def test_interactive_limits_all_cpu_paths_and_restores_after_error(self):
        environment = {'TRELLIS_INTERACTIVE_COMPUTE': '1', 'OMP_NUM_THREADS': '8'}
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(InterruptedError, 'bake stopped'):
                with self.runner.runtime_ops(None):
                    self.assertEqual(os.environ['OMP_NUM_THREADS'], '4')
                    self.assertEqual(os.environ['OPENBLAS_NUM_THREADS'], '4')
                    self.assertEqual(self.thread_count.value, 4)
                    self.assertEqual(self.cpu.parallel_workers(), 4)
                    with patch.dict(os.environ, {'UTX_CPU_PARALLEL': '0'}):
                        self.assertEqual(self.cpu.parallel_workers(), 1)
                    self.pools['scipy_blas'] = 16
                    receipt = self.cpu.configure_cpu()
                    self.assertEqual(receipt['logical_processors'], 24)
                    self.assertEqual(receipt['torch_threads'], 4)
                    self.assertEqual(receipt['native_pools'],
                                     [dict(prefix=name, internal_api='test', num_threads=4) for name in self.pools])
                    self.assertIsNot(self.graphics.bake.interrupt, self.interrupt)
                    raise InterruptedError('bake stopped')
            self.assertEqual(dict(os.environ), environment)
        self.assertEqual(self.thread_count.value, 8)
        self.assertEqual(self.pools, {'torch_openmp': 8, 'numpy_blas': 24, 'scipy_blas': 16})
        self.assertIs(self.cpu.configure_cpu, self.configure)
        self.assertIs(self.cpu.parallel_workers, self.workers)
        self.assertIs(self.graphics.bake.interrupt, self.interrupt)
        self.assertIs(self.graphics.fastbake._interrupt, self.interrupt)
        self.assertIs(self.graphics.fastbake.choose_device, self.choose_device)

    def test_normal_mode_keeps_the_original_cpu_settings(self):
        environment = {'TRELLIS_INTERACTIVE_COMPUTE': '0', 'OMP_NUM_THREADS': '8'}
        with patch.dict(os.environ, environment, clear=True):
            with self.runner.runtime_ops(None):
                self.assertIs(self.cpu.configure_cpu, self.configure)
                self.assertIs(self.cpu.parallel_workers, self.workers)
                self.assertEqual(self.cpu.parallel_workers(), 24)
                self.assertEqual(self.thread_count.value, 8)
                self.assertEqual(self.pools, {'torch_openmp': 8, 'numpy_blas': 24})
                self.assertEqual(dict(os.environ), environment)


class SharedDependencyPaths(unittest.TestCase):
    def test_shared_directories_resolve_to_configured_paths_and_keep_version_checks(self):
        sys.path.insert(0, str(ROOT))
        from native_ultratex.dependencies import dependency_paths, geometry_paths

        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            root, shared = base / 'studio', base / 'shared-packages'
            support, deps = shared / 'support-deps', shared / 'deps'
            support.mkdir(parents=True)
            deps.mkdir()
            link = root / 'runtime/native-pixal3d/packages'
            link.parent.mkdir(parents=True)
            try:
                link.symlink_to(shared, target_is_directory=True)
            except OSError:
                self.skipTest('Directory symlink creation needs additional privileges on this host.')
            (root / 'config').mkdir()
            (root / 'config/native-pixal3d.json').write_text(json.dumps(
                {'dependencies': [str(support.resolve()), str(deps.resolve())]}), encoding='utf-8')
            (root / 'installer').mkdir()
            (root / 'installer/requirements-native-ultratex.txt').write_text('fixture-package==1.0\n')
            metadata = support / 'fixture_package-1.0.dist-info'
            metadata.mkdir()
            (metadata / 'METADATA').write_text('Metadata-Version: 2.1\nName: fixture-package\nVersion: 1.0\n')
            expected = (link / 'support-deps', link / 'deps')
            self.assertEqual(geometry_paths(root), expected)
            self.assertEqual(dependency_paths(root), expected)
            (metadata / 'METADATA').write_text('Metadata-Version: 2.1\nName: fixture-package\nVersion: 0.9\n')
            with self.assertRaises(RuntimeError):
                dependency_paths(root)


if __name__ == '__main__':
    unittest.main()
