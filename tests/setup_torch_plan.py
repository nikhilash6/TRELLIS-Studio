"""Linux PyTorch plan selection and per-plan CUDA builds; stdlib only, no install and no GPU."""
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import MagicMock, patch
import importlib.util
import io
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('studio_setup', ROOT / 'installer/setup.py')
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)
import gpu_runtime

NEW_PLAN = 'torch213-cu130-linux'
DEFAULT_PLAN_ID = 'torch28-cu128-linux'
ENGINE_SETUP = (
    b"from setuptools import setup\n"
    b"import os\n"
    b"flags = [\n"
    b"    '-std=c++17',\n"
    b"    '-gencode=arch=compute_61,code=sm_61',\n"
    b"    '-gencode=arch=compute_75,code=sm_75',\n"
    b"]\n"
    b"os.environ['TORCH_CUDA_ARCH_LIST'] = '6.1;7.5;8.6;8.9;9.0'\n"
)
CHECKOUT_SETUP = (
    b"from setuptools import setup\n"
    b"flags = [\n"
    b"    '-std=c++17',\n"
    b"    '-gencode=arch=compute_61,code=sm_61',\n"
    b"]\n"
)
PATCHED = {
    'cxx_standard': '20',
    'drop_pascal': True,
    'build_extensions': [
        {'name': 'cumesh', 'git': 'x', 'commit': 'y'},
        {'name': 'o_voxel', 'path': 'engine/o-voxel'},
    ],
}
DEFAULT = {'build_extensions': PATCHED['build_extensions']}


def fake_checkout(git, commit, dest):
    """Stands in for pinned_checkout: a fresh checkout of the pinned source."""
    Path(dest).mkdir(parents=True, exist_ok=True)
    (Path(dest) / 'setup.py').write_bytes(CHECKOUT_SETUP)


def run_build(root, plan, plan_id):
    """Run build_linux_extensions with every external step mocked; return the pip mock."""
    run = MagicMock()
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {'CUDA_HOME': str(root / 'cuda'), 'TORCH_CUDA_ARCH_LIST': '6.1;7.5;8.6'}))
        stack.enter_context(patch.object(setup, 'ROOT', root))
        stack.enter_context(patch.object(setup, 'run', run))
        stack.enter_context(patch.object(setup, 'select_gpu', MagicMock()))
        stack.enter_context(patch.object(setup.subprocess, 'check_output', return_value='12.0\n'))
        stack.enter_context(patch.object(setup, 'pinned_checkout', side_effect=fake_checkout))
        stack.enter_context(redirect_stdout(io.StringIO()))
        setup.build_linux_extensions(Path('uv'), Path('python'), plan, plan_id)
    return run


class PlanSelectionTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='torch-plan-select-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'installer').mkdir()
        (self.root / 'installer/gpu-runtime-profiles.json').write_bytes((ROOT / 'installer/gpu-runtime-profiles.json').read_bytes())
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop('TRELLIS_TORCH_PLAN', None)

    def select(self, capability='12.0', driver='580.95'):
        # Plan selection is Linux-only for these plans; the Windows check reads os.name at call time.
        with patch.object(gpu_runtime.os, 'name', 'posix'):
            return gpu_runtime.windows_package_plan(capability, driver, self.root)

    def test_environment_selects_new_plan(self):
        os.environ['TRELLIS_TORCH_PLAN'] = NEW_PLAN
        profile, plan_id, plan = self.select()
        self.assertEqual((profile, plan_id), ('blackwell', NEW_PLAN))
        self.assertEqual(plan['cxx_standard'], '20')

    def test_default_returns_standard_linux_plan(self):
        os.environ['TRELLIS_TORCH_PLAN'] = 'default'
        self.assertEqual(self.select()[1], DEFAULT_PLAN_ID)

    def test_no_environment_and_no_saved_plan_uses_standard_plan(self):
        self.assertEqual(self.select()[1], DEFAULT_PLAN_ID)

    def test_saved_plan_used_when_environment_unset(self):
        (self.root / 'config').mkdir()
        (self.root / 'config/runtime.json').write_text(json.dumps({'torch_plan': NEW_PLAN}), encoding='utf-8')
        self.assertEqual(self.select()[1], NEW_PLAN)

    def test_environment_overrides_saved_plan(self):
        (self.root / 'config').mkdir()
        (self.root / 'config/runtime.json').write_text(json.dumps({'torch_plan': NEW_PLAN}), encoding='utf-8')
        os.environ['TRELLIS_TORCH_PLAN'] = 'default'
        self.assertEqual(self.select()[1], DEFAULT_PLAN_ID)

    def test_unknown_plan_raises(self):
        os.environ['TRELLIS_TORCH_PLAN'] = 'torch999-linux'
        with self.assertRaisesRegex(RuntimeError, 'Unknown'):
            self.select()

    def test_new_plan_refuses_pascal(self):
        os.environ['TRELLIS_TORCH_PLAN'] = NEW_PLAN
        with self.assertRaisesRegex(RuntimeError, 'No Linux GPU package plan for CUDA capability 6.1'):
            self.select('6.1', '580.95')

    def test_named_standard_plan_cannot_bypass_pascal_refusal(self):
        os.environ['TRELLIS_TORCH_PLAN'] = 'torch28-cu128-linux'
        with self.assertRaisesRegex(RuntimeError, 'No Linux GPU package plan for CUDA capability 6.1'):
            self.select('6.1', '580.95')

    def test_saved_standard_plan_cannot_bypass_pascal_refusal(self):
        (self.root / 'config').mkdir()
        (self.root / 'config/runtime.json').write_text(json.dumps({'torch_plan': 'torch28-cu128-linux'}), encoding='utf-8')
        with self.assertRaisesRegex(RuntimeError, 'No Linux GPU package plan for CUDA capability 6.1'):
            self.select('6.1', '580.95')

    def test_named_windows_plan_cannot_bypass_pascal_refusal(self):
        os.environ['TRELLIS_TORCH_PLAN'] = 'torch28-cu128'
        with patch.object(gpu_runtime.os, 'name', 'nt'), self.assertRaisesRegex(RuntimeError, 'No Windows GPU package plan for CUDA capability 6.1'):
            gpu_runtime.windows_package_plan('6.1', '580.95', self.root)

    def test_unlisted_capability_raises_clear_error(self):
        os.environ['TRELLIS_TORCH_PLAN'] = NEW_PLAN
        with self.assertRaisesRegex(RuntimeError, 'No Linux GPU package plan for CUDA capability 9.0'):
            self.select('9.0', '580.95')

    def test_new_plan_refuses_old_driver(self):
        os.environ['TRELLIS_TORCH_PLAN'] = NEW_PLAN
        with self.assertRaisesRegex(RuntimeError, 'Update'):
            self.select('12.0', '570.10')

    def test_linux_plan_is_refused_on_windows(self):
        os.environ['TRELLIS_TORCH_PLAN'] = NEW_PLAN
        with patch.object(gpu_runtime.os, 'name', 'nt'), self.assertRaises(RuntimeError) as raised:
            gpu_runtime.windows_package_plan('12.0', '580.95', self.root)
        self.assertIn('is a Linux package plan', str(raised.exception))
        self.assertIn('not available on Windows', str(raised.exception))


class PerPlanBuildTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='torch-plan-build-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / 'engine/o-voxel').mkdir(parents=True)
        (self.root / 'engine/o-voxel/setup.py').write_bytes(ENGINE_SETUP)
        (self.root / 'cuda/bin').mkdir(parents=True)
        (self.root / 'cuda/bin/nvcc').write_bytes(b'')

    def engine_setup(self):
        return (self.root / 'engine/o-voxel/setup.py').read_bytes()

    def test_patched_plan_builds_copies(self):
        run = run_build(self.root, PATCHED, NEW_PLAN)
        self.assertEqual(self.engine_setup(), ENGINE_SETUP)
        build_dir = self.root / '.build' / NEW_PLAN
        o_voxel = (build_dir / 'o_voxel/setup.py').read_text(encoding='utf-8')
        self.assertIn('c++20', o_voxel)
        self.assertNotIn('compute_61', o_voxel)
        self.assertIn('compute_75', o_voxel)
        self.assertNotIn("'6.1;", o_voxel)
        self.assertIn("'7.5;8.6;8.9;9.0'", o_voxel)
        self.assertIn('c++20', (build_dir / 'cumesh/setup.py').read_text(encoding='utf-8'))
        last_source = Path(run.call_args_list[-1].args[-1])
        self.assertEqual(run.call_args_list[-1].args[-2], 'o_voxel')
        self.assertTrue(last_source.resolve().is_relative_to(build_dir.resolve()))

    def test_default_plan_builds_engine_in_place(self):
        run = run_build(self.root, DEFAULT, DEFAULT_PLAN_ID)
        self.assertEqual(self.engine_setup(), ENGINE_SETUP)
        self.assertFalse((self.root / '.build' / DEFAULT_PLAN_ID).exists())
        self.assertEqual(Path(run.call_args_list[-1].args[-1]).resolve(), (self.root / 'engine/o-voxel').resolve())

    def test_switching_back_leaves_engine_source_unchanged(self):
        run_build(self.root, PATCHED, NEW_PLAN)
        run = run_build(self.root, DEFAULT, DEFAULT_PLAN_ID)
        self.assertEqual(self.engine_setup(), ENGINE_SETUP)
        self.assertEqual(Path(run.call_args_list[-1].args[-1]).resolve(), (self.root / 'engine/o-voxel').resolve())


class SavedPlanTests(TestCase):
    def run_saved_plan(self, plan_id, environment, initial_config=None, install_error=None, events=None, existing_venv_marker=None):
        """Run setup.main() with the saved-plan step real and every external step mocked; return the saved runtime.json.

        events receives what the mocks saw: call order, the venv marker at install time and after main(), and any error main() raised.
        """
        events = {} if events is None else events
        with TemporaryDirectory(prefix='saved-plan-setup-') as directory:
            root = Path(directory)
            (root / 'installer').mkdir()
            (root / 'installer/gpu-runtime-profiles.json').write_bytes((ROOT / 'installer/gpu-runtime-profiles.json').read_bytes())
            if initial_config is not None:
                (root / 'config').mkdir()
                (root / 'config/runtime.json').write_text(json.dumps(initial_config), encoding='utf-8')
            if existing_venv_marker is not None:
                (root / '.venv').mkdir()
                (root / '.venv/sentinel.txt').write_text('old', encoding='utf-8')
                (root / '.venv/trellis-package-plan').write_text(existing_venv_marker + '\n', encoding='utf-8')
            marker = root / '.venv/trellis-package-plan'
            events['order'] = []

            def ensure_venvs(uv):
                events['order'].append('ensure_venvs')
                events['venv_before_ensure'] = (root / '.venv').exists()
                return root / 'python'

            def install_native_packages(*args):
                events['order'].append('install_native_packages')
                events['marker_at_install'] = marker.read_text(encoding='utf-8') if marker.is_file() else None
                if install_error is not None:
                    raise install_error

            uv = root / 'uv'
            uv.write_bytes(b'')
            mocks = {
                'detect_windows_package_plan': MagicMock(return_value=('blackwell', plan_id, {})),
                'source': MagicMock(),
                'ensure_venvs': MagicMock(side_effect=ensure_venvs),
                'install_native_packages': MagicMock(side_effect=install_native_packages),
                'run': MagicMock(),
                'ensure_web': MagicMock(),
                'download_assets': MagicMock(),
                'verify': MagicMock(),
                'record_workshop': MagicMock(),
                'install_rig': MagicMock(),
                'bundled_web': MagicMock(return_value=True),
            }
            for name in ('select_gpu', 'forward_gpu_to_wsl'):
                if hasattr(setup, name):
                    mocks[name] = MagicMock()
            argv = ['setup.py', '--uv', str(uv), '--accept-dinov3-license', '--skip-rig']
            with ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ))
                os.environ.pop('TRELLIS_TORCH_PLAN', None)
                stack.enter_context(patch.dict(os.environ, environment))
                stack.enter_context(patch.dict(sys.modules, {'studio_import': SimpleNamespace(find_blender=lambda: '/blender')}))
                stack.enter_context(patch.object(sys, 'argv', argv))
                stack.enter_context(patch.object(setup, 'ROOT', root))
                stack.enter_context(patch.object(setup.shutil, 'disk_usage', return_value=SimpleNamespace(free=10**15)))
                for name, mock in mocks.items():
                    stack.enter_context(patch.object(setup, name, mock))
                stack.enter_context(redirect_stdout(io.StringIO()))
                try:
                    setup.main()
                except RuntimeError as error:
                    if install_error is None:
                        raise
                    events['error'] = error
            events['marker_after'] = marker.read_text(encoding='utf-8') if marker.is_file() else None
            return json.loads((root / 'config/runtime.json').read_text(encoding='utf-8'))

    def test_environment_plan_is_saved(self):
        saved = self.run_saved_plan(NEW_PLAN, {'TRELLIS_TORCH_PLAN': NEW_PLAN})
        self.assertEqual(saved['torch_plan'], NEW_PLAN)

    def test_default_environment_forgets_saved_plan(self):
        saved = self.run_saved_plan(DEFAULT_PLAN_ID, {'TRELLIS_TORCH_PLAN': 'default'}, {'torch_plan': NEW_PLAN, 'keep': 1})
        self.assertNotIn('torch_plan', saved)
        self.assertEqual(saved['keep'], 1)

    def test_unset_environment_leaves_saved_plan_alone(self):
        initial = {'torch_plan': NEW_PLAN}
        saved = self.run_saved_plan(NEW_PLAN, {}, initial)
        self.assertEqual(saved, initial)

    def test_failed_switch_back_still_forgets_saved_plan(self):
        events = {}
        saved = self.run_saved_plan(DEFAULT_PLAN_ID, {'TRELLIS_TORCH_PLAN': 'default'}, {'torch_plan': NEW_PLAN, 'keep': 1},
                                    install_error=RuntimeError('pip failed'), events=events)
        self.assertEqual(str(events['error']), 'pip failed')
        self.assertNotIn('torch_plan', saved)
        self.assertEqual(saved['keep'], 1)

    def test_environment_plan_marker_is_recorded(self):
        events = {}
        self.run_saved_plan(NEW_PLAN, {'TRELLIS_TORCH_PLAN': NEW_PLAN}, events=events)
        self.assertEqual(events['marker_after'], NEW_PLAN + '\n')

    def test_plan_marker_is_written_before_native_install(self):
        events = {}
        self.run_saved_plan(NEW_PLAN, {'TRELLIS_TORCH_PLAN': NEW_PLAN}, events=events)
        self.assertEqual(events['order'], ['ensure_venvs', 'install_native_packages'])
        self.assertEqual(events['marker_at_install'], NEW_PLAN + '\n')

    def test_venv_built_for_other_plan_is_rebuilt_before_ensure_venvs(self):
        events = {}
        self.run_saved_plan(NEW_PLAN, {'TRELLIS_TORCH_PLAN': NEW_PLAN}, events=events, existing_venv_marker=DEFAULT_PLAN_ID)
        self.assertFalse(events['venv_before_ensure'])
        self.assertEqual(events['marker_after'], NEW_PLAN + '\n')


class VenvPlanTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='venv-plan-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        root_patch = patch.object(setup, 'ROOT', self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        self.venv = self.root / '.venv'

    def make_venv(self, marker=None):
        self.venv.mkdir()
        (self.venv / 'sentinel.txt').write_text('keep', encoding='utf-8')
        if marker is not None:
            (self.venv / 'trellis-package-plan').write_text(marker + '\n', encoding='utf-8')

    def reset(self, plan_id, standard_plan):
        with redirect_stdout(io.StringIO()) as output:
            setup.reset_venv_for_plan(plan_id, standard_plan)
        return output.getvalue()

    def test_missing_venv_is_left_alone(self):
        self.assertEqual(self.reset(NEW_PLAN, DEFAULT_PLAN_ID), '')
        self.assertFalse(self.venv.exists())

    def test_venv_marked_for_another_plan_is_rebuilt(self):
        self.make_venv(NEW_PLAN)
        message = self.reset(DEFAULT_PLAN_ID, DEFAULT_PLAN_ID)
        self.assertFalse(self.venv.exists())
        self.assertIn(f'it was built for {NEW_PLAN}, this install uses {DEFAULT_PLAN_ID}', message)

    def test_venv_marked_for_requested_plan_is_kept(self):
        self.make_venv(NEW_PLAN)
        self.assertEqual(self.reset(NEW_PLAN, DEFAULT_PLAN_ID), '')
        self.assertTrue((self.venv / 'sentinel.txt').is_file())

    def test_unmarked_venv_counts_as_standard_plan(self):
        self.make_venv()
        self.reset(DEFAULT_PLAN_ID, DEFAULT_PLAN_ID)
        self.assertTrue((self.venv / 'sentinel.txt').is_file())

    def test_unmarked_venv_is_rebuilt_for_new_plan(self):
        self.make_venv()
        self.reset(NEW_PLAN, DEFAULT_PLAN_ID)
        self.assertFalse(self.venv.exists())

    def test_existing_venv_replaced_folder_survives_switch(self):
        replaced = self.root / '.venv-replaced'
        replaced.mkdir()
        (replaced / 'keep.txt').write_text('keep', encoding='utf-8')
        self.make_venv(NEW_PLAN)
        self.reset(DEFAULT_PLAN_ID, DEFAULT_PLAN_ID)
        self.assertFalse(self.venv.exists())
        self.assertEqual((replaced / 'keep.txt').read_text(encoding='utf-8'), 'keep')

    def test_switch_leaves_no_temporary_folder(self):
        self.make_venv(NEW_PLAN)
        self.reset(DEFAULT_PLAN_ID, DEFAULT_PLAN_ID)
        leftovers = [entry.name for entry in self.root.iterdir() if entry.name.startswith('.venv-replaced-')]
        self.assertEqual(leftovers, [])

    def test_failed_move_leaves_venv_and_no_temporary_folder(self):
        self.make_venv(NEW_PLAN)
        with patch.object(setup.Path, 'rename', side_effect=OSError('in use')), self.assertRaisesRegex(OSError, 'in use'):
            self.reset(DEFAULT_PLAN_ID, DEFAULT_PLAN_ID)
        self.assertTrue((self.venv / 'trellis-package-plan').is_file())
        leftovers = [entry.name for entry in self.root.iterdir() if entry.name.startswith('.venv-replaced-')]
        self.assertEqual(leftovers, [])

    def test_mcp_venv_survives_rebuild(self):
        mcp = self.root / '.mcp-venv'
        mcp.mkdir()
        (mcp / 'sentinel.txt').write_text('keep', encoding='utf-8')
        self.make_venv(NEW_PLAN)
        self.reset(DEFAULT_PLAN_ID, DEFAULT_PLAN_ID)
        self.assertFalse(self.venv.exists())
        self.assertTrue((mcp / 'sentinel.txt').is_file())

    def test_record_writes_marker_and_creates_venv(self):
        setup.record_venv_plan(NEW_PLAN)
        self.assertEqual((self.venv / 'trellis-package-plan').read_text(encoding='utf-8'), NEW_PLAN + '\n')


class NativePackageTests(TestCase):
    def test_requirement_overrides_reach_the_requirements_install(self):
        plan = {
            'packages': ['torch==2.8.0'],
            'index_url': 'https://packages.example.invalid/simple',
            'requirement_overrides': ['triton==3.7.1'],
            'requirements': 'requirements-linux.txt',
        }
        with TemporaryDirectory(prefix='native-packages-') as directory:
            root = Path(directory)
            run = MagicMock()
            with ExitStack() as stack:
                stack.enter_context(patch.object(setup, 'ROOT', root))
                stack.enter_context(patch.object(setup, 'WINDOWS', False))
                stack.enter_context(patch.object(setup, 'run', run))
                stack.enter_context(patch.object(setup, 'build_linux_extensions', MagicMock()))
                stack.enter_context(redirect_stdout(io.StringIO()))
                setup.install_native_packages(Path('uv'), Path('python'), plan, NEW_PLAN)
            override_file = root / '.downloads/requirement-overrides.txt'
            self.assertEqual(override_file.read_text(encoding='utf-8'), 'triton==3.7.1\n')
            requirements_call = run.call_args_list[1].args
            self.assertIn('-r', requirements_call)
            self.assertEqual(Path(requirements_call[requirements_call.index('--overrides') + 1]), override_file)


class AttentionTests(TestCase):
    def test_missing_xformers_is_not_an_error(self):
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, get_device_capability=lambda: (12, 0)))
        missing = gpu_runtime.importlib.metadata.PackageNotFoundError('xformers')
        with patch.object(gpu_runtime.importlib.metadata, 'version', side_effect=missing):
            self.assertIsNone(gpu_runtime.configure_attention(torch))


if __name__ == '__main__':
    main()
