"""WTiVo admission, geometry-only exchange, and isolation without CUDA."""
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import wtivo_runtime as wtivo


class WTiVoTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='trellis-wtivo-contract-')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / 'external' / 'source'
        (self.source / 'build').mkdir(parents=True)
        self.native = self.source / 'build' / 'example.pyd'
        self.script = self.source / 'wtivo.py'
        pins = {}
        for path in (self.script, self.native):
            path.write_bytes(b'Pinned external test fixture')
            pins[path.relative_to(self.source).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
        for name, value in [('PINNED_FILES', pins), ('WTIVO_OUTPUT_BYTES', 1024 ** 2)]:
            patcher = patch.object(wtivo, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        platform = patch.object(wtivo.sys, 'platform', 'win32')
        platform.start()
        self.addCleanup(platform.stop)
        self.env = self.root / 'external' / 'venv'
        self.python = self.env / 'Scripts' / 'python.exe'
        self.python.parent.mkdir(parents=True)
        self.python.touch()
        (self.env / 'pyvenv.cfg').write_text('version_info = 3.12\n', encoding='utf-8')
        metadata = self.env / 'Lib/site-packages/torch-2.8.0+cu128.dist-info/METADATA'
        metadata.parent.mkdir(parents=True)
        metadata.touch()
        self.config = self.root / 'config' / 'wtivo-runtime.json'
        self.config.parent.mkdir()
        self.job = self.root / 'job'
        self.job.mkdir()
        self.vertices = np.array([[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.]], dtype=np.float32)
        self.faces = np.array([[0, 1, 2]], dtype=np.int32)

    def configure(self):
        self.config.write_text(json.dumps(dict(python=str(self.python), source=str(self.source))), encoding='utf-8')

    def emulate(self, command, *, cwd, env, grid=1024, final_grid=None, component_mode='keep_all', **kwargs):
        self.assertEqual(command[:7], [str(self.python), '-I', '-B', '-u', '-X', 'utf8', str(self.script)])
        self.assertEqual(cwd.resolve().parent, self.job.resolve())
        self.assertEqual(Path(env['TMP']), cwd)
        self.assertEqual(kwargs['timeout'], 2400)

        def path(option):
            result = Path(command[command.index(option) + 1])
            self.assertEqual(result.parent, cwd)
            return result

        v = np.load(path('--input-vertices-npy'), allow_pickle=False)
        f = np.load(path('--input-faces-npy'), allow_pickle=False)
        self.assertTrue(np.array_equal(v, self.vertices))
        self.assertTrue(np.array_equal(f, self.faces))
        for option, expected in (('--input-res', str(grid)), ('--final-res', str(final_grid or grid)),
                                 ('--faithc_component_mode', component_mode)):
            self.assertEqual(command[command.index(option) + 1], expected)
        np.save(path('--output-vertices-npy'), v, allow_pickle=False)
        np.save(path('--output-faces-npy'), f, allow_pickle=False)
        return subprocess.CompletedProcess(command, 0,
            '[FINAL] watertight=False | bad_edge_groups=0 | native_edge_watertight=True | trimesh_closed=False\n')

    def test_unavailable_and_changed_binary(self):
        self.assertFalse(wtivo.wtivo_capability(self.root, 1024)[0])
        self.configure()
        self.assertFalse(wtivo.wtivo_capability(self.root, 512)[0])
        self.assertEqual(wtivo.wtivo_capability(self.root, 1024), (True, ''))
        self.native.write_bytes(b'Modified external binary')
        available, reason = wtivo.wtivo_capability(self.root, 1024)
        self.assertFalse(available)
        self.assertIn('verified', reason)
        with patch.object(wtivo.subprocess, 'run') as process, self.assertRaises(ValueError):
            wtivo.reconstruct(self.root, self.job, self.vertices, self.faces)
        process.assert_not_called()

    def test_verified_geometry_exchange_cleans_temporary_files(self):
        self.configure()
        with patch.object(wtivo.subprocess, 'run', side_effect=self.emulate):
            vertices, faces, audit = wtivo.reconstruct(self.root, self.job, self.vertices, self.faces)
        self.assertTrue(np.array_equal(vertices, self.vertices))
        self.assertTrue(np.array_equal(faces, self.faces))
        self.assertFalse(audit['watertight_before_reduction'])
        self.assertTrue(audit['native_edge_watertight_before_reduction'])
        self.assertFalse(list(self.job.iterdir()))

    def test_character_geometry_uses_the_1536_largest_component_recipe(self):
        self.configure()

        def emulate_character(command, **kwargs):
            return self.emulate(command, grid=1536, component_mode='largest', **kwargs)

        with patch.object(wtivo.subprocess, 'run', side_effect=emulate_character):
            _, _, audit = wtivo.reconstruct(self.root, self.job, self.vertices, self.faces,
                                            grid=1536, component_mode='largest')
        self.assertEqual((audit['grid'], audit['component_mode']), (1536, 'largest'))

    def test_character_recipe_passes_distinct_grids_and_proxy_to_runtime(self):
        self.configure()
        options = dict(input_res=768, final_res=1024, proxy_points=100_000, proxy_eps_scale=1.5,
                       proxy_feature_weight=2.0, lambda_fill=30.0, threads=4, thin_iso_vox=-0.5,
                       faithc_component_mode='auto')

        def emulate_character(command, **kwargs):
            for flag, value in (('--proxy_points', '100000'), ('--proxy_eps_scale', '1.5'),
                                ('--proxy_feature_weight', '2.0'), ('--lambda_fill', '30.0'),
                                ('--threads', '4'), ('--thin_iso_vox', '-0.5')):
                self.assertEqual(command[command.index(flag) + 1], value)
            return self.emulate(command, grid=768, final_grid=1024, component_mode='auto', **kwargs)

        with patch.object(wtivo.subprocess, 'run', side_effect=emulate_character):
            _, _, report = wtivo.reconstruct(self.root, self.job, self.vertices, self.faces, options=options)
        self.assertEqual((report['grid'], report['final_grid'], report['proxy_points']), (768, 1024, 100_000))

    def test_failed_audit_leaves_no_stage_or_result(self):
        self.configure()
        with patch.object(wtivo.subprocess, 'run', return_value=subprocess.CompletedProcess([], 1, '')):
            with self.assertRaisesRegex(ValueError, 'did not return a verified mesh'):
                wtivo.reconstruct(self.root, self.job, self.vertices, self.faces)
        self.assertFalse(list(self.job.iterdir()))

    def test_timeout_keeps_the_last_native_stage_in_the_log(self):
        self.configure()
        log = StringIO()
        output = f'{self.source}\nTetrahedralizing + exporting neighbors...\n'.encode()
        failure = subprocess.TimeoutExpired([], 2400, output=output)
        with (patch.object(wtivo.subprocess, 'run', side_effect=failure), redirect_stdout(log),
              self.assertRaisesRegex(wtivo.WTiVoTimeout, 'exceeded 40 minutes at 1024')):
            wtivo.reconstruct(self.root, self.job, self.vertices, self.faces)
        self.assertIn('Tetrahedralizing + exporting neighbors...', log.getvalue())
        self.assertNotIn(str(self.source), log.getvalue())
        self.assertFalse(list(self.job.iterdir()))

    def test_progress_is_reported_before_native_stage_finishes(self):
        acknowledged = self.job / 'observed'
        code = '''
from pathlib import Path
import time
print('Tetrahedralizing + exporting neighbors...', flush=True)
while not Path('observed').exists():
    time.sleep(0.02)
print('Done', flush=True)
'''
        updates = []

        def progress(label):
            updates.append(label)
            if 'Building tetrahedra' in label:
                acknowledged.touch()

        result = wtivo._run_with_progress([sys.executable, '-B', '-u', '-c', code], self.job, os.environ,
                                          progress, timeout=8)
        self.assertEqual(result.returncode, 0)
        self.assertTrue(result.stdout.rstrip().endswith('Done'))
        self.assertTrue(any('Building tetrahedra' in label and 'elapsed' in label for label in updates))

    def test_progress_deadline_preserves_native_log_during_a_silent_stage(self):
        raw = b'Tetrahedralizing + exporting neighbors...\r\npartial progress\r'
        code = f"import os,time; os.write(1,{raw!r}); time.sleep(12)"
        with self.assertRaises(subprocess.TimeoutExpired) as raised:
            wtivo._run_with_progress([sys.executable, '-B', '-u', '-c', code], self.job, os.environ,
                                     lambda _label: None, timeout=2)
        self.assertEqual(raised.exception.timeout, 2)
        self.assertEqual(raised.exception.output,raw)
        self.assertEqual((self.job/'runtime.log').read_bytes(),raw)

    def test_real_progress_process_normalizes_all_line_endings_but_preserves_raw_log(self):
        line='[FINAL] watertight=False | bad_edge_groups=7 | native_edge_watertight=True | trimesh_closed=False'
        expected='Tetrahedralizing + exporting neighbors...\n'+line+'\n'
        for ending in (b'\n',b'\r\n',b'\r'):
            with self.subTest(ending=ending):
                raw=ending.join((b'Tetrahedralizing + exporting neighbors...',line.encode()))+ending
                code=f'import os; os.write(1,{raw!r})'
                result=wtivo._run_with_progress([sys.executable,'-I','-B','-u','-c',code],
                    self.job,os.environ,lambda _:None,timeout=8)
                self.assertEqual(result.returncode,0)
                self.assertEqual(result.stdout,expected)
                self.assertEqual(wtivo.AUDIT.search(result.stdout).groups(),('False','7','True','False'))
                self.assertEqual((self.job/'runtime.log').read_bytes(),raw)

    def cpu_runtime_script(self, raw, *, returncode=0, bad_indices=False):
        self.script.write_text(
            'import os,sys\nimport numpy as np\n'
            'def argument(name):return sys.argv[sys.argv.index(name)+1]\n'
            "vertices=np.load(argument('--input-vertices-npy'),allow_pickle=False)\n"
            "faces=np.load(argument('--input-faces-npy'),allow_pickle=False)\n"
            + ('faces[0,2]=len(vertices)+1\n' if bad_indices else '')
            + "np.save(argument('--output-vertices-npy'),vertices,allow_pickle=False)\n"
            + "np.save(argument('--output-faces-npy'),faces,allow_pickle=False)\n"
            + f'os.write(1,{raw!r})\nraise SystemExit({returncode})\n',encoding='utf-8')
        return wtivo.Runtime(Path(sys.executable),self.source)

    def test_real_cpu_reconstruction_keeps_historical_audit_flags_for_each_line_ending(self):
        original_vertices,original_faces=self.vertices.copy(),self.faces.copy()
        for flags in (('False','7','True','False'),('False','3','False','False'),('True','0','True','True')):
            expected=None
            for ending in (b'\n',b'\r\n',b'\r'):
                with self.subTest(flags=flags,ending=ending):
                    line=f'[FINAL] watertight={flags[0]} | bad_edge_groups={flags[1]} | native_edge_watertight={flags[2]} | trimesh_closed={flags[3]}'
                    raw=line.encode()+ending
                    runtime=self.cpu_runtime_script(raw);observed=[];real_run=wtivo._run_with_progress
                    def record(*args,**kwargs):
                        result=real_run(*args,**kwargs)
                        observed.append((result.stdout,(args[1]/'runtime.log').read_bytes()))
                        return result
                    with patch.object(wtivo,'_read_runtime',return_value=runtime), \
                         patch.object(wtivo,'_run_with_progress',side_effect=record),redirect_stdout(StringIO()):
                        vertices,faces,audit=wtivo.reconstruct(self.root,self.job,self.vertices,self.faces,progress=lambda _:None)
                    self.assertTrue(np.array_equal(vertices,original_vertices))
                    self.assertTrue(np.array_equal(faces,original_faces))
                    self.assertEqual(observed,[(line+'\n',raw)])
                    self.assertEqual(wtivo.AUDIT.search(observed[0][0]).groups(),flags)
                    stable={key:value for key,value in audit.items() if key!='seconds'}
                    if expected is None:expected=stable
                    self.assertEqual(stable,expected)
                    self.assertEqual(audit['watertight_before_reduction'],flags[0]=='True')
                    self.assertEqual(audit['bad_edge_groups_before_reduction'],int(flags[1]))
                    self.assertEqual(audit['native_edge_watertight_before_reduction'],flags[2]=='True')
                    self.assertFalse(list(self.job.iterdir()))
        self.assertTrue(np.array_equal(self.vertices,original_vertices))
        self.assertTrue(np.array_equal(self.faces,original_faces))

    def test_real_cpu_reconstruction_still_rejects_nonzero_malformed_audit_and_bad_indices(self):
        valid=b'[FINAL] watertight=False | bad_edge_groups=9 | native_edge_watertight=True | trimesh_closed=False\r\n'
        for label,raw,returncode,bad_indices in (
            ('nonzero',valid,1,False),('malformed',valid.replace(b'native_edge_watertight=True',b'native_edge_watertight=Unknown'),0,False),
            ('bad_indices',valid,0,True)):
            with self.subTest(label=label):
                runtime=self.cpu_runtime_script(raw,returncode=returncode,bad_indices=bad_indices)
                with patch.object(wtivo,'_read_runtime',return_value=runtime),redirect_stdout(StringIO()):
                    with self.assertRaisesRegex(ValueError,'invalid model' if bad_indices else 'did not return a verified mesh'):
                        wtivo.reconstruct(self.root,self.job,self.vertices,self.faces,progress=lambda _:None)
                self.assertFalse(list(self.job.iterdir()))


if __name__ == '__main__':
    unittest.main()
