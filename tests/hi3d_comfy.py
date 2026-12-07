"""Pinned recipe parity, strict binding and owned runner publication contracts."""
import hashlib
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
from time import monotonic
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hi3d_comfy as runner

# Canonical JSON digest of the independently validated upstream 48-node API
# graph (only its private input filename replaced with reference.webp).
GOLDEN_1024 = '7b70636296e2acee764531a707826521dfd0b3be7d2fcfd7df7038e019ced07d'

FAKE_MAIN = '''
import asyncio,json,struct,time,os,sys
from pathlib import Path
from types import SimpleNamespace
os.chdir(sys.argv[sys.argv.index('--base-directory')+1])
def validate_prompt(identifier,graph,partial):
    async def check():
        if '24' in graph:
            assert graph['1']['inputs']['image']=='reference.webp'
            assert graph['31']['inputs']['steps']==12
        elif '337' in graph:
            assert graph['337']['inputs']['mesh']==['900',0]
        elif '356' in graph:
            assert '383' in graph and '354' not in graph
        else:
            assert '354' in graph and '24' not in graph
        return True,None,['386'],{}
    return check()
execution=SimpleNamespace(validate_prompt=validate_prompt)
def start_comfyui():
    server=SimpleNamespace(asset_manager=SimpleNamespace(shutdown=lambda:None))
    histories={}
    class Queue:
        def put(self,item):
            data=Path('input/reference.webp').read_bytes()
            if data==b'delay': time.sleep(20)
            if data==b'failure':
                histories[item[1]]={'status':{'status_str':'error'}}
                return
            server.send_sync('executing',{'node':'46'})
            resolution='1536' if '49' in item[2] else '1024'
            output=Path('output/3d');output.mkdir(parents=True)
            content=b'{"asset":{"version":"2.0"}} '
            glb=struct.pack('<4sIIII',b'glTF',2,20+len(content),len(content),0x4e4f534a)+content
            if data==b'invalid':glb=b'incomplete'
            (output/f'Studio_Hi3D01_{resolution}_UltraTex_HD_00001_.glb').write_bytes(glb)
            if '24' in item[2]:
                geometry=Path('output/hi3d');geometry.mkdir()
                (geometry/f'refined_{resolution}_00001_.glb').write_bytes(glb)
            histories[item[1]]={'status':{'status_str':'success'}}
        def get_history(self,*,prompt_id):return {prompt_id:histories[prompt_id]}
    server.prompt_queue=Queue()
    return asyncio.new_event_loop(),server,None
'''


class RecipeParity(unittest.TestCase):
    def test_both_recipes_keep_the_proven_upstream_1024_graph(self):
        for key in runner.PROFILES:
            graph = runner.prepare_prompt(key, 'reference.webp')
            original = {str(i): graph[str(i)] for i in range(1, 49)}
            digest = hashlib.sha256(json.dumps(original, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            self.assertEqual(digest, GOLDEN_1024)
            self.assertEqual(graph['337']['inputs']['mesh'], ['47' if key.endswith('1024') else '51', 0])
            self.assertFalse(any('LOD' in n['class_type'] or 'Simplify' in n['class_type'] for n in graph.values()))
        self.assertNotIn('49', runner.prepare_prompt('hi3d_comfy_1024', 'reference.webp'))
        self.assertEqual(runner.prepare_prompt('hi3d_comfy_1536', 'reference.webp')['49']['inputs']['resolution'], '1536')

    def test_binding_changes_only_the_reference_and_never_mutates_the_recipe(self):
        key = 'hi3d_comfy_1024'
        before = runner.recipe_path(key).read_bytes()
        graph = runner.prepare_prompt(key, 'reference.png')
        expected = json.loads(before)['prompt']
        expected['1']['inputs']['image'] = 'reference.png'
        self.assertEqual(graph, expected)
        self.assertEqual(runner.recipe_path(key).read_bytes(), before)

    def test_incomplete_installation_is_unavailable(self):
        with TemporaryDirectory() as folder:
            status = runner.runtime_status('hi3d_comfy_1024', config_path=Path(folder) / 'absent.json')
        self.assertFalse(status['available'])


class OwnedRunner(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix='hi3d-runner-contract-')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.fake = self.root / 'comfy'
        (self.fake / 'comfy').mkdir(parents=True)
        (self.fake / 'comfy/__init__.py').touch()
        (self.fake / 'comfy/options.py').write_text('def enable_args_parsing():pass')
        (self.fake / 'comfyui_version.py').write_text("__version__='0.45.4'")
        (self.fake / 'cuda_malloc.py').touch()
        (self.fake / 'comfy_api').mkdir()
        (self.fake / 'comfy_api/__init__.py').touch()
        (self.fake / 'comfy_api/latest.py').write_text('class Types:pass')
        (self.fake / 'nodes.py').write_text('''
class Node:
    RETURN_TYPES=[]
    @classmethod
    def INPUT_TYPES(cls):return {}
class Nodes(dict):
    def __getitem__(self,key):return Node
NODE_CLASS_MAPPINGS=Nodes()
''')
        (self.fake / 'main.py').write_text(FAKE_MAIN)
        runtime = {'python': sys.executable, 'comfy': str(self.fake), 'model_paths': str(self.fake / 'models.yaml')}
        mocked = patch.object(runner, '_runtime', return_value=runtime)
        mocked.start(); self.addCleanup(mocked.stop)
        self.source = self.root / 'source.webp'
        self.source.write_bytes(b'valid')
        self.output = self.root / 'model.glb'

    def run_recipe(self, **kwargs):
        return runner.run_profile('hi3d_comfy_1024', self.source, self.output, self.root, **kwargs)

    def test_real_child_validates_without_generation(self):
        result = self.run_recipe(validate_only=True)
        self.assertTrue(result['validated_only'])
        self.assertEqual(len(result['phases']), 4)
        self.assertEqual(len({phase['process_id'] for phase in result['phases']}), 4)
        self.assertEqual(result['process_ids'], [phase['process_id'] for phase in result['phases']])
        self.assertEqual(result['min_available_ram_bytes'], min(phase['min_available_ram_bytes'] for phase in result['phases']))
        self.assertEqual(result['peak_process_tree_rss_bytes'], max(phase['peak_process_tree_rss_bytes'] for phase in result['phases']))
        self.assertTrue(all(phase['process_tree_drained'] for phase in result['phases']))
        self.assertFalse(self.output.exists())
        self.assertFalse(list(self.root.glob('hi3d-comfy-*/')))

    def test_real_child_publishes_only_valid_final_and_keeps_raw_geometry(self):
        result = self.run_recipe()
        self.assertTrue(result['success'])
        self.assertEqual(self.output.read_bytes()[:4], b'glTF')
        self.assertTrue((self.root / 'hi3d-geometry.glb').is_file())
        self.assertEqual(self.source.read_bytes(), b'valid')
        self.assertEqual(result['graph_seconds'], round(sum(phase['graph_seconds'] for phase in result['phases']), 3))
        for phase in ('geometry', 'uv', 'prompts', 'materials'):
            resources = json.loads((self.root / f'hi3d-{phase}-resources.json').read_text())
            self.assertEqual(resources['process_returncode'], 0)
            if sys.platform == 'win32':
                self.assertGreater(resources['peak_job_commit_bytes'], 0)
                self.assertLessEqual(resources['peak_job_commit_bytes'], resources['job_commit_limit_bytes'])

    def test_receipt_reports_the_edited_atlas_and_exact_executed_prompt(self):
        result = self.run_recipe(workflow_options={'374': {'atlas_size': 4096},
                                                  '377': {'texture_size': 4096}})
        self.assertEqual(result['texture_size'], 4096)
        prompt = json.loads((self.root / 'hi3d-comfy-prompt.json').read_text())
        self.assertEqual(prompt['377']['inputs']['texture_size'], 4096)
        self.assertEqual(result['executed_prompt_sha256'], runner._sha(self.root / 'hi3d-comfy-prompt.json'))

    def test_windows_checkpoint_cleanup_failure_cannot_discard_a_published_model(self):
        checkpoint = self.root / 'hi3d-handoff'
        checkpoint.mkdir()
        (checkpoint / 'proof').write_bytes(b'preserved')
        original = runner.shutil.rmtree
        def delayed_release(path, *args, **kwargs):
            if Path(path) == checkpoint:
                raise PermissionError('Simulated delayed Windows file release')
            return original(path, *args, **kwargs)
        with patch.object(runner.shutil, 'rmtree', side_effect=delayed_release):
            result = self.run_recipe()
        self.assertTrue(result['success'])
        self.assertEqual(result['handoff_cleanup'], 'retained')
        self.assertEqual(self.output.read_bytes()[:4], b'glTF')
        self.assertEqual((checkpoint / 'proof').read_bytes(), b'preserved')

    def test_failure_or_incomplete_glb_cannot_publish(self):
        for mode in (b'failure', b'invalid'):
            self.source.write_bytes(mode)
            with self.assertRaises((RuntimeError, ValueError)):
                self.run_recipe()
            self.assertFalse(self.output.exists())
            self.assertFalse(list(self.root.glob('hi3d-comfy-*/')))

    def test_cancel_during_child_work_drains_and_preserves_input(self):
        self.source.write_bytes(b'delay')
        started = monotonic()
        with self.assertRaises(InterruptedError):
            self.run_recipe(cancelled=lambda: monotonic() - started > .8)
        self.assertLess(monotonic() - started, 10)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.source.read_bytes(), b'delay')
        self.assertFalse(list(self.root.glob('hi3d-comfy-*/')))

    def test_six_gib_available_is_allowed_but_three_stops_with_exact_diagnostic(self):
        from types import SimpleNamespace
        for available, passes in [(6, True), (3, False)]:
            self.output.unlink(missing_ok=True)
            memory = SimpleNamespace(total=32 * 1024**3, available=available * 1024**3)
            with patch('psutil.virtual_memory', return_value=memory):
                if passes:
                    self.assertTrue(self.run_recipe(validate_only=True)['success'])
                else:
                    with self.assertRaisesRegex(RuntimeError, r'3.00 GiB.*4.00 GiB'):
                        self.run_recipe()
            if not passes:
                record = json.loads((self.root / 'hi3d-memory-stop.json').read_text())
                self.assertEqual(record['available_bytes'], 3 * 1024**3)

    def test_complete_geometry_is_retained_before_material_failure(self):
        work = self.root / 'worker'
        folder = work / 'output/hi3d'
        folder.mkdir(parents=True)
        path = folder / 'refined_1024_00001_.glb'
        path.write_bytes(b'partial')
        runner._checkpoint_geometry('hi3d_comfy_1024', work, self.root)
        self.assertFalse((self.root / 'hi3d-geometry.glb').exists())
        content = b'{"asset":{"version":"2.0"}} '
        path.write_bytes(struct.pack('<4sIIII', b'glTF', 2, 20+len(content), len(content), 0x4e4f534a)+content)
        runner._checkpoint_geometry('hi3d_comfy_1024', work, self.root)
        self.assertEqual((self.root / 'hi3d-geometry.glb').read_bytes(), path.read_bytes())
        self.assertTrue((self.root / 'hi3d-geometry-receipt.json').is_file())


if __name__ == '__main__':
    unittest.main()
