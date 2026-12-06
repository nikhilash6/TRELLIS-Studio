"""Stdlib-only component reconciliation and explicit licence evidence contracts."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import component_install_state as state


def fixture(folder):
    for name in ('installer/manifest.json', 'installer/gpu-runtime-profiles.json',
                 'installer/kimodo-manifest.json', 'installer/unimate-manifest.json',
                 'licenses/DINOv3-LICENSE.md', 'licenses/FLUX.2-klein-base-9B-LICENSE.md',
                 'licenses/Hi3D-1.0-LICENSE.md', 'licenses/Stable-Diffusion-2.1-OpenRAIL++-M.txt'):
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    return folder / 'config/component-install.json'


def receipt(path, status='failed', licenses=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    value = dict(schema=1, requested=['pixal3d'], components={
        'pixal3d': dict(status=status, message='Old attempt stopped.', checked_at='2026-01-01T00:00:00Z')},
        licenses=licenses or {}, retained_custom_field='preserve')
    path.write_text(json.dumps(value), encoding='utf-8')
    return value


class ComponentStateTests(unittest.TestCase):
    def test_current_runtime_reconciles_old_failure_without_writing_or_inventing_consent(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);path = fixture(root);receipt(path)
            before = path.read_bytes()
            health = state.read_component_health(root, 'pixal3d', True)
            self.assertEqual((health['status'], health['recorded_status'], health['reconciled']), ('ready', 'failed', True))
            self.assertEqual(health['actions'], ['repair', 'review_licenses'])
            self.assertIsNone(health['license']['accepted'])
            self.assertEqual(path.read_bytes(), before)
            health = state.read_component_health(root, 'pixal3d', False, 'Pinned source is missing.')
            self.assertEqual((health['status'], health['reason']), ('unavailable', 'Pinned source is missing.'))
            self.assertEqual(health['actions'][0], 'resume')

    def test_recorded_ready_is_not_current_readiness_and_fresh_failure_wins(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);path = fixture(root);receipt(path, 'ready')
            health = state.read_component_health(root, 'pixal3d')
            self.assertEqual((health['status'], health['recorded_status'], health['runtime_ready']), ('unknown', 'ready', None))
            self.assertEqual(state.read_component_health(root, 'pixal3d', False)['status'], 'unavailable')
            self.assertEqual(len(state.get_component_state(root)['components']), len(state.COMPONENT_IDS))
            path.unlink()
            self.assertEqual(state.read_component_health(root, 'pixal3d', False)['actions'][0], 'install')

    def test_malformed_nested_metadata_is_unchecked_not_an_exception_or_consent(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);fixture(root)
            (root/'installer/manifest.json').write_text('{"extracted_files": [null, "invalid"]}')
            (root/'installer/gpu-runtime-profiles.json').write_text('{"native_workflows":null,"hi3d":[],"ultratex":"invalid"}')
            health = state.get_component_state(root, {'pixal3d': None})
            rows = {item['id']:item for item in health['components']}
            self.assertEqual(rows['pixal3d']['license']['status'], 'invalid_terms')
            self.assertEqual(rows['native-workflows']['status'], 'unknown')

    def test_explicit_acceptance_preserves_history_and_matches_only_the_current_pinned_terms(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);path = fixture(root);original = receipt(path)
            with self.assertRaises(ValueError):state.record_acceptance(root, 'dinov3')
            self.assertEqual(json.loads(path.read_text()), original)
            digest = state.record_acceptance(root, 'dinov3', accepted=True)
            revised = json.loads(path.read_text())
            self.assertEqual(revised['components'], original['components'])
            self.assertEqual(revised['requested'], original['requested'])
            self.assertEqual(revised['retained_custom_field'], 'preserve')
            self.assertEqual(revised['licenses'], {'dinov3': digest.upper()})
            self.assertTrue(state.read_component_health(root, 'pixal3d')['license']['accepted'])
            revised['licenses']['dinov3'] = digest.lower();path.write_text(json.dumps(revised))
            self.assertTrue(state.read_component_health(root, 'pixal3d')['license']['accepted'])

    def test_missing_changed_and_tampered_terms_never_become_accepted_from_runtime(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);path = fixture(root);receipt(path, 'ready', {'dinov3': '0' * 64})
            health = state.read_component_health(root, 'pixal3d', True)
            self.assertEqual(health['status'], 'ready')
            self.assertEqual(health['license']['status'], 'changed')
            self.assertFalse(health['license']['accepted'])
            before = path.read_bytes()
            (root / 'licenses/DINOv3-LICENSE.md').write_text('different agreement')
            self.assertEqual(state.read_component_health(root, 'pixal3d')['license']['status'], 'invalid_terms')
            with self.assertRaises(ValueError):state.record_acceptance(root, 'dinov3', accepted=True)
            self.assertEqual(path.read_bytes(), before)

    def test_native_agreements_are_separate_and_no_component_is_marked_installed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);path = fixture(root)
            state.record_acceptance(root, 'flux', accepted=True)
            health = state.read_component_health(root, 'native-workflows')
            terms = {item['id']:item for item in health['license']['terms']}
            self.assertTrue(terms['flux']['accepted'])
            self.assertFalse(terms['meshlib']['accepted'])
            self.assertFalse(terms['dinov3']['accepted'])
            self.assertNotIn('components', json.loads(path.read_text()))
            state.record_acceptance(root, 'dinov3', accepted=True)
            state.record_acceptance(root, 'meshlib', accepted=True)
            self.assertTrue(state.read_component_health(root, 'native-workflows')['license']['accepted'])

    def test_corrupt_receipt_is_preserved_and_default_cli_is_read_only_without_site_packages(self):
        with TemporaryDirectory() as directory:
            root = Path(directory);path = fixture(root);path.parent.mkdir();path.write_bytes(b'{broken')
            before = path.read_bytes()
            with self.assertRaises(ValueError):state.record_acceptance(root, 'dinov3', accepted=True)
            result = subprocess.run([sys.executable, '-I', '-B', '-S', str(ROOT/'component_install_state.py'),
                                     '--root', str(root)], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)['schema'], 1)
            self.assertEqual(path.read_bytes(), before)

    def test_real_app_capabilities_do_not_apply_a_historical_veto(self):
        source = ast.parse((ROOT / 'app.py').read_text(encoding='utf-8'))
        functions = [node for node in source.body if isinstance(node, ast.FunctionDef)
                     and node.name in ('guided_install_failure', 'pixal3d_capabilities')]
        with TemporaryDirectory() as directory:
            root=Path(directory);path=fixture(root);receipt(path)
            scope=dict(ROOT=root, guided_install=lambda _:True,
                       pixal3d_runtime_status=lambda _:dict(ready=True,message='',single_image=dict(ready=True)),
                       PIXAL_CHARACTER_PROFILE={'id':'fixture'},PIXAL_PROFILES=[],HUMANOID_EXPERIMENTAL='x',PIXAL_TEXTURE_SIZES=[2048])
            exec(compile(ast.Module(body=functions,type_ignores=[]),'app.py','exec'),scope)
            self.assertTrue(scope['pixal3d_capabilities']()['ready'])
            scope['pixal3d_runtime_status']=lambda _:dict(ready=False,message='Current pinned runtime missing.')
            receipt(path,'ready')
            self.assertFalse(scope['pixal3d_capabilities']()['ready'])
            self.assertEqual(scope['pixal3d_capabilities']()['message'],'Current pinned runtime missing.')

    def test_native_component_observation_does_not_consult_experimental_qualification(self):
        source=ast.parse((ROOT/'app.py').read_text(encoding='utf-8'))
        function=next(node for node in source.body if isinstance(node,ast.FunctionDef) and node.name=='installation_observations')
        with TemporaryDirectory() as directory:
            root=Path(directory)
            scope=dict(ROOT=root,json=json,pixal3d_runtime_status=lambda _:dict(ready=True),
                       hi3d_status=lambda _:dict(available=False,reason='missing'),
                       multiview_texture_capability=lambda:dict(available=False,reason='missing'),
                       ultratex_texture_capability=lambda:dict(available=False,reason='missing'))
            high=SimpleNamespace(runtime_status=lambda:dict(available=True),ultratex_status=lambda:dict(available=True))
            game=SimpleNamespace(geometry_status=lambda _:dict(available=True),finishing_status=lambda:dict(available=True),
                                 runtime_status=lambda *a,**k:(_ for _ in ()).throw(AssertionError('Do not conflate full qualification')))
            topos=SimpleNamespace(capability=lambda:dict(available=True))
            kimodo=SimpleNamespace(public_status=lambda _:dict(ready=True))
            unimate=SimpleNamespace(public_status=lambda _:dict(ready=False))
            exec(compile(ast.Module(body=[function],type_ignores=[]),'app.py','exec'),scope)
            with patch.dict(sys.modules,{'native_high_detail':high,'native_game_profile':game,
                                         'face_refine_engine':topos,'generated_animation_runtime':kimodo,
                                         'unimate_runtime':unimate}):
                result=scope['installation_observations']()
            self.assertTrue(result['native-workflows']['ready'])
            self.assertTrue(result['topos']['ready'])
            self.assertTrue(result['kimodo']['ready'])
            self.assertFalse(result['unimate']['ready'])
            self.assertFalse(result['animations']['ready'])
            self.assertEqual(list(root.iterdir()),[])


if __name__ == '__main__':unittest.main()
