"""Editable Hi3D graph recipes, admission, retry and GLB handoff without inference."""
import ast
import asyncio
import copy
import io
import json
import os
from pathlib import Path
import shutil
import struct
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
from generation_profiles import (CHARACTERS_PROFILE, HI3D_COMFY_PROFILES, STARTUP_PROFILE,
                                 ProfileStore, builtin_profiles, hi3d_workflow_settings,
                                 hi3d_workflow_summary)
from studio_workspace import read, write
from _support import isolated_workspace


def textured_glb(path):
    image = io.BytesIO()
    Image.new('RGB', (1, 1), '#447788').save(image, 'PNG')
    positions = struct.pack('<9f', 0, 0, 0, 1, 0, 0, 0, 1, 0)
    binary = positions + struct.pack('<3H', 0, 1, 2) + b'\0\0' + image.getvalue()
    document = dict(asset={'version': '2.0'}, scene=0, scenes=[{'nodes': [0]}], nodes=[{'mesh': 0}],
        buffers=[{'byteLength': len(binary)}], bufferViews=[{'buffer': 0, 'byteOffset': 0, 'byteLength': 36},
            {'buffer': 0, 'byteOffset': 36, 'byteLength': 6},
            {'buffer': 0, 'byteOffset': 44, 'byteLength': len(image.getvalue())}],
        accessors=[{'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3',
                    'min': [0, 0, 0], 'max': [1, 1, 0]},
                   {'bufferView': 1, 'componentType': 5123, 'count': 3, 'type': 'SCALAR'}],
        meshes=[{'primitives': [{'attributes': {'POSITION': 0}, 'indices': 1, 'material': 0}]}],
        materials=[{'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}],
        textures=[{'source': 0}], images=[{'bufferView': 2, 'mimeType': 'image/png'}])
    encoded = json.dumps(document).encode()
    encoded += b' ' * (-len(encoded) % 4)
    binary += b'\0' * (-len(binary) % 4)
    path.write_bytes(struct.pack('<III', 0x46546c67, 2, 28 + len(encoded) + len(binary))
        + struct.pack('<II', len(encoded), 0x4e4f534a) + encoded
        + struct.pack('<II', len(binary), 0x004e4942) + binary)
    return document, binary


class ProfileContracts(unittest.TestCase):
    def test_selectable_builtins_and_retired_character_recipe_preserve_history(self):
        catalogue = {p['id']: p for p in builtin_profiles()}
        self.assertEqual(STARTUP_PROFILE, 'high_detail_native')
        self.assertTrue(catalogue[CHARACTERS_PROFILE]['retired'])
        for key, resolution in [('hi3d_comfy_1024', 1024), ('hi3d_comfy_1536', 1536)]:
            profile = catalogue[key]
            self.assertEqual(profile['name'], f'High Detail · Hi3D {resolution}')
            for text in [profile['name'], profile['description'], profile['workflow']['label'],
                         profile['workflow']['recipe_note']]:
                self.assertNotIn('comfy', text.casefold())
            self.assertEqual(profile['workflow']['target_faces'], 0)
            self.assertFalse(profile['workflow']['fixed_recipe'])
            self.assertTrue(profile['workflow']['custom_profiles'])
            self.assertTrue(profile['workflow']['advanced'])
            self.assertTrue(profile['workflow']['topology']['columns'])
            self.assertEqual(profile['settings']['texture_size'], 2048)
            self.assertEqual(profile['settings']['seed'], int(profile['settings']['workflow_options']['24']['seed']))
            self.assertEqual(profile['experimental'], resolution == 1536)
        with TemporaryDirectory() as directory:
            store = ProfileStore(Path(directory) / 'profiles.json')
            previous = store.save({'name': 'Saved historical recipe', 'settings': {
                'preset': 'high_detail_native', 'workflow_options': catalogue[CHARACTERS_PROFILE]['settings']['workflow_options']}})
            before = store.path.read_bytes()
            self.assertIn(previous, store.list())
            self.assertEqual(store.path.read_bytes(), before)

    def test_named_knobs_are_editable_and_do_not_mutate_baseline_or_saved_recipe(self):
        for key in HI3D_COMFY_PROFILES:
            baseline = hi3d_workflow_settings(key)
            edited = hi3d_workflow_settings(key, {'24': {'seed': 123456, 'steps': 13},
                '42': {'steps': 26}, '374': {'atlas_size': 4096}, '377': {'texture_size': 4096},
                **({'341': {'normal_map_resolution': 4096}} if key == 'hi3d_comfy_lowpoly_1024' else {})})
            self.assertEqual((int(edited['24']['seed']), edited['24']['steps'], edited['42']['steps'],
                              hi3d_workflow_summary(key, edited)['texture_size']), (123456, 13, 26, 4096))
            self.assertEqual(hi3d_workflow_settings(key), baseline)
            self.assertEqual(hi3d_workflow_settings(key, {}, saved={}), baseline)
            with TemporaryDirectory() as directory:
                store = ProfileStore(Path(directory) / 'profiles.json')
                saved = store.save({'name': 'Personal Hi3D graph', 'settings': {
                    'preset': key, 'workflow_options': edited}})
                self.assertEqual(store.list()[-1], saved)
                self.assertEqual(saved['settings']['workflow_options'], edited)
                retried = hi3d_workflow_settings(key, {'24': {'steps': 14}}, saved=edited)
                self.assertEqual((retried['24']['steps'], int(retried['24']['seed'])), (14, 123456))
                self.assertEqual(saved['settings']['workflow_options'], edited)
            for value in [False, [], 'invalid', {'seed': 42}, {'24': {'unknown': 1}}, {'24': {'steps': 0}}]:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    hi3d_workflow_settings(key, value)
                with self.assertRaises(ValueError):
                    hi3d_workflow_settings(key, saved=value)

    def test_server_reservation_and_finisher_precedence(self):
        from server_runtime import reserve_bytes, MIB
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            (folder / 'source.glb').write_bytes(b'x' * 1024)
            for key in HI3D_COMFY_PROFILES:
                settings = {'workflow_id': key}
                self.assertEqual(reserve_bytes(settings, 'worker.py', folder), 4096 * MIB)
                self.assertEqual(reserve_bytes({**settings, 'source_kind': 'reference_retexture'},
                    'model_finishing_worker.py', folder), 128 * MIB + 3 * 1024)


class ApiContracts(unittest.TestCase):
    def test_real_server_admission_charges_credit_and_reserves_quota_atomically(self):
        from builtin_multiview_profile import request
        from server_lan import PASSWORD
        from server_store import Store, StoreError
        from server_runtime import ServerRuntime, PrivateStudio, MIB
        from fastapi.responses import JSONResponse

        async def verify(root):
            store = Store(root / 'accounts.sqlite3')
            profile = lambda name: dict(first_name=name, last_name='Fixture', email=name+'@example.test')
            admin = store.bootstrap_admin(profile('admin'), PASSWORD)
            user = store.create_user(admin['id'], profile('operator'), PASSWORD, credits=0)['user']
            runtime = ServerRuntime(root, store)
            private = PrivateStudio(runtime.user_path(user['id']), user['id'])
            runtime.workspaces[user['id']] = private
            module = private.studio
            module.STUDIO.workspace.queue['paused'] = True
            upload_id = '9' * 32
            upload = private.state / 'uploads' / upload_id
            upload.mkdir(parents=True)
            Image.new('RGB', (12, 16), 'gray').save(upload / 'input.png')
            write(upload / 'upload.json', {'kind': 'image', 'file': 'input.png', 'name': 'fixture.png'})
            payload = dict(upload_id=upload_id, profile_id='hi3d_comfy_1024')
            original = (upload / 'input.png').read_bytes()
            async def invoke():
                code, body = await request(module, 'POST', '/api/v1/generations', payload, server=True)
                return JSONResponse(body, status_code=code)
            try:
                with patch.dict(sys.modules, {'hi3d_comfy': SimpleNamespace(
                        runtime_status=lambda _: {'available': True, 'reason': ''})}):
                    with self.assertRaises(StoreError) as denied:
                        await runtime.submit(user, private, '/api/v1/generations', 0, invoke)
                    self.assertEqual(denied.exception.status, 402)
                    self.assertFalse(list(private.outputs.iterdir()))
                    self.assertEqual(private.workspace.queue['items'], [])
                    store.update_user(admin['id'], user['id'], dict(credits=1, reason='Synthetic test allowance',
                                                                  disk_limit_bytes=8 * MIB))
                    with self.assertRaises(StoreError) as denied:
                        await runtime.submit(user, private, '/api/v1/generations', 0, invoke)
                    self.assertEqual(denied.exception.status, 413)
                    self.assertFalse(list(private.outputs.iterdir()))
                    store.update_user(admin['id'], user['id'], dict(disk_limit_bytes=8192 * MIB))
                    response = await runtime.submit(user, private, '/api/v1/generations', 0, invoke)
                    self.assertEqual(response.status_code, 202)
                    fresh = store.get_user(user['id'])
                    self.assertEqual((fresh['credits'], fresh['credits_reserved'], fresh['credits_available']), (1, 1, 0))
                    self.assertEqual(fresh['storage_reserved_bytes'], 4096 * MIB)
                    self.assertEqual(len(store.jobs(user['id'])), 1)
                    self.assertEqual((upload / 'input.png').read_bytes(), original)
            finally:
                sys.modules.pop(private.module_name, None)

        with isolated_workspace('hi3d-billing') as root, patch('gpu_runtime.select_gpu'), \
             patch('gpu_runtime.forward_gpu_to_wsl'), patch('collection_preview.CollectionPreviews.start'):
            asyncio.run(verify(root / 'server'))

    def test_desktop_server_edit_copy_submit_retry_and_old_empty_recipe_isolation(self):
        from builtin_multiview_profile import request
        from server_runtime import PrivateStudio

        async def verify(module, server):
            module.STUDIO.workspace.queue['paused'] = True
            identifier = '7' * 32
            upload = module.STUDIO.workspace.root / 'uploads' / identifier
            upload.mkdir(parents=True)
            Image.new('RGB', (24, 32), 'gray').save(upload / 'input.png')
            write(upload / 'upload.json', {'kind': 'image', 'file': 'input.png', 'name': 'fixture.png'})
            capability = {'available': True, 'reason': ''}
            runtime = Mock(side_effect=lambda profile_id: dict(capability))
            workflow_capability = module.workflow_capability
            def available(profile_id, *args, **kwargs):
                return (workflow_capability(profile_id, *args, **kwargs) if profile_id in HI3D_COMFY_PROFILES
                        else {'available': True, 'reason': ''})
            with patch.dict(sys.modules, {'hi3d_comfy': SimpleNamespace(runtime_status=runtime)}), \
                 patch.object(module, 'workflow_capability', side_effect=available), \
                 patch.object(module, 'launch_worker', side_effect=AssertionError('No inference')):
                code, catalogue = await request(module, 'GET', '/api/v1/profiles', server=server)
                self.assertEqual(code, 200)
                self.assertEqual(catalogue['default_profile'], 'game_d')
                self.assertEqual(catalogue['startup_profile'], 'high_detail_native')
                profiles = {p['id']: p for p in catalogue['profiles']}
                self.assertTrue(profiles[CHARACTERS_PROFILE]['retired'])
                for key in HI3D_COMFY_PROFILES:
                    self.assertTrue(profiles[key]['workflow']['available'])
                    overrides = {'24': {'seed': 765432, 'steps': 13},
                                 '374': {'atlas_size': 4096}, '377': {'texture_size': 4096}}
                    if key == 'hi3d_comfy_lowpoly_1024':
                        overrides.update({'335': {'target_tris': 14000}, '341': {'normal_map_resolution': 4096}})
                    payload = dict(upload_id=identifier, profile_id=key, name='Edited graph fixture', height_m=1.75,
                                   overrides={'workflow_options': overrides})
                    code, response = await request(module, 'POST', '/api/v1/generations', payload, server=server)
                    self.assertEqual(code, 202, response)
                    folder = module.OUTPUT / response['id']
                    saved = read(folder / 'settings.json')
                    self.assertEqual(saved['workflow_id'], key)
                    expected = hi3d_workflow_settings(key, overrides)
                    self.assertEqual(saved['workflow_options'], expected)
                    self.assertEqual(saved['height_m'], 1.75)
                    self.assertEqual(saved['seed'], 765432)
                    self.assertEqual((saved['triangles'], saved['texture_size']),
                                     (14000 if key == 'hi3d_comfy_lowpoly_1024' else 0, 4096))
                    before = (folder / 'settings.json').read_bytes()
                    revised, priority, sources = module.STUDIO.retry_recipe(folder, saved, 0,
                        {'height_m': 2, 'priority': 1, 'workflow_options': {'42': {'steps': 27}}})
                    self.assertEqual((revised['height_m'], priority), (2, 1))
                    self.assertEqual(revised['workflow_options']['42']['steps'], 27)
                    self.assertEqual(int(revised['workflow_options']['24']['seed']), 765432)
                    self.assertTrue(all(source.is_file() for source in sources))
                    self.assertEqual((folder / 'settings.json').read_bytes(), before)
                    legacy = dict(saved, workflow_options={}, fixed_recipe=True, seed=None, texture_size=2048)
                    replay, _, _ = module.STUDIO.retry_recipe(folder, legacy, 0, {})
                    self.assertEqual(replay['workflow_options'], hi3d_workflow_settings(key))
                    self.assertEqual(legacy['workflow_options'], {})
                    self.assertFalse(replay['fixed_recipe'])
                    write(folder / 'status.json', {'state': 'error', 'stage': 'Synthetic failure', 'progress': 0})
                    code, retried = await request(module, 'POST', '/api/queue/' + response['id'] + '/retry',
                        {'workflow_options': {'42': {'steps': 29}}}, server=server)
                    self.assertEqual(code, 202, retried)
                    retry_folder = module.OUTPUT / retried['id']
                    retry_settings = read(retry_folder / 'settings.json')
                    self.assertEqual(retry_settings['retry_of'], response['id'])
                    self.assertEqual(retry_settings['workflow_options']['42']['steps'], 29)
                    self.assertEqual(int(retry_settings['workflow_options']['24']['seed']), 765432)
                    self.assertEqual((retry_folder / saved['workflow_input']).read_bytes(),
                                     (folder / saved['workflow_input']).read_bytes())
                    self.assertEqual((folder / 'settings.json').read_bytes(), before)
                    code, personal = await request(module, 'POST', '/api/profiles', dict(
                        name='Personal graph '+key, settings={'preset': key, 'workflow_options': overrides}), server=server)
                    self.assertEqual(code, 201, personal)
                    self.assertEqual(personal['settings']['workflow_options'], expected)
                    code, listed = await request(module, 'GET', '/api/v1/profiles', server=server)
                    self.assertEqual(code, 200)
                    hydrated = next(p for p in listed['profiles'] if p['id'] == personal['id'])
                    self.assertEqual(hydrated['settings']['workflow_options'], expected)
                    self.assertEqual(hydrated['workflow']['texture_size'], 4096)
                    self.assertIn('4K', hydrated['workflow']['label'])
                    self.assertTrue(hydrated['workflow']['topology']['columns'])
                    code, copied = await request(module, 'POST', '/api/v1/generations', dict(
                        upload_id=identifier, profile_id=personal['id'], overrides={
                            'workflow_options': {'42': {'steps': 28}}}), server=server)
                    self.assertEqual(code, 202, copied)
                    copy_settings = read(module.OUTPUT / copied['id'] / 'settings.json')
                    self.assertEqual(copy_settings['profile']['id'], personal['id'])
                    self.assertEqual((int(copy_settings['workflow_options']['24']['seed']),
                                      copy_settings['workflow_options']['42']['steps']), (765432, 28))
                    self.assertEqual(copy_settings['texture_size'], 4096)
                    for changes in [{'seed': 42}, {'workflow_options': {'42': {'unknown': 1}}}]:
                        with self.assertRaises(ValueError):
                            module.STUDIO.retry_recipe(folder, saved, 0, changes)
                    for extra in [dict(seed=42), dict(overrides={'triangles': 1000}),
                                  dict(overrides={'workflow_options': {'42': {'unknown': 1}}}),
                                  dict(overrides={'texture_size': 2048}),
                                  dict(texture_method='ultratex'),
                                  dict(overrides={'resolution': HI3D_COMFY_PROFILES[key]['resolution']}),
                                  dict(overrides={'remove_bg': False}), dict(overrides={'resolution': 512})]:
                        before_ids = set(module.OUTPUT.iterdir())
                        code, body = await request(module, 'POST', '/api/v1/generations', {**payload, **extra}, server=server)
                        self.assertEqual(code, 400, body)
                        self.assertEqual(set(module.OUTPUT.iterdir()), before_ids)
                    capability.update(available=False, reason='Configure the dedicated Hi3D runtime.')
                    code, body = await request(module, 'POST', '/api/v1/generations', payload, server=server)
                    self.assertEqual(code, 503, body)
                    self.assertIn('dedicated', body['detail'])
                    capability.update(available=True, reason='')

        with isolated_workspace('hi3d-comfy-profiles') as root, patch('gpu_runtime.select_gpu'), \
             patch('gpu_runtime.forward_gpu_to_wsl'), patch('collection_preview.CollectionPreviews.start'):
            import app
            asyncio.run(verify(app, False))
            private = PrivateStudio(root / 'server' / ('a' * 32), 'a' * 32)
            self.assertFalse(private.studio.low_poly_allowed())
            private.studio.WORKSPACE_CONFIG['low_poly_access'] = True
            other = PrivateStudio(root / 'server' / ('b' * 32), 'b' * 32)
            try:
                asyncio.run(verify(private.studio, True))
                created = next(p.name for p in private.outputs.iterdir() if len(p.name) == 32)
                self.assertEqual(asyncio.run(request(other.studio, 'GET', '/api/jobs/' + created, server=True))[0], 404)
            finally:
                sys.modules.pop(private.module_name, None)
                sys.modules.pop(other.module_name, None)


class WorkerHandoff(unittest.TestCase):
    def test_actual_worker_preserves_mesh_material_bytes_and_only_places_scene(self):
        import comfy_profiles
        tree = ast.parse((ROOT / 'worker.py').read_text(encoding='utf-8'))
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in ('generate_standalone_workflow', 'native_document_bounds')]
        for key in HI3D_COMFY_PROFILES:
            with TemporaryDirectory() as directory:
                folder = Path(directory)
                source = folder / 'workflow-input.png'
                source.write_bytes(b'original fixture bytes')
                expected = hi3d_workflow_settings(key, {'24': {'seed': 24680}, '42': {'steps': 26}})
                settings = dict(name='Fixture', workflow_id=key, workflow_options=expected, view_mode='single',
                                workflow_input=source.name, height_m=2, **hi3d_workflow_summary(key, expected))
                events = []
                scope = dict(settings=settings, JOB=folder, Path=Path, TemporaryDirectory=TemporaryDirectory,
                             np=np, os=os, json=json, struct=struct, shutil=shutil, time=time,
                             started=time.time(), status=lambda *a, **k: events.append((a, k)))
                exec(compile(ast.Module(body=functions, type_ignores=[]), 'worker.py', 'exec'), scope)
                original = {}
                def run(profile_id, image, output, job, *, progress, workflow_options):
                    self.assertEqual((profile_id, image, job), (key, source, folder))
                    self.assertEqual(workflow_options, expected)
                    original['document'], original['binary'] = textured_glb(output)
                    return {'engine': 'fixture Hi3D', 'workflow_options': workflow_options}
                with patch.object(comfy_profiles, 'run_profile', side_effect=run) as runner, \
                     patch('native_recovery.clear_completed', side_effect=AssertionError('No native recovery')):
                    scope['generate_standalone_workflow']()
                runner.assert_called_once()
                data = (folder / 'model.glb').read_bytes()
                size = struct.unpack_from('<I', data, 12)[0]
                document = json.loads(data[20:20+size])
                binary = data[28+size:]
                self.assertEqual(binary, original['binary'])
                for field in ['meshes', 'accessors', 'bufferViews', 'materials', 'textures', 'images']:
                    self.assertEqual(document[field], original['document'][field])
                self.assertEqual(document['nodes'][-1]['scale'], [2, 2, 2])
                self.assertEqual(source.read_bytes(), b'original fixture bytes')
                self.assertEqual(events[-1][0], ('done', 'Model ready', 100))
                # The original profiles stored no per-node recipe and used
                # metadata that is now superseded by the hydrated graph.
                expected = hi3d_workflow_settings(key)
                settings.update(workflow_options={}, seed=None, fixed_recipe=True,
                                geometry_backend='comfy_trellis2_int8_hi3d')
                legacy_before = copy.deepcopy(settings)
                with patch.object(comfy_profiles, 'run_profile', side_effect=run) as runner:
                    scope['generate_standalone_workflow']()
                runner.assert_called_once()
                self.assertEqual(settings, legacy_before)
                self.assertEqual(events[-1][1]['result']['seed'], int(expected['24']['seed']))
                settings['workflow_options'] = {'24': {'steps': 0}}
                with patch.object(comfy_profiles, 'run_profile') as runner, self.assertRaises(ValueError):
                    scope['generate_standalone_workflow']()
                runner.assert_not_called()


class FailedCheckpointRetention(unittest.TestCase):
    def test_server_retains_geometry_and_diagnostics_without_retaining_scratch(self):
        from server_runtime import ServerRuntime
        async def verify():
            with TemporaryDirectory() as directory:
                root = Path(directory)
                workspace = SimpleNamespace(outputs=root/'outputs', face_previews=root/'faces',
                                            generated_animations=root/'animations')
                folder = workspace.outputs / ('e' * 32)
                folder.mkdir(parents=True)
                write(folder/'settings.json', {'workflow_id': 'hi3d_comfy_1536'})
                names = ['hi3d-geometry.glb', 'hi3d-geometry-receipt.json', 'hi3d-comfy.log',
                         'hi3d-comfy-prompt.json', 'hi3d-memory-stop.json', 'scratch.bin']
                for name in names:
                    (folder/name).write_bytes(b'fixture')
                with patch('native_recovery.availability', return_value={'available': False}):
                    await ServerRuntime.trim_failed(SimpleNamespace(), workspace, folder)
                    self.assertTrue((folder/'hi3d-geometry.glb').is_file())
                    self.assertTrue((folder/'hi3d-comfy.log').is_file())
                    self.assertTrue((folder/'hi3d-memory-stop.json').is_file())
                    self.assertFalse((folder/'scratch.bin').exists())
                    # A quota cleanup may still reclaim the large checkpoint.
                    await ServerRuntime.trim_failed(SimpleNamespace(), workspace, folder, preserve_recovery=False)
                    self.assertFalse((folder/'hi3d-geometry.glb').exists())
                    self.assertTrue((folder/'hi3d-comfy.log').is_file())
        asyncio.run(verify())


if __name__ == '__main__':
    unittest.main()
