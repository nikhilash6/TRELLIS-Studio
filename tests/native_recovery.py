"""Verified native restart points, atomic publication and isolated API retries on CPU."""

import asyncio
from contextlib import contextmanager, nullcontext
from functools import partial
import json
from importlib.util import find_spec
import os
from pathlib import Path
import sys
import socket
import threading
import time
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import native_high_detail as native
import native_recovery as recovery
from native_workflow_options import settings as workflow_settings, summary
from studio_workspace import read, write


@contextmanager
def client_for(app):
    import requests
    import uvicorn
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=port, log_level='error'))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(150):
            if server.started:
                break
            time.sleep(.04)
        assert server.started
        yield SimpleNamespace(get=lambda path, **kwargs: requests.get(base + path, timeout=10, **kwargs),
                              post=lambda path, **kwargs: requests.post(base + path, timeout=10, **kwargs))
    finally:
        server.should_exit = True
        thread.join(8)
        assert not thread.is_alive()


def fixture(folder):
    folder.mkdir(parents=True, exist_ok=True)
    recipe = workflow_settings('high_detail_native', {'25': {'texture_method': 'ultratex'}})
    settings = dict(name='Native recovery fixture', workflow_id='high_detail_native',
                    preset='high_detail_native', workflow_input='workflow-input.png', workflow_options=recipe,
                    height_m=1.8, **summary('high_detail_native', recipe))
    write(folder / 'settings.json', settings)
    write(folder / 'status.json', dict(state='error', stage='UV interrupted', progress=90))
    (folder / 'input.png').write_bytes(b'original reference')
    (folder / 'workflow-input.png').write_bytes(b'pipeline reference')
    vertices = np.array([[0., 0., 0.], [.4, 0., 0.], [0., .4, 0.]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    normals = np.tile([0., 0., 1.], (3, 1))
    assert recovery.save_mesh(folder, vertices, faces, normals, recipe, native._provenance(recipe))
    return settings, recipe, (vertices, faces, normals)


class CheckpointTests(unittest.TestCase):
    def test_completed_model_remains_done_when_checkpoint_cleanup_is_rejected(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            write(folder / 'status.json', dict(state='done', stage='Model ready', progress=100))
            (folder / 'model.glb').write_bytes(b'published model')
            before = {p.name: p.read_bytes() for p in folder.iterdir()}
            for failure in (ValueError('Recovery directory replaced by link'), PermissionError('Reader holds file')):
                with patch.object(recovery, 'clear', side_effect=failure):
                    self.assertFalse(recovery.clear_completed(folder))
                self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, before)

    def test_roundtrip_exact_buffers_and_recipe_reference_integrity(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            settings, recipe, expected = fixture(folder)
            manifest, payload = recovery.inspect(folder, settings)
            arrays = recovery.load_mesh(payload)
            for name, value in zip(('vertices', 'faces', 'normals'), expected):
                np.testing.assert_array_equal(arrays[name], value)
                self.assertEqual(arrays[name].dtype, value.dtype)
            self.assertEqual(manifest['recipe'], recipe)
            self.assertEqual(recovery.availability(folder, settings)['stage'], 'pre_uv')
            with self.assertRaisesRegex(ValueError, 'matching'):
                recovery.inspect(folder, settings | {'height_m': 2.})
            (folder / 'input.png').write_bytes(b'changed reference')
            with self.assertRaisesRegex(ValueError, 'references'):
                recovery.inspect(folder, settings)

    def test_incomplete_publication_keeps_previous_checkpoint_and_compacts(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            settings, recipe, arrays = fixture(folder)
            original, payload = recovery.inspect(folder, settings)
            with patch.object(recovery, 'write', side_effect=OSError('Interrupted manifest')):
                with self.assertRaises(OSError):
                    recovery.save_mesh(folder, *arrays, recipe, {})
            self.assertEqual(recovery.inspect(folder, settings)[0], original)
            recovery.compact(folder)
            self.assertEqual({path.name for path in (folder / recovery.DIRECTORY).iterdir()},
                             {'manifest.json', payload.name})
            donor = folder / 'donor.glb'
            donor.write_bytes(b'UV donor')
            recovery.save_donor(folder, donor, recipe, {'triangles': 1})
            current, saved = recovery.inspect(folder, settings)
            self.assertEqual(current['stage'], 'uv_ready')
            self.assertEqual(saved.read_bytes(), donor.read_bytes())
            self.assertFalse(payload.exists())

    def test_tampering_unsupported_recipe_and_unsafe_manifest_are_rejected(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            settings, recipe, arrays = fixture(folder)
            manifest, payload = recovery.inspect(folder, settings)
            content = payload.read_bytes()
            payload.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
            self.assertFalse(recovery.availability(folder, settings)['available'])
            payload.write_bytes(content)
            write(folder / recovery.DIRECTORY / 'manifest.json', manifest | {'payload': {'file': '../outside.npz'}})
            with self.assertRaisesRegex(ValueError, 'payload'):
                recovery.inspect(folder, settings)
            self.assertIn('High Detail', recovery.reason(settings | {'workflow_id': 'game_asset_native'}))
            self.assertFalse(recovery.availability(folder, settings | {'workflow_options': {'25': {'texture_method': 'trellis2'}}})['available'])

    @unittest.skipUnless(find_spec('trimesh'), 'requires the Studio mesh runtime')
    def test_uv_resume_uses_preprocessed_coordinates_without_loading_neural_models(self):
        import trimesh
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            settings, recipe, arrays = fixture(folder)
            def unwrap(pipeline, mesh, material):
                self.assertIs(pipeline.preprocess_mesh(mesh), mesh)
                np.testing.assert_array_equal(mesh.vertices, arrays[0])
                np.testing.assert_array_equal(mesh.faces, arrays[1])
                return trimesh.Trimesh(vertices=mesh.vertices, faces=mesh.faces, process=False,
                    visual=trimesh.visual.TextureVisuals(uv=np.array([[0., 0.], [1., 0.], [0., 1.]])))
            with (patch.object(native, '_configure'), patch.object(native, '_unwrap_for_ultratex', side_effect=unwrap),
                  patch.object(native, '_load_model', side_effect=AssertionError('GGUF must remain unloaded')),
                  patch('workflow_previews.save_preview')):
                output = folder / 'resumed.glb'
                result = native._resume_uv_donor(output, folder, recipe, {}, Mock(), 0.)
            self.assertTrue(output.is_file())
            self.assertEqual(result['triangles'], 1)
            self.assertEqual(recovery.inspect(folder, settings)[0]['stage'], 'uv_ready')

    def test_material_resume_reuses_verified_uv_donor_and_never_starts_geometry(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            settings, recipe, _ = fixture(folder)
            donor = folder / 'donor.glb'
            donor.write_bytes(b'verified donor')
            recovery.save_donor(folder, donor, recipe, {'triangles': 1})
            def texture(staging, reference, destination, scratch, mask, size, progress, **kwargs):
                self.assertEqual(staging.read_bytes(), b'verified donor')
                destination.write_bytes(b'resumed texture')
                return {'engine': 'fixture'}
            with (patch.object(native, '_runtime', return_value={}), patch.object(native, '_configure'),
                  patch.object(native, 'ultratex_status', return_value={'available': True}),
                  patch.object(native, '_check_geometry_backend', side_effect=AssertionError('No geometry check')),
                  patch.object(native, '_isolated_ultratex_donor', side_effect=AssertionError('No geometry subprocess')),
                  patch.object(native, '_load_model', side_effect=AssertionError('No GGUF')),
                  patch('native_pixal3d.pending_texture_mask', return_value=nullcontext(Mock())),
                  patch.object(native, '_retexture_ultratex', side_effect=texture),
                  patch('workflow_previews.save_preview')):
                result = native.run_profile(folder / 'input.png', folder / 'result.glb', folder, recipe, resume=True)
            self.assertEqual(result['resumed_from'], 'uv_ready')


@unittest.skipIf(os.environ.get('TRELLIS_RECOVERY_UNIT_ONLY') == '1', 'API tests require the Studio web runtime')
class ApiTests(unittest.TestCase):
    def test_server_recovery_is_private_and_uses_existing_credit_quota_and_cancellation_policy(self):
        from _support import isolated_workspace
        from server_lan import account, call, eventually, login, serve
        from fastapi.staticfiles import StaticFiles
        with (TemporaryDirectory() as directory, isolated_workspace('native-recovery-server'),
              patch('server_app.StaticFiles', partial(StaticFiles, check_dir=False))):
            data = Path(directory).resolve()
            token = 'checkpoint-test-setup'
            with serve(data, token) as (base, _):
                admin_id = call(base, 'POST', '/server/api/setup', 201,
                                json={**account('admin'), 'token': token}).json()['user']['id']
            with serve(data) as (base, state):
                state.runtime.paused = True
                for name in ('alice', 'bob'):
                    call(base, 'POST', '/server/api/register', 201, json=account(name))
                users = {u['first_name']: u for u in state.store.all_users()}
                for name in ('alice', 'bob'):
                    state.store.update_user(admin_id, users[name]['id'], {'status': 'active', 'disk_limit_bytes': 1024**3})
                alice, _ = login(base, 'alice')
                bob, _ = login(base, 'bob')
                call(base, 'GET', '/api/jobs', client=alice)
                workspace = state.runtime.workspaces[users['alice']['id']]
                identifier = 'a' * 32
                folder = workspace.outputs / identifier
                fixture(folder)
                workspace.workspace.enqueue(identifier)
                with patch.object(workspace.studio, 'require_workflow_options'):
                    path = f'/api/v1/queue/{identifier}'
                    self.assertTrue(call(base, 'GET', path + '/recovery', client=alice).json()['available'])
                    call(base, 'GET', path + '/recovery', 404, client=bob)
                    call(base, 'POST', path + '/retry', 404, client=bob, json={'resume_from_checkpoint': True})
                    before = {p.name for p in workspace.outputs.iterdir()}
                    call(base, 'POST', path + '/retry', 402, client=alice, json={'resume_from_checkpoint': True})
                    self.assertEqual({p.name for p in workspace.outputs.iterdir()}, before)
                    state.store.update_user(admin_id, users['alice']['id'], {'credit_delta': 1, 'reason': 'Fixture',
                                                                            'disk_limit_bytes': 0})
                    call(base, 'POST', path + '/retry', 413, client=alice, json={'resume_from_checkpoint': True})
                    state.store.update_user(admin_id, users['alice']['id'], {'disk_limit_bytes': 1024**3})
                    response = call(base, 'POST', path + '/retry', 202, client=alice,
                                    json={'resume_from_checkpoint': True}).json()
                    current = state.store.get_user(users['alice']['id'])
                    self.assertEqual(current['credits_reserved'], 1)
                    self.assertEqual(current['credits_available'], 0)
                    target = workspace.outputs / response['id']
                    recovery.inspect(target, read(target / 'settings.json'))
                    call(base, 'POST', response['status_url'] + '/cancel', client=alice)
                    eventually(lambda: state.store.get_user(users['alice']['id'])['credits_reserved'] == 0)
                    self.assertEqual(state.store.get_user(users['alice']['id'])['credits'], 1)
                    self.assertTrue((target / recovery.DIRECTORY).is_dir())

    def test_desktop_retry_clones_checkpoint_and_preserves_original_and_full_retry(self):
        from _support import isolated_workspace
        with isolated_workspace('native-recovery'):
            import app
            identifier = 'a' * 32
            folder = app.OUTPUT / identifier
            settings, recipe, _ = fixture(folder)
            app.STUDIO.workspace.queue['paused'] = True
            app.STUDIO.workspace.enqueue(identifier)
            original = {p.relative_to(folder): p.read_bytes() for p in folder.rglob('*') if p.is_file()}
            with patch.object(app, 'require_workflow_options'), client_for(app.app) as client:
                state = client.get(f'/api/v1/queue/{identifier}/recovery')
                self.assertEqual(state.status_code, 200, state.text)
                self.assertTrue(state.json()['available'])
                response = client.post(f'/api/v1/queue/{identifier}/retry', json={'resume_from_checkpoint': True})
                self.assertEqual(response.status_code, 202, response.text)
                target = app.OUTPUT / response.json()['id']
                revised = read(target / 'settings.json')
                self.assertTrue(revised['native_resume'])
                self.assertEqual(revised['workflow_options'], settings['workflow_options'])
                recovery.inspect(target, revised)
                self.assertEqual({p.relative_to(folder): p.read_bytes() for p in folder.rglob('*') if p.is_file()}, original)
                response = client.post(f'/api/v1/queue/{identifier}/retry', json={'resume_from_checkpoint': True, 'height_m': 2.})
                self.assertEqual(response.status_code, 400)
                response = client.post(f'/api/v1/queue/{identifier}/retry', json={'resume_from_checkpoint': 'yes'})
                self.assertEqual(response.status_code, 422)
                response = client.post(f'/api/v1/queue/{identifier}/retry', json={})
                self.assertEqual(response.status_code, 202, response.text)
                plain = app.OUTPUT / response.json()['id']
                self.assertNotIn('native_resume', read(plain / 'settings.json'))
                self.assertFalse((plain / recovery.DIRECTORY).exists())
                self.assertEqual(client.get('/api/v1/queue/' + 'b' * 32 + '/recovery').status_code, 404)

    def test_server_failure_cleanup_preserves_verified_checkpoint_unless_over_quota(self):
        from server_runtime import ServerRuntime
        with TemporaryDirectory() as directory:
            outputs = Path(directory) / 'outputs'
            folder = outputs / ('a' * 32)
            fixture(folder)
            (folder / 'incomplete-output.bin').write_bytes(b'incomplete result')
            workspace = SimpleNamespace(outputs=outputs, generated_animations=outputs.parent / 'animations',
                                        face_previews=outputs.parent / 'faces')
            runtime = ServerRuntime.__new__(ServerRuntime)
            self.assertTrue(asyncio.run(runtime.trim_failed(workspace, folder)))
            self.assertTrue((folder / recovery.DIRECTORY).is_dir())
            self.assertFalse((folder / 'incomplete-output.bin').exists())
            self.assertTrue(asyncio.run(runtime.trim_failed(workspace, folder, preserve_recovery=False)))
            self.assertFalse((folder / recovery.DIRECTORY).exists())


if __name__ == '__main__':
    unittest.main()
