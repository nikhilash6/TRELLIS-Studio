"""Real isolated API/catalogue and Server cleanup/accounting, without inference."""
import asyncio
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch
import unittest

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
from _support import isolated_workspace
from studio_workspace import read, write
from workflow_previews import HI3D_PREVIEWS, hi3d_available_previews


def png():
    stream = io.BytesIO()
    Image.new('RGBA', (7, 5), (60, 120, 180, 90)).save(stream, 'PNG')
    return stream.getvalue()


def fixture(folder, workflow='hi3d_comfy_1536'):
    folder.mkdir(parents=True)
    write(folder / 'settings.json', dict(name='Preview fixture', workflow_id=workflow,
        preset=workflow, engine='studio_workflow', workflow_options={},
        workflow_input='workflow-input.png', height_m=1.75, texture_size=2048))
    write(folder / 'status.json', dict(state='error', stage='Synthetic resource guard', progress=60))
    write(folder / 'server-work.json', dict(script='worker.py'))
    for name in ('input.png', 'workflow-input.png'):
        (folder / name).write_bytes(png())
    for preview in HI3D_PREVIEWS:
        (folder / preview['file']).write_bytes(png())
    for phase in ('geometry', 'uv', 'prompts', 'materials'):
        (folder / f'hi3d-{phase}.log').write_text('Synthetic phase log.', encoding='utf-8')
        write(folder / f'hi3d-{phase}-phase-receipt.json', {'fixture': True})
        write(folder / f'hi3d-{phase}-resources.json', {'peak_job_commit_bytes': 12345})
    (folder / 'hi3d-geometry.glb').write_bytes(b'Private checkpoint fixture, not a renderable GLB.')
    write(folder / 'hi3d-geometry-receipt.json', {'fixture': True})
    (folder / 'hi3d-handoff').mkdir()
    (folder / 'hi3d-handoff' / 'donor.bin').write_bytes(b'private UV checkpoint')
    (folder / 'model.glb').write_bytes(b'incomplete model, must be discarded')
    (folder / 'temporary-cache').mkdir()
    (folder / 'temporary-cache' / 'scratch.bin').write_bytes(b'transient cache')


async def request(module, path, *, server=False):
    scope = dict(type='http', asgi={'version': '3.0', 'spec_version': '2.4'}, http_version='1.1',
        scheme='https' if server else 'http', method='GET', path=path, root_path='', query_string=b'',
        headers=[], server=('studio.test' if server else '127.0.0.1', 443 if server else 80),
        **({'trellis.server': True} if server else {}))
    messages = []
    async def receive():
        return {'type': 'http.request', 'body': b'', 'more_body': False}
    async def send(message):
        messages.append(message)
    await module.app(scope, receive, send)
    body = b''.join(item.get('body', b'') for item in messages if item['type'] == 'http.response.body')
    headers = dict(messages[0]['headers'])
    return messages[0]['status'], json.loads(body) if b'application/json' in headers.get(b'content-type', b'') else body


class PreviewCatalogue(unittest.TestCase):
    def test_real_desktop_and_private_server_records_routes_and_isolation(self):
        from server_runtime import PrivateStudio
        async def verify(module, other=None):
            for char, workflow in [('1', 'hi3d_comfy_1024'), ('2', 'hi3d_comfy_1536')]:
                identifier = char * 32
                folder = module.OUTPUT / identifier
                fixture(folder, workflow)
                before = {name: (folder / name).read_bytes() for name in ('settings.json', 'workflow-input.png')}
                expected = hi3d_available_previews(folder, workflow)
                self.assertEqual(module.job_record(folder)['workflow_previews'], expected)
                for route in ('/api/jobs/', '/api/v1/jobs/'):
                    code, record = await request(module, route + identifier, server=other is not None)
                    self.assertEqual(code, 200, record)
                    self.assertEqual(record['state'], 'error')
                    self.assertEqual(record['workflow_previews'], expected)
                    self.assertFalse(record['media']['available'])
                for preview in expected:
                    code, content = await request(module,
                        f"/api/v1/models/{identifier}/files/{preview['file']}", server=other is not None)
                    self.assertEqual(code, 200)
                    self.assertEqual(content, (folder / preview['file']).read_bytes())
                code, _ = await request(module, f'/api/jobs/{identifier}/files/not-a-preview.png')
                self.assertEqual(code, 404)
                if other is not None:
                    self.assertEqual((await request(other, '/api/jobs/' + identifier, server=True))[0], 404)
                    self.assertEqual((await request(other,
                        f'/api/v1/models/{identifier}/files/workflow-hi3d-1024.png', server=True))[0], 404)
                self.assertEqual({name: (folder / name).read_bytes() for name in before}, before)
                (folder / 'workflow-hi3d-1024.png').unlink()
                self.assertNotIn('48', {item['stage'] for item in module.job_record(folder)['workflow_previews']})

        with isolated_workspace('hi3d-preview-routes') as root, patch('gpu_runtime.select_gpu'), \
             patch('gpu_runtime.forward_gpu_to_wsl'), patch('collection_preview.CollectionPreviews.start'):
            import app
            asyncio.run(verify(app))
            private = PrivateStudio(root / 'server' / ('a' * 32), 'a' * 32)
            other = PrivateStudio(root / 'server' / ('b' * 32), 'b' * 32)
            try:
                asyncio.run(verify(private.studio, other.studio))
            finally:
                sys.modules.pop(private.module_name, None)
                sys.modules.pop(other.module_name, None)
                sys.modules.pop('app', None)

    def test_actual_trim_preserves_preview_bytes_and_selectively_keeps_checkpoints(self):
        from server_runtime import PrivateStudio, ServerRuntime
        async def verify(root):
            private = PrivateStudio(root / 'server' / ('a' * 32), 'a' * 32)
            runtime = ServerRuntime(root / 'server', None)
            try:
                for index, (workflow, keep) in enumerate((('hi3d_comfy_1024', True),
                    ('hi3d_comfy_1536', True), ('hi3d_comfy_1024', False), ('hi3d_comfy_1536', False)), 1):
                    folder = private.outputs / (str(index) * 32)
                    fixture(folder, workflow)
                    preserved = {path.name: path.read_bytes() for path in folder.glob('workflow-*.png')}
                    self.assertTrue(await runtime.trim_failed(private, folder, preserve_recovery=keep))
                    self.assertEqual({name: (folder / name).read_bytes() for name in preserved}, preserved)
                    self.assertEqual((folder / 'hi3d-geometry.glb').exists(), keep)
                    self.assertEqual((folder / 'hi3d-handoff' / 'donor.bin').exists(), keep)
                    self.assertFalse((folder / 'model.glb').exists())
                    self.assertFalse((folder / 'temporary-cache').exists())
                    for phase in ('geometry', 'uv', 'prompts', 'materials'):
                        self.assertTrue((folder / f'hi3d-{phase}.log').is_file())
                        self.assertTrue((folder / f'hi3d-{phase}-phase-receipt.json').is_file())
                        self.assertEqual(read(folder / f'hi3d-{phase}-resources.json')['peak_job_commit_bytes'], 12345)
            finally:
                sys.modules.pop(private.module_name, None)
        with isolated_workspace('hi3d-preview-trim') as root, patch('gpu_runtime.select_gpu'), \
             patch('gpu_runtime.forward_gpu_to_wsl'):
            asyncio.run(verify(root))

    def test_quota_reconcile_counts_retained_previews_releases_reservation_and_waits_for_locked_output(self):
        from server_runtime import PrivateStudio, ServerRuntime, MIB, tree_bytes, remove_child
        from server_store import Store
        async def verify(root):
            store = Store(root / 'accounts.sqlite3')
            profile = lambda name: dict(first_name=name, last_name='Fixture', email=name+'@example.test')
            password = 'Synthetic password 3'
            admin = store.bootstrap_admin(profile('admin'), password)
            user = store.create_user(admin['id'], profile('artist'), password, credits=2)['user']
            runtime = ServerRuntime(root / 'server', store)
            private = PrivateStudio(runtime.user_path(user['id']), user['id'])
            runtime.workspaces[user['id']] = private
            try:
                for char, over in [('3', False), ('4', True)]:
                    identifier = char * 32
                    store.update_user(admin['id'], user['id'], {'disk_limit_bytes': 8192 * MIB})
                    store.reserve_job(user['id'], identifier, generation=True, reserve_bytes=4096 * MIB)
                    folder = private.outputs / identifier
                    fixture(folder)
                    original = (folder / 'workflow-hi3d-1024.png').read_bytes()
                    if over:
                        store.update_user(admin['id'], user['id'], {'disk_limit_bytes': 1})
                    else:
                        blocked = folder / 'model.glb'
                        def locked(parent, path):
                            if path == blocked:
                                error = OSError('Synthetic Windows sharing lock')
                                error.winerror = 32
                                raise error
                            return remove_child(parent, path)
                        with patch('server_runtime.remove_child', side_effect=locked):
                            await runtime.reconcile(private, [row for row in store.jobs(user['id']) if row['id'] == identifier])
                        self.assertEqual(store.get_user(user['id'])['storage_reserved_bytes'], 4096 * MIB)
                        self.assertEqual(next(row for row in store.jobs(user['id']) if row['id'] == identifier)['state'], 'reserved')
                    await runtime.reconcile(private, [row for row in store.jobs(user['id']) if row['id'] == identifier])
                    current = store.get_user(user['id'])
                    self.assertEqual(current['storage_reserved_bytes'], 0)
                    self.assertEqual(current['credits'], 2)
                    self.assertEqual(current['credits_reserved'], 0)
                    self.assertEqual(current['disk_used_bytes'], tree_bytes(private.directory))
                    self.assertEqual((folder / 'workflow-hi3d-1024.png').read_bytes(), original)
                    self.assertEqual((folder / 'hi3d-geometry.glb').exists(), not over)
                    self.assertFalse((folder / 'model.glb').exists())
                    if over:
                        self.assertIn('quota', read(folder / 'status.json')['error'].lower())
                    self.assertEqual(next(row for row in store.jobs(user['id']) if row['id'] == identifier)['state'], 'error')
            finally:
                sys.modules.pop(private.module_name, None)
        with isolated_workspace('hi3d-preview-accounting') as root, patch('gpu_runtime.select_gpu'), \
             patch('gpu_runtime.forward_gpu_to_wsl'):
            asyncio.run(verify(root))


if __name__ == '__main__':
    unittest.main()
