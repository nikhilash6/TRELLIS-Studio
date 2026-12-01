"""Exercise the shared profile catalogue and collection transfer without launching Studio."""
import asyncio
import json
import struct
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import UploadFile
from starlette.requests import Request
from collection_preview import CollectionPreviews
from generation_profiles import PIXAL_MULTIVIEW_PROFILE, builtin_profiles
from native_workflow_options import settings as workflow_settings
from server_runtime import PrivateStudio
from studio_transfer import build


async def request(module, method, path, body=None, *, server=False):
    payload = json.dumps(body).encode() if body is not None else b''
    scope = dict(type='http', asgi={'version': '3.0', 'spec_version': '2.4'}, http_version='1.1',
                 scheme='https' if server else 'http', method=method, path=path,
                 root_path='', query_string=b'', headers=[(b'content-type', b'application/json')],
                 server=('studio.test' if server else '127.0.0.1', 443 if server else 80))
    if server:
        scope['trellis.server'] = True

    async def receive():
        return {'type': 'http.request', 'body': payload, 'more_body': False}

    messages = []

    async def send(message):
        messages.append(message)

    await module.app(scope, receive, send)
    assert messages[0]['type'] == 'http.response.start', messages
    result = b''.join(message.get('body', b'') for message in messages if message['type'] == 'http.response.body')
    return messages[0]['status'], json.loads(result) if result else None


def native_options():
    defaults = workflow_settings('high_detail_native')
    for stage in defaults.values():
        stage.pop('seed', None)
    defaults['44']['geometry_backend'] = 'pixal3d'
    defaults['25'].update(texture_method='ultratex', ultratex_size=2048)
    return defaults


async def check_catalogue(module, *, server):
    previous_recipe = dict(name='High Detail - Pixal3D Multi-view', settings=dict(
        preset='high_detail_native', workflow_options=native_options()))
    previous = module.PROFILES.save(previous_recipe)
    initial_store = module.PROFILES.path.read_bytes()

    multi_available = False

    def capability(preset, backend=None, texture_method=None, *, view_mode='single'):
        return dict(available=view_mode == 'single' or multi_available, reason='Fixture capability by view mode')

    with patch.object(module, 'workflow_capability', side_effect=capability), \
            patch.object(module, 'workflow_advanced_capabilities', side_effect=lambda _, stages: stages):
        code, result = await request(module, 'GET', '/api/v1/profiles', server=server)
        assert code == 200, result
        profiles = {profile['id']: profile for profile in result['profiles']}
        alias = profiles[PIXAL_MULTIVIEW_PROFILE]
        assert alias['builtin'] and not alias.get('retired')
        assert alias['settings']['preset'] == 'high_detail_native'
        assert alias['settings']['multiview_only'] and alias['workflow']['multiview_only']
        assert not alias['workflow']['available']
        assert profiles[previous['id']]['workflow']['available']
        assert not profiles[previous['id']]['settings'].get('multiview_only')
        assert profiles[previous['id']]['name'] == previous['name']
        assert result['startup_profile'] == 'high_detail_native' and result['default_profile'] == 'game_d'

        def field(profile, stage_id, name):
            stage = next(stage for stage in profile['workflow']['advanced'] if stage['id'] == stage_id)
            return next(field for field in stage['fields'] if field['name'] == name)

        backend = field(alias, '44', 'geometry_backend')
        assert backend['default'] == 'pixal3d' and backend['locked']
        assert field(alias, '25', 'texture_method')['default'] == 'ultratex'
        assert field(alias, '25', 'ultratex_size')['default'] == 2048
        assert field(profiles['high_detail_native'], '44', 'geometry_backend')['default'] == 'trellis2_gguf'

        url = '/api/profiles/' + PIXAL_MULTIVIEW_PROFILE
        assert (await request(module, 'PUT', url, previous_recipe, server=server))[0] == 403
        assert (await request(module, 'DELETE', url, server=server))[0] == 403
        assert module.PROFILES.path.read_bytes() == initial_store

        copy = dict(name='Editable multi-view fixture', settings={**previous_recipe['settings'], 'multiview_only': True})
        status, saved = await request(module, 'POST', '/api/profiles', copy, server=server)
        assert status == 201 and saved['settings']['multiview_only'], saved
        assert saved['workflow']['multiview_only'] and not saved['workflow']['available']
        assert next(profile for profile in module.PROFILES.list() if profile['id'] == previous['id']) == previous

        invalid = dict(name='Invalid fixture', settings={**copy['settings'], 'multiview_only': 'true'})
        assert (await request(module, 'POST', '/api/profiles', invalid, server=server))[0] == 400
        multi_available = True
        status, ready = await request(module, 'GET', '/api/v1/profiles', server=server)
        assert status == 200 and next(p for p in ready['profiles'] if p['id'] == alias['id'])['workflow']['available']
        return saved


async def check_transfer(source, target, folder, copied):
    identifier = 'a' * 32
    model = source.OUTPUT / identifier
    model.mkdir()
    alias = next(profile for profile in builtin_profiles() if profile['id'] == PIXAL_MULTIVIEW_PROFILE)
    values = dict(name='Archive fixture', view_mode='multi', workflow_id='high_detail_native',
                  profile={'id': alias['id'], 'name': alias['name']}, workflow_options=native_options())
    (model / 'settings.json').write_text(json.dumps(values), encoding='utf-8')
    chunk = b'{"asset":{"version":"2.0"},"meshes":[{"primitives":[]}]}'
    chunk += b' ' * (-len(chunk) % 4)
    (model / 'model.glb').write_bytes(struct.pack('<4sIIII', b'glTF', 2, 20 + len(chunk), len(chunk), 0x4e4f534a) + chunk)
    archive = folder / 'collection.zip'
    build(source.OUTPUT, archive, source.STUDIO.workspace.data, source.PROFILES.list())

    def endpoint(path):
        return next(route.endpoint for route in target.app.routes if route.path == path)

    inspect = endpoint('/api/transfers/inspect')
    restore = endpoint('/api/transfers/{identifier}/restore')
    copy = UploadFile(BytesIO(archive.read_bytes()), filename='collection.zip')
    receipt = await inspect(copy)
    restore_request = Request({'type': 'http'})
    with patch.object(restore_request, 'json', return_value={'name': 'Restored fixture'}):
        result = await restore(receipt['id'], restore_request)
    restored = json.loads((target.OUTPUT / result['ids'][0] / 'settings.json').read_text(encoding='utf-8'))
    assert restored == values
    custom = next(profile for profile in target.PROFILES.list() if profile['name'] == copied['name'])
    assert custom['settings']['multiview_only'] and custom['settings']['workflow_options'] == native_options()
    assert custom['id'] != copied['id']


async def main(folder):
    environment = {'TRELLIS_' + key: str(folder / 'desktop' / path) for key, path in (
        ('OUTPUT_DIR', 'outputs'), ('TRASH_DIR', 'trash'), ('EXPORT_DIR', 'exports'),
        ('STATE_DIR', 'state'), ('PROFILES_FILE', 'profiles.json'))}
    with patch.dict('os.environ', environment), patch('gpu_runtime.select_gpu'), patch('gpu_runtime.forward_gpu_to_wsl'), \
            patch.object(subprocess, 'check_output', side_effect=FileNotFoundError), \
            patch.object(CollectionPreviews, 'start', side_effect=AssertionError('Previews must not start')):
        import app
        server = PrivateStudio(folder / 'server', 'profile_fixture').studio
        assert app.PROFILES.path == folder / 'desktop' / 'profiles.json'
        assert server.PROFILES.path == folder / 'server' / 'state' / 'profiles.json'
        alias = next(p for p in builtin_profiles() if p['id'] == PIXAL_MULTIVIEW_PROFILE)
        assert alias['settings']['workflow_options'] == native_options()
        desktop_copy = await check_catalogue(app, server=False)
        assert not server.PROFILES.path.exists()
        await check_transfer(app, server, folder, desktop_copy)
        second_server = PrivateStudio(folder / 'second-server', 'second_profile_fixture').studio
        assert not second_server.PROFILES.path.exists()
        await check_catalogue(second_server, server=True)


if __name__ == '__main__':
    with TemporaryDirectory(prefix='trellis-builtin-multiview-') as directory:
        asyncio.run(main(Path(directory)))
    print('Built-in multi-view profile, isolated workspaces and collection transfer passed.')
