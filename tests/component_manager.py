"""Installation UI contract: no network downloads or real native process is started."""
from pathlib import Path
import asyncio
import json
import os
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from component_manager import COMPONENTS, ComponentError, ComponentManager, install_routes, local_request


class Components(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix='trellis-component-api-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.busy = False
        self.launcher = Mock(return_value=SimpleNamespace(poll=lambda: None))
        self.manager = ComponentManager(self.root, busy=lambda: self.busy,
            reader=lambda root, **_: {'components': [{'id': 'trellis', 'status': 'failed', 'reason': 'Interrupted transfer'}]}, launcher=self.launcher)

    def test_inventory_and_rescan_never_launch_or_modify(self):
        self.assertEqual(self.manager.snapshot()['components'][0]['status'], 'failed')
        self.assertIn('runtime check did not pass',self.manager.rescan(can_manage=True)['components'][0]['reason'])
        self.assertEqual(list(self.root.iterdir()), [])
        self.launcher.assert_not_called()

    def test_raw_host_diagnostics_are_not_exposed_even_to_admin_inventory(self):
        private='C:/private-host/PRIVATE_NAME/secret.log https://example.test/asset?token=PRIVATE_TOKEN'
        self.manager.reader=lambda root:{'components':[{'id':'trellis','name':private,'status':'failed','reason':private,'message':private}],'private_path':private}
        for admin in (False,True):
            text=json.dumps(self.manager.snapshot(can_manage=admin))
            self.assertNotIn('PRIVATE_NAME',text);self.assertNotIn('PRIVATE_TOKEN',text);self.assertNotIn('private_path',text)

    def test_rescan_reconciles_old_failed_from_fresh_runtime_observations(self):
        directory=self.root/'config';directory.mkdir();(directory/'component-install.json').write_text(json.dumps({'schema':1,'components':{'trellis':{'status':'failed','message':'old failure'}}}))
        ready=False
        manager=ComponentManager(self.root,observations=lambda:{'trellis':{'ready':ready,'reason':'Current runtime check'}},launcher=self.launcher)
        self.assertNotEqual(next(row for row in manager.rescan(can_manage=True)['components'] if row['id']=='trellis')['status'],'ready')
        ready=True
        row=next(row for row in manager.rescan(can_manage=True)['components'] if row['id']=='trellis')
        self.assertEqual(row['status'],'ready');self.assertTrue(row['reconciled']);self.assertEqual(row['recorded_status'],'failed')
        self.assertEqual(json.loads((directory/'component-install.json').read_text())['components']['trellis']['status'],'failed')

    def test_actions_are_exact_allowlist_and_never_accept_terms(self):
        for value in [None, {}, {'component_id': '../other', 'action': 'install'},
                      {'component_id': 'trellis', 'action': 'delete'},
                      {'component_id': 'trellis', 'action': 'install', 'accept_licenses': True},
                      {'component_id': 'trellis', 'action': 'install', 'path': 'C:/other'}]:
            with self.subTest(value=value), self.assertRaises(ComponentError):
                self.manager.launch(value, can_manage=True, local_actions=True)
        self.launcher.assert_not_called()

    def test_busy_remote_and_unauthorized_do_not_launch(self):
        data = {'component_id': 'trellis', 'action': 'repair'}
        for manage, local, busy, status in [(False, True, False, 403), (True, False, False, 409), (True, True, True, 409)]:
            self.busy = busy
            with self.subTest(status=status), self.assertRaises(ComponentError) as caught:
                self.manager.launch(data, can_manage=manage, local_actions=local)
            self.assertEqual(caught.exception.status, status)
        self.launcher.assert_not_called()

    def test_handoff_is_not_reported_as_installation_success(self):
        data = self.manager.launch({'component_id': 'trellis', 'action': 'resume'}, can_manage=True, local_actions=True)
        self.launcher.assert_called_once_with(self.root, 'trellis')
        self.assertEqual(data['handoff']['state'], 'opened')
        self.assertEqual(data['components'][0]['status'], 'failed')
        with self.assertRaises(ComponentError):
            self.manager.launch({'component_id': 'ultratex', 'action': 'install'}, can_manage=True, local_actions=True)

    @unittest.skipUnless(os.name=='nt','Windows command construction')
    def test_native_command_forces_guided_license_review_without_acceptance(self):
        from component_manager import launch_windows
        script=self.root/'installer/windows/Launch-Installed.ps1';script.parent.mkdir(parents=True);script.write_text('# fixture')
        with patch('component_manager.subprocess.Popen') as spawn:
            launch_windows(self.root,'ultratex')
        command=spawn.call_args.args[0]
        self.assertIn('-Guided',command);self.assertIn('-ReviewLicenses',command)
        self.assertEqual(command[command.index('-Components')+1],'ultratex')
        self.assertFalse(any(value.startswith('-Accept') for value in command));self.assertNotIn('shell',spawn.call_args.kwargs)

    def test_all_component_ids_match_guided_inventory(self):
        from component_install_state import COMPONENT_IDS
        self.assertEqual(set(COMPONENTS), set(COMPONENT_IDS))

    def test_experimental_types_scope_and_auth_are_enforced(self):
        payload = {'profile_id': 'game_asset_native', 'backend': 'pixal3d', 'view_mode': 'multi', 'enabled': True}
        for changes in [{'enabled': 'true'}, {'backend': 'trellis2'}, {'profile_id': 'high_detail_native'}, {'extra': True}]:
            with self.subTest(changes=changes), self.assertRaises(ComponentError):
                self.manager.experimental({**payload, **changes}, can_manage=True)
        with self.assertRaises(ComponentError):
            self.manager.experimental(payload, can_manage=False)
        with patch('native_experimental.set_opt_in', return_value={'experimental_enabled': True}) as save:
            self.assertTrue(self.manager.experimental(payload, can_manage=True)['updated'])
            save.assert_called_once_with(self.root, 'game_asset_native', True, backend='pixal3d', view_mode='multi')
        for failure,status in [(ValueError('private config'),409),(OSError('private path'),503)]:
            with patch('native_experimental.set_opt_in',side_effect=failure),self.assertRaises(ComponentError) as caught:
                self.manager.experimental(payload,can_manage=True)
            self.assertEqual(caught.exception.status,status);self.assertNotIn('private',str(caught.exception))
        self.launcher.assert_not_called()

    def test_reverse_proxy_and_remote_host_are_not_a_local_interactive_user(self):
        def request(url, peer='127.0.0.1', headers=None):
            return SimpleNamespace(url=url, client=SimpleNamespace(host=peer), headers=headers or {})
        self.assertTrue(local_request(request('http://127.0.0.1:7862/api/installation')))
        self.assertTrue(local_request(request('http://localhost:7862/api/installation')))
        self.assertFalse(local_request(request('https://studio.test/api/installation')))
        self.assertFalse(local_request(request('http://127.0.0.1:7862/api/installation', headers={'x-forwarded-for': '127.0.0.1'})))
        self.assertFalse(local_request(request('http://localhost:7862/api/installation', peer='192.0.2.1')))


async def call(app, path, *, method='GET', payload=None, headers=None, raw=None):
    raw = raw if raw is not None else json.dumps(payload).encode() if payload is not None else b''
    fields = {'host': '127.0.0.1:7862', 'content-length': str(len(raw)), **(headers or {})}
    scope = {'type':'http','http_version':'1.1','method':method,'scheme':'https' if fields['host']=='studio.test' else 'http',
             'path':path,'raw_path':path.encode(),'query_string':b'', 'root_path':'',
             'headers':[(key.encode(),value.encode()) for key,value in fields.items()],
             'client':('127.0.0.1',12345),'server':('127.0.0.1',7862),'asgi':{'version':'3.0','spec_version':'2.3'}}
    sent=False;done=asyncio.Event();messages=[]
    async def receive():
        nonlocal sent
        if not sent:
            sent=True;return {'type':'http.request','body':raw,'more_body':False}
        await done.wait();return {'type':'http.disconnect'}
    async def send(message):
        messages.append(message)
        if message['type']=='http.response.body' and not message.get('more_body'):done.set()
    await asyncio.wait_for(app(scope,receive,send),10)
    start=next(message for message in messages if message['type']=='http.response.start')
    return start['status'],dict((key.decode(),value.decode()) for key,value in start['headers']),b''.join(message.get('body',b'') for message in messages if message['type']=='http.response.body')


class HTTP(unittest.TestCase):
    setUp = Components.setUp
    def app(self):
        from fastapi import FastAPI
        app = FastAPI()
        install_routes(app, self.root, manager=self.manager)
        return app

    def test_desktop_routes_origin_size_and_cache(self):
        app=self.app()
        status,headers,_=asyncio.run(call(app,'/api/installation'))
        self.assertEqual(status,200);self.assertIn('no-store',headers['cache-control'])
        self.assertEqual(asyncio.run(call(app,'/api/installation/actions',method='POST',payload={'component_id':'trellis','action':'repair'},headers={'origin':'https://other.test'}))[0],403)
        self.assertEqual(asyncio.run(call(app,'/api/installation/actions',method='POST',raw=b'x'*2049))[0],413)
        self.assertEqual(asyncio.run(call(app,'/api/installation/actions',method='POST',payload={'component_id':'trellis','action':'delete'}))[0],400)
        self.launcher.assert_not_called()

    def test_real_server_actor_requires_admin_for_all_mutations(self):
        from fastapi.staticfiles import StaticFiles
        import server_app
        from server_store import StoreError
        with patch('server_app.StaticFiles', side_effect=lambda **kw: StaticFiles(**{**kw, 'check_dir': False})):
            app = server_app.app_for(self.root, 'https://studio.test')
        production = app.state.component_manager
        production.reader = self.manager.reader
        production.launcher = self.launcher
        def authenticate(token):
            if token not in ('admin', 'user'):
                raise StoreError('Sign in first.', 401, 'unauthorized')
            return {'id': 'a' * 32, 'role': token, 'password_change_required': False, 'totp_enabled': True}
        app.state.store.authenticate = authenticate
        def request(path,role=None,method='GET',payload=None):
            headers={'host':'studio.test','origin':'https://studio.test'}
            if role:headers['cookie']=server_app.SESSION+'='+role
            return asyncio.run(call(app,path,method=method,payload=payload,headers=headers))[0]
        self.assertEqual(request('/api/installation'),401)
        self.assertEqual(request('/api/installation','user'),200)
        for path in ('rescan','actions','experimental'):
            self.assertEqual(request('/api/installation/'+path,'user','POST',{}),403)
        self.assertEqual(request('/api/installation/rescan','admin','POST',{}),200)
        self.assertEqual(request('/api/installation/actions','admin','POST',{'component_id':'trellis','action':'repair'}),409)
        self.launcher.assert_not_called()


if __name__ == '__main__':
    unittest.main()
