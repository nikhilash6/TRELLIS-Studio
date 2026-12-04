"""Real CPU Desktop/Server sculpt copies, account isolation and quota rollback."""
from contextlib import ExitStack
from functools import partial
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from fastapi.staticfiles import StaticFiles
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from glb_data import accessor, read as read_glb
from server_lan import serve, call, login, account, PASSWORD, MIB
from server_store import Store
from studio_workspace import read, write

def source(folder):
    fixture_path=Path(__file__).with_name('sculpt_geometry.py')
    spec=importlib.util.spec_from_file_location('sculpt_fixtures',fixture_path)
    fixtures=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixtures)
    folder.mkdir();fixtures.fixture(folder/'model.glb')
    write(folder/'settings.json',dict(name='Sculpt source',asset_type='imported',source_kind='import',
          workflow_id='high_detail_native',engine='studio_workflow',seed=991,keep_finishing_source=True))
    write(folder/'metadata.json',dict(display_name='Original source',favorite=True))
    write(folder/'status.json',dict(state='done',stage='Ready'))
    return {p.name:p.read_bytes() for p in folder.iterdir() if p.is_file()}

def payload(folder,sha):
    doc,binary=read_glb(folder/'model.glb')
    prim=doc['meshes'][0]['primitives'][0]
    positions=accessor(doc,binary,prim['attributes']['POSITION']).astype(np.float32)
    positions[:,2]+=.02
    return {'source_sha256':sha,'positions':positions.reshape(-1).tolist()}

def check_copy(folder,parent,original):
    assert folder!=parent and (folder/'model.glb').is_file()
    settings=read(folder/'settings.json')
    assert settings['source_kind']=='sculpt_copy' and settings['parent_id']==parent.name
    assert not any(key in settings for key in ('workflow_id','engine','seed','keep_finishing_source'))
    assert read(folder/'status.json')['state']=='done'
    before,binary=read_glb(parent/'model.glb');after,output=read_glb(folder/'model.glb')
    a=before['meshes'][0]['primitives'][0];b=after['meshes'][0]['primitives'][0]
    assert before['nodes']==after['nodes'] and before['materials']==after['materials']
    assert np.array_equal(accessor(before,binary,a['indices']),accessor(after,output,b['indices']))
    assert np.array_equal(accessor(before,binary,a['attributes']['TEXCOORD_0']),accessor(after,output,b['attributes']['TEXCOORD_0']))
    assert not np.array_equal(accessor(before,binary,a['attributes']['POSITION']),accessor(after,output,b['attributes']['POSITION']))
    for name,value in original.items():assert (parent/name).read_bytes()==value

def run():
    with TemporaryDirectory(prefix='trellis-sculpt-api-') as temporary,ExitStack() as stack:
        data=Path(temporary).resolve();store=Store(data/'server.sqlite3')
        profile=lambda name:{key:value for key,value in account(name).items() if key!='password'}
        admin=store.bootstrap_admin(profile('admin'),PASSWORD);users={}
        for name in ('alice','bob'):
            user=store.register(profile(name),PASSWORD)
            users[name]=store.update_user(admin['id'],user['id'],dict(status='active',credits=0,disk_limit_bytes=512*MIB))
        write(data/'queue-control.json',dict(paused=True))
        stack.enter_context(patch('server_app.StaticFiles',partial(StaticFiles,check_dir=False)))
        stack.enter_context(patch('fastapi.staticfiles.StaticFiles',partial(StaticFiles,check_dir=False)))
        stack.enter_context(patch('collection_preview.CollectionPreviews.start'))
        stack.enter_context(patch('gpu_runtime.select_gpu'))
        stack.enter_context(patch('gpu_runtime.configure_interactive_process'))
        with serve(data) as (base,state):
            alice,_=login(base,'alice');bob,_=login(base,'bob')
            for client in (alice,bob):call(base,'GET','/api/jobs',client=client)
            workspace=state.runtime.workspaces[users['alice']['id']]
            parent=workspace.outputs/('a'*32);original=source(parent)
            route=f'/api/v1/models/{parent.name}/sculpt'
            call(base,'GET',route,401);call(base,'GET',route,404,bob)
            support=call(base,'GET',route,client=alice).json();assert support['supported']
            recipe=payload(parent,support['source_sha256'])
            call(base,'POST',route,404,bob,json=recipe)
            call(base,'POST',route,403,alice,headers={'Origin':'https://unrelated.example.test'},json=recipe)
            original_folders=set(workspace.outputs.iterdir())
            call(base,'POST',route,409,alice,json={**recipe,'source_sha256':'0'*64})
            call(base,'POST',route,400,alice,json={**recipe,'positions':recipe['positions'][:-1]})
            call(base,'POST',route,400,alice,json={**recipe,'unexpected':True})
            assert set(workspace.outputs.iterdir())==original_folders
            schema=call(base,'GET','/api/openapi.json',client=alice).json()
            assert '/api/v1/models/{identifier}/sculpt' in schema['paths']
            old_usage=state.runtime.usage
            async def simulated_quota(owner):
                actual=await old_usage(owner)
                return 513*MIB if set(workspace.outputs.iterdir())!=original_folders else actual
            with patch.object(state.runtime,'usage',simulated_quota):
                call(base,'POST',route,413,alice,json=recipe)
            assert set(workspace.outputs.iterdir())==original_folders,'Quota refusal must remove the entire derived copy.'
            result=call(base,'POST',route,201,alice,json=recipe).json()
            child=workspace.outputs/result['id'];check_copy(child,parent,original)
            assert result['state']=='done'
            call(base,'GET',result['model_url'],404,bob)
            assert call(base,'GET',result['model_url'],client=alice).content==(child/'model.glb').read_bytes()
            assert call(base,'GET',result['status_url'],client=alice).json()['state']=='done'
            assert store.get_user(users['alice']['id'])['credits']==0
            assert not store.user_ledger(users['alice']['id'])
        from _support import isolated_workspace
        from reference_retexture_server import desktop_server
        with isolated_workspace('sculpt-desktop'):
            import app
            parent=app.OUTPUT/('d'*32);original=source(parent)
            with desktop_server(app.app) as base:
                route=f'/api/v1/models/{parent.name}/sculpt'
                support=call(base,'GET',route).json();assert support['supported']
                result=call(base,'POST',route,201,json=payload(parent,support['source_sha256'])).json()
                check_copy(app.OUTPUT/result['id'],parent,original)
    print('Sculpt CPU Desktop/Server copies, source preservation, isolation, origin and quota rollback passed.')

if __name__=='__main__':run()
