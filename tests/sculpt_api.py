"""Real CPU Desktop/Server sculpt copies, account isolation and quota rollback."""
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import asyncio
from functools import partial
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from fastapi.staticfiles import StaticFiles
from fastapi import HTTPException, Request
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from glb_data import accessor, read as read_glb
from server_lan import serve, call, login, account, PASSWORD, MIB
from server_store import Store
from studio_workspace import read, write
import sculpt_api
import sculpt_geometry


def fixture_module():
    fixture_path=Path(__file__).with_name('sculpt_geometry.py')
    spec=importlib.util.spec_from_file_location('sculpt_fixtures',fixture_path)
    fixtures=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixtures)
    return fixtures


def payload_contracts():
    """Exercise streaming limits and declared lengths without permissive HTTP client rewrites."""
    sha='a'*64
    async def parse(raw, headers=None, blocks=None):
        parts=iter(blocks if blocks is not None else [raw])
        async def receive():
            try: return dict(type='http.request',body=next(parts),more_body=True)
            except StopIteration: return dict(type='http.request',body=b'',more_body=False)
        values={'content-type':'application/octet-stream','x-trellis-source-sha256':sha,**(headers or {})}
        request=Request(dict(type='http',headers=[(key.encode(),value.encode()) for key,value in values.items()]),receive)
        return await sculpt_api.payload(request)
    def rejected(raw, code, **kwargs):
        try: asyncio.run(parse(raw,**kwargs))
        except HTTPException as error: assert error.status_code==code,(error.status_code,error.detail)
        else: raise AssertionError('The invalid sculpt upload was accepted')
    raw=np.array([.1,.2,.3],dtype='<f4').tobytes()
    result=asyncio.run(parse(raw,headers={'content-length':str(len(raw))},blocks=[raw[:5],raw[5:]]))
    assert isinstance(result['positions'],np.ndarray) and result['positions'].dtype==np.dtype('<f4')
    assert not result['positions'].flags.owndata,'Binary admission must retain a view, not a Python float list.'
    assert result['positions_encoding']=='float32-le'
    assert result['positions_sha256']==__import__('hashlib').sha256(raw).hexdigest()
    rejected(raw,400,headers={'x-trellis-source-sha256':''})
    rejected(raw,400,headers={'x-trellis-source-sha256':'A'*64})
    rejected(raw,400,headers={'content-length':'13'})
    rejected(raw,415,headers={'content-type':'text/plain'})
    rejected(b'',400);rejected(raw[:-1],400)
    for value in (float('nan'),float('inf'),float('-inf')):
        rejected(np.array([value,0,0],dtype='<f4').tobytes(),400)
    with patch.object(sculpt_api,'MAX_BINARY_BYTES',24):
        rejected(raw,413,headers={'content-length':'25'})
        rejected(raw,413,blocks=[raw,raw,b'\0'])
    json_raw=json.dumps(dict(source_sha256=sha,positions=[0.,0.,0.,1.,1.,1.])).encode()
    with patch.object(sculpt_api,'MAX_JSON_VERTICES',1):
        rejected(json_raw,400,headers={'content-type':'application/json'})

def source(folder):
    folder.mkdir();fixture_module().fixture(folder/'model.glb')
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

def run(dense=False):
    payload_contracts()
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
            assert support['max_vertices']==2_200_000 and support['max_triangles']==2_200_000
            assert support['max_json_vertices']==250_000 and support['max_binary_bytes']==26_400_000
            assert support['binary_format']=='float32-le' and support['binary_content_type']=='application/octet-stream'
            assert support['binary_source_header']=='X-Trellis-Source-SHA256'
            recipe=payload(parent,support['source_sha256'])
            raw=np.asarray(recipe['positions'],dtype='<f4').tobytes()
            binary_headers={'Content-Type':support['binary_content_type'],support['binary_source_header']:support['source_sha256']}
            call(base,'POST',route,404,bob,json=recipe)
            call(base,'POST',route,403,alice,headers={'Origin':'https://unrelated.example.test'},json=recipe)
            original_folders=set(workspace.outputs.iterdir())
            call(base,'POST',route,409,alice,json={**recipe,'source_sha256':'0'*64})
            call(base,'POST',route,400,alice,json={**recipe,'positions':recipe['positions'][:-1]})
            call(base,'POST',route,400,alice,json={**recipe,'unexpected':True})
            call(base,'POST',route,404,bob,headers=binary_headers,data=raw)
            call(base,'POST',route,403,alice,headers={**binary_headers,'Origin':'https://unrelated.example.test'},data=raw)
            call(base,'POST',route,400,alice,headers={'Content-Type':'application/octet-stream'},data=raw)
            call(base,'POST',route,409,alice,headers={**binary_headers,'X-Trellis-Source-SHA256':'0'*64},data=raw)
            call(base,'POST',route,400,alice,headers=binary_headers,data=raw[:-12])
            call(base,'POST',route,400,alice,headers=binary_headers,data=raw[:-1])
            nonfinite=bytearray(raw);nonfinite[:4]=np.array([np.nan],dtype='<f4').tobytes()
            call(base,'POST',route,400,alice,headers=binary_headers,data=nonfinite)
            assert set(workspace.outputs.iterdir())==original_folders
            schema=call(base,'GET','/api/openapi.json',client=alice).json()
            assert '/api/v1/models/{identifier}/sculpt' in schema['paths']
            old_usage=state.runtime.usage
            async def simulated_quota(owner):
                actual=await old_usage(owner)
                return 513*MIB if set(workspace.outputs.iterdir())!=original_folders else actual
            with patch.object(state.runtime,'usage',simulated_quota):
                call(base,'POST',route,413,alice,json=recipe)
                call(base,'POST',route,413,alice,headers=binary_headers,data=raw)
            assert set(workspace.outputs.iterdir())==original_folders,'Quota refusal must remove the entire derived copy.'
            result=call(base,'POST',route,201,alice,json=recipe).json()
            child=workspace.outputs/result['id'];check_copy(child,parent,original)
            assert result['state']=='done'
            call(base,'GET',result['model_url'],404,bob)
            assert call(base,'GET',result['model_url'],client=alice).content==(child/'model.glb').read_bytes()
            assert call(base,'GET',result['status_url'],client=alice).json()['state']=='done'
            # Old JSON identities remain valid even without the new descriptive encoding field.
            settings=read(child/'settings.json');settings['sculpt'].pop('positions_encoding');write(child/'settings.json',settings)
            assert call(base,'POST',route,201,alice,json=recipe).json()['id']==result['id']
            # Hold the first save until the second HTTP request reaches submit(), proving that
            # its workspace lock serializes publication rather than merely testing two retries.
            gate=threading.Event();seen=0;writes=0;submit=state.runtime.submit;apply=sculpt_api.apply_positions
            async def concurrent_submit(*args,**kwargs):
                nonlocal seen
                seen+=1
                if seen==2:gate.set()
                return await submit(*args,**kwargs)
            def counted_apply(*args,**kwargs):
                nonlocal writes
                writes+=1
                assert gate.wait(5),'Both requests must reach the Server publication boundary.'
                return apply(*args,**kwargs)
            def concurrent_save(_):
                import requests
                with requests.Session() as client:
                    client.cookies.update(alice.cookies)
                    return call(base,'POST',route,201,client,headers=binary_headers,data=raw).json()
            with patch.object(state.runtime,'submit',concurrent_submit),patch.object(sculpt_api,'apply_positions',counted_apply):
                with ThreadPoolExecutor(max_workers=2) as pool:parallel=list(pool.map(concurrent_save,range(2)))
            assert parallel[0]==parallel[1] and writes==1 and seen==2
            binary_result=parallel[0]
            binary_child=workspace.outputs/binary_result['id'];check_copy(binary_child,parent,original)
            assert read(binary_child/'settings.json')['sculpt']['positions_encoding']=='float32-le'
            assert call(base,'POST',route,201,alice,headers=binary_headers,data=raw).json()==binary_result
            copy_bytes=(binary_child/'model.glb').read_bytes()
            (binary_child/'model.glb').write_bytes(copy_bytes+b'altered')
            call(base,'POST',route,409,alice,headers=binary_headers,data=raw)
            assert (binary_child/'model.glb').read_bytes()==copy_bytes+b'altered'
            (binary_child/'model.glb').write_bytes(copy_bytes)
            assert store.get_user(users['alice']['id'])['credits']==0
            assert not store.user_ledger(users['alice']['id'])
            if dense:
                fixtures=fixture_module();dense_parent=workspace.outputs/('e'*32);dense_parent.mkdir()
                positions=fixtures.dense_fixture(dense_parent/'model.glb')
                write(dense_parent/'settings.json',dict(name='Dense CPU fixture',asset_type='imported',source_kind='import'))
                write(dense_parent/'status.json',dict(state='done',stage='Ready'))
                sha=sculpt_geometry.digest(dense_parent/'model.glb');protected=fixtures.protected_channels(dense_parent/'model.glb')
                dense_route=f'/api/v1/models/{dense_parent.name}/sculpt'
                info=call(base,'GET',dense_route,client=alice).json()
                assert info['supported'] and info['vertex_count']==2_200_000
                wire=positions.tobytes();del positions
                headers={'X-Trellis-Request':'1','Content-Type':'application/octet-stream','X-Trellis-Source-SHA256':sha}
                started=time.monotonic()
                response=alice.post(base+dense_route,headers=headers,data=wire,timeout=180)
                assert response.status_code==201,(response.status_code,response.text[:300])
                elapsed=time.monotonic()-started;result=response.json();dense_child=workspace.outputs/result['id']
                assert result['state']=='done' and sculpt_geometry.digest(dense_parent/'model.glb')==sha
                assert fixtures.protected_channels(dense_child/'model.glb')==protected
                stats=read(dense_child/'status.json')['result'];assert stats['vertices']==2_200_000 and stats['triangles']==2_195_802
                repeated=alice.post(base+dense_route,headers=headers,data=wire,timeout=180)
                assert repeated.status_code==201 and repeated.json()==result
                call(base,'GET',result['model_url'],404,bob)
                assert call(base,'GET',result['status_url'],client=alice).json()['state']=='done'
                assert store.get_user(users['alice']['id'])['credits']==0 and not store.user_ledger(users['alice']['id'])
                print(json.dumps(dict(test='dense-sculpt-server-binary',vertices=stats['vertices'],triangles=stats['triangles'],
                                      upload_bytes=len(wire),seconds=elapsed)))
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
                wire=np.asarray(payload(parent,support['source_sha256'])['positions'],dtype='<f4').tobytes()
                binary=call(base,'POST',route,201,headers={'Content-Type':'application/octet-stream',
                            'X-Trellis-Source-SHA256':support['source_sha256']},data=wire).json()
                check_copy(app.OUTPUT/binary['id'],parent,original)
    print('Sculpt CPU Desktop/Server copies, source preservation, isolation, origin and quota rollback passed.')

if __name__=='__main__':run(dense=sys.argv[1:]==['--dense'])
