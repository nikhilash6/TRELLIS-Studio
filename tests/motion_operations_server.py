"""Authenticated two-account Motion workshop admission and publication; no GPU or real Blender."""
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import contextlib,io,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.staticfiles import StaticFiles
from server_lan import PASSWORD,MIB,account,call,eventually,login,serve
from server_store import Store
from server_runtime import tree_bytes
from studio_workspace import read,write
from motion_operations import create_model,fake_blender
import asset_work


def run():
    with TemporaryDirectory(prefix='trellis-motion-api-') as temporary,ExitStack() as stack:
        data=Path(temporary).resolve();store=Store(data/'server.sqlite3')
        profile=lambda name:{key:value for key,value in account(name).items() if key!='password'}
        admin=store.bootstrap_admin(profile('admin'),PASSWORD)
        users={}
        for name in ('alice','bob'):
            user=store.register(profile(name),PASSWORD)
            users[name]=store.update_user(admin['id'],user['id'],dict(status='active',credits=0,disk_limit_bytes=256*MIB))
        write(data/'queue-control.json',dict(paused=True))
        # These API fixtures mount but never request web dependencies.
        static=partial(StaticFiles,check_dir=False)
        stack.enter_context(patch('server_app.StaticFiles',static))
        stack.enter_context(patch('fastapi.staticfiles.StaticFiles',static))
        stack.enter_context(patch('collection_preview.CollectionPreviews.start'))
        stack.enter_context(patch.object(asset_work.subprocess,'run',side_effect=fake_blender))
        with serve(data) as (base,state):
            alice,_=login(base,'alice');bob,_=login(base,'bob')
            for client in (alice,bob):call(base,'GET','/api/jobs',client=client)
            workspace=state.runtime.workspaces[users['alice']['id']]
            workspace.studio.find_blender=lambda:Path('fixture-blender')
            model=workspace.outputs/('a'*32);request=create_model(model);options=request['options']
            original={name:(model/name).read_bytes() for name in ('model.glb','model.blend','settings.json','result.json','metadata.json','LODs/LOD1.glb')}
            route=f'/api/v1/models/{model.name}/motion-edits'
            legacy=f'/api/jobs/{model.name}/prepare/motion'
            call(base,'POST',route,401,json=options)
            call(base,'POST',route,404,bob,json=options)
            call(base,'POST',legacy,404,bob,json=options)
            call(base,'POST',route,403,alice,headers={'Origin':'https://unrelated.example.test'},json=options)
            call(base,'POST',legacy,400,alice,json=[])
            call(base,'POST',legacy,400,alice,json={**options,'clip':[]})
            call(base,'POST',route,400,alice,json={**options,'clip':'Missing clip'})
            schema=call(base,'GET','/api/openapi.json',client=alice).json()
            assert route.replace(model.name,'{identifier}') in schema['paths']
            queued=call(base,'POST',route,202,alice,json=options).json()
            operation=workspace.animation_operations/queued['operation_id']
            assert queued['id']==model.name and queued['status_url'].endswith(operation.name)
            assert read(operation/'operation.json')['kind']=='motion_edit'
            assert read(operation/'work-request.json')['defer_publish'] is True
            assert workspace.job_spec(operation)[0]=='asset_work.py'
            row=next(row for row in store.jobs(users['alice']['id']) if row['id']==operation.name)
            assert row['credit_cost']==0 and row['reserve_bytes']>64*MIB
            assert store.get_user(users['alice']['id'])['credits']==0
            assert not (model/'Revisions').exists()
            for name,value in original.items():assert (model/name).read_bytes()==value
            call(base,'GET',queued['status_url'],404,bob)
            call(base,'POST',queued['status_url']+'/cancel',404,bob)
            before=set(workspace.animation_operations.iterdir())
            call(base,'POST',legacy,409,alice,json=options)
            assert set(workspace.animation_operations.iterdir())==before
            call(base,'POST',queued['status_url']+'/cancel',client=alice)
            eventually(lambda:store.get_user(users['alice']['id'])['storage_reserved_bytes']==0)
            assert (model/'model.glb').read_bytes()==original['model.glb']
            # Admission failure after staging must roll back queue, operation and model.
            used=store.get_user(users['alice']['id'])['disk_used_bytes']
            store.update_user(admin['id'],users['alice']['id'],dict(disk_limit_bytes=used+MIB))
            before=set(workspace.animation_operations.iterdir())
            call(base,'POST',route,413,alice,json=options)
            assert set(workspace.animation_operations.iterdir())==before
            assert store.get_user(users['alice']['id'])['storage_reserved_bytes']==0
            for name,value in original.items():assert (model/name).read_bytes()==value
            store.update_user(admin['id'],users['alice']['id'],dict(disk_limit_bytes=256*MIB))
            def launch(folder,script,source_id=None):
                assert script=='asset_work.py'
                assert asset_work.main(folder)==0
            workspace.launch=launch
            # Worker failure leaves the original immediately reusable; a fresh edit can succeed.
            def fail(folder,script,source_id=None):write(folder/'status.json',dict(state='error',error='Fixture worker failure'))
            workspace.launch=fail
            failed=call(base,'POST',route,202,alice,json=options).json()
            state.runtime.set_paused(False)
            eventually(lambda:call(base,'GET',failed['status_url'],client=alice).json()['state']=='error')
            state.runtime.set_paused(True)
            eventually(lambda:store.get_user(users['alice']['id'])['storage_reserved_bytes']==0)
            for name,value in original.items():assert (model/name).read_bytes()==value
            # Revision conflict is rejected at commit, even if the worker has valid output.
            def changed(folder,script,source_id=None):
                launch(folder,script,source_id)
                import os
                timestamp=(model/'model.glb').stat().st_mtime_ns+10000000
                os.utime(model/'model.glb',ns=(timestamp,timestamp))
            workspace.launch=changed
            conflict=call(base,'POST',legacy,202,alice,json=options).json()
            state.runtime.set_paused(False)
            eventually(lambda:call(base,'GET',conflict['status_url'],client=alice).json()['state']=='error')
            state.runtime.set_paused(True)
            assert not (model/'Revisions').exists()
            assert (model/'model.glb').read_bytes()==original['model.glb']
            # A limit lowered during computation refuses the extra history snapshot before publication.
            def quota(folder,script,source_id=None):
                launch(folder,script,source_id)
                store.update_user(admin['id'],users['alice']['id'],dict(disk_limit_bytes=tree_bytes(workspace.directory)+500))
            workspace.launch=quota
            limited=call(base,'POST',route,202,alice,json=options).json()
            state.runtime.set_paused(False)
            eventually(lambda:call(base,'GET',limited['status_url'],client=alice).json()['state']=='error')
            state.runtime.set_paused(True)
            assert not (model/'Revisions').exists()
            for name,value in original.items():assert (model/name).read_bytes()==value
            store.update_user(admin['id'],users['alice']['id'],dict(disk_limit_bytes=256*MIB))
            workspace.launch=launch
            saved=call(base,'POST',route,202,alice,json=options).json()
            state.runtime.set_paused(False)
            eventually(lambda:call(base,'GET',saved['status_url'],client=alice).json()['state']=='done')
            state.runtime.set_paused(True)
            saved_operation=workspace.animation_operations/saved['operation_id']
            for name,value in original.items():assert (model/'Revisions'/saved_operation.name/name).read_bytes()==value
            assert (model/'metadata.json').read_bytes()==original['metadata.json']
            assert read(model/'status.json')['state']=='done'
            assert (model/'LODs/LOD0.glb').read_bytes()==(model/'model.glb').read_bytes()
            assert set(workspace.outputs.iterdir())=={model}
            assert {path.name for path in saved_operation.iterdir()}<={'operation.json','status.json','generation.log'}
            assert store.get_user(users['alice']['id'])['credits']==0 and not store.user_ledger(users['alice']['id'])
            # A queued edit is still private and can resume after a server restart.
            options={**options,'clip':'TS_walk_3.0s'}
            pending=call(base,'POST',route,202,alice,json=options).json()
            installed=(model/'model.glb').read_bytes()
        with serve(data) as (base,state):
            alice,_=login(base,'alice');bob,_=login(base,'bob')
            workspace=state.runtime.workspaces[users['alice']['id']]
            workspace.studio.find_blender=lambda:Path('fixture-blender')
            model=workspace.outputs/('a'*32)
            assert (model/'model.glb').read_bytes()==installed
            assert call(base,'GET',pending['status_url'],client=alice).json()['state']=='queued'
            call(base,'GET',pending['status_url'],404,bob)
            def launch(folder,script,source_id=None):assert asset_work.main(folder)==0
            workspace.launch=launch
            state.runtime.set_paused(False)
            eventually(lambda:call(base,'GET',pending['status_url'],client=alice).json()['state']=='done')
            state.runtime.set_paused(True)
            assert len(list((model/'Revisions').glob('*/revision.json')))==2
            # Running work without a worker process becomes a recoverable failure after restart.
            interrupted=call(base,'POST',route,202,alice,json=options).json()
            operation=workspace.animation_operations/interrupted['operation_id']
            write(operation/'status.json',dict(state='running',stage='Interrupted fixture',progress=40))
            store.mark_running(users['alice']['id'],operation.name)
        with serve(data) as (base,state):
            alice,_=login(base,'alice')
            assert call(base,'GET',interrupted['status_url'],client=alice).json()['state']=='error'
            workspace=state.runtime.workspaces[users['alice']['id']]
            model=workspace.outputs/('a'*32)
            assert read(model/'status.json')['state']=='done'
            assert len(list((model/'Revisions').glob('*/revision.json')))==2
            assert store.get_user(users['alice']['id'])['storage_reserved_bytes']==0
    print('Motion workshop Server auth, two-account isolation, zero credits, quota, cancellation, failure, revision and restart checks passed.')


if __name__=='__main__':run()
