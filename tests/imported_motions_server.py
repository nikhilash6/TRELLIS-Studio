"""Real scoped Server HTTP save/application/lifecycle, with CPU workers and zero credits."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import runpy
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(1,str(ROOT/'tests'))
from server_lan import serve,call,login,account,eventually,PASSWORD,MIB
from server_store import Store
from studio_workspace import write
from glb_data import read
from generated_motion import write_glb
from imported_motions import tracks
import generated_animation_worker as worker
import numpy as np

fixture=runpy.run_path(str(ROOT/'tests/imported_motions.py'))['fixture']


def model(workspace,identifier,*,bone_height=1.):
    folder=workspace.outputs/identifier;folder.mkdir()
    fixture(folder/'model.glb',bone_height=bone_height)
    write(folder/'settings.json',dict(name='Imported fixture',asset_type='imported',source_kind='import'))
    write(folder/'metadata.json',dict(display_name='Imported fixture'))
    write(folder/'status.json',dict(state='done',stage='Ready',progress=100))
    return folder


def run():
    with TemporaryDirectory(prefix='trellis-imported-clips-server-') as temporary:
        data=Path(temporary).resolve();store=Store(data/'server.sqlite3')
        public=lambda name:{k:v for k,v in account(name).items() if k!='password'}
        admin=store.bootstrap_admin(public('admin'),PASSWORD);users={}
        for name in ('alice','bob'):
            user=store.register(public(name),PASSWORD)
            users[name]=store.update_user(admin['id'],user['id'],dict(status='active',credits=0,disk_limit_bytes=128*MIB,reason='Fixture'))
        write(data/'queue-control.json',dict(paused=True))
        with patch('collection_preview.CollectionPreviews.start'),serve(data) as (base,state):
            call(base,'POST','/api/v1/models/'+('a'*32)+'/my-animations/save-clip',401,json={})
            alice,_=login(base,'alice');bob,_=login(base,'bob')
            call(base,'GET','/api/v1/my-animations',client=alice)
            call(base,'GET','/api/v1/my-animations',client=bob)
            workspace=state.runtime.workspaces[users['alice']['id']]
            source=model(workspace,'a'*32);target=model(workspace,'b'*32);bad=model(workspace,'c'*32,bone_height=1.2)
            original=(source/'model.glb').read_bytes();old,old_binary=read(target/'model.glb')
            payload=dict(clip_index=0,expected_name='Original walk',name='Imported walk')
            route='/api/v1/models/'+('a'*32)+'/my-animations/save-clip'
            call(base,'POST',route,404,bob,json=payload)
            saved=call(base,'POST',route,201,alice,json=payload).json()
            assert saved['origin']=='imported' and saved['engine']=='imported' and saved['rig_bound']
            assert (source/'model.glb').read_bytes()==original
            assert store.get_user(users['alice']['id'])['credits']==0
            assert store.user_ledger(users['alice']['id'])==[]
            saved_url='/api/v1/my-animations/'+saved['id']
            call(base,'GET',saved_url,404,bob)
            call(base,'GET',saved['preview_url'],404,bob)
            call(base,'DELETE',saved_url,404,bob)
            assert call(base,'GET','/api/v1/my-animations',client=bob).json()['animations']==[]
            call(base,'POST',route,422,alice,json={**payload,'expected_name':'Stale'})
            call(base,'POST','/api/v1/models/'+('c'*32)+'/my-animations',422,alice,json={'animation_id':saved['id']})
            call(base,'POST','/api/v1/models/'+('b'*32)+'/my-animations',422,alice,json={'animation_id':saved['id'],'in_place':True})
            # A zero-quota account cannot save even though no generation credit is required.
            other=state.runtime.workspaces[users['bob']['id']];model(other,'d'*32)
            store.update_user(admin['id'],users['bob']['id'],dict(disk_limit_bytes=0))
            call(base,'POST','/api/v1/models/'+('d'*32)+'/my-animations/save-clip',413,bob,json=payload)
            assert not list(other.generated_animations.glob('*'))
            # Admission can fit but the completed preview can exceed the remaining quota.
            store.update_user(admin['id'],users['bob']['id'],dict(disk_limit_bytes=128*MIB))
            bob_source=other.outputs/('d'*32)/'model.glb'
            descriptor,body=read(bob_source)
            descriptor['animations'][0]['extras']={'source_credit':'Fixture author','fixture_padding':'x'*12000}
            write_glb(bob_source,descriptor,body)
            bob_original=bob_source.read_bytes()
            call(base,'POST','/api/v1/models/'+('d'*32)+'/my-animations/save-clip',422,bob,json={**payload,'expected_name':'Stale'})
            used=store.get_user(users['bob']['id'])['disk_used_bytes']
            store.update_user(admin['id'],users['bob']['id'],dict(disk_limit_bytes=used+5000))
            call(base,'POST','/api/v1/models/'+('d'*32)+'/my-animations/save-clip',413,bob,json=payload)
            assert not list(other.generated_animations.glob('*'))
            assert bob_source.read_bytes()==bob_original
            # Finish through the existing deferred worker/publication route, without a model source.
            (source/'model.glb').unlink()
            def transfer(folder,script,source_id=None):
                assert script=='generated_animation_worker.py'
                assert worker.main(folder)==0
            workspace.launch=transfer
            applied=call(base,'POST','/api/v1/models/'+('b'*32)+'/my-animations',202,alice,json={'animation_id':saved['id']}).json()
            state.runtime.set_paused(False)
            eventually(lambda:next(row for row in store.jobs(users['alice']['id']) if row['id']==applied['operation_id'])['state']=='done')
            after,new_binary=read(target/'model.glb')
            assert len(after['animations'])==len(old['animations'])+1
            for a,b in zip(tracks(old,old_binary,old['animations'][0]),tracks(after,new_binary,after['animations'][-1])):
                assert a['interpolation']==b['interpolation']
                for key in ('times','values'):assert np.array_equal(a[key],b[key])
            call(base,'POST','/api/v1/models/'+('b'*32)+'/my-animations',409,alice,json={'animation_id':saved['id']})
            assert store.get_user(users['alice']['id'])['credits']==0
            assert store.user_ledger(users['alice']['id'])==[]
            call(base,'DELETE',saved_url,client=alice)
            call(base,'GET',saved_url,404,alice)
            call(base,'GET',saved['preview_url'],404,alice)
            assert len(read(target/'model.glb')[0]['animations'])==len(after['animations'])
    print('PASS: HTTP two-account isolation, zero credits/ledger, save, quota refusal, '
          'exact tracks on real CPU publication, incompatible rest rig, duplicate and deletion lifecycle.')

if __name__=='__main__':run()
