"""Desktop/Server image retexturing API admission and account isolation without inference."""
from contextlib import ExitStack,contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import io,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.staticfiles import StaticFiles
from PIL import Image
from server_lan import PASSWORD,MIB,account,call,eventually,login,serve
from server_store import Store
from server_runtime import reserve_bytes
from studio_workspace import read,write
from generation_view_projection import digest
from reference_retexture_cpu import fixture,fake_mask,fake_texture
from model_finishing_worker import run as run_worker
from reference_retexture import OPERATION,verify_geometry


@contextmanager
def desktop_server(application):
    import socket,threading,time,uvicorn
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    server=uvicorn.Server(uvicorn.Config(application,host='127.0.0.1',port=port,log_level='error'))
    thread=threading.Thread(target=server.run,daemon=True);thread.start()
    try:
        for _ in range(150):
            if server.started:break
            time.sleep(.04)
        assert server.started
        yield f'http://127.0.0.1:{port}'
    finally:
        server.should_exit=True;thread.join(8);assert not thread.is_alive()


def create_source(folder):
    folder.mkdir();fixture(folder/'model.glb')
    settings=dict(name='Imported source',asset_type='imported',workflow_id='high_detail_native',
        workflow_input='workflow-input.png',engine='studio_workflow',view_mode='multi',geometry_backend='pixal3d',
        reference_edits={'front':{'crop':[.1,.1,.9,.9]}},keep_finishing_source=True,seed=919,
        workflow_options={'387':{'token_chunk':32768}},reference_retexture={'memory_mode':'balanced'})
    write(folder/'settings.json',settings);write(folder/'metadata.json',dict(display_name='Original card',favorite=True))
    write(folder/'status.json',dict(state='done',stage='Ready',result={'triangles':1,'old_geometry_recipe':'parent only'}))
    for name in ('input.png','prepared.png','workflow-input.png','left.png','right.png','back.png'):
        Image.new('RGBA',(32,32),'#992233ff').save(folder/name)
    return {path.name:path.read_bytes() for path in folder.iterdir() if path.is_file()}


def new_image():
    stream=io.BytesIO();Image.new('RGBA',(48,64),'#1199ccff').save(stream,format='PNG');return stream.getvalue()


def check_copy(folder,parent,original,*,memory_mode='low_vram',memory_diagnostics=False,allocator_budget_mib=0):
    assert (folder/'source.glb').read_bytes()==original['model.glb']
    settings=read(folder/'settings.json');assert settings['asset_type']=='imported' and settings['source_kind']==OPERATION
    assert settings['parent_id']==parent.name and settings['texture_size']==2048
    assert settings['height_m']==2.25
    for name in ('workflow_id','workflow_input','engine','view_mode','views','workflow_options','reference_edits',
                 'keep_finishing_source','finish_source_id','seed'):
        assert name not in settings,(name,settings)
    for name in ('prepared.png','workflow-input.png','left.png','right.png','back.png','raw_state.pt'):
        assert not (folder/name).exists(),name
    request=read(folder/'finishing-request.json');assert 'retained_generation_views' not in request
    from reference_retexture import runtime_options
    provenance=request['reference_retexture']
    assert provenance['memory_mode']==memory_mode and provenance['memory_diagnostics'] is memory_diagnostics
    assert provenance['runtime_options']==runtime_options(memory_mode,memory_diagnostics,allocator_budget_mib=allocator_budget_mib)
    if allocator_budget_mib:assert provenance['experimental_allocator_budget_mib']==allocator_budget_mib
    else:assert 'experimental_allocator_budget_mib' not in provenance
    assert settings['reference_retexture']=={**provenance,'source_sha256':digest(folder/'source.glb')}
    assert request['multiview_reference']['reference_file']=='input.png' and request['multiview_reference']['native_ultratex']
    assert (folder/'reference-original.png').read_bytes()==new_image()
    with Image.open(folder/'input.png') as image:assert image.size==(48,32)
    for name,value in original.items():assert (parent/name).read_bytes()==value


def run():
    runtime=dict(available=True,reason='')
    with TemporaryDirectory(prefix='trellis-retexture-api-') as temporary,ExitStack() as stack:
        data=Path(temporary).resolve();store=Store(data/'server.sqlite3')
        profile=lambda name:{key:value for key,value in account(name).items() if key!='password'}
        admin=store.bootstrap_admin(profile('admin'),PASSWORD);users={}
        for name in ('alice','bob'):
            user=store.register(profile(name),PASSWORD)
            users[name]=store.update_user(admin['id'],user['id'],dict(status='active',credits=0,disk_limit_bytes=512*MIB))
        write(data/'queue-control.json',dict(paused=True))
        static=partial(StaticFiles,check_dir=False)
        stack.enter_context(patch('server_app.StaticFiles',static));stack.enter_context(patch('fastapi.staticfiles.StaticFiles',static))
        stack.enter_context(patch('collection_preview.CollectionPreviews.start'))
        stack.enter_context(patch('native_game_profile.texture_runtime_status',return_value=runtime))
        stack.enter_context(patch('native_pixal3d.texture_mask_status',return_value=runtime))
        stack.enter_context(patch('gpu_runtime.select_gpu'));stack.enter_context(patch('gpu_runtime.configure_interactive_process'))
        stack.enter_context(patch('native_pixal3d.prepare_texture_mask',fake_mask));stack.enter_context(patch('native_game_profile.texture_mesh',fake_texture))
        with serve(data) as (base,state):
            alice,_=login(base,'alice');bob,_=login(base,'bob')
            for client in (alice,bob):call(base,'GET','/api/jobs',client=client)
            workspace=state.runtime.workspaces[users['alice']['id']]
            parent=workspace.outputs/('a'*32);original=create_source(parent)
            route=f'/api/v1/models/{parent.name}/retexture'
            call(base,'GET',route,401);call(base,'GET',route,404,bob)
            support=call(base,'GET',route,client=alice).json()
            assert support['ready'] and support['supported'] and support['output_atlas']==[2048,2048] and support['local_preview']
            assert support['default_memory_mode']=='low_vram'
            assert support['memory_modes']==[dict(id='low_vram',label='Low VRAM',token_chunk=1024),dict(id='balanced',label='Balanced',token_chunk=4096)]
            upload=lambda client:call(base,'POST','/api/v1/uploads',201,client,files={'file':('new.png',new_image(),'image/png')}).json()
            other=upload(bob);own=upload(alice);recipe=dict(upload_id=own['id'],crop=[0,.25,1,.75])
            call(base,'POST',route,404,bob,json=recipe)
            call(base,'POST',route,400,alice,json={**recipe,'upload_id':other['id']})
            call(base,'POST',route,422,alice,json={**recipe,'crop':[0,0,0,1]})
            call(base,'POST',route,422,alice,json={**recipe,'memory_mode':'unknown'})
            call(base,'POST',route,422,alice,json={**recipe,'memory_diagnostics':'yes'})
            call(base,'POST',route,422,alice,json={**recipe,'allocator_budget_mib':8192})
            call(base,'POST',route,403,alice,headers={'Origin':'https://unrelated.example.test'},json=recipe)
            before=set(workspace.outputs.iterdir())
            call(base,'POST',route,400,alice,json={**recipe,'crop':[0,0,.01,1]})
            assert set(workspace.outputs.iterdir())==before
            with patch('native_game_profile.texture_runtime_status',return_value=dict(available=False,reason='Fixture missing runtime')):
                call(base,'POST',route,503,alice,json=recipe)
            schema=call(base,'GET','/api/openapi.json',client=alice).json()
            assert '/api/v1/models/{identifier}/retexture' in schema['paths']
            mode=schema['components']['schemas']['ReferenceRetexture']['properties']['memory_mode']
            assert mode['enum']==['low_vram','balanced'] and mode['default']=='low_vram'
            # Admission rollback includes the newly staged reference and entire derived model.
            used=store.get_user(users['alice']['id'])['disk_used_bytes']
            store.update_user(admin['id'],users['alice']['id'],dict(disk_limit_bytes=used+MIB))
            call(base,'POST',route,413,alice,json=recipe)
            assert set(workspace.outputs.iterdir())==before
            store.update_user(admin['id'],users['alice']['id'],dict(disk_limit_bytes=512*MIB))
            accepted=call(base,'POST',route,202,alice,json=recipe).json();child=workspace.outputs/accepted['id']
            check_copy(child,parent,original)
            budget=reserve_bytes({'source_kind':OPERATION},'model_finishing_worker.py',child)
            assert budget==reserve_bytes({'source_kind':'multiview_texture_refinement'},'model_finishing_worker.py',child)
            assert budget==128*MIB+3*(child/'source.glb').stat().st_size
            assert next(row for row in store.jobs(users['alice']['id']) if row['id']==child.name)['credit_cost']==0
            assert next(row for row in store.jobs(users['alice']['id']) if row['id']==child.name)['reserve_bytes']==budget
            call(base,'GET',accepted['status_url'],404,bob)
            call(base,'GET',f'/api/v1/models/{child.name}/files/input.png',404,bob)
            call(base,'POST',f'/api/v1/jobs/{child.name}/cancel',404,bob)
            # Normal queued cancellation cannot alter the parent.
            call(base,'POST',f'/api/v1/jobs/{child.name}/cancel',client=alice)
            for name,value in original.items():assert (parent/name).read_bytes()==value
            accepted=call(base,'POST',route,202,alice,json={**recipe,'memory_mode':'balanced','memory_diagnostics':True}).json()
            child=workspace.outputs/accepted['id']
            check_copy(child,parent,original,memory_mode='balanced',memory_diagnostics=True)
            def launch(folder,script,source_id=None):
                assert script=='model_finishing_worker.py' and source_id==parent.name
                run_worker(folder)
            workspace.launch=launch;state.runtime.set_paused(False)
            eventually(lambda:call(base,'GET',accepted['status_url'],client=alice).json()['state']=='done')
            state.runtime.set_paused(True)
            assert verify_geometry(parent/'model.glb',child/'model.glb')
            assert read(child/'result.json')[OPERATION]['geometry_uv_equal']
            provenance=read(child/'result.json')[OPERATION]['reference_retexture']
            assert provenance['memory_mode']=='balanced' and provenance['runtime_options']=={'387':{'token_chunk':4096,'adaptive_diagnostics':True}}
            # The private-process experiment is recorded at admission, then survives
            # clearing that environment before the real queued worker dispatch.
            from reference_retexture import PRIVATE_ALLOCATOR_BUDGET_ENV
            with patch.dict('os.environ',{PRIVATE_ALLOCATOR_BUDGET_ENV:'8192'}):
                experimental=call(base,'POST',route,202,alice,json=recipe).json()
                budget_child=workspace.outputs/experimental['id']
                check_copy(budget_child,parent,original,allocator_budget_mib=8192)
                balanced=call(base,'POST',route,202,alice,json={**recipe,'memory_mode':'balanced'}).json()
                check_copy(workspace.outputs/balanced['id'],parent,original,memory_mode='balanced')
                call(base,'POST',f'/api/v1/jobs/{balanced["id"]}/cancel',client=alice)
            state.runtime.set_paused(False)
            eventually(lambda:call(base,'GET',experimental['status_url'],client=alice).json()['state']=='done')
            state.runtime.set_paused(True)
            budget_result=read(budget_child/'result.json')[OPERATION]['reference_retexture']
            assert budget_result['experimental_allocator_budget_mib']==8192
            assert budget_result['runtime_options']=={'387':{'token_chunk':1024,'max_vram_mb':8192}}
            chained=call(base,'POST',f'/api/v1/models/{child.name}/retexture',202,alice,json=recipe).json()
            grandchild=workspace.outputs/chained['id']
            assert read(grandchild/'settings.json')['parent_id']==child.name
            assert (grandchild/'source.glb').read_bytes()==(child/'model.glb').read_bytes()
            assert read(grandchild/'settings.json')['reference_retexture']['runtime_options']=={'387':{'token_chunk':1024}}
            call(base,'POST',f'/api/v1/jobs/{grandchild.name}/cancel',client=alice)
            assert store.get_user(users['alice']['id'])['credits']==0 and not store.user_ledger(users['alice']['id'])
            for name,value in original.items():assert (parent/name).read_bytes()==value
        # Same JSON route and queued worker dispatch in an independent Desktop workspace.
        from _support import isolated_workspace
        with isolated_workspace('reference-retexture-desktop'):
            import app
            app.STUDIO.workspace.queue['paused']=True
            parent=app.OUTPUT/('a'*32);original=create_source(parent)
            with desktop_server(app.app) as base:
                own=call(base,'POST','/api/v1/uploads',201,files={'file':('new.png',new_image(),'image/png')}).json()
                response=call(base,'POST',f'/api/v1/models/{parent.name}/retexture',202,json=dict(upload_id=own['id'],crop=[0,.25,1,.75]))
                child=app.OUTPUT/response.json()['id'];check_copy(child,parent,original)
                assert app.STUDIO.workspace.pending(child.name)
                run_worker(child);assert verify_geometry(parent/'model.glb',child/'model.glb')
                assert read(child/'status.json')['state']=='done'
                assert read(child/'result.json')[OPERATION]['reference_retexture']['runtime_options']=={'387':{'token_chunk':1024}}
                balanced=call(base,'POST',f'/api/v1/models/{parent.name}/retexture',202,
                    json=dict(upload_id=own['id'],crop=[0,.25,1,.75],memory_mode='balanced',memory_diagnostics=True))
                child=app.OUTPUT/balanced.json()['id'];check_copy(child,parent,original,memory_mode='balanced',memory_diagnostics=True)
                run_worker(child);assert read(child/'status.json')['state']=='done'
                assert read(child/'result.json')[OPERATION]['reference_retexture']['runtime_options']=={'387':{'token_chunk':4096,'adaptive_diagnostics':True}}
    print('Reference retexture Desktop/Server API, new-reference lineage, account isolation, zero credits, quota and source preservation passed.')


if __name__=='__main__':run()
