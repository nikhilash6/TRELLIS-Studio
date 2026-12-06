"""Real isolated Server support downloads: account isolation, privacy and no credit charge."""
from contextlib import ExitStack
import asyncio
from functools import partial
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from fastapi.staticfiles import StaticFiles
from server_lan import PASSWORD,MIB,account,call,login,serve
from server_store import Store
from studio_workspace import write


def retention():
    """Call the real failure cleanup without starting a Server, worker or GPU."""
    from server_runtime import ServerRuntime
    from generation_support import build_support
    with TemporaryDirectory(prefix='trellis-support-retention-') as temporary:
        root=Path(temporary).resolve()
        workspace=SimpleNamespace(outputs=root/'outputs',face_previews=root/'face-previews',
                                  generated_animations=root/'generated-animations')
        workspace.outputs.mkdir()
        for state,identifier in [('error','e'*32),('cancelled','f'*32)]:
            folder=workspace.outputs/identifier;failed_job(folder)
            write(folder/'status.json',dict(state=state,stage='Stopped'))
            write(folder/'workflow-ultratex-reference-evidence.json',dict(version=1,max_side=1024,conditioning_exact=True))
            for name in ('workflow-reference-cutout.png','workflow-reference-conditioning.png',
                         'workflow-decoded-surface.png','workflow-ultratex-reference-cutout.png',
                         'workflow-ultratex-reference-conditioning.png'):
                (folder/name).write_bytes(b'SYNTHETIC RETAINED PREVIEW')
            (folder/'raw_state.pt').write_bytes(b'SYNTHETIC LARGE INTERMEDIATE')
            scratch=folder/'scratch';scratch.mkdir();(scratch/'temporary.bin').write_bytes(b'DISCARD')
            expected={'settings.json','status.json','generation.log','input.png','workflow-input.png',
                'geometry-stages.json','reference-preparation.json','workflow-ultratex-reference-evidence.json',
                'workflow-reference-cutout.png','workflow-reference-conditioning.png','workflow-decoded-surface.png',
                'workflow-ultratex-reference-cutout.png','workflow-ultratex-reference-conditioning.png'}
            preserved={name:((folder/name).read_bytes(),(folder/name).stat().st_mtime_ns) for name in expected}
            assert asyncio.run(ServerRuntime.trim_failed(SimpleNamespace(),workspace,folder)) is True
            assert not (folder/'model.glb').exists() and not (folder/'raw_state.pt').exists() and not scratch.exists()
            assert preserved=={path.name:(path.read_bytes(),path.stat().st_mtime_ns) for path in folder.iterdir()}
            with ZipFile(io.BytesIO(build_support(folder))) as archive:
                assert json.loads(archive.read('geometry-stages.json'))['stages'][0]['stage']=='decoded'
                assert json.loads(archive.read('reference-preparation.json'))['source_size']==[250,400]
    print('Real failed/cancelled cleanup preserves support evidence and removes bulky results without a Server or worker.')


def files(folder):
    return {path.name:hashlib.sha256(path.read_bytes()).hexdigest()
            for path in folder.iterdir() if path.is_file() and not path.is_symlink()}


def failed_job(folder):
    folder.mkdir()
    write(folder/'settings.json',dict(name='Private test model',workflow_id='high_detail_native',
        seed=12345,geometry_backend='trellis2_gguf',reference_prompt='PRIVATE PROMPT'))
    write(folder/'status.json',dict(state='error',stage='Geometry failed',progress=42))
    (folder/'generation.log').write_text('First repair: thin surface.\nFile C:\\fixture-support\\Private\\input.png\n'
        'email fixture@example.test\nAuthorization: Bearer private-token\n',encoding='utf-8')
    write(folder/'geometry-stages.json',dict(version=1,stages=[dict(stage='decoded',frame='stage_local',
        vertices=8,triangles=12,bounds_min=[-.5,-.5,-.001],bounds_max=[.5,.5,.001],dimensions=[1,1,.002],
        min_to_max_extent=.002,near_planar=True,private_path='GEOMETRY_PRIVATE_PATH')]))
    write(folder/'reference-preparation.json',dict(version=1,source_size=[250,400],prepared_size=[512,512],
        conditioning_size=[562,562],foreground_bounds=[10,20,230,390],foreground_fraction=.6,
        padding=25,max_size=2048,background_removed=True,source_had_alpha=False,touches_border=False,
        conditioning_sha256='a'*64,cutout_sha256='b'*64,source_path='PREPARATION_PRIVATE_PATH'))
    for name in ('input.png','workflow-input.png','reference-cutout.png','reference-conditioning.png','model.glb'):
        (folder/name).write_bytes(b'RAW_PRIVATE_IMAGE_OR_MODEL')
    return files(folder)


def check_zip(response):
    assert response.headers['content-type'].startswith('application/zip')
    assert response.headers['cache-control']=='private, no-store'
    assert response.headers['x-content-type-options']=='nosniff'
    assert 'attachment;' in response.headers['content-disposition']
    assert 'Private test model' not in response.headers['content-disposition']
    assert int(response.headers['content-length'])==len(response.content)
    with ZipFile(io.BytesIO(response.content)) as archive:
        assert set(archive.namelist())=={'README.txt','support.json','generation.log','settings.json',
            'geometry-stages.json','reference-preparation.json'}
        values={name:archive.read(name) for name in archive.namelist()}
    raw=b'\n'.join(values.values())
    for private in (b'RAW_PRIVATE_IMAGE_OR_MODEL',b'PRIVATE PROMPT',b'Private test model',
                    b'fixture@example.test',b'private-token',b'C:\\fixture-support',b'OTHER ACCOUNT SECRET',
                    b'GEOMETRY_PRIVATE_PATH',b'PREPARATION_PRIVATE_PATH'):
        assert private not in raw
    assert b'First repair: thin surface.' in values['generation.log']
    assert json.loads(values['support.json'])['source_images_included'] is False
    assert json.loads(values['geometry-stages.json'])['stages'][0]['stage']=='decoded'
    assert json.loads(values['reference-preparation.json'])['source_size']==[250,400]
    return values


def run():
    with TemporaryDirectory(prefix='trellis-generation-support-api-') as temporary,ExitStack() as stack:
        data=Path(temporary).resolve();store=Store(data/'server.sqlite3')
        profile=lambda name:{key:value for key,value in account(name).items() if key!='password'}
        admin=store.bootstrap_admin(profile('admin'),PASSWORD);users={}
        for name in ('alice','bob'):
            user=store.register(profile(name),PASSWORD)
            users[name]=store.update_user(admin['id'],user['id'],dict(status='active',credits=0,disk_limit_bytes=128*MIB))
        write(data/'queue-control.json',dict(paused=True))
        static=partial(StaticFiles,check_dir=False)
        stack.enter_context(patch('server_app.StaticFiles',static))
        stack.enter_context(patch('fastapi.staticfiles.StaticFiles',static))
        stack.enter_context(patch('collection_preview.CollectionPreviews.start'))
        stack.enter_context(patch('gpu_runtime.select_gpu',return_value=None))
        stack.enter_context(patch('gpu_runtime.configure_interactive_process',side_effect=AssertionError('No worker permitted')))
        with serve(data) as (base,state):
            alice,_=login(base,'alice');bob,_=login(base,'bob')
            for client in (alice,bob):call(base,'GET','/api/jobs',client=client)
            workspace=state.runtime.workspaces[users['alice']['id']]
            other=state.runtime.workspaces[users['bob']['id']]
            own=workspace.outputs/('a'*32);original=failed_job(own)
            theirs=other.outputs/('b'*32);failed_job(theirs)
            (theirs/'generation.log').write_text('OTHER ACCOUNT SECRET',encoding='utf-8')
            other_before=files(theirs)
            for prefix in ('/api/jobs/','/api/v1/models/'):
                route=prefix+own.name+'/support'
                call(base,'GET',route,401)
                call(base,'GET',route,404,bob)
                check_zip(call(base,'GET',route,client=alice))
                call(base,'GET',prefix+theirs.name+'/support',404,alice)
            record=call(base,'GET','/api/jobs/'+own.name,client=alice).json()
            assert record['state']=='error' and record['generation_support']['available'] is True
            assert record['generation_support']['url']=='/api/jobs/'+own.name+'/support'
            assert files(own)==original and files(theirs)==other_before
            assert store.get_user(users['alice']['id'])['credits']==0
            assert not store.user_ledger(users['alice']['id']) and not store.jobs(users['alice']['id'])
            # A failed job with no saved support data returns404, without requiring model.glb.
            empty=workspace.outputs/('c'*32);empty.mkdir()
            write(empty/'settings.json',dict(workflow_id='high_detail_native',name='Empty job'))
            write(empty/'status.json',dict(state='error',stage='Not started'))
            call(base,'GET','/api/v1/models/'+empty.name+'/support',404,alice)
            assert call(base,'GET','/api/jobs/'+empty.name,client=alice).json()['generation_support']['available'] is False
            # Test a genuine symlink only when the host permits it. Never create hard links.
            alias=workspace.outputs/('d'*32);alias.mkdir()
            write(alias/'settings.json',dict(workflow_id='high_detail_native',name='Alias job'))
            write(alias/'status.json',dict(state='error',stage='Failed'))
            try:(alias/'generation.log').symlink_to(theirs/'generation.log')
            except OSError:print('SKIP: host cannot create an unprivileged symlink; module reparse/identity checks are covered on CPU.')
            else:
                call(base,'GET','/api/v1/models/'+alias.name+'/support',404,alice)
                write(alias/'reference-preparation.json',dict(version=1,prepared_size=[512,512]))
                response=call(base,'GET','/api/v1/models/'+alias.name+'/support',client=alice)
                with ZipFile(io.BytesIO(response.content)) as archive:
                    assert b'OTHER ACCOUNT SECRET' not in b''.join(archive.read(name) for name in archive.namelist())
            assert files(own)==original and files(theirs)==other_before
            assert store.get_user(users['alice']['id'])['credits']==0 and not store.user_ledger(users['alice']['id'])
            assert workspace.studio.PROCESS is None and other.studio.PROCESS is None
    print('Generation support HTTP: failed job, legacy/REST downloads, two accounts, privacy, no-store and zero credits passed.')


if __name__=='__main__':
    retention()
    if sys.argv[1:]!=['--retention-only']:run()
