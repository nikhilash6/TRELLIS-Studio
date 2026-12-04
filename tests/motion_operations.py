"""CPU-only motion worker, checkpoint and publication rollback checks; Blender is simulated."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from collections import Counter
import contextlib,io,json,struct,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import asset_work
import animation_edits
import studio_workspace
from studio_workspace import read,write,checkpoint
from glb_data import read as read_glb


def fixture(path):
    payload=struct.pack('<ffffff',0,0,0,1,1,1)+struct.pack('<ff',0,1)
    document={'asset':{'version':'2.0'},'scene':0,'scenes':[{'nodes':[0]}],
        'nodes':[{'name':'Root','mesh':0}], 'meshes':[{'primitives':[{'attributes':{'POSITION':0}}]}],
        'buffers':[{'byteLength':len(payload)}],
        'bufferViews':[{'buffer':0,'byteOffset':0,'byteLength':24},{'buffer':0,'byteOffset':24,'byteLength':8}],
        'accessors':[{'bufferView':0,'componentType':5126,'count':2,'type':'VEC3'},
                     {'bufferView':1,'componentType':5126,'count':2,'type':'SCALAR'}],
        'animations':[{'name':name,'channels':[],'samplers':[{'input':1,'output':0}]} for name in ('TS_walk_2.5s','Keep other clip')]}
    save_glb(path,document,payload)


def save_glb(path,document,payload):
    text=json.dumps(document).encode();text+=b' '*(-len(text)%4);payload+=b'\0'*(-len(payload)%4)
    Path(path).write_bytes(struct.pack('<4sII',b'glTF',2,28+len(text)+len(payload))+
                          struct.pack('<II',len(text),0x4e4f534a)+text+struct.pack('<II',len(payload),0x004e4942)+payload)


def fake_blender(command,**kwargs):
    stage=Path(command[-1]);request=read(stage/'work-request.json')
    data,payload=read_glb(stage/'source.glb')
    name=request['options']['clip'];renamed='TS_walk_3.0s' if name.startswith('TS_') else name
    for clip in data['animations']:
        if clip['name']==name:clip['name']=renamed
    save_glb(stage/'model.glb',data,payload)
    (stage/'model.blend').write_bytes(b'new Blender companion')
    report=dict(clip=renamed,options=request['options'],contacts={},assessment='CPU fixture')
    write(stage/'motion-report.json',report);write(stage/'work-result.json',dict(motion_report=report))


def create_model(folder):
    folder.mkdir();fixture(folder/'model.glb');(folder/'model.blend').write_bytes(b'original companion')
    write(folder/'settings.json',dict(name='Motion fixture',asset_type='rigged',animation_clips=[dict(id='walk',duration=2.5)]))
    write(folder/'metadata.json',dict(display_name='Preserve name',favorite=True))
    result=dict(revision=123,animation_set=[dict(id='walk',clip='TS_walk_2.5s',duration_s=2.5)])
    write(folder/'result.json',result);write(folder/'status.json',dict(state='done',stage='Ready',result=result))
    (folder/'LODs').mkdir()
    for name in ('LOD0.glb','LOD1.glb'):(folder/'LODs'/name).write_bytes((folder/'model.glb').read_bytes())
    return dict(operation='motion',options=dict(clip='TS_walk_2.5s',start=0,end=1,duration=3,loop=True,blend=.15,mode='in_place',distance=0),
                settings=read(folder/'settings.json'),result=result)


def run():
    with TemporaryDirectory(prefix='trellis-motion-transaction-') as temporary:
        root=Path(temporary);model=root/'model';request=create_model(model)
        original={name:(model/name).read_bytes() for name in ('model.glb','model.blend','settings.json','result.json','metadata.json','LODs/LOD1.glb')}
        write(model/'work-request.json',request)
        with patch.object(asset_work.subprocess,'run',side_effect=fake_blender):
            assert asset_work.main(model)==0
        assert read(model/'status.json')['state']=='done'
        snapshots=list((model/'Revisions').glob('*/revision.json'));assert len(snapshots)==1
        for name,value in original.items():assert (snapshots[0].parent/name).read_bytes()==value
        data,_=read_glb(model/'model.glb');assert Counter(c['name'] for c in data['animations'])==Counter(['TS_walk_3.0s','Keep other clip'])
        assert (model/'LODs/LOD0.glb').read_bytes()==(model/'model.glb').read_bytes()
        assert read(model/'settings.json')['animation_clips'][0]['duration']==3
        assert not list(model.glob('.animation-*')) and not (model/'animation-transaction.json').exists()
        before={name:(model/name).read_bytes() for name in original}
        with patch.object(asset_work.subprocess,'run',side_effect=RuntimeError('Blender fixture failure')),contextlib.redirect_stderr(io.StringIO()):
            assert asset_work.main(model)==1
        assert read(model/'status.json')['state']=='done' and read(model/'status.json')['operation_error']
        for name,value in before.items():assert (model/name).read_bytes()==value
        # A failed checkpoint is never exposed as a restorable partial snapshot.
        copy=studio_workspace.shutil.copy2
        with patch.object(studio_workspace.shutil,'copy2',side_effect=OSError('Checkpoint fixture failure')):
            try:checkpoint(model,'Failure fixture')
            except OSError:pass
            else:raise AssertionError('Expected checkpoint failure')
        assert len(list((model/'Revisions').iterdir()))==1
        # Deferred worker output is private until a quota-checked Server commit.
        parent=root/'parent';request=create_model(parent);source=(parent/'model.glb').read_bytes()
        operation=root/('a'*32);operation.mkdir();(operation/'source.glb').write_bytes(source)
        import shutil
        shutil.copytree(parent/'LODs',operation/'LODs')
        write(operation/'settings.json',request['settings']);write(operation/'work-request.json',dict(request,linked=True,defer_publish=True))
        write(operation/'operation.json',dict(kind='motion_edit',model_id='b'*32))
        with patch.object(asset_work.subprocess,'run',side_effect=fake_blender):assert asset_work.main(operation)==0
        state=read(operation/'status.json');assert state['state']=='ready'
        assert (parent/'model.glb').read_bytes()==source and not (parent/'Revisions').exists()
        revision=str((parent/'model.glb').stat().st_mtime_ns)
        replace=animation_edits.replace_file;count=0
        def fail_partial(source_path,target):
            nonlocal count
            count+=1
            if count==2:raise OSError('Commit fixture failure')
            replace(source_path,target)
        with patch.object(animation_edits,'replace_file',side_effect=fail_partial):
            try:animation_edits.publish_operation(parent,operation,state,revision)
            except OSError:pass
            else:raise AssertionError('Expected commit failure')
        assert (parent/'model.glb').read_bytes()==source
        assert not (parent/'animation-transaction.json').exists()
        assert (parent/'Revisions'/operation.name/'model.glb').read_bytes()==source
        # Re-run the private worker, then publish once; a repeated settle creates no extra checkpoint.
        with patch.object(asset_work.subprocess,'run',side_effect=fake_blender):assert asset_work.main(operation)==0
        animation_edits.publish_operation(parent,operation,read(operation/'status.json'),revision)
        animation_edits.publish_operation(parent,operation,read(operation/'status.json'),revision)
        assert len(list((parent/'Revisions').glob('*/revision.json')))==1
        assert read(parent/'status.json')['last_animation_operation']==operation.name
    print('Motion workshop CPU worker, Desktop preservation, checkpoint and deferred rollback checks passed.')


if __name__=='__main__':run()
