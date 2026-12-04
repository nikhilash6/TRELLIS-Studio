"""CPU-only exact skeletal clip reuse, including short and irregularly sampled clips."""
from pathlib import Path
from tempfile import TemporaryDirectory
import copy
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from generated_bound_preview import append_accessor
from generated_motion import write_glb, verify_preservation
from generated_animations import discard_entry
from glb_data import read
from imported_motions import append_imported_clip, append_tracks, save_clip, tracks
from studio_workspace import read as read_json


def fixture(path, *, bone_height=1., mesh_scale=1.):
    document=dict(asset={'version':'2.0'},scene=0,scenes=[{'nodes':[0,2]}],
        nodes=[{'name':'Root','children':[1]},{'name':'Joint','translation':[0,bone_height,0]},
               {'name':'Surface','mesh':0,'skin':0}],skins=[{'joints':[0,1]}],
        buffers=[{'byteLength':0}],accessors=[],bufferViews=[],materials=[{}],meshes=[{'primitives':[]}])
    binary=bytearray()
    positions=np.array([[0,0,0],[.1,0,0],[0,1,0],[.1,1,0]],dtype=np.float32)*mesh_scale
    attributes={'POSITION':append_accessor(document,binary,positions,'VEC3',5126),
        'JOINTS_0':append_accessor(document,binary,[[0,0,0,0],[0,0,0,0],[1,0,0,0],[1,0,0,0]],'VEC4',5121),
        'WEIGHTS_0':append_accessor(document,binary,[[1,0,0,0]]*4,'VEC4',5126)}
    indices=append_accessor(document,binary,[0,1,2,1,3,2],'SCALAR',5123)
    document['meshes'][0]['primitives'].append(dict(attributes=attributes,indices=indices,material=0))
    binds=np.tile(np.eye(4),(2,1,1));binds[1,1,3]=-bone_height
    document['skins'][0]['inverseBindMatrices']=append_accessor(document,binary,binds.transpose(0,2,1).reshape(2,16),'MAT4',5126)
    times=np.array([0,.17,.5],dtype=np.float32)
    cubic=np.zeros((9,3),dtype=np.float32);cubic[1::3,2]=[0,.1,.2]
    samples=[dict(joint='Root',path='translation',interpolation='CUBICSPLINE',times=times,values=cubic),
        dict(joint='Joint',path='rotation',interpolation='LINEAR',times=times,
             values=np.array([[0,0,0,1],[0,0,.1,np.sqrt(.99)],[0,0,0,1]],dtype=np.float32)),
        dict(joint='Joint',path='scale',interpolation='STEP',times=times,
             values=np.array([[1,1,1],[1,.99,1],[1,1,1]],dtype=np.float32))]
    append_tracks(document,binary,samples,'Original walk',{'source_credit':'Fixture author'})
    write_glb(path,document,binary)


def reject(function, message):
    try:function()
    except ValueError as error:assert message in str(error),error
    else:raise AssertionError('Expected rejection: '+message)


def run():
    with TemporaryDirectory(prefix='trellis-imported-clips-') as temporary:
        root=Path(temporary);source=root/'source.glb';fixture(source)
        original=source.read_bytes();library=root/'library'
        motion=save_clip(library,source,index=0,expected_name='Original walk',name='Walk',source_model_id='a'*32)
        assert source.read_bytes()==original
        assert motion['engine']=='imported' and motion['origin']=='imported' and motion['rig_bound']
        assert motion['duration']==.5 and motion['fps']==0
        folder=library/motion['id'];manifest=read_json(folder/'manifest.json')
        target=root/'variant.glb';fixture(target,mesh_scale=1.1)
        before,old=read(target);destination=root/'applied.glb'
        append_imported_clip(target,destination,library=folder,manifest=manifest)
        after,new=read(destination);verify_preservation(before,old,after,new)
        assert len(after['animations'])==len(before['animations'])+1
        original_tracks=tracks(before,old,before['animations'][0]);saved_tracks=tracks(after,new,after['animations'][-1])
        for a,b in zip(original_tracks,saved_tracks):
            assert (a['joint'],a['path'],a['interpolation'])==(b['joint'],b['path'],b['interpolation'])
            for key in ('times','values'):assert np.array_equal(a[key],b[key])
        assert after['animations'][-1]['extras']==before['animations'][0]['extras']
        incompatible=root/'incompatible.glb';fixture(incompatible,bone_height=1.2)
        reject(lambda:append_imported_clip(incompatible,root/'bad.glb',library=folder,manifest=manifest),'same rest skeleton')
        assert not (root/'bad.glb').exists()
        reject(lambda:save_clip(library,source,index=0,expected_name='Stale name',name='Bad',source_model_id='a'*32),'clip changed')
        bad_document=copy.deepcopy(before);bad_document['animations'][0]['channels'][0]['target']['path']='weights'
        reject(lambda:tracks(bad_document,old,bad_document['animations'][0]),'Morph and object')
        reject(lambda:append_imported_clip(target,root/'in-place.glb',library=folder,manifest=manifest,in_place=True),'in_place=false')
        source.unlink() # The standalone library clip remains usable after the model source disappears.
        append_imported_clip(target,root/'independent.glb',library=folder,manifest=manifest)
        preview=folder/'preview.glb';preview.write_bytes(preview.read_bytes()+b'x')
        reject(lambda:append_imported_clip(target,root/'corrupt.glb',library=folder,manifest=manifest),'clip changed')
        discard_entry(library,motion['id']);assert not folder.exists()
        assert read(destination)[0]['animations'][-1]['name']==motion['clip_name']
    print('PASS: imported origin, short variable timing, exact LINEAR/STEP/CUBICSPLINE joint TRS tracks, '
          'same-rig mesh variants, preservation, incompatible rig, source independence, corruption and deletion.')

if __name__=='__main__':run()
