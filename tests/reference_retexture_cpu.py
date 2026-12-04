"""CPU reference staging and bit-preserving GLB material copies; inference is replaced by fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import contextlib,io,json,struct,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from glb_data import read as read_glb,image,accessor
from generation_view_projection import digest
from studio_workspace import read,write
from reference_retexture import OPERATION,inspect,stage_reference,verify_geometry,crop_box
from retexture_worker import append_textures
from model_finishing_worker import run as run_worker


def write_glb(path,document,binary):
    binary+=b'\0'*(-len(binary)%4);document['buffers'][0]['byteLength']=len(binary)
    text=json.dumps(document,separators=(',',':')).encode();text+=b' '*(-len(text)%4)
    path.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(text)+len(binary))+
       struct.pack('<II',len(text),0x4e4f534a)+text+struct.pack('<II',len(binary),0x004e4942)+binary)


def fixture(path,size=1024):
    document=dict(asset={'version':'2.0'},scene=0,scenes=[{'nodes':[1]}],
        nodes=[{'mesh':0},{'children':[0],'scale':[2.25]*3,'translation':[3,2,1]}],
        meshes=[{'primitives':[{}]}],materials=[],images=[],textures=[],buffers=[{}],bufferViews=[],accessors=[])
    binary=bytearray()
    def view(payload):
        binary.extend(b'\0'*(-len(binary)%4));index=len(document['bufferViews'])
        document['bufferViews'].append(dict(buffer=0,byteOffset=len(binary),byteLength=len(payload)));binary.extend(payload);return index
    def array(values,dtype,component,kind):
        values=np.array(values,dtype=dtype);index=len(document['accessors'])
        document['accessors'].append(dict(bufferView=view(values.tobytes()),componentType=component,count=len(values),type=kind));return index
    attrs=dict(POSITION=array([[0,0,0],[1,0,0],[0,1,.2]],'<f4',5126,'VEC3'),
        NORMAL=array([[0,0,1]]*3,'<f4',5126,'VEC3'),TEXCOORD_0=array([[0,0],[1,0],[0,1]],'<f4',5126,'VEC2'))
    indices=array([0,1,2],'<u2',5123,'SCALAR')
    stream=io.BytesIO();Image.new('RGB',(size,size),'#776644').save(stream,format='PNG')
    document['images']=[dict(bufferView=view(stream.getvalue()),mimeType='image/png')];document['textures']=[{'source':0}]
    document['materials']=[dict(pbrMetallicRoughness={'baseColorTexture':{'index':0}},normalTexture={'index':0,'scale':.7})]
    document['meshes'][0]['primitives'][0]=dict(attributes=attrs,indices=indices,material=0)
    write_glb(path,document,bytes(binary))


def fake_mask(reference,output):
    output.write_bytes(b'CPU mask fixture');return output


def fake_texture(source,reference,mask,output,work,progress=None):
    document,binary=read_glb(source)
    assert all(not set(node)&{'scale','translation','rotation','matrix'} for node in document['nodes'])
    append_textures(output,document,binary,Image.new('RGB',(2048,2048),'#22aa66'),Image.new('RGB',(2048,2048),'#007700'))
    return dict(atlas_size=2048,output_sha256=digest(output))


def staged_job(folder,source,reference,crop=(0,0,1,1)):
    import shutil
    folder.mkdir();shutil.copy2(source,folder/'source.glb')
    provenance=stage_reference(reference,folder,crop)
    settings=dict(name='Retexture fixture',parent_id='a'*32,source_kind=OPERATION,asset_type='imported',texture_size=2048,texture_method='ultratex')
    write(folder/'settings.json',settings)
    write(folder/'finishing-request.json',dict(operation=OPERATION,result={},texture_method='ultratex',reference_retexture=provenance,
        multiview_reference=dict(reference_file='input.png',source_sha256=digest(source),reference_sha256=provenance['reference_sha256'],native_ultratex=True)))
    return provenance


def run():
    with TemporaryDirectory(prefix='trellis-reference-retexture-') as temporary:
        root=Path(temporary);source=root/'source.glb';fixture(source)
        original=source.read_bytes();assert inspect(source)['supported']
        for size in (2048,4096):
            fixture(root/f'{size}.glb',size);assert inspect(root/f'{size}.glb')['supported']
        fixture(root/'small.glb',512);assert not inspect(root/'small.glb')['supported']
        document,binary=read_glb(source);document['animations']=[{'name':'Animated'}]
        write_glb(root/'animated.glb',document,binary);assert not inspect(root/'animated.glb')['supported']
        reference=root/'new.png';pixels=Image.new('RGBA',(48,64),'#1199ccff');pixels.paste('#dd4400ff',(0,0,48,16));pixels.save(reference)
        reference_bytes=reference.read_bytes()
        provenance=staged_job(root/'job',source,reference,(0,.25,1,.75));job=root/'job'
        assert provenance['size']==[48,32] and (job/'reference-original.png').read_bytes()==reference_bytes
        with Image.open(job/'input.png') as cropped:assert cropped.size==(48,32) and cropped.getpixel((0,0))==(17,153,204,255)
        with (patch('gpu_runtime.select_gpu'),patch('gpu_runtime.configure_interactive_process'),
              patch('native_pixal3d.prepare_texture_mask',fake_mask),patch('native_game_profile.texture_mesh',fake_texture)):
            run_worker(job)
        assert read(job/'status.json')['state']=='done',read(job/'status.json')
        assert verify_geometry(source,job/'model.glb')
        result=read(job/'result.json');assert result['texture_size']==2048
        assert result[OPERATION]['reference_retexture']['crop']==[0,.25,1,.75]
        before,old=read_glb(source);after,new=read_glb(job/'model.glb');assert new.startswith(old)
        primitive=before['meshes'][0]['primitives'][0]
        for index in [*primitive['attributes'].values(),primitive['indices']]:
            assert accessor(before,old,index).tobytes()==accessor(after,new,index).tobytes()
        material=after['materials'][after['meshes'][0]['primitives'][0]['material']]
        assert material['normalTexture']==before['materials'][0]['normalTexture']
        color=material['pbrMetallicRoughness']['baseColorTexture']['index']
        assert image(after,new,after['textures'][color]['source']).getpixel((0,0))==(34,170,102)
        assert source.read_bytes()==original and reference.read_bytes()==reference_bytes
        assert not (job/'source.glb').exists() and (job/'input.png').exists()
        # A changed reference is rejected before inference, without publishing any GLB.
        changed=root/'changed';staged_job(changed,source,reference)
        Image.new('RGBA',(48,64),'white').save(changed/'input.png')
        with patch('gpu_runtime.select_gpu') as select,patch('gpu_runtime.configure_interactive_process'),contextlib.redirect_stderr(io.StringIO()):run_worker(changed)
        assert read(changed/'status.json')['state']=='error' and not (changed/'model.glb').exists();select.assert_not_called()
        # A baker returning altered vertex bytes cannot pass the material-only contract.
        bad=root/'bad';staged_job(bad,source,reference)
        def corrupt(*args,**kwargs):
            report=fake_texture(*args,**kwargs);target=args[3]
            doc,payload=read_glb(target);blob=bytearray(payload);struct.pack_into('<f',blob,0,999)
            write_glb(target,doc,bytes(blob));report['output_sha256']=digest(target);return report
        with (patch('gpu_runtime.select_gpu'),patch('gpu_runtime.configure_interactive_process'),
              patch('native_pixal3d.prepare_texture_mask',fake_mask),patch('native_game_profile.texture_mesh',corrupt),contextlib.redirect_stderr(io.StringIO())):run_worker(bad)
        assert read(bad/'status.json')['state']=='error' and not (bad/'model.glb').exists()
        for invalid in [(0,0,0,1),(0,0,2,1),(float('nan'),0,1,1)]:
            try:crop_box(invalid)
            except ValueError:pass
            else:raise AssertionError('Invalid crop accepted')
        assert source.read_bytes()==original
    print('Reference retexture CPU atlas, image/crop provenance, source preservation, geometry/UV bits and corrupt-output checks passed.')


if __name__=='__main__':run()
