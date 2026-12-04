"""CPU admission and provenance for a new image on an unchanged static GLB."""
from copy import deepcopy
from pathlib import Path
import math
import os
import shutil

from PIL import Image,ImageOps
from generation_view_projection import digest
from glb_data import accessor,read,static_placement

OPERATION='reference_retexture'
MAX_REFERENCE_PIXELS=16_777_216
ORIGINAL_REFERENCE_FILES=tuple('reference-original'+suffix for suffix in ('.png','.jpg','.jpeg','.webp'))
MEMORY_CHUNKS={'low_vram':1024,'balanced':4096}
PRIVATE_ALLOCATOR_BUDGET_ENV='TRELLIS_RETEXTURE_ALLOCATOR_BUDGET_MIB'


def checked_allocator_budget(value):
    if type(value) is not int or (value!=0 and not (256<=value<=131072 and value%256==0)):
        raise ValueError('Allocator budget must be zero or a multiple of 256 MiB between 256 and 131072 MiB.')
    return value


def runtime_options(memory_mode='low_vram',memory_diagnostics=False,*,allocator_budget_mib=0):
    """Change projection storage only, independently of the parent's recipe."""
    if type(memory_mode) is not str or memory_mode not in MEMORY_CHUNKS:
        raise ValueError('Choose Low VRAM or Balanced memory mode.')
    if type(memory_diagnostics) is not bool:
        raise ValueError('Memory diagnostics must be on or off.')
    budget=checked_allocator_budget(allocator_budget_mib)
    if budget and memory_mode!='low_vram':
        raise ValueError('The private allocator experiment is available only in Low VRAM mode.')
    options={'387':{'token_chunk':MEMORY_CHUNKS[memory_mode]}}
    if memory_diagnostics:options['387']['adaptive_diagnostics']=True
    if budget:options['387']['max_vram_mb']=budget
    return options


def private_allocator_budget(memory_mode):
    """An explicit private-process experiment; ordinary admissions remain unchanged."""
    raw=os.environ.get(PRIVATE_ALLOCATOR_BUDGET_ENV,'') if memory_mode=='low_vram' else ''
    if not raw:return 0
    if not raw.isascii() or not raw.isdecimal():
        raise ValueError('The private allocator budget must be a whole number of MiB.')
    return checked_allocator_budget(int(raw))


def inspect(source):
    import numpy as np
    from native_ultratex.existing_mesh import inspect as inspect_native

    support=inspect_native(source)
    if not support['supported']:return support
    try:
        if support['atlas'] not in ([1024,1024],[2048,2048],[4096,4096]):
            raise ValueError('Choose a square 1K, 2K or 4K source color atlas with UV0.')
        document,binary=read(source);primitive=document['meshes'][0]['primitives'][0]
        positions=accessor(document,binary,primitive['attributes']['POSITION'])
        uv=accessor(document,binary,primitive['attributes']['TEXCOORD_0'])
        faces=accessor(document,binary,primitive['indices'])
        if (positions.ndim!=2 or positions.shape[1]!=3 or not len(positions) or uv.shape!=(len(positions),2)
                or not np.isfinite(positions).all() or not np.isfinite(uv).all() or uv.min()<0 or uv.max()>1
                or faces.dtype.kind not in 'iu' or not faces.size or faces.size%3 or faces.max()>=len(positions)
                or faces.min()<0 or np.ptp(positions,axis=0).max()<=0):
            raise ValueError('Use finite indexed triangles and UV0 coordinates inside one texture tile.')
        placement=static_placement(document,allow_identity=True)
        height=round(float(np.ptp(positions[:,1])*(placement[0] if placement else 1)),6)
        return {**support,'output_atlas':[2048,2048],'geometry_preserved':True,'uv_preserved':True,'height_m':height}
    except (OSError,ValueError,TypeError,KeyError,IndexError) as error:
        return dict(supported=False,reason=str(error) or 'This model has no usable UV0 surface.')


def crop_box(crop):
    if (not isinstance(crop,(list,tuple)) or len(crop)!=4
            or any(type(value) not in (int,float) or not math.isfinite(value) or not 0<=value<=1 for value in crop)
            or crop[0]>=crop[2] or crop[1]>=crop[3]):
        raise ValueError('Choose a nonempty crop inside the reference image.')
    return tuple(crop)


def stage_reference(reference,target,crop):
    """Retain the original upload and a separately decoded/cropped PNG, never old views."""
    reference,target=Path(reference),Path(target)
    crop=crop_box(crop)
    if reference.is_symlink() or reference.suffix.lower() not in ('.png','.jpg','.jpeg','.webp'):
        raise ValueError('Choose an available PNG, JPEG or WebP reference.')
    try:
        with Image.open(reference) as saved:
            if (saved.format not in ('PNG','JPEG','WEBP') or min(saved.size)<16
                    or saved.width*saved.height>MAX_REFERENCE_PIXELS):
                raise ValueError('Choose a reference of at least 16 pixels per side and at most 16 megapixels.')
            image=ImageOps.exif_transpose(saved).convert('RGBA')
            width,height=image.size
            box=tuple(math.floor(value*dimension+.5) for value,dimension in zip(crop,(width,height,width,height)))
            if box[2]-box[0]<16 or box[3]-box[1]<16:
                raise ValueError('Keep at least 16 pixels in each cropped image dimension.')
            image=image.crop(box)
            image.save(target/'input.png',format='PNG')
    except Image.DecompressionBombError as error:
        raise ValueError('Resize the reference to at most 16 megapixels.') from error
    original=target/('reference-original'+reference.suffix.lower())
    shutil.copy2(reference,original)
    return dict(reference_file='input.png',reference_sha256=digest(target/'input.png'),
                original_file=original.name,original_sha256=digest(original),crop=list(crop),
                size=list(image.size),source_size=[width,height])


def verify_geometry(source,target):
    original,binary=read(source);finished,payload=read(target)
    left,right=deepcopy(original['meshes']),deepcopy(finished['meshes'])
    left[0]['primitives'][0].pop('material',None);right[0]['primitives'][0].pop('material',None)
    if (left!=right or not payload.startswith(binary)
            or original.get('accessors')!=finished.get('accessors')
            or original['bufferViews']!=finished['bufferViews'][:len(original['bufferViews'])]
            or any(original.get(key)!=finished.get(key) for key in ('nodes','scenes','scene','skins','animations'))):
        raise ValueError('Retexturing changed the source geometry, UVs or scene placement.')
    return True
