"""Private copy preparation / transactional clip editing, never a live Blender scene."""
from collections import Counter
from pathlib import Path
import os,re,shutil,subprocess,sys,time,traceback,uuid
from studio_import import find_blender,validate_glb
from studio_workspace import read,write,checkpoint
from animation_edits import FILES,recover,replace_file
from lod_animations import prepare as prepare_lod_clips

ROOT=Path(__file__).resolve().parent


def main(folder):
    job=Path(folder).resolve();request=read(job/'work-request.json');started=time.time()
    editing=request['operation']=='motion'
    deferred=editing and request.get('linked') is True and request.get('defer_publish') is True
    # Private Server operations already have a unique directory. Keep their
    # inner workspace short enough for Windows atomic-write suffixes.
    stage_name='.m-'+uuid.uuid4().hex[:8] if deferred else '.animation-'+uuid.uuid4().hex
    stage=job/stage_name if editing else job

    def status(state,label,progress,**extra):
        write(job/'status.json',dict(state=state,stage=label,progress=progress,
              operation='animation' if editing else request['operation'],elapsed=round(time.time()-started,1),
              result=request.get('result'),**extra))

    try:
        if editing:
            stage.mkdir();(stage/'backup').mkdir()
            source=job/('source.glb' if deferred else 'model.glb')
            source_data=validate_glb(source)
            shutil.copy2(source,stage/'source.glb')
            write(stage/'settings.json',request['settings']);write(stage/'work-request.json',request)
        status('running','Preparing '+{'lod':'detail levels','game':'game copy','motion':'animation edit','reduce':'mesh'}[request['operation']],8)
        oriented=None
        if request['operation']=='game' and request['options'].get('collider')=='none' and not (stage/'LODs').exists():
            from orientation_copy import OrientationUnavailable,orient_static_glb
            try:
                oriented=orient_static_glb(stage/'source.glb',stage/'model.glb',request['options'])
            except OrientationUnavailable:
                pass
        if oriented is not None:
            write(stage/'work-result.json',oriented);write(stage/'physics.json',oriented['physics'])
        else:
            command=[str(find_blender()),'--background','--factory-startup','--disable-autoexec','--threads','4',
                     '--python-exit-code','1','--python',str(ROOT/'work_blender.py'),'--',str(stage)]
            if request['operation']=='reduce':
                import psutil
                from native_process import owned_process
                gib=1024**3
                memory=psutil.virtual_memory()
                if memory.available < 6*gib:
                    raise RuntimeError('Free at least 6 GiB of RAM before starting Reduce Mesh.')
                limits=(dict(memory_limit_bytes=min(24*gib,int(memory.total*.75)),below_normal=True)
                        if os.name=='nt' else {})
                deadline=time.monotonic()+1800
                peak=0
                with owned_process(command,**limits) as owned:
                    p=owned.process
                    while p.poll() is None:
                        if time.monotonic()>deadline:
                            raise TimeoutError('Reduce Mesh timed out after 30 minutes.')
                        if psutil.virtual_memory().available < 3*gib:
                            raise RuntimeError('Reduce Mesh stopped to preserve free RAM; close other heavy applications and try again.')
                        try: peak=max(peak,psutil.Process(p.pid).memory_info().rss)
                        except (psutil.NoSuchProcess,psutil.AccessDenied): pass
                        time.sleep(.5)
                    if p.returncode:
                        raise RuntimeError('Blender could not reduce this mesh within the current resource limits. See the job log.')
                    if not owned.wait_empty(2):
                        raise RuntimeError('Reduce Mesh did not release its Blender process.')
                print(f'Reduce Mesh Blender peak RSS: {peak/gib:.2f} GiB.',flush=True)
            else:
                subprocess.run(command,check=True,timeout=1800,stdout=sys.stdout,stderr=subprocess.STDOUT,
                               creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        model=validate_glb(stage/'model.glb')
        result={**request.get('result',{}),**read(stage/'work-result.json'),'revision':time.time_ns()}
        write(stage/'result.json',result)
        settings=read(stage/'settings.json')
        if request['operation']=='reduce':
            from studio_import import reduction_mesh_info
            original=reduction_mesh_info(job/'source.glb')
            reduced=reduction_mesh_info(job/'model.glb')
            target=request['options']['target_triangles']
            if (not 0<reduced['triangles']<=target<original['triangles']
                    or original['uv0'] and not reduced['uv0']
                    or not set(original['texture_maps'])<=set(reduced['texture_maps'])):
                raise ValueError('The reduced export missed the triangle budget or lost UVs or texture channels.')
            # Measure the actual exported GLB: the exporter can split vertices at seams.
            for key in ('workflow','vertex_count','face_count','rig','animation_set'):
                result.pop(key,None)
            result.update(triangles=reduced['triangles'],vertices=reduced['vertices'],
                          source_triangles=original['triangles'],target_triangles=target,engine='mesh_reduction')
            write(stage/'result.json',result)
            (job/'source.glb').unlink()
        if editing:
            edited={**request['options'],'source_clip':request['options']['clip'],'clip':result['motion_report']['clip']}
            expected=Counter(clip.get('name') for clip in source_data.get('animations',[]))
            expected.subtract([edited['source_clip']]);expected.update([edited['clip']])
            if Counter(clip.get('name') for clip in model.get('animations',[])) != +expected:
                raise ValueError('The motion edit did not preserve the complete animation set.')
            match=re.match(r'^TS_(.+)_[0-9.]+s$',request['options']['clip'])
            if match:
                for clip in settings.get('animation_clips',[]):
                    if clip['id']==match[1]:clip['duration']=edited['duration']
                for clip in result.get('animation_set',[]):
                    if clip['id']==match[1]:clip.update(clip=edited['clip'],duration_s=edited['duration'])
                write(stage/'result.json',result)
            settings['motion_edits']=[entry for entry in settings.get('motion_edits',[])
                                     if entry['clip'] not in (edited['clip'],edited['source_clip'])]+[edited]
            write(stage/'settings.json',settings)
            edited_files=(*FILES,'motion-report.json',*prepare_lod_clips(job,stage))
            if not deferred:
                checkpoint(job,'Before motion edit','motion')
                for file in edited_files:
                    if (job/file).is_file():
                        (stage/'backup'/file).parent.mkdir(parents=True,exist_ok=True)
                        shutil.copy2(job/file,stage/'backup'/file)
                write(job/'animation-transaction.json',dict(stage=stage.name,files=list(edited_files),
                      missing=[file for file in edited_files if not (job/file).is_file()]))
            for file in edited_files:
                (job/file).parent.mkdir(parents=True,exist_ok=True)
                replace_file(stage/file,job/file)
            if not deferred:(job/'animation-transaction.json').unlink()
        request['result']=result
        status('ready' if deferred else 'done',{'lod':'LOD set ready','game':'Game copy ready','motion':'Animation edit saved','reduce':'Reduced mesh ready'}[request['operation']],
               100,**(dict(updated_files=edited_files) if deferred else {}))
        return 0
    except Exception as error:
        traceback.print_exc()
        if editing and not deferred:
            recover(job);status('done','Previous model preserved',100,operation_error=str(error))
        else:
            if request['operation']=='reduce':
                for filename in ('source.glb','model.glb','result.json'):
                    try: (stage/filename).unlink(missing_ok=True)
                    except OSError: traceback.print_exc()
            status('error','Preparation failed',0,error=str(error))
        return 1
    finally:
        if editing and stage.resolve().parent==job and stage.name.startswith('.m-' if deferred else '.animation-'):
            shutil.rmtree(stage,ignore_errors=True)


if __name__=='__main__':
    raise SystemExit(main(sys.argv[1]))
