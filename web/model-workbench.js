import {button,dialog,el,field,input,select,action} from './workbench-ui.js?v=3.4.0';
import {createPreparationPreview} from './preparation-preview.js?v=studio-timing';
import {waitForMotionOperation} from './motion-operation.js?v=server-motion-workshop';

export function canOrientModel(job) {
 const type=job?.settings?.asset_type;
 return job?.state==='done'&&job.media?.available===true&&!job.media.animated&&!job.media.bones
  &&type!=='rigged'&&type!=='terrain_unity';
}

export function createModelWorkbench({api,getJob,startJob,compare,labelAnimation,getMaterialAdjustment}){
 const ui=dialog('prepareDialog','Prepare model','MODEL WORKBENCH','Build a dedicated copy for your next workflow.','prepare-dialog');ui.body.classList.add('prepare-layout');const view=el('div','prepare-preview'),form=el('section','prepare-settings');ui.body.append(view,form);const submit=button('Create copy','layers','primary'),frame=button('Frame model','fit','secondary',()=>preview?.frame());ui.foot.append(frame,submit);let job=null,mode='lod',preview=null,loading=0,previewRequest=null,readOptions=()=>({});
 function closePreview(){++loading;previewRequest?.abort();previewRequest=null;preview?.dispose();preview=null;view.replaceChildren();}ui.element.addEventListener('close',()=>{if(!ui.element.open)closePreview();});
 function numeric(label,value,min,max,step,onchange){const n=input('number',value,{min,max,step});n.oninput=onchange||(()=>{});return [field(label,n),n];}
 async function open(selected,operation){
  job=selected||getJob();
  if(!job||job.state!=='done'||operation==='orientation'&&!canOrientModel(job))return;
  mode=operation;
  closePreview();
  ui.show();
  form.replaceChildren();
  form._contacts=null;
  submit.disabled=true;
  const token=++loading;
  const titles={lod:'Automatic LODs',game:'Game preparation',motion:'Motion workshop',orientation:'Orientation & ground'};
  const descriptions={
   lod:'Prepare detail levels and compare their silhouettes.',
   game:'Set the pivot and collisions on a dedicated copy.',
   motion:'Refine one clip while keeping the complete animation set.',
   orientation:'Rotate the whole model and choose its pivot before creating a separate copy.',
  };
  document.getElementById('prepareDialogTitle').textContent=titles[mode];
  ui.element.querySelector('.studio-dialog-head p').textContent=descriptions[mode];
  const submitLabel={motion:'Save animation edit',orientation:'Create oriented copy'}[mode]||'Create dedicated copy';
  submit.replaceChildren(...button(submitLabel,mode==='motion'?'check':'layers').childNodes);
  if(mode==='lod'){
   form.append(el('h3','','Detail levels'),el('p','hint','LOD 0 keeps the full model. Lower levels reduce geometry while keeping its UVs, materials and available skin weights.'));const ratios=[.5,.25,.125],controls=[];for(let i=0;i<3;i++){const wrap=el('div','lod-setting'),toggle=input('checkbox',''),slider=input('range',ratios[i]*100,{min:2,max:95,step:1}),out=el('output');toggle.checked=true;slider.setAttribute('aria-label','LOD '+(i+1)+' detail');const update=()=>{out.value=slider.value+'%';};slider.oninput=update;update();wrap.append(field('LOD '+(i+1),toggle),slider,out);form.append(wrap);controls.push({toggle,slider});}readOptions=()=>({ratios:controls.filter(c=>c.toggle.checked).map(c=>Number(c.slider.value)/100)});
   if(job.lods){const existing=el('div','lod-existing');existing.append(el('h3','','Current LOD set'));for(const level of job.lods.levels){const row=el('div','lod-level-row');row.append(el('span','',`LOD ${level.level}`),el('small','',Number(level.triangles).toLocaleString('en-US')+' triangles'));if(level.level)row.append(button('Compare','compare','quiet',()=>{ui.close();compare.openLOD(job,level.level);}));existing.append(row);}form.append(existing);}form.append(el('p','hint','Inspect the silhouette and deformation at each level before choosing game-specific switching distances.'));
  }else if(mode==='orientation'){
   const pivot=select([['ground','Ground · bottom centre'],['center','Geometric centre'],
    ['source','Keep source pivot']],'ground');
   const axes=el('div','axis-fields');
   const rotation=[];
   axes.append(el('h3','','Rotation in degrees'));
   for(const axis of ['Pitch · X','Yaw · Y','Roll · Z']){
    const [label,control]=numeric(axis,0,-180,180,.5);
    control.required=true;
    rotation.push(control);
    axes.append(label);
   }
   readOptions=()=>({pivot:pivot.value,collider:'none',scale:1,offset:[0,0,0],
    rotation:rotation.map(control=>control.valueAsNumber)});
   const updateOrientation=()=>{
    if(rotation.every(control=>control.checkValidity()))preview?.game(readOptions());
   };
   for(const control of [pivot,...rotation])control.addEventListener('input',updateOrientation);
   const reset=button('Reset rotation','rotate','secondary',()=>{
    for(const control of rotation)control.value='0';
    updateOrientation();
   });
   form.append(axes,field('Pivot',pivot),reset,el('p','hint',
    'Use the preview grid to check the model’s contact with the ground.'));
  }else if(mode==='game'){
   const pivot=select([['ground','Bottom centre'],['center','Geometric centre'],['source','Keep source pivot']],'ground'),collider=select([['box','Box'],['convex','Convex hull'],['none','None']],'box'),scale=input('number',1,{min:.001,max:100,step:.01});form.append(field('Pivot',pivot),field('Collision proxy',collider),field('Uniform scale',scale));const rotation=[],offset=[];for(const [title,values,range,step]of [['Rotation · degrees',rotation,180,1],['Offset · metres',offset,100,.01]]){const group=el('div','axis-fields');group.append(el('h3','',title));for(const axis of ['X','Y','Z']){const [f,n]=numeric(axis,0,-range,range,step);group.append(f);values.push(n);}form.append(group);}readOptions=()=>({pivot:pivot.value,collider:collider.value,scale:Number(scale.value),rotation:rotation.map(n=>Number(n.value)),offset:offset.map(n=>Number(n.value))});for(const control of [pivot,collider,scale,...rotation,...offset])control.addEventListener('input',()=>{const o=readOptions();if(Number.isFinite(o.scale)&&o.rotation.every(Number.isFinite)&&o.offset.every(Number.isFinite))preview?.game(o);});form.append(el('p','hint','The axis marker shows the origin. The green envelope previews the collision bounds; convex geometry is computed when the copy is prepared.'));
  }else{
   form.append(el('h3','','Clip & playback'));const clipChoice=select([],''),start=input('range',0,{min:0,max:.95,step:.01}),end=input('range',1,{min:.05,max:1,step:.01}),duration=input('range',2.5,{min:2,max:5,step:.5}),loop=input('checkbox',''),blend=input('range',.15,{min:0,max:.4,step:.01}),modeSelect=select([['in_place','In place'],['root_motion','Root motion']],'in_place'),distance=input('number',0,{min:-10,max:10,step:.1});clipChoice.setAttribute('aria-label','Clip to edit');form.append(field('Animation',clipChoice));for(const[label,control,unit]of [['Trim start',start,'%'],['Trim end',end,'%'],['Output duration',duration,'s'],['Loop blend',blend,'%']]){const out=el('output'),wrap=field(label,control);wrap.append(out);control.oninput=()=>out.value=(unit==='%'?Math.round(Number(control.value)*100):Number(control.value))+' '+unit;control.oninput();form.append(wrap);}form.append(field('Make a seamless pose loop',loop),field('Movement',modeSelect),field('Extra forward travel · m',distance,'Use 0 to preserve authored travel. Add distance for an in-place source clip.'));modeSelect.onchange=()=>{distance.disabled=modeSelect.value!=='root_motion';};modeSelect.onchange();readOptions=()=>({clip:clipChoice.value,start:Number(start.value),end:Number(end.value),duration:Number(duration.value),loop:loop.checked,blend:Number(blend.value),mode:modeSelect.value,distance:Number(distance.value)});clipChoice.onchange=()=>{const i=preview?.clips.findIndex(c=>c.name===clipChoice.value);if(i>=0){const existing=form._contacts?.clip===clipChoice.value?form._contacts:null;loop.checked=!!existing?.options?.loop;blend.value=existing?.options?.blend??.15;blend.oninput();modeSelect.value=existing?.options?.mode||'in_place';modeSelect.onchange();distance.value=0;duration.value=Math.max(2,Math.min(5,preview.clips[i].duration));duration.oninput();preview.play(i);preview.contacts(form._contacts?.clip===clipChoice.value?form._contacts:null);}};form.append(el('p','hint','Playback previews the saved clip. Save an edit to evaluate its new loop and travel. A checkpoint protects the previous version.'));form.dataset.motion='true';form._clipChoice=clipChoice;
   const contacts=el('div','motion-contacts');contacts.append(el('h3','','Foot contacts'));const report=await api('/api/jobs/'+job.id+'/motion-report');if(token!==loading)return;if(report.contacts){for(const[side,foot]of Object.entries(report.contacts))contacts.append(el('p','',`${side}: ${Math.round(foot.contact_ratio*100)}% estimated support · ${(foot.travel_during_contact_m*100).toFixed(1)} cm movement`));contacts.append(el('p','hint',report.assessment));form._contacts=report;}else contacts.append(el('p','hint','Save a motion edit to measure estimated ankle support and movement. In-place walking naturally moves the feet relative to the origin.'));form.append(contacts);
  }
  previewRequest=new AbortController();ui.notice.textContent='Loading preview…';try{const loaded=await createPreparationPreview(view,`/api/jobs/${job.id}/files/model.glb?v=${job.result?.revision||0}`,previewRequest.signal,getMaterialAdjustment?.(job.id)||{});if(token!==loading){loaded?.dispose();return;}preview=loaded;if(mode==='game'||mode==='orientation')preview.game(readOptions());if(mode==='motion'){const choice=form._clipChoice;choice.replaceChildren(...preview.clips.map(c=>{const o=el('option','',labelAnimation(c.name));o.value=c.name;return o;}));if(preview.clips.length){const i=Math.max(0,preview.clips.findIndex(c=>c.name===form._contacts?.clip));choice.value=preview.clips[i].name;choice.onchange();}if(form._contacts)preview.contacts(form._contacts);if(!preview.clips.length)throw Error('Add an animation to this model first.');}ui.notice.textContent='';submit.disabled=false;}catch(e){if(token===loading)ui.notice.textContent=e.message;}}
 submit.onclick=()=>{
  if(mode==='orientation'&&[...form.querySelectorAll('input[type=number]')].some(control=>!control.reportValidity()))return;
  const operation=mode==='orientation'?'game':mode;
  return action(ui,submit,async()=>{
   const result=await api('/api/jobs/'+job.id+'/prepare/'+operation,{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify(readOptions())});
   await waitForMotionOperation(api,result,message=>{ui.notice.textContent=message;});
   ui.close();
   await startJob(result.id);
  });
 };
 return {open};
}

export function createReduceMesh({api,startJob}){
 const ui=dialog('reduceMeshDialog','Reduce Mesh','MODEL WORKBENCH',
  'Create a lighter copy of this static model. The original is unchanged.');
 const source=el('p','hint',''), target=input('number','',{min:100,step:1,required:''});
 const submit=button('Create reduced copy','layers','primary');
 ui.body.append(source,field('Target triangles',target,
  'Keeps existing UVs and texture channels where possible. No new texture bake. Review seams and detail.'));
 ui.foot.append(submit);
 let revision=0,job=null,pending=false;
 ui.element.addEventListener('close',()=>{if(!ui.element.open)++revision;});
 submit.onclick=async()=>{
  if(pending||submit.disabled||!target.reportValidity())return;
  const token=revision;
  pending=true;submit.disabled=true;target.disabled=true;ui.notice.textContent='Starting reduction...';
  try{
   const result=await api('/api/jobs/'+job.id+'/prepare/reduce',{
    method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({target_triangles:target.valueAsNumber})});
   if(token===revision)ui.close();
   await startJob(result.id);
  }catch(error){
   if(token===revision){ui.notice.textContent=error.message;target.disabled=false;submit.disabled=false;}
  }finally{pending=false;}
 };
 return {async open(selected){
  if(pending||!canOrientModel(selected))return;
  const token=++revision;job=selected;
  ui.show();source.textContent='';target.value='';target.disabled=submit.disabled=true;
  ui.notice.textContent='Checking the source mesh...';
  try{
   const info=await api('/api/jobs/'+selected.id+'/prepare/reduce');
   if(token!==revision)return;
   ui.notice.textContent=info.supported?'':info.reason;
   if(!info.supported)return;
   source.textContent=Number(info.source_triangles).toLocaleString('en-US')+' source triangles';
   target.min=info.min_target;target.max=info.max_target;
   target.value=Math.max(info.min_target,Math.min(2000000,Math.floor(info.source_triangles*.5),info.max_target));
   target.disabled=submit.disabled=false;
  }catch(error){if(token===revision)ui.notice.textContent=error.message;}
 }};
}
