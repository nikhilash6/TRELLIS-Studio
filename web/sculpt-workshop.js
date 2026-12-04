import * as THREE from 'three';
import {button,dialog,el,field,input} from './workbench-ui.js?v=3.4.0';
import {createPreparationPreview} from './preparation-preview.js?v=sculpt-workshop';
import {createSculptGeometry} from './sculpt-geometry.js?v=sculpt-workshop';
import {icon} from './card-menu.js?v=3.4.0';

const endpoint=id=>`/api/v1/models/${encodeURIComponent(id)}/sculpt`;
const modelName=model=>model?.metadata?.display_name||model?.settings?.name||'Model';
const tools=[
 ['orbit','Orbit','rotate','Navigate safely. Choose a brush to start sculpting.'],
 ['smooth','Smooth','brush-smooth','Soften surface irregularities with short, light strokes.'],
 ['grab','Grab','grab','Drag a local area along the view plane.'],
 ['inflate','Inflate','inflate','Build the surface outward within the brush.'],
 ['deflate','Deflate','deflate','Push the surface inward within the brush.'],
];

export function createSculptWorkshop({api,startJob,onSaved}){
 const ui=dialog('sculptWorkshop','Sculpt workshop','Prepare',
  'Refine a static model with local brushes, then save a separate sculpted copy.','sculpt-dialog');
 const expand=button('Expand','expand','sculpt-window-button');
 expand.setAttribute('aria-label','Expand workshop');expand.setAttribute('aria-pressed','false');
 const closeButton=ui.element.querySelector('.dialog-x');closeButton.before(expand);
 expand.onclick=()=>{const expanded=ui.element.classList.toggle('sculpt-expanded');expand.setAttribute('aria-pressed',String(expanded));expand.setAttribute('aria-label',expanded?'Restore workshop size':'Expand workshop');expand.lastChild.textContent=expanded?'Restore':'Expand';};
 let session;
 const current=s=>session===s&&ui.element.open;
 function mayDiscard(s){
  if(s?.pending)return false;
  finishStroke(s);
  return !s?.editor?.dirty||window.confirm('Discard unsaved sculpt changes? The original model will stay unchanged.');
 }
 function requestClose(){if(!session||mayDiscard(session)){ui.close();return true;}return false;}
 closeButton.onclick=requestClose;
 ui.element.addEventListener('cancel',event=>{event.preventDefault();requestClose();});

 function changed(s){
  if(!s.mesh||!s.editor)return;
  s.mesh.geometry.getAttribute('position').needsUpdate=true;
  const normals=s.editor.computeNormals(),normal=s.mesh.geometry.getAttribute('normal');
  if(normal?.array===normals)normal.needsUpdate=true;
  else s.mesh.geometry.setAttribute('normal',new THREE.BufferAttribute(normals,3));
  if(s.mesh.geometry.index&&s.mesh.geometry.getAttribute('uv')&&s.mesh.geometry.getAttribute('tangent')){
   s.mesh.geometry.computeTangents();s.mesh.geometry.getAttribute('tangent').needsUpdate=true;
  }
  s.mesh.geometry.computeBoundingBox();s.mesh.geometry.computeBoundingSphere();
  refresh(s);
 }
 function finishStroke(s,cancel=false){
  if(!s.stroke)return;
  if(s.frame){cancelAnimationFrame(s.frame);s.frame=0;}
  const stroke=s.stroke;s.stroke=null;s.point=null;
  if(cancel){if(s.editor.cancelStroke())changed(s);}
  else{s.editor.endStroke();refresh(s);}
  if(s.preview)s.preview.controls.enabled=!s.pending;
  if(s.preview?.canvas.hasPointerCapture(stroke.pointerId))s.preview.canvas.releasePointerCapture(stroke.pointerId);
 }
 function release(s){
  finishStroke(s,true);s.controller.abort();if(s.frame)cancelAnimationFrame(s.frame);
  if(s.mesh&&s.originalMaterial)s.mesh.material=s.originalMaterial;
  s.clay?.dispose();s.editor?.dispose();s.preview?.dispose();
 }
 ui.element.addEventListener('close',()=>{if(!ui.element.open&&session){const old=session;session=null;release(old);ui.body.replaceChildren();ui.foot.replaceChildren();}});

 function refresh(s){
  if(!current(s))return;
  const ready=!!s.editor,locked=!ready||s.pending;
  closeButton.disabled=!!s.pending;
  s.toolButtons.forEach((control,key)=>{control.disabled=locked;control.setAttribute('aria-pressed',String(key===s.tool));});
  for(const control of [s.radius,s.strength,s.fit,...s.viewButtons])control.disabled=locked;
  s.undo.disabled=locked||!s.editor?.canUndo;s.redo.disabled=locked||!s.editor?.canRedo;
  s.reset.disabled=locked||!s.editor?.dirty;s.save.disabled=locked||!s.editor?.dirty;
  s.save.lastChild.textContent=s.pending?'Saving copy…':'Save sculpted copy';
  s.changeState.textContent=s.pending?'Saving copy…':s.editor?.dirty?'Unsaved sculpt':'No changes';
  s.changeState.dataset.changed=String(!!s.editor?.dirty);
  const active=tools.find(([key])=>key===s.tool);
  s.toolHint.textContent=active[3];
  if(s.activeBrushName.textContent!==active[1]){s.activeBrushIcon.replaceChildren(icon(active[2]));s.activeBrushName.textContent=active[1];}
  if(ready){
   const stats=s.editor.stats(),diagonal=stats.sourceDiagonal;
   if(diagonal>0)s.displacement.textContent=`${(100*stats.maxDisplacement/diagonal).toFixed(1)}% / ${(100*stats.displacementLimit/diagonal).toFixed(0)}% of model diagonal`;
   s.historyHint.textContent=stats.historyDropped?'Undo history is limited; the oldest strokes have been dropped.':'Undo: Ctrl/Cmd+Z · Redo: Ctrl/Cmd+Shift+Z';
  }
 }
 function chooseTool(s,tool){finishStroke(s);s.tool=tool;if(s.ring)s.ring.hidden=true;refresh(s);}
 function viewMode(s,mode){
  if(!s.mesh)return;
  s.mesh.material=mode==='clay'?s.clay:s.originalMaterial;s.view=mode;
  s.viewButtons.forEach(control=>control.setAttribute('aria-pressed',String(control.dataset.view===mode)));
  s.viewLabel.textContent=mode==='clay'?'Clay':'Textured';
 }
 function localHit(s,position){
  const canvas=s.preview.canvas,box=canvas.getBoundingClientRect();
  s.ray.setFromCamera(new THREE.Vector2((position.x-box.left)/box.width*2-1,-(position.y-box.top)/box.height*2+1),s.preview.camera);
  s.mesh.updateWorldMatrix(true,false);
  const intersection=s.ray.intersectObject(s.mesh,false)[0];
  if(!intersection)return null;
  const point=s.mesh.worldToLocal(intersection.point.clone());
  const camera=s.mesh.worldToLocal(s.preview.camera.getWorldPosition(new THREE.Vector3()));
  return {point:point.toArray(),viewDirection:camera.sub(point).normalize().toArray(),worldPoint:intersection.point};
 }
 function showRing(s,hit){
  if(!hit||s.tool==='orbit'||s.pending){s.ring.hidden=true;return;}
  const camera=s.preview.camera,box=s.preview.canvas.getBoundingClientRect(),size=s.viewport.getBoundingClientRect();
  const center=hit.worldPoint.clone(),radius=s.support.local_diagonal*Number(s.radius.value)/100;
  const right=new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld,0).normalize();
  const edge=center.clone().addScaledVector(right,radius*s.mesh.matrixWorld.getMaxScaleOnAxis()).project(camera);
  center.project(camera);
  const pixels=Math.max(3,Math.abs(edge.x-center.x)*box.width/2);
  s.ring.style.width=s.ring.style.height=`${pixels*2}px`;
  s.ring.style.left=`${box.left-size.left+(center.x+1)*box.width/2}px`;
  s.ring.style.top=`${box.top-size.top+(1-center.y)*box.height/2}px`;
  s.ring.hidden=false;
 }
 function applyPoint(s,position){
  if(!s.stroke||s.pending)return;
  let hit=localHit(s,position),sample;
  if(s.tool==='grab'){
   const world=s.ray.ray.intersectPlane(s.stroke.plane,new THREE.Vector3());
   if(!world)return;
   const point=s.mesh.worldToLocal(world.clone());
   sample={point:point.toArray(),viewDirection:s.stroke.viewDirection,
    displacement:point.sub(s.stroke.start).toArray()};
  }else if(hit)sample={point:hit.point,viewDirection:hit.viewDirection};
  if(!sample)return;
  try{
   const result=s.editor.stroke(sample);
   if(result.changed)changed(s);
   if(result.clampedVertices)ui.notice.textContent='The displacement limit was reached in part of this brush stroke.';
   showRing(s,hit);
  }catch(error){finishStroke(s,true);ui.notice.textContent=error.message||'This stroke could not be applied. Try a smaller brush.';}
 }
 function wirePreview(s){
  const canvas=s.preview.canvas,controls=s.preview.controls,signal=s.controller.signal;
  controls.mouseButtons.LEFT=THREE.MOUSE.ROTATE;controls.mouseButtons.RIGHT=THREE.MOUSE.ROTATE;
  canvas.tabIndex=0;canvas.setAttribute('aria-label','Sculpt preview. Orbit by default. With a brush selected, drag to sculpt; Alt and drag or right drag to orbit.');
  canvas.addEventListener('pointerdown',event=>{
   if(!current(s)||s.pending||s.tool==='orbit'||event.button!==0||event.altKey||!event.isPrimary)return;
   const hit=localHit(s,{x:event.clientX,y:event.clientY});if(!hit)return;
   event.preventDefault();event.stopImmediatePropagation();
   try{
    ui.notice.textContent='';
    s.editor.beginStroke({tool:s.tool,point:hit.point,viewDirection:hit.viewDirection,
     radius:s.support.local_diagonal*Number(s.radius.value)/100,strength:Number(s.strength.value)/100,
     protectBoundary:true,frontFacesOnly:true});
    s.stroke={pointerId:event.pointerId,start:new THREE.Vector3(...hit.point),viewDirection:hit.viewDirection,
     plane:new THREE.Plane().setFromNormalAndCoplanarPoint(s.ray.ray.direction.clone().negate(),hit.worldPoint)};
    controls.enabled=false;canvas.setPointerCapture(event.pointerId);
    if(s.tool!=='grab')applyPoint(s,{x:event.clientX,y:event.clientY});
   }catch(error){finishStroke(s,true);ui.notice.textContent=error.message||'Try a smaller brush radius.';}
  },{capture:true,signal});
  canvas.addEventListener('pointermove',event=>{
   if(!current(s)||s.pending)return;
   if(s.tool==='orbit'||(!s.stroke&&(event.altKey||event.buttons&2))){s.ring.hidden=true;return;}
   const position={x:event.clientX,y:event.clientY};
   if(s.stroke){
    if(event.pointerId!==s.stroke.pointerId)return;
    s.point=position;
    if(!s.frame)s.frame=requestAnimationFrame(()=>{s.frame=0;const next=s.point;s.point=null;if(current(s)&&next)applyPoint(s,next);});
   }else showRing(s,localHit(s,position));
  },{signal});
  canvas.addEventListener('pointerup',event=>{
   if(s.stroke?.pointerId!==event.pointerId)return;
   if(s.frame){cancelAnimationFrame(s.frame);s.frame=0;}
   if(s.point){const last=s.point;s.point=null;applyPoint(s,last);}
   finishStroke(s);
  },{signal});
  for(const name of ['pointercancel','lostpointercapture'])canvas.addEventListener(name,event=>{if(s.stroke?.pointerId===event.pointerId)finishStroke(s,true);},{signal});
  canvas.addEventListener('pointerleave',()=>{if(!s.stroke)s.ring.hidden=true;},{signal});
  window.addEventListener('blur',()=>finishStroke(s,true),{signal});
 }

 async function open(base){
  if(!base||base.state!=='done')return;
  if(session){if(!mayDiscard(session))return;const previous=session;session=null;release(previous);}
  const s=session={base,controller:new AbortController(),tool:'orbit',view:'clay',pending:false,
   toolButtons:new Map(),viewButtons:[],ray:new THREE.Raycaster(),frame:0};
  ui.body.replaceChildren();ui.foot.replaceChildren();ui.show();ui.notice.textContent='Checking this model…';
  const toolbar=el('div','sculpt-toolbar');toolbar.setAttribute('role','toolbar');toolbar.setAttribute('aria-label','Sculpt tools');
  const navigation=el('div','sculpt-tool-group sculpt-navigation'),brushes=el('div','sculpt-tool-group sculpt-brush-tools');
  navigation.setAttribute('role','group');navigation.setAttribute('aria-label','Navigation');
  brushes.setAttribute('role','group');brushes.setAttribute('aria-label','Sculpt brushes');
  for(const[key,name,glyph,description]of tools){const control=button(name,glyph,'sculpt-tool',()=>chooseTool(s,key));control.dataset.tool=key;control.title=description;s.toolButtons.set(key,control);(key==='orbit'?navigation:brushes).append(control);}
  toolbar.append(navigation,brushes);
  s.fit=button('Fit view','fit','sculpt-fit',()=>{finishStroke(s);s.preview?.frame();});toolbar.append(s.fit);
  const main=el('div','sculpt-main');s.viewport=el('div','sculpt-viewport');
  s.loading=el('div','sculpt-loading','Checking model compatibility…');s.loading.setAttribute('role','status');
  s.ring=el('div','sculpt-brush-outline');s.ring.hidden=true;s.ring.setAttribute('aria-hidden','true');
  s.viewLabel=el('span','sculpt-view-label','Clay');s.viewport.append(s.loading,s.ring,s.viewLabel,el('span','sculpt-preview-badge','Preview · static model'));
  const panel=el('aside','sculpt-settings');panel.setAttribute('aria-label','Brush and view settings');
  panel.append(el('h3','sculpt-section-label','Active tool'));
  const activeBrush=el('div','sculpt-active-brush');s.activeBrushIcon=el('span','sculpt-active-brush-icon');s.activeBrushName=el('strong');
  activeBrush.append(s.activeBrushIcon,s.activeBrushName);panel.append(activeBrush);
  s.radius=input('range',8,{min:1,max:30,step:.5});s.radius.setAttribute('aria-label','Brush radius');
  s.strength=input('range',20,{min:1,max:100,step:1});s.strength.setAttribute('aria-label','Brush strength');
  for(const[name,control]of [['Radius',s.radius],['Strength',s.strength]]){
   const output=el('output'),wrap=field(name,control);wrap.append(output);
   control.oninput=()=>{finishStroke(s);output.value=`${control.value}%`;control.setAttribute('aria-valuetext',output.value);s.ring.hidden=true;};control.oninput();panel.append(wrap);
  }
  s.toolHint=el('p','sculpt-hint');panel.append(s.toolHint,el('h3','sculpt-section-label','Surface view'));
  const views=el('div','sculpt-view-switch');views.setAttribute('role','group');views.setAttribute('aria-label','Surface view');
  for(const[mode,name,glyph]of [['clay','Clay','sphere'],['textured','Textured','palette']]){const control=button(name,glyph,'secondary',()=>viewMode(s,mode));control.dataset.view=mode;control.setAttribute('aria-pressed',String(mode===s.view));s.viewButtons.push(control);views.append(control);}panel.append(views);
  panel.append(el('h3','sculpt-section-label','History'));
  const history=el('div','sculpt-history');
  s.undo=button('Undo','undo','secondary',()=>{finishStroke(s);if(s.editor.undo())changed(s);});
  s.redo=button('Redo','redo','secondary',()=>{finishStroke(s);if(s.editor.redo())changed(s);});history.append(s.undo,s.redo);
  s.reset=button('Reset sculpt','restore','secondary sculpt-reset',()=>{finishStroke(s);if(s.editor.reset())changed(s);});
  s.historyHint=el('p','sculpt-hint');panel.append(history,s.reset,s.historyHint,el('h3','sculpt-section-label','Model'));
  const modelSummary=el('div','sculpt-model-summary');modelSummary.append(el('strong','sculpt-source-name',modelName(base)));
  s.count=el('p','sculpt-hint');s.limit=el('p','sculpt-hint');modelSummary.append(s.count);
  const limits=el('details','sculpt-model-details');limits.append(el('summary','','Compatibility & limits'),s.limit,
   el('p','sculpt-hint','Static, single-mesh models only. For a heavier model, create a lighter Game Copy first.'));
  panel.append(modelSummary,limits);
  main.append(s.viewport,panel);
  const status=el('div','sculpt-status');s.changeState=el('span');s.changeState.setAttribute('role','status');s.displacement=el('span');status.append(s.changeState,s.displacement);
  const gestures=el('p','sculpt-gestures','Orbit is safe by default. With a brush selected: drag to sculpt · right drag or Alt + drag to orbit. On touch, select Orbit to navigate.');
  ui.body.append(toolbar,main,status,gestures);
  s.save=button('Save sculpted copy','save','primary');
  ui.foot.append(el('small','sculpt-preservation','The original stays unchanged. Check silhouette and texture stretching on the saved copy.'),s.save);
  s.save.onclick=async()=>{
   if(!s.editor||s.pending||!s.editor.dirty)return;
   finishStroke(s);s.pending=true;s.preview.controls.enabled=false;refresh(s);ui.notice.textContent='Saving sculpted copy…';
   try{
    const result=await api(endpoint(base.id),{method:'POST',headers:{'Content-Type':'application/json'},
     body:JSON.stringify({source_sha256:s.support.source_sha256,positions:Array.from(s.editor.exportPositions())}),signal:s.controller.signal});
    if(!current(s))return;
    if(!result?.id)throw Error('The saved copy did not return a model identifier.');
    ui.close();if(onSaved)await onSaved(result,base);else await startJob?.(result.id);
   }catch(error){if(current(s)&&error.name!=='AbortError')ui.notice.textContent=error.message||'The sculpt could not be saved. Your edits are still available.';}
   finally{if(current(s)){s.pending=false;s.preview.controls.enabled=true;refresh(s);}}
  };
  ui.element.addEventListener('keydown',event=>{
   if(!current(s)||!s.editor||s.pending||event.target.matches('input,select,textarea'))return;
   if(!(event.ctrlKey||event.metaKey)||!['z','y'].includes(event.key.toLowerCase()))return;
   event.preventDefault();finishStroke(s);
   const redo=event.key.toLowerCase()==='y'||event.shiftKey;
   if(redo?s.editor.redo():s.editor.undo())changed(s);
  },{signal:s.controller.signal});
  window.addEventListener('beforeunload',event=>{
   if(current(s)&&(s.pending||s.editor?.dirty)){event.preventDefault();event.returnValue='';}
  },{signal:s.controller.signal});
  refresh(s);
  try{
   const support=await api(endpoint(base.id),{signal:s.controller.signal});if(!current(s))return;s.support=support;
   const maximum=support.max_vertices||250000;
   if(!support.supported||support.vertex_count>maximum){s.loading.textContent=support.reason||`Use a model with at most ${maximum.toLocaleString()} vertices. Create a lighter Game Copy first.`;ui.notice.textContent=s.loading.textContent;return;}
   if(!support.model_url||!(support.local_diagonal>0))throw Error('This model did not provide a valid sculpt source.');
   s.count.textContent=`${support.vertex_count.toLocaleString()} vertices · ${support.triangle_count.toLocaleString()} triangles`;
   s.limit.textContent=`Displacement limit: ${Math.round(support.max_displacement_ratio*100)}% of the model diagonal. Boundary edges are protected.`;
   s.loading.textContent='Loading sculpt preview…';
   const preview=await createPreparationPreview(s.viewport,support.model_url,s.controller.signal);
   if(!current(s)){preview.dispose();return;}s.preview=preview;
   const meshes=[];preview.root.traverse(object=>{if(object.isMesh)meshes.push(object);});
   if(meshes.length!==1||preview.clips.length||meshes[0].isSkinnedMesh||Object.values(meshes[0].geometry.morphAttributes).some(values=>values.length))throw Error('Sculpt workshop requires one static mesh without animations or morph targets.');
   s.mesh=meshes[0];const source=s.mesh.geometry,attribute=source.getAttribute('position');
   if(!source.index||attribute.count!==support.vertex_count)throw Error('The sculpt source changed or uses unsupported geometry. Reopen this model.');
   const positions=new Float32Array(attribute.count*3),sourceNormal=source.getAttribute('normal');
   const normals=sourceNormal?new Float32Array(attribute.count*3):undefined;
   for(let i=0;i<attribute.count;i++){
    positions[i*3]=attribute.getX(i);positions[i*3+1]=attribute.getY(i);positions[i*3+2]=attribute.getZ(i);
    if(normals){normals[i*3]=sourceNormal.getX(i);normals[i*3+1]=sourceNormal.getY(i);normals[i*3+2]=sourceNormal.getZ(i);}
   }
   s.editor=createSculptGeometry({positions,normals,indices:new Uint32Array(source.index.array),maxVertices:250000,
    historyBytes:33554432,historyStrokes:32,maxBrushVertices:50000,maxDisplacement:support.max_displacement});
   const geometry=source.clone();geometry.setAttribute('position',new THREE.BufferAttribute(s.editor.positions(),3));s.mesh.geometry=geometry;source.dispose();
   s.originalMaterial=s.mesh.material;s.clay=new THREE.MeshStandardMaterial({color:0xc2ceb7,roughness:.85,metalness:0});viewMode(s,'clay');
   s.loading.hidden=true;wirePreview(s);refresh(s);ui.notice.textContent='';preview.canvas.focus({preventScroll:true});
  }catch(error){if(current(s)&&error.name!=='AbortError'){s.loading.hidden=false;s.loading.textContent=error.message||'The sculpt preview could not be opened.';ui.notice.textContent=s.loading.textContent;}}
 }
 return {open,close:requestClose};
}
