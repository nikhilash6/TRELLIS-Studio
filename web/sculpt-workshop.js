import * as THREE from 'three';
import {button as baseButton,dialog,el,field,input} from './workbench-ui.js?v=3.4.0';
import {createPreparationPreview} from './preparation-preview.js?v=sculpt-workshop';
import {createSculptGeometryAsync,SCULPT_MAX_VERTICES} from './sculpt-geometry.js?v=sculpt-selective-1';
import {createSculptRaycast} from './sculpt-raycast.js?v=sculpt-selective-1';
import {createSculptTangents} from './sculpt-tangents.js?v=sculpt-selective-1';
import {queueSculptUpload as upload} from './sculpt-upload.js?v=sculpt-selective-1';
import {icon as baseIcon} from './card-menu.js?v=3.4.0';

const icon=name=>{const node=baseIcon(name);node.querySelector('use').setAttribute('href',`/web/icons.svg?v=sculpt-selective-1#${name}`);return node;};
const button=(name,glyph,...args)=>{const node=baseButton(name,glyph,...args);node.querySelector('use')?.setAttribute('href',`/web/icons.svg?v=sculpt-selective-1#${glyph}`);return node;};
const maskTool=tool=>tool==='mask'||tool==='erase';

const endpoint=id=>`/api/v1/models/${encodeURIComponent(id)}/sculpt`;
const modelName=model=>model?.metadata?.display_name||model?.settings?.name||'Model';
const tools=[
 ['orbit','Orbit','rotate','Navigate safely. Choose a brush to start sculpting.'],
 ['smooth','Smooth','brush-smooth','Soften surface irregularities with short, light strokes.'],
 ['grab','Grab','grab','Drag a local area along the view plane.'],
 ['inflate','Inflate','inflate','Build the surface outward within the brush.'],
 ['deflate','Deflate','deflate','Push the surface inward within the brush.'],
 ['restore','Restore','brush-restore','Brush edited areas back towards their original shape. Protected areas stay unchanged.'],
 ['mask','Mask','mask-paint','Paint protection onto the surface. Blue areas resist shape brushes.'],
 ['erase','Erase','mask-erase','Remove protection from the surface.'],
];

export function createSculptWorkshop({api,startJob,onSaved}){
 const ui=dialog('sculptWorkshop','Sculpt workshop','Shape editor',
  'Refine the silhouette. Smooth the details. Save your own version.','sculpt-dialog');
 const expand=button('Expand','expand','sculpt-window-button');
 expand.setAttribute('aria-label','Expand workshop');expand.setAttribute('aria-pressed','false');
 const closeButton=ui.element.querySelector('.dialog-x');closeButton.before(expand);
 expand.onclick=()=>{const expanded=ui.element.classList.toggle('sculpt-expanded');expand.setAttribute('aria-pressed',String(expanded));expand.setAttribute('aria-label',expanded?'Restore workshop size':'Expand workshop');expand.lastChild.textContent=expanded?'Restore':'Expand';};
 let session;
 const current=s=>session===s&&ui.element.open;
 function mayDiscard(s){
  if(s?.pending)return false;
  finishStroke(s);
  return !s?.editor?.hasUnsavedSessionChanges||window.confirm('Discard this sculpt session? Unsaved edits and masks will be lost. The original model will stay unchanged.');
 }
 function requestClose(){if(!session||mayDiscard(session)){ui.close();return true;}return false;}
 closeButton.onclick=requestClose;
 ui.element.addEventListener('cancel',event=>{event.preventDefault();requestClose();});

 function changed(s){
  if(!s.mesh||!s.editor)return;
  const faces=s.editor.updatedFaces();
  const vertices=s.editor.updatedVertices(),masked=s.editor.maskUpdatedVertices();
  if(masked.length)upload(s.editGeometry.getAttribute('sculptMask'),masked);
  if(vertices.length){
   s.picking?.refit(faces);upload(s.editGeometry.getAttribute('position'),vertices);
   const normals=s.editor.computeNormals(),normal=s.editGeometry.getAttribute('normal');
   if(normal?.array===normals)upload(normal,s.editor.updatedNormalVertices());
   else s.editGeometry.setAttribute('normal',new THREE.BufferAttribute(normals,3));
   if(s.tangents){
    const attribute=s.editGeometry.getAttribute('tangent');
    upload(attribute,s.tangents.update(normals,attribute.array,faces,s.editor.updatedNormalVertices()));
   }
  }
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
  if(s.mesh&&s.editGeometry)s.mesh.geometry=s.editGeometry;
  finishStroke(s,true);s.controller.abort();if(s.frame)cancelAnimationFrame(s.frame);
  s.maskOverlay?.removeFromParent();s.maskMaterial?.dispose();s.originalGeometry?.dispose();
  if(s.mesh&&s.originalMaterial)s.mesh.material=s.originalMaterial;
  s.clay?.dispose();s.picking?.dispose();s.editor?.dispose();s.preview?.dispose();
 }
 ui.element.addEventListener('close',()=>{if(!ui.element.open&&session){const old=session;session=null;release(old);ui.body.replaceChildren();ui.foot.replaceChildren();}});

 function refresh(s){
  if(!current(s))return;
  const ready=!!s.editor,locked=!ready||s.pending||s.comparing;
  closeButton.disabled=!!s.pending;
  s.toolButtons.forEach((control,key)=>{control.disabled=locked;control.setAttribute('aria-pressed',String(key===s.tool));});
  for(const control of [s.radius,s.strength,s.fit,s.maskVisibility,s.clearMask,s.invertMask,...s.viewButtons])control.disabled=locked;
  s.clearMask.disabled=locked||!s.editor?.hasMask;
  s.compare.disabled=!ready||s.pending;
  s.compare.setAttribute('aria-pressed',String(!!s.comparing));
  s.compare.lastChild.textContent=s.comparing?'Showing original':'Hold to compare';
  ui.element.dataset.comparing=String(!!s.comparing);
  s.maskVisibility.setAttribute('aria-pressed',String(s.showMask));
  if(s.maskOverlay)s.maskOverlay.visible=!s.comparing&&s.showMask&&!!s.editor?.hasMask;
  s.undo.disabled=locked||!s.editor?.canUndo;s.redo.disabled=locked||!s.editor?.canRedo;
  s.reset.disabled=locked||!s.editor?.dirty;s.save.disabled=locked||!s.editor?.dirty;
  s.save.lastChild.textContent=s.pending?'Saving copy…':'Save sculpted copy';
  s.changeState.textContent=s.pending?'Saving copy…':s.comparing?'Original · release to return':s.editor?.dirty?'Unsaved sculpt':s.editor?.hasMask?'Mask only · no shape changes':'No changes';
  s.changeState.dataset.changed=String(!!s.editor?.dirty);
  const active=tools.find(([key])=>key===s.tool);
  s.toolHint.textContent=active[3];
  if(s.activeBrushName.textContent!==active[1]){s.activeBrushIcon.replaceChildren(icon(active[2]));s.activeBrushName.textContent=active[1];}
  if(ready){
   const stats=s.editor.stats(),diagonal=stats.sourceDiagonal;
   s.maskSummary.textContent=stats.maskedVertices?`${stats.maskedVertices.toLocaleString()} protected vertices`:'No protected areas';
   if(diagonal>0)s.displacement.textContent=`${(100*stats.maxDisplacement/diagonal).toFixed(1)}% / ${(100*stats.displacementLimit/diagonal).toFixed(0)}% of model diagonal`;
   s.historyHint.textContent=stats.historyDropped?'Undo history is limited; the oldest strokes have been dropped.':'Undo: Ctrl/Cmd+Z · Redo: Ctrl/Cmd+Shift+Z';
  }
 }
 function chooseTool(s,tool){
  finishStroke(s);s.tool=tool;s.strength.value=maskTool(tool)?s.maskStrength:s.shapeStrength;s.strength.oninput();
  s.viewport.dataset.maskTool=String(maskTool(tool));if(s.ring)s.ring.hidden=true;refresh(s);
 }
 function comparison(s,reason,enabled){
  if(!current(s)||!s.editor||s.pending)return;
  if(enabled){finishStroke(s);s.compareReasons.add(reason);}else s.compareReasons.delete(reason);
  const showing=s.compareReasons.size>0;if(showing===s.comparing)return;
  s.comparing=showing;s.mesh.geometry=showing?s.originalGeometry:s.editGeometry;s.ring.hidden=true;
  s.viewLabel.textContent=(showing?'Original · ':'')+(s.view==='clay'?'Clay':'Textured');refresh(s);
 }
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
  const inverse=new THREE.Matrix4().copy(s.mesh.matrixWorld).invert(),local=s.ray.ray.clone().applyMatrix4(inverse);
  const intersection=s.picking.intersect(local.origin.toArray(),local.direction.toArray(),{backfaces:s.mesh.material.side===THREE.DoubleSide});
  if(!intersection)return null;
  const point=new THREE.Vector3(...intersection.point),worldPoint=s.mesh.localToWorld(point.clone());
  const camera=s.mesh.worldToLocal(s.preview.camera.getWorldPosition(new THREE.Vector3()));
  return {point:point.toArray(),viewDirection:camera.sub(point).normalize().toArray(),worldPoint};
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
  if(!s.stroke||s.pending||s.comparing)return;
  let hit,sample;
  if(s.tool==='grab'){
   const box=s.preview.canvas.getBoundingClientRect();
   s.ray.setFromCamera(new THREE.Vector2((position.x-box.left)/box.width*2-1,-(position.y-box.top)/box.height*2+1),s.preview.camera);
   const world=s.ray.ray.intersectPlane(s.stroke.plane,new THREE.Vector3());
   if(!world)return;
   const point=s.mesh.worldToLocal(world.clone());
   sample={point:point.toArray(),viewDirection:s.stroke.viewDirection,
    displacement:point.sub(s.stroke.start).toArray()};
  }else{hit=localHit(s,position);if(hit)sample={point:hit.point,viewDirection:hit.viewDirection};}
  if(!sample)return;
  try{
   const result=s.editor.stroke(sample);
   if(result.changed)changed(s);
   if(result.clampedVertices)ui.notice.textContent='The displacement limit was reached in part of this brush stroke.';
   else if(result.surfaceLimitedVertices>0)ui.notice.textContent=result.changed?
    'Some fragile parts of this area are protected. The rest of the brush remains active.':
    'This part of the surface is protected. Try a lighter stroke or smooth the surrounding area.';
   showRing(s,hit);
  }catch(error){
   if(error.code==='SCULPT_BRUSH_CAPACITY'){
    ui.notice.textContent='This area is too dense for this brush size. Reduce the radius; your earlier strokes are preserved.';
    showRing(s,hit);
   }else{finishStroke(s,true);ui.notice.textContent=error.message||'This stroke could not be applied. Try a smaller brush.';}
  }
 }
 function wirePreview(s){
  const canvas=s.preview.canvas,controls=s.preview.controls,signal=s.controller.signal;
  controls.mouseButtons.LEFT=THREE.MOUSE.ROTATE;controls.mouseButtons.RIGHT=THREE.MOUSE.ROTATE;
  canvas.tabIndex=0;canvas.setAttribute('aria-label','Sculpt preview. Orbit by default. With a brush selected, drag to sculpt; Alt and drag or right drag to orbit.');
  canvas.addEventListener('pointerdown',event=>{
   if(!current(s)||s.pending||s.comparing||s.tool==='orbit'||event.button!==0||event.altKey||!event.isPrimary)return;
   const hit=localHit(s,{x:event.clientX,y:event.clientY});if(!hit)return;
   canvas.focus({preventScroll:true});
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
   if(!current(s)||s.pending||s.comparing)return;
   if(s.tool==='orbit'||(!s.stroke&&(event.altKey||event.buttons&2))){s.ring.hidden=true;return;}
   const position={x:event.clientX,y:event.clientY};
   if(s.stroke){
    if(event.pointerId!==s.stroke.pointerId)return;
    s.point=position;
    if(!s.frame)s.frame=requestAnimationFrame(()=>{s.frame=0;const next=s.point;s.point=null;if(current(s)&&next)applyPoint(s,next);});
   }else{
    s.hoverPoint=position;
    if(!s.frame)s.frame=requestAnimationFrame(()=>{s.frame=0;const next=s.hoverPoint;s.hoverPoint=null;if(current(s)&&next)showRing(s,localHit(s,next));});
   }
  },{signal});
  canvas.addEventListener('pointerup',event=>{
   if(s.stroke?.pointerId!==event.pointerId)return;
   if(s.frame){cancelAnimationFrame(s.frame);s.frame=0;}
   if(s.point){const last=s.point;s.point=null;applyPoint(s,last);}
   finishStroke(s);
  },{signal});
  for(const name of ['pointercancel','lostpointercapture'])canvas.addEventListener(name,event=>{if(s.stroke?.pointerId===event.pointerId)finishStroke(s,true);},{signal});
  canvas.addEventListener('pointerleave',()=>{if(!s.stroke)s.ring.hidden=true;},{signal});
  window.addEventListener('blur',()=>{s.compareReasons.clear();comparison(s,'blur',false);finishStroke(s,true);},{signal});
 }

 async function open(base){
  if(!base||base.state!=='done')return;
  if(session){if(!mayDiscard(session))return;const previous=session;session=null;release(previous);}
  const s=session={base,controller:new AbortController(),tool:'orbit',view:'clay',pending:false,
   toolButtons:new Map(),viewButtons:[],ray:new THREE.Raycaster(),frame:0,
   showMask:true,shapeStrength:20,maskStrength:100,comparing:false,compareReasons:new Set()};
  ui.body.replaceChildren();ui.foot.replaceChildren();ui.show();ui.notice.textContent='Checking this model…';
  const toolbar=el('div','sculpt-toolbar');toolbar.setAttribute('role','toolbar');toolbar.setAttribute('aria-label','Sculpt tools');
  const navigation=el('div','sculpt-tool-group sculpt-navigation'),brushes=el('div','sculpt-tool-group sculpt-brush-tools');
  navigation.setAttribute('role','group');navigation.setAttribute('aria-label','Navigation');
  brushes.setAttribute('role','group');brushes.setAttribute('aria-label','Sculpt brushes');
  const maskTools=el('div','sculpt-mask-tools');maskTools.setAttribute('role','group');maskTools.setAttribute('aria-label','Mask tools');
  for(const[key,name,glyph,description]of tools){const control=button(name,glyph,'sculpt-tool',()=>chooseTool(s,key));control.dataset.tool=key;control.title=description;s.toolButtons.set(key,control);(maskTool(key)?maskTools:key==='orbit'?navigation:brushes).append(control);}
  toolbar.append(navigation,brushes);
  s.fit=button('Fit view','fit','sculpt-fit',()=>{finishStroke(s);s.preview?.frame();});toolbar.append(s.fit);
  const main=el('div','sculpt-main');s.viewport=el('div','sculpt-viewport');
  s.loading=el('div','sculpt-loading','Checking model compatibility…');s.loading.setAttribute('role','status');
  s.ring=el('div','sculpt-brush-outline');s.ring.hidden=true;s.ring.setAttribute('aria-hidden','true');
  s.viewLabel=el('span','sculpt-view-label','Clay');s.viewport.append(s.loading,s.ring,s.viewLabel,el('span','sculpt-preview-badge','Local sculpt · source protected'),ui.notice,toolbar);
  const panel=el('aside','sculpt-settings');panel.setAttribute('aria-label','Brush and view settings');
  panel.append(el('h3','sculpt-section-label','Active tool'));
  const activeBrush=el('div','sculpt-active-brush');s.activeBrushIcon=el('span','sculpt-active-brush-icon');s.activeBrushName=el('strong');
  activeBrush.append(s.activeBrushIcon,s.activeBrushName);panel.append(activeBrush);
  s.radius=input('range',8,{min:1,max:30,step:.5});s.radius.setAttribute('aria-label','Brush radius');
  s.strength=input('range',20,{min:1,max:100,step:1});s.strength.setAttribute('aria-label','Brush strength');
  for(const[name,control]of [['Radius',s.radius],['Strength',s.strength]]){
   const output=el('output'),wrap=field(name,control);wrap.append(output);
   control.oninput=()=>{finishStroke(s);output.value=`${control.value}%`;control.setAttribute('aria-valuetext',output.value);s.ring.hidden=true;
    if(control===s.strength){if(maskTool(s.tool))s.maskStrength=Number(control.value);else s.shapeStrength=Number(control.value);}
   };control.oninput();panel.append(wrap);
  }
  s.toolHint=el('p','sculpt-hint');panel.append(s.toolHint);
  const maskPanel=el('section','sculpt-mask-controls');maskPanel.setAttribute('aria-label','Protection mask');
  maskPanel.append(el('h3','sculpt-section-label','Protection mask'),maskTools);
  s.maskVisibility=button('Show mask','mask-paint','secondary sculpt-mask-visibility',()=>{s.showMask=!s.showMask;refresh(s);});
  s.maskVisibility.setAttribute('aria-pressed','true');
  s.clearMask=button('Clear','mask-clear','secondary',()=>{finishStroke(s);if(s.editor.clearMask())changed(s);});
  s.invertMask=button('Invert','mask-invert','secondary',()=>{finishStroke(s);if(s.editor.invertMask())changed(s);});
  const maskActions=el('div','sculpt-mask-actions');maskActions.append(s.clearMask,s.invertMask);
  s.maskSummary=el('p','sculpt-mask-summary','No protected areas');s.maskSummary.setAttribute('role','status');
  maskPanel.append(s.maskVisibility,maskActions,s.maskSummary,el('p','sculpt-hint','Blue areas resist shape brushes. The mask stays in this editing session.'));
  panel.append(maskPanel,el('h3','sculpt-section-label','Surface view'));
  const views=el('div','sculpt-view-switch');views.setAttribute('role','group');views.setAttribute('aria-label','Surface view');
  for(const[mode,name,glyph]of [['clay','Clay','sphere'],['textured','Textured','palette']]){const control=button(name,glyph,'secondary',()=>viewMode(s,mode));control.dataset.view=mode;control.setAttribute('aria-pressed',String(mode===s.view));s.viewButtons.push(control);views.append(control);}panel.append(views);
  s.compare=button('Hold to compare','compare','secondary sculpt-compare-button');s.compare.title='Hold to see the original shape (C)';s.compare.setAttribute('aria-pressed','false');
  s.compare.addEventListener('pointerdown',event=>{
   if(event.button!==0||s.compare.disabled)return;event.preventDefault();comparison(s,'pointer',true);s.compare.setPointerCapture(event.pointerId);
  },{signal:s.controller.signal});
  for(const name of ['pointerup','pointercancel','lostpointercapture'])s.compare.addEventListener(name,()=>comparison(s,'pointer',false),{signal:s.controller.signal});
  s.compare.addEventListener('keydown',event=>{if(['Space','Enter'].includes(event.code)){event.preventDefault();if(!event.repeat)comparison(s,'button-key',true);}},{signal:s.controller.signal});
  s.compare.addEventListener('keyup',event=>{if(['Space','Enter'].includes(event.code)){event.preventDefault();comparison(s,'button-key',false);}},{signal:s.controller.signal});
  s.compare.addEventListener('blur',()=>comparison(s,'button-key',false),{signal:s.controller.signal});
  panel.append(s.compare,el('p','sculpt-hint','Hold C or the compare button to inspect the original shape.'));
  panel.append(el('h3','sculpt-section-label','History'));
  const history=el('div','sculpt-history');
  s.undo=button('Undo','undo','secondary',()=>{finishStroke(s);if(s.editor.undo())changed(s);});
  s.redo=button('Redo','redo','secondary',()=>{finishStroke(s);if(s.editor.redo())changed(s);});history.append(s.undo,s.redo);
  s.reset=button('Reset sculpt','restore','secondary sculpt-reset',()=>{finishStroke(s);if(s.editor.reset())changed(s);});
  s.reset.title='Return the entire shape to its original state and clear undo history. Keep the current mask.';
  s.historyHint=el('p','sculpt-hint');panel.append(history,s.reset,s.historyHint,el('h3','sculpt-section-label','Model'));
  const modelSummary=el('div','sculpt-model-summary');modelSummary.append(el('strong','sculpt-source-name',modelName(base)));
  s.count=el('p','sculpt-hint');s.limit=el('p','sculpt-hint');modelSummary.append(s.count);
  const limits=el('details','sculpt-model-details');limits.append(el('summary','','Compatibility & limits'),s.limit,
   el('p','sculpt-hint','Static, single-mesh models only. Geometry, UV seams and materials stay together. Topology changes are not supported.'));
  panel.append(modelSummary,limits);
  main.append(s.viewport,panel);
  const status=el('div','sculpt-status');s.changeState=el('span');s.changeState.setAttribute('role','status');s.displacement=el('span');status.append(s.changeState,s.displacement);
  const gestures=el('p','sculpt-gestures','Orbit is safe by default. With a brush selected: drag to sculpt · right drag or Alt + drag to orbit. On touch, select Orbit to navigate.');
  ui.body.append(main,status,gestures);
  s.save=button('Save sculpted copy','save','primary');
  ui.foot.append(el('small','sculpt-preservation','The original stays unchanged. Check silhouette and texture stretching on the saved copy.'),s.save);
  s.save.onclick=async()=>{
   if(!s.editor||s.pending||s.comparing||!s.editor.dirty)return;
   finishStroke(s);s.pending=true;s.preview.controls.enabled=false;refresh(s);ui.notice.textContent='Saving sculpted copy…';
   try{
    const positions=s.editor.exportPositions();
    // Float32 bytes keep HD saves bounded and avoid millions of JS/Python
    // number objects. The API validates the exact byte count and source SHA.
    if(new Uint8Array(new Uint32Array([1]).buffer)[0]!==1)throw Error('This sculpt upload requires a little-endian browser.');
    const binary=s.support.binary_format==='float32-le';
    const headers=binary?{'Content-Type':'application/octet-stream','X-Trellis-Source-SHA256':s.support.source_sha256}:{'Content-Type':'application/json'};
    const body=binary?positions.buffer:JSON.stringify({source_sha256:s.support.source_sha256,positions:Array.from(positions)});
    const result=await api(endpoint(base.id),{method:'POST',headers,body,signal:s.controller.signal});
    if(!current(s))return;
    if(!result?.id)throw Error('The saved copy did not return a model identifier.');
    ui.close();if(onSaved)await onSaved(result,base);else await startJob?.(result.id);
   }catch(error){if(current(s)&&error.name!=='AbortError')ui.notice.textContent=error.message||'The sculpt could not be saved. Your edits are still available.';}
   finally{if(current(s)){s.pending=false;s.preview.controls.enabled=true;refresh(s);}}
  };
  ui.element.addEventListener('keydown',event=>{
   if(!current(s)||!s.editor||s.pending||event.target.matches('input,select,textarea'))return;
   if(event.code==='KeyC'&&!event.ctrlKey&&!event.metaKey&&!event.altKey){event.preventDefault();if(!event.repeat)comparison(s,'key',true);return;}
   if(s.comparing)return;
   if(!(event.ctrlKey||event.metaKey)||!['z','y'].includes(event.key.toLowerCase()))return;
   event.preventDefault();finishStroke(s);
   const redo=event.key.toLowerCase()==='y'||event.shiftKey;
   if(redo?s.editor.redo():s.editor.undo())changed(s);
  },{signal:s.controller.signal});
  window.addEventListener('keyup',event=>{if(event.code==='KeyC')comparison(s,'key',false);},{signal:s.controller.signal});
  window.addEventListener('beforeunload',event=>{
   if(current(s)&&(s.pending||s.editor?.hasUnsavedSessionChanges)){event.preventDefault();event.returnValue='';}
  },{signal:s.controller.signal});
  refresh(s);
  try{
   const support=await api(endpoint(base.id),{signal:s.controller.signal});if(!current(s))return;s.support=support;
   const maximum=Math.min(support.max_vertices||250000,SCULPT_MAX_VERTICES);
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
   s.loading.textContent='Preparing local brushes…';
   s.editor=await createSculptGeometryAsync({positions,normals,indices:new Uint32Array(source.index.array),maxVertices:maximum,
    historyBytes:33554432,historyStrokes:32,maxBrushVertices:50000,maxDisplacement:support.max_displacement},
    {signal:s.controller.signal});
   if(!current(s)){s.editor.dispose();return;}
   const geometry=source.clone();s.originalGeometry=source;s.editGeometry=geometry;
   geometry.setAttribute('position',new THREE.BufferAttribute(s.editor.positions(),3));s.mesh.geometry=geometry;
   geometry.setAttribute('sculptMask',new THREE.BufferAttribute(s.editor.mask(),1).setUsage(THREE.DynamicDrawUsage));
   geometry.getAttribute('position').setUsage(THREE.DynamicDrawUsage);
   geometry.setAttribute('normal',new THREE.BufferAttribute(s.editor.normals(),3).setUsage(THREE.DynamicDrawUsage));
   // Conservative bounds cover every permitted edit. Exact bounds are rebuilt
   // by the save validator; explicit Fit still frames current positions.
   geometry.computeBoundingBox();geometry.boundingBox.expandByScalar(support.max_displacement);
   geometry.boundingSphere=geometry.boundingBox.getBoundingSphere(new THREE.Sphere());
   s.loading.textContent='Preparing precise brush picking…';
   s.picking=await createSculptRaycast(s.editor.positions(),new Uint32Array(geometry.index.array),{signal:s.controller.signal});
   const uv=geometry.getAttribute('uv'),tangent=geometry.getAttribute('tangent');
   if(uv&&tangent){
    s.loading.textContent='Preparing material shading…';const coordinates=new Float32Array(uv.count*2);
    for(let i=0;i<uv.count;i++){coordinates[i*2]=uv.getX(i);coordinates[i*2+1]=uv.getY(i);}
    s.tangents=await createSculptTangents(s.editor.positions(),new Uint32Array(geometry.index.array),coordinates,{signal:s.controller.signal});
    const values=new Float32Array(tangent.count*4);
    for(let i=0;i<tangent.count;i++){values[i*4]=tangent.getX(i);values[i*4+1]=tangent.getY(i);values[i*4+2]=tangent.getZ(i);values[i*4+3]=tangent.getW(i);}
    geometry.setAttribute('tangent',new THREE.BufferAttribute(values,4).setUsage(THREE.DynamicDrawUsage));
   }
   if(!current(s)){s.picking.dispose();return;}
   s.originalMaterial=s.mesh.material;s.clay=new THREE.MeshStandardMaterial({color:0x8e999c,roughness:.78,metalness:.03});viewMode(s,'clay');
   s.maskMaterial=new THREE.ShaderMaterial({
    transparent:true,depthWrite:false,polygonOffset:true,polygonOffsetFactor:-1,polygonOffsetUnits:-1,side:THREE.DoubleSide,
    uniforms:{maskColor:{value:new THREE.Color(0x5ca7ff)}},
    vertexShader:'attribute float sculptMask; varying float protection; void main(){protection=sculptMask;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}',
    fragmentShader:'uniform vec3 maskColor; varying float protection; void main(){if(protection<0.005)discard;gl_FragColor=vec4(maskColor,protection*0.58);\n#include <tonemapping_fragment>\n#include <colorspace_fragment>\n}',
   });
   s.maskOverlay=new THREE.Mesh(geometry,s.maskMaterial);s.maskOverlay.renderOrder=2;s.mesh.add(s.maskOverlay);
   s.loading.hidden=true;wirePreview(s);refresh(s);ui.notice.textContent='';
  }catch(error){if(current(s)&&error.name!=='AbortError'){s.loading.hidden=false;s.loading.textContent=error.message||'The sculpt preview could not be opened.';ui.notice.textContent=s.loading.textContent;}}
 }
 return {open,close:requestClose};
}
