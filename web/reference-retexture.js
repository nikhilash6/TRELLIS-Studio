import {button,dialog,el,field,input,select,action} from './workbench-ui.js?v=3.4.0';
import {cropFromPoints,validCrop} from './reference-crop-geometry.js?v=reference-retexture';
import {icon} from './card-menu.js?v=3.4.0';

const endpoint=id=>`/api/v1/models/${encodeURIComponent(id)}/retexture`;
const label=job=>job?.metadata?.display_name||job?.settings?.name||'Model';

export function createReferenceRetexture({api,getRecords,startJob,compare}){
 const ui=dialog('referenceRetexture','Retexture from image','Prepare',
  'Generate new 2K PBR materials on a separate copy. Keep the existing shape, UVs and placement.','retexture-dialog');
 let session;
 const current=s=>session===s&&ui.element.open;
 function release(s){s.controller.abort();if(s.url)URL.revokeObjectURL(s.url);}
 ui.element.addEventListener('close',()=>{if(!ui.element.open&&session){release(session);session=null;ui.body.replaceChildren();ui.foot.replaceChildren();}});
 function variants(s){
  if(!current(s))return;
  s.variants.replaceChildren(el('h3','','Texture copies'));
  if(s.parent){
   const previous=button('Compare this model with its parent','compare','secondary',()=>{ui.close();compare.open(s.parent,s.base);});
   previous.classList.add('retexture-parent-compare');previous.disabled=s.parent.state!=='done';s.variants.append(previous);
  }
  const copies=getRecords().filter(job=>job.settings?.source_kind==='reference_retexture'&&job.settings.parent_id===s.base.id)
   .sort((a,b)=>(b.settings.created||0)-(a.settings.created||0));
  for(const copy of copies){
   const row=el('div','retexture-copy'),copyInfo=el('div','retexture-copy-info');
   copyInfo.append(el('strong','',label(copy)),el('small','retexture-copy-status',copy.stage||copy.state));row.append(copyInfo);
   const compareButton=button('Compare with base model','compare','secondary',()=>{ui.close();compare.open(s.base,copy);});
   compareButton.disabled=copy.state!=='done'||copy.media?.available===false;row.append(compareButton);s.variants.append(row);
  }
  if(!copies.length)s.variants.append(el('p','hint retexture-copies-empty','Completed copies appear here for comparison with the original.'));
 }
 function draw(s,syncFields=true){
  if(!s.image)return;
  const {canvas,image,crop}=s,ctx=canvas.getContext('2d');
  if(validCrop(crop))s.displayCrop=[...crop];
  const [left,top,right,bottom]=s.displayCrop||[0,0,1,1];
  const width=canvas.width,height=canvas.height;
  ctx.clearRect(0,0,width,height);ctx.drawImage(image,0,0,width,height);ctx.fillStyle='rgba(0,0,0,.58)';
  ctx.fillRect(0,0,width,top*height);ctx.fillRect(0,bottom*height,width,(1-bottom)*height);
  ctx.fillRect(0,top*height,left*width,(bottom-top)*height);ctx.fillRect(right*width,top*height,(1-right)*width,(bottom-top)*height);
  ctx.strokeStyle='#c8ff80';ctx.lineWidth=2;ctx.strokeRect(left*width,top*height,(right-left)*width,(bottom-top)*height);
  if(syncFields)s.fields.forEach((control,index)=>{control.value=Number((crop[index]*100).toFixed(2));});
  const valid=validCrop(crop,image.naturalWidth,image.naturalHeight,16);
  s.queue.disabled=!valid||s.support?.ready!==true||s.pending;
  s.cropHint.textContent=valid?'The highlighted image area will guide the new materials.':'Keep a crop of at least 16 pixels per side.';
 }
 function commitCrop(s){
  const fallback=s.displayCrop||[0,0,1,1];
  s.crop=s.fields.map((control,index)=>Number.isFinite(control.valueAsNumber)
   ?Math.round(Math.max(0,Math.min(100,control.valueAsNumber))*100)/10000:fallback[index]);
  draw(s);
 }
 async function load(s,file){
  const token=++s.imageRequest;s.upload=null;s.image=null;s.queue.disabled=true;s.crop=[0,0,1,1];
  if(s.url)URL.revokeObjectURL(s.url);s.url=null;
  if(!file)return;
  if(file.size>25*1024**2){ui.notice.textContent='Choose an image smaller than 25 MB.';return;}
  s.file=file;s.url=URL.createObjectURL(file);const image=new Image();image.src=s.url;
  try{
   await image.decode();if(!current(s)||token!==s.imageRequest)return;
   if(image.naturalWidth*image.naturalHeight>s.support.max_reference_pixels||Math.min(image.naturalWidth,image.naturalHeight)<16)throw Error('Choose a reference of at least 16 pixels per side and at most 16 megapixels.');
   s.image=image;const scale=Math.min(800/image.naturalWidth,500/image.naturalHeight,1);
   s.canvas.width=Math.round(image.naturalWidth*scale);s.canvas.height=Math.round(image.naturalHeight*scale);
   s.cropArea.hidden=false;ui.notice.textContent='';draw(s);
  }catch(error){if(current(s)&&token===s.imageRequest)ui.notice.textContent=error.message||'This image could not be opened.';}
 }
 async function open(selected){
  if(!selected||selected.state!=='done')return;
  if(session)release(session);
  const base=selected;
  const parent=selected.settings?.source_kind==='reference_retexture'?getRecords().find(job=>job.id===selected.settings.parent_id):null;
  const s=session={base,parent,controller:new AbortController(),crop:[0,0,1,1],fields:[],imageRequest:0};
  ui.show();ui.body.replaceChildren();ui.foot.replaceChildren();ui.notice.textContent='Checking this model…';
  const baseInfo=el('div','retexture-base');baseInfo.append(el('span','','Base model'),el('strong','',label(base)));
  s.variants=el('section','retexture-copies');ui.body.append(baseInfo,s.variants);variants(s);
  try{
   s.support=await api(endpoint(base.id),{signal:s.controller.signal});if(!current(s))return;
   const support=s.support;
   ui.body.insertBefore(el('p','hint retexture-support',support.supported?`${support.atlas[0]} × ${support.atlas[1]} source atlas → 2048 × 2048 output. ${support.usage}`:support.reason),s.variants);
   if(!support.ready){ui.notice.textContent=support.reason||'Install the optional native UltraTex component on the generation host.';return;}
   const choose=input('file','',{accept:'image/png,image/jpeg,image/webp'});choose.id='referenceRetextureFile';choose.className='retexture-file-input';choose.setAttribute('aria-label','New texture reference');
   const chooser=el('div','field retexture-reference'),chooseTitle=el('label','retexture-label','New front reference image');chooseTitle.htmlFor=choose.id;
   const picker=el('div','retexture-file-picker'),pickAction=el('label','retexture-file-action'),pickText=el('span','','Choose image');pickAction.htmlFor=choose.id;pickAction.append(icon('image'),pickText);
   const fileInfo=el('div','retexture-file-info'),fileName=el('strong','','No image selected');fileName.id='referenceRetextureFileName';fileName.setAttribute('aria-live','polite');
   fileInfo.append(fileName,el('small','','PNG, JPEG or WebP · up to 25 MB'));picker.append(choose,pickAction,fileInfo);
   const chooseHint=el('small','','Choose a clear, level view. Unseen sides are generated; inspect their materials and seams.');chooseHint.id='referenceRetextureFileHint';
   choose.setAttribute('aria-describedby',`${fileName.id} ${chooseHint.id}`);chooser.append(chooseTitle,picker,chooseHint);
   choose.onchange=()=>{const file=choose.files?.[0];fileName.textContent=file?.name||'No image selected';fileName.title=file?.name||'';pickText.textContent=file?'Replace image':'Choose image';void load(s,file);};
   const memory=select([['low_vram','Low VRAM · 768 px views'],['balanced','Balanced · 1024 px views']],'low_vram');memory.setAttribute('aria-label','Memory mode');
   const memoryField=field('Memory mode',memory,'Low VRAM uses smaller internal views and may soften texture detail. The final atlas remains 2K.');
   memoryField.classList.add('retexture-memory');
   const diagnostics=input('checkbox','');
   const diagnosticsField=el('label','check');diagnosticsField.append(diagnostics,el('span','','Log memory estimates'));
   s.cropArea=el('section','retexture-crop');s.cropArea.hidden=true;
   s.canvas=el('canvas');s.canvas.setAttribute('role','img');s.canvas.setAttribute('aria-label','Reference crop. Drag a rectangle or use the crop fields below.');
   const controls=el('div','retexture-crop-fields');
   ['Left','Top','Right','Bottom'].forEach((name,index)=>{
    const control=input('number',index<2?0:100,{min:0,max:100,step:.1});
    // Keep the browser's intermediate decimal text (such as "0.") intact.
    control.oninput=()=>{s.crop=s.fields.map(field=>field.valueAsNumber/100);draw(s,false);};
    control.onchange=()=>commitCrop(s);control.onblur=()=>commitCrop(s);
    s.fields.push(control);controls.append(field(name+' · %',control));
   });
   const reset=button('Use whole image','restore','secondary',()=>{s.crop=[0,0,1,1];draw(s);});
   s.cropHint=el('p','hint');s.cropHint.setAttribute('role','status');s.cropArea.append(el('h3','','Reference crop'),s.canvas,controls,reset,s.cropHint);
   let origin;
   const point=event=>{const box=s.canvas.getBoundingClientRect();return [(event.clientX-box.left)/box.width,(event.clientY-box.top)/box.height];};
   s.canvas.onpointerdown=event=>{if(event.button!==0||!event.isPrimary)return;origin=point(event);s.canvas.setPointerCapture(event.pointerId);};
   s.canvas.onpointermove=event=>{if(origin&&s.canvas.hasPointerCapture(event.pointerId)){s.crop=cropFromPoints(origin,point(event));draw(s);}};
   s.canvas.onlostpointercapture=()=>{origin=null;};
   ui.body.insertBefore(chooser,s.variants);ui.body.insertBefore(memoryField,s.variants);ui.body.insertBefore(diagnosticsField,s.variants);ui.body.insertBefore(s.cropArea,s.variants);
   s.queue=button('Create texture copy','image','primary');s.queue.disabled=true;
   s.queue.onclick=()=>action(ui,s.queue,async()=>{
    if(!s.file||!s.image||!validCrop(s.crop,s.image.naturalWidth,s.image.naturalHeight,16))throw Error('Choose an image and a crop of at least 16 pixels per side.');
    const file=s.file,crop=[...s.crop],memory_mode=memory.value,memory_diagnostics=diagnostics.checked;
    s.pending=true;choose.disabled=true;memory.disabled=true;diagnostics.disabled=true;reset.disabled=true;s.fields.forEach(control=>{control.disabled=true;});
    s.canvas.style.pointerEvents='none';
    try{
     if(!s.upload){const data=new FormData();data.append('file',file);s.upload=await api('/api/v1/uploads',{method:'POST',body:data,signal:s.controller.signal});}
     const result=await api(endpoint(base.id),{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({upload_id:s.upload.id,crop,memory_mode,memory_diagnostics}),signal:s.controller.signal});
     ui.close();await startJob(result.id);
    }finally{
     s.pending=false;choose.disabled=false;memory.disabled=false;diagnostics.disabled=false;reset.disabled=false;s.fields.forEach(control=>{control.disabled=false;});
     s.canvas.style.pointerEvents='';
    }
   });
   ui.foot.append(el('small','retexture-footnote','Creates a separate 2K texture copy'),s.queue);ui.notice.textContent='';
  }catch(error){if(current(s))ui.notice.textContent=error.message;}
 }
 return {open,update(){if(session)variants(session);}};
}
