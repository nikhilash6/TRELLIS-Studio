import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {test} from 'node:test';
import {createWorkflowFields} from '../web/advanced-controls.js';
import {groupWorkflowStages} from '../web/workflow-graph.js';
import {workflowTopology} from '../web/workflow-topology.js';
import {createRunGraph, hasGenerationGraph, runningNode, runTimings, savedWorkflowRows} from '../web/workflow-run.js';
import {generationVisualStages, generationVisuals} from '../web/workflow-visuals.js';
import {hi3dBudget, applyHi3dProfileMessages} from '../web/hi3d-workflow.js';

const definitions = await Promise.all([1024, 1536].map(async resolution =>
  JSON.parse(await readFile(new URL(`../native_workflows/hi3d_comfy_${resolution}.json`, import.meta.url), 'utf8'))));
const lowDefinition = JSON.parse(await readFile(new URL('../native_workflows/hi3d_comfy_lowpoly_1024.json', import.meta.url), 'utf8'));
const defaults = schema => Object.fromEntries(schema.stages.map(stage => [stage.id,
  Object.fromEntries(stage.fields.map(field => [field.name, field.default]))]));

test('both editable graphs contain exactly the real API operators and data transfers', async () => {
  for (const [index, schema] of definitions.entries()) {
    const resolution = index ? 1536 : 1024;
    const api = JSON.parse(await readFile(new URL(`../comfy_workflows/hi3d-ultratex-${resolution}.json`, import.meta.url), 'utf8')).prompt;
    const graph = workflowTopology(schema.stages, schema.topology);
    assert.deepEqual([...graph.nodes.keys()].sort(), Object.keys(api).sort());
    assert.equal(graph.nodes.size, index ? 70 : 66);
    assert.equal(graph.links.length, index ? 121 : 111);
    assert.equal(graph.nodes.has('reference'), false);
    assert.equal(graph.nodes.has('export'), false);
    assert.ok(graph.links.some(([from,to]) => from === (index ? '51' : '47') && to === '337'));
    for (const [from,to] of graph.links) assert.ok(Object.values(api[to].inputs)
      .some(value => Array.isArray(value) && value[0] === from), `${from} -> ${to}`);
    assert.deepEqual(groupWorkflowStages(schema.stages).map(group => group.title),
      ['Reference', 'Geometry', 'Mesh finishing', 'Texturing', 'Output']);
  }
});

test('worker stage messages and recorded timings select actual graph nodes without percentage guesses', async () => {
  const worker = await readFile(new URL('../hi3d_comfy.py', import.meta.url), 'utf8');
  const reports = [...worker.matchAll(/^\s*'(\d+)': \(\d+, '([^']+)'\),$/gm)].map(([,id,label]) => [id,label]);
  assert.ok(reports.length >= 17);
  for (const schema of definitions) {
    const settings = {workflow_id: schema.profile, profile: {id:'user_copy'}, workflow_options:{}};
    assert.equal(hasGenerationGraph({settings}), true);
    assert.equal(hasGenerationGraph({settings:{preset:schema.profile,workflow_options:{}}}),true);
    assert.equal(runningNode({settings:{preset:schema.profile,workflow_options:{}},state:'running',
      stage:'Refining the surface with Hi3D 1024'}),'46');
    for (const [node,stage] of reports) {
      if (!schema.stages.some(item => item.id === node)) continue;
      assert.equal(runningNode({settings,state:'running',stage,progress:17}), node, stage);
    }
    assert.equal(runningNode({settings,state:'running',stage:'Checking the pinned Hi3D and UltraTex models',progress:47}),null);
    for (const [stage,node] of [['Starting the Hi3D geometry runtime','1'],
      ['Starting the surface UV runtime','337'],['Starting the UltraTex prompt runtime','356'],
      ['Starting the UltraTex runtime','354']]) {
      assert.equal(runningNode({settings,state:'running',stage,progress:60}),node);
      assert.equal(runningNode({settings,state:'running',stage:stage+' · preparing',progress:60}),node);
    }
    assert.equal(runningNode({settings,state:'running',stage:'Writing the Studio GLB',progress:99}),'386');
    for (const state of ['queued','done','error','cancelled']) {
      assert.equal(hasGenerationGraph({settings,state}),true);
      assert.equal(runningNode({settings,state,stage:reports[0][1]}),null);
    }
    assert.equal(runTimings({settings,state:'running'}),null);
    const measured=runTimings({settings,state:'done',stage_timings:{version:1,elapsed_s:15,entries:[
      {stage:'Refining the surface with Hi3D 1024',start_s:0,duration_s:10},
      {stage:'Baking the UltraTex atlas',start_s:10,duration_s:5},
    ]}});
    assert.deepEqual(measured.entries.map(entry=>[entry.node,entry.duration]),[['46',10],['377',5]]);
    const materialHistory=runTimings({settings,state:'error',stage_timings:{version:1,elapsed_s:21,entries:[
      {stage:'Starting the UltraTex runtime',start_s:0,duration_s:1},
      ...reports.filter(([node])=>['354','355','356','357','375'].includes(node))
        .map(([,stage],index)=>({stage,start_s:1+4*index,duration_s:4})),
    ]}});
    assert.deepEqual(materialHistory.entries.map(entry=>entry.node),['354','354','355','356','357','375']);
    assert.ok(materialHistory.entries.every(entry=>entry.node!=='337'));
  }
});

test('historical fixed jobs display recipe defaults while saved edits take priority', () => {
  for (const schema of definitions) {
    const stage = schema.stages.find(item=>item.id==='46');
    const prior = {workflow_id:schema.profile,workflow_options:{}};
    assert.equal(savedWorkflowRows(stage,prior).find(([name])=>name==='Steps')[1],25);
    assert.equal(savedWorkflowRows(stage,{...prior,workflow_options:{'46':{steps:17,seed:'123'}}})
      .find(([name])=>name==='Steps')[1],17);
    assert.equal(hi3dBudget({resolution:1536,texture_size:2048,target_faces:2000000}, {'377':{texture_size:4096}}).texture_size,4096);
  }
});

test('Hi3D previews attach to real source/output nodes without inventing generated images', () => {
  const settings={workflow_id:'hi3d_comfy_1024'};
  assert.deepEqual(generationVisualStages(settings),['1','5','39','33','44','48','337','374','375','358','364','377','386']);
  const visuals=generationVisuals({id:'job',settings,state:'done'});
  assert.equal(visuals.reference,undefined);assert.equal(visuals.export,undefined);
  assert.equal(visuals['1'].groups[0].images[0].url,'/api/jobs/job/files/input.png');
  assert.equal(visuals['386'].openModel,true);
  assert.equal(visuals['47'],undefined);
});

test('real Hi3D intermediate manifests keep geometry, UV, generated views and atlas distinct after failure', () => {
  const previews=[
    ['5','workflow-hi3d-reference-coarse.png','Model input','Coarse geometry input'],
    ['39','workflow-hi3d-reference-hi3d.png','Model input','Hi3D refinement input'],
    ['33','workflow-hi3d-coarse.png','Geometry','Coarse geometry · clay'],
    ['44','workflow-hi3d-512.png','Geometry','Hi3D 512 · clay'],
    ['48','workflow-hi3d-1024.png','Geometry','Hi3D 1024 · clay'],
    ['52','workflow-hi3d-1536.png','Geometry','Hi3D 1536 · clay'],
    ['337','workflow-hi3d-uv.png','UV checker','Unwrapped surface · UV checker'],
    ['374','workflow-hi3d-uv-prepared.png','UV checker','Prepared texture surface · UV checker'],
    ['375','workflow-ultratex-reference-conditioning.png','Reference preparation','Aligned conditioning · actual input'],
    ['358','workflow-ultratex-albedo-front.png','Base color','Front'],
    ['364','workflow-ultratex-mr-front.png','Metallic & roughness','Front'],
    ['377','workflow-base-color.png','Baked atlas','Baked base color atlas'],
  ].map(([stage,file,group,label])=>({stage,file,group,label}));
  for (const schema of definitions) {
    const visuals=generationVisuals({id:'failed-dense',state:'error',progress:60,
      settings:{workflow_id:schema.profile},workflow_previews:previews});
    for (const preview of previews) {
      if(preview.stage==='52'&&schema.profile.endsWith('1024')) {
        assert.equal(visuals['52'],undefined);continue;
      }
      assert.ok(schema.stages.some(stage=>stage.id===preview.stage));
      assert.deepEqual(visuals[preview.stage].groups,[{label:preview.group,images:[{
        label:preview.label,url:'/api/jobs/failed-dense/files/'+preview.file}]}]);
      assert.equal(visuals[preview.stage].openModel,undefined);
    }
    assert.equal(visuals['386'],undefined);
  }
});

test('historical, partial and legacy-preset Hi3D previews never borrow another stage or final thumbnail', () => {
  const settings={preset:'hi3d_comfy_1536'};
  const job={id:'legacy',state:'error',settings,workflow_previews:[
    {stage:'48',file:'workflow-hi3d-1024.png',label:'Hi3D 1024 · clay',group:'Geometry'},
    {stage:'unknown',file:'workflow-hi3d-1536.png'},
    {stage:'52',file:'../workflow-hi3d-1536.png'},
    {stage:'337',file:'https://invalid.test/workflow-hi3d-uv.png'},
  ],collection_preview:{textured_url:'/api/v1/models/legacy/collection-preview/textured.webp'}};
  const visuals=generationVisuals(job);
  assert.deepEqual(Object.keys(visuals),['1','48']);
  assert.equal(visuals['48'].groups[0].images[0].label,'Hi3D 1024 · clay');
  assert.deepEqual(Object.keys(generationVisuals({...job,workflow_previews:[]})),['1']);
});

test('Hi3D descriptions stay empty and hidden, including copies, but genuine unavailable reasons remain visible', () => {
  for (const preset of ['hi3d_comfy_1024','hi3d_comfy_1536']) {
    for (const id of [preset,'user_saved_copy']) {
      const purpose={textContent:'Long technical description',hidden:false};
      const hint={textContent:'Repeated experimental prose',hidden:false};
      const status={textContent:'Long technical description',hidden:false};
      const profile={id,settings:{preset},workflow:{available:true,experimental:true}};
      assert.equal(applyHi3dProfileMessages(profile,[purpose,hint],status),true);
      for (const node of [purpose,hint,status])assert.deepEqual(node,{textContent:'',hidden:true});
      profile.workflow={available:false,reason:'A required component is unavailable.'};
      applyHi3dProfileMessages(profile,[purpose,hint],status);
      assert.deepEqual(status,{textContent:'A required component is unavailable.',hidden:false});
    }
  }
  const other={textContent:'Existing profile notice',hidden:false};
  assert.equal(applyHi3dProfileMessages({settings:{preset:'high_detail_native'}},[other],other),false);
  assert.deepEqual(other,{textContent:'Existing profile notice',hidden:false});
});

// Small DOM surface for the real editor and graph renderer. It does not
// implement graph or field logic: those are exercised from the production JS.
class Element {
  constructor(tag,registry){this.tagName=tag.toUpperCase();this.children=[];this.parentElement=null;this.className='';this.dataset={};this.style={};this.attributes={};this.listeners={};this.registry=registry;registry.push(this);this.selectedIndex=0;}
  get classList(){return {add:(...names)=>{this.className=[...new Set([...this.className.split(' ').filter(Boolean),...names])].join(' ');},
    contains:name=>this.className.split(' ').includes(name),toggle:(name,on)=>{const enabled=on??!this.className.split(' ').includes(name);this.className=this.className.split(' ').filter(x=>x&&x!==name).concat(enabled?[name]:[]).join(' ');return enabled;},remove:name=>{this.className=this.className.split(' ').filter(x=>x!==name).join(' ');}};}
  set value(value){if(this.tagName==='SELECT')this.selectedIndex=this.children.findIndex(x=>x.value===String(value));else this._value=String(value);}
  get value(){return this.tagName==='SELECT'?this.children[this.selectedIndex]?.value??'':this._value??'';}
  get valueAsNumber(){return this.value===''?NaN:Number(this.value);}
  get isConnected(){return false;}
  append(...items){for(const item of items){if(typeof item==='object')item.parentElement=this;this.children.push(item);}}
  prepend(...items){for(const item of items)if(typeof item==='object')item.parentElement=this;this.children.unshift(...items);}
  replaceChildren(...items){this.children=[];this.append(...items);}
  addEventListener(type,listener){(this.listeners[type]??=[]).push(listener);}
  dispatchEvent(event){for(const listener of this.listeners[event.type]??[])listener(event);return true;}
  setAttribute(name,value){this.attributes[name]=String(value);}
  removeAttribute(name){delete this.attributes[name];}
  getAttribute(name){return this.attributes[name]??null;}
  cloneNode(deep){const copy=new Element(this.tagName,this.registry);for(const key of ['className','id','type','disabled','checked','hidden','min','max','required','pattern','step','_value','selectedIndex'])copy[key]=this[key];if(deep)copy.append(...this.children.map(x=>typeof x==='object'?x.cloneNode(true):x));return copy;}
  checkValidity(){return this.disabled||this.type!=='number'||Number.isFinite(this.valueAsNumber)&&(this.min===undefined||this.valueAsNumber>=this.min)&&(this.max===undefined||this.valueAsNumber<=this.max);}
  closest(selector){for(let node=this;node;node=node.parentElement){if(selector==='details'&&node.tagName==='DETAILS'||selector.startsWith('.')&&node.classList.contains(selector.slice(1)))return node;}return null;}
  reportValidity(){return this.checkValidity();}
  focus(){} querySelector(){return null;}
}

test('one atlas edit keeps UV preparation and baking coherent through form, graph, copy and reset', () => {
  const previous={document:globalThis.document,Option:globalThis.Option,ResizeObserver:globalThis.ResizeObserver};
  const registry=[];
  globalThis.document={createElement:tag=>new Element(tag,registry),createElementNS:(_,tag)=>new Element(tag,registry),createTextNode:text=>String(text)};
  globalThis.Option=class extends Element {constructor(label,value){super('option',registry);this.textContent=label;this.value=value;}};
  globalThis.ResizeObserver=class {observe(){}disconnect(){}};
  try {
    for (const definition of [...definitions,lowDefinition]) {
      registry.length=0;
      const schema=structuredClone(definition);
      for(const stage of schema.stages)for(const field of stage.fields)delete field.hint;
      const container=new Element('div',registry),workspace=new Element('div',registry);
      const original=defaults(schema);
      const editor=createWorkflowFields(container,schema.stages,original,{workspace,topology:schema.topology});
      const control=suffix=>registry.find(item=>item.id?.endsWith(suffix));
      const size=schema.stages.find(stage=>stage.id==='377').fields.find(field=>field.name==='texture_size');
      for (const [suffix,value,type] of [
        ['-377-texture_size',4096,'change'], ['-374-atlas_size-graph',2048,'input'],
        ['-377-texture_size-graph',4096,'change'], ['-374-atlas_size',2048,'input'],
      ]) {
        const input=control(suffix);
        input.value=String(size.choices.findIndex(choice=>choice.value===value));
        input.dispatchEvent(new Event(type));
        const expected=structuredClone(original);
        expected['374'].atlas_size=expected['377'].texture_size=value;
        if(expected['341'])expected['341'].normal_map_resolution=value;
        assert.deepEqual(editor.read(),expected);
        assert.equal(size.choices[control('-374-atlas_size').selectedIndex].value,value);
        assert.equal(size.choices[control('-374-atlas_size-graph').selectedIndex].value,value);
        for(const suffix of ['-377-texture_size','-377-texture_size-graph'])
          assert.equal(size.choices[control(suffix).selectedIndex].value,value);
      }
      control('-377-texture_size').value=String(size.choices.findIndex(choice=>choice.value===4096));
      control('-377-texture_size').dispatchEvent(new Event('change'));
      const saved=editor.read();
      const copy=createWorkflowFields(container,schema.stages,saved);
      assert.deepEqual(copy.read(),saved);
      assert.equal(copy.validate(),true);
      const reset=createWorkflowFields(container,schema.stages);
      assert.deepEqual(reset.read(),original);
      assert.equal(saved['377'].texture_size,4096);
      assert.equal(original['377'].texture_size,2048);
    }
  } finally {for(const [key,value]of Object.entries(previous))if(value===undefined)delete globalThis[key];else globalThis[key]=value;}
});

test('real form and graph controls mirror edits, validate and serialize copied/reset recipes', () => {
  const previous={document:globalThis.document,Option:globalThis.Option,ResizeObserver:globalThis.ResizeObserver};
  const registry=[];
  globalThis.document={createElement:tag=>new Element(tag,registry),createElementNS:(_,tag)=>new Element(tag,registry),createTextNode:text=>String(text)};
  globalThis.Option=class extends Element {constructor(label,value){super('option',registry);this.textContent=label;this.value=value;}};
  globalThis.ResizeObserver=class {observe(){}disconnect(){}};
  try {
    for (const definition of [...definitions,lowDefinition]) {
      registry.length=0;
      const schema=structuredClone(definition);
      for(const stage of schema.stages)for(const field of stage.fields)delete field.hint;
      const container=new Element('div',registry),workspace=new Element('div',registry);
      const saved=defaults(schema);saved['46'].steps=17;saved['358'].tiled_decode=false;
      const editor=createWorkflowFields(container,schema.stages,saved,{workspace,topology:schema.topology,profileName:'Hi3D'});
      assert.deepEqual(editor.read(),saved);
      const control=suffix=>registry.find(item=>item.id?.endsWith(suffix));
      if(saved['335']){ const tris=control('-335-target_tris'), triPeer=control('-335-target_tris-graph');
        assert.equal(tris.valueAsNumber,12000);triPeer.value='14000';triPeer.dispatchEvent(new Event('input'));
        assert.equal(tris.valueAsNumber,14000);assert.equal(editor.read()['335'].target_tris,14000);
        assert.equal(hi3dBudget({resolution:1024,texture_size:2048},editor.read()).triangles,14000); }
      const steps=control('-46-steps'),peer=control('-46-steps-graph');
      assert.ok(steps&&peer);assert.equal(steps.disabled,false);
      peer.value='19';peer.dispatchEvent(new Event('input'));
      assert.equal(steps.valueAsNumber,19);assert.equal(editor.read()['46'].steps,19);
      const tiled=control('-358-tiled_decode'),tiledPeer=control('-358-tiled_decode-graph');
      tiled.checked=true;tiled.dispatchEvent(new Event('change'));assert.equal(tiledPeer.checked,true);
      assert.equal(editor.read()['358'].tiled_decode,true);
      steps.value='1000000';assert.equal(editor.validate(),false);
      const reset=createWorkflowFields(container,schema.stages);assert.deepEqual(reset.read(),defaults(schema));
      assert.equal(reset.validate(),true);assert.equal(saved['46'].steps,17);
      const graph=createRunGraph(workspace,{id:'history',state:'done',settings:{workflow_id:schema.profile,workflow_options:{}}},schema.stages,[],()=>{},schema.topology);
      assert.ok(graph);graph.setRun({id:'history',state:'done',settings:{workflow_id:schema.profile},media:{available:false}},null,null);
    }
  } finally {for(const [key,value]of Object.entries(previous))if(value===undefined)delete globalThis[key];else globalThis[key]=value;}
});
