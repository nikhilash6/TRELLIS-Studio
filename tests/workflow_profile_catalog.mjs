import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {test} from 'node:test';
import {standardWorkflowDefinition} from '../web/standard-workflow-graph.js';
import {hasGenerationGraph, runningNode} from '../web/workflow-run.js';
import {workflowTopology} from '../web/workflow-topology.js';
import {defaultCreateProfile, isSelectableCreateProfile, syncCreateProfileChoice} from '../web/profiles.js';

const highDetail = 'high_detail_native';
const gameAsset = 'game_asset_native';
const multiHighDetail = 'high_detail_pixal3d_multiview';
const custom = 'user_0123456789abcdef0123456789abcdef';

function nativeRecipe(profile, workflow, settings = {}) {
  return {preset: workflow, workflow_id: workflow, profile: {id: profile}, engine: 'studio_workflow', ...settings};
}

async function graphFor(settings) {
  if (!settings.workflow_id) {
    const {stages, topology} = standardWorkflowDefinition(settings.preset, []);
    return workflowTopology(stages, topology);
  }
  const file = new URL(`../native_workflows/${settings.workflow_id}.json`, import.meta.url);
  const definition = JSON.parse(await readFile(file, 'utf8'));
  return workflowTopology(definition.stages, definition.topology);
}

async function assertTracked(settings, reports) {
  const graph = await graphFor(settings);
  for (const [stage, progress, node] of reports) {
    const job = {state: 'running', settings, stage, progress};
    assert.ok(hasGenerationGraph(job), settings.profile?.id || settings.preset);
    assert.equal(runningNode(job), node, stage);
    assert.ok(graph.columns.some(column => column.includes(node)), node);
  }
}

test('all standard generation presets and saved copies can be followed', async () => {
  for (const preset of ['game_d', 'high_detail', 'figure_master', 'humanoid_experimental',
    'dense_master', 'fast', 'balanced', 'detail']) {
    await assertTracked({preset}, [
      ['Preparing image', 3, 'reference'], ['Loading model weights', 8, 'weights'],
      ['Building volume', 20, 'structure'], ['Generating geometry', 40, 'shape'],
      ['Unwrapping the surface and baking native materials', 87, 'uv'], ['Finalizing model', 99, 'export'],
    ]);
  }
  await assertTracked({preset: 'dense_master', profile: {id: 'detail_study'}}, [
    ['Refining the decoded surface with Hi3D 1024', 84, 'finish'],
  ]);
  await assertTracked({preset: 'high_detail', profile: {id: custom}, parent_id: 'prior-model'}, [
    ['Generating geometry', 40, 'shape'],
  ]);
  for (const [preset, view_mode] of [['character_pixal', 'multi'], ['high_detail', 'single'], ['high_detail', 'multi']]) {
    await assertTracked({preset, engine: 'pixal3d', view_mode, profile: {id: view_mode === 'single' ? custom : preset}}, [
      ['Encoding Pixal3D reference views', 12, 'reference'],
      ['Reconstructing Pixal3D geometry', 44, 'pixal3d'], ['Generating Pixal3D materials', 66, 'texture'],
    ]);
  }
});

test('native built-in, multiview alias and saved copies use the recorded workflow', async () => {
  await assertTracked(nativeRecipe(highDetail, highDetail, {geometry_backend: 'trellis2_gguf'}), [
    ['Loading TRELLIS.2 GGUF model weights', 13, '44'],
    ['Generating dense TRELLIS.2 geometry', 18, '17'],
  ]);
  await assertTracked(nativeRecipe(custom, highDetail, {workflow_options: {'44': {geometry_backend: 'pixal3d'}}}), [
    ['Removing the reference background with BiRefNet', 12, 'reference'],
    ['Sampling the first shape latent (4/20)', 30, 'pixal'],
    ['Refining the TRELLIS.2 mesh', 56, '20'],
  ]);
  for (const id of [multiHighDetail, custom]) {
    await assertTracked(nativeRecipe(id, highDetail, {view_mode: 'multi', geometry_backend: 'pixal3d'}), [
      ['Building Pixal3D volume', 17, 'pixal'],
      ['Unwrapping the mesh for UltraTex · Computing charts (45/100)', 90, '25'],
    ]);
  }
  for (const [id, options, loader] of [[gameAsset, {value: false}, '319'], [custom, {value: true}, '40']]) {
    await assertTracked(nativeRecipe(id, gameAsset, {workflow_options: {'316': options}}), [
      ['Loading native structure_model weights', 23, loader],
      ['Sampling the first shape latent (4/20)', 30, '18'],
      ['Baking the 2048px UltraTex albedo and material maps', 84, '377'],
    ]);
  }
});

test('queued and historical generations have graphs without a live highlight', () => {
  for (const settings of [{preset: 'game_d'}, nativeRecipe(multiHighDetail, highDetail, {view_mode: 'multi'})]) {
    for (const state of ['queued', 'done', 'error', 'cancelled']) {
      const job = {state, settings, stage: 'Finalizing model', progress: 99};
      assert.equal(hasGenerationGraph(job), true);
      assert.equal(runningNode(job), null);
    }
  }
});

test('Hi3D built-ins, saved copies and historical fixed recipes follow their actual operators', async () => {
  for (const workflow of ['hi3d_comfy_1024', 'hi3d_comfy_1536']) {
    for (const profile of [workflow, custom]) {
      await assertTracked(nativeRecipe(profile, workflow, {workflow_options: {}}), [
        ['Isolating the reference with BiRefNet', 8, '3'],
        ['Sampling the TRELLIS.2 shape at 1024', 28, '31'],
        ['Refining the surface with Hi3D 1024', 47, '46'],
        ['Unwrapping the complete Hi3D surface', 60, '337'],
        ['Generating UltraTex color views', 70, '358'],
        ['Baking the UltraTex atlas', 94, '377'],
        ['Writing the Studio GLB', 99, '386'],
      ]);
    }
  }
});

test('derived operations and unsupported workflows are outside generation tracking', () => {
  const settings = {preset: 'high_detail'};
  const sources = ['refinish', 'face_refinement', 'import', 'animation_copy', 'print'];
  const jobs = [
    ...sources.map(source_kind => ({settings: {...settings, source_kind}})),
    ...['animation', 'rig_refinement'].map(operation => ({settings, operation})),
    {settings: {preset: 'unknown'}},
    ...['game_asset_comfy', 'high_detail_comfy']
      .map(workflow => ({settings: nativeRecipe(workflow, workflow)})),
  ];
  for (const job of jobs) {
    const running = {...job, state: 'running', stage: 'Finalizing model', progress: 99};
    assert.equal(hasGenerationGraph(running), false);
    assert.equal(runningNode(running), null);
  }
});

test('Create picker hides only the three legacy built-ins, not Hi3D or either Pixal3D profile', () => {
  const hidden = ['high_detail', 'figure_master', 'game_asset_native'];
  const visible = ['high_detail_native', 'hi3d_comfy_1024', 'hi3d_comfy_1536',
    'hi3d_comfy_lowpoly_1024', 'high_detail_pixal3d_multiview', 'game_asset_pixal3d_multiview'];
  const copy = {id: 'user_game', builtin: false, settings: {preset: 'game_asset_native'}};
  const catalogue = [...hidden, ...visible].map(id => ({id, builtin: true}));
  catalogue.push({id: 'game_d', builtin: true, retired: true}, copy);
  assert.deepEqual(catalogue.filter(isSelectableCreateProfile).map(({id}) => id), [...visible, copy.id]);
  assert.ok(hidden.every(id => catalogue.find(profile => profile.id === id)));
});

test('a guided or restored hidden preset can be displayed but never selected from the menu', () => {
  const options = [{value: 'hi3d_comfy_1024', disabled: false, dataset: {}}];
  const choice = {
    options,
    value: '',
    querySelector: () => options.find(option => option.dataset.currentSettings),
    append(option) {
      options.push(option);
      option.remove = () => options.splice(options.indexOf(option), 1);
    },
  };
  const oldOption = globalThis.Option;
  globalThis.Option = class {
    constructor(label, value) { Object.assign(this, {label, value, disabled: false, dataset: {}}); }
  };
  try {
    syncCreateProfileChoice(choice, {id: 'high_detail'});
    assert.equal(choice.value, 'high_detail');
    assert.equal(options.at(-1).disabled, true);
    assert.equal(options.at(-1).label, 'Current profile settings');
    syncCreateProfileChoice(choice, {id: 'game_asset_native'});
    assert.equal(choice.value, 'game_asset_native');
    assert.equal(options.length, 2);
    syncCreateProfileChoice(choice, {id: 'hi3d_comfy_1024'});
    assert.equal(choice.value, 'hi3d_comfy_1024');
    assert.equal(options.length, 1);
  } finally {
    if (oldOption === undefined) delete globalThis.Option;
    else globalThis.Option = oldOption;
  }
});

test('Create starts on the ready Hi3D 1024 preset, otherwise keeps the server fallback', () => {
  const native={id:'high_detail_native',builtin:true,workflow:{available:true}};
  const hi3d={id:'hi3d_comfy_1024',builtin:true,workflow:{available:true}};
  assert.equal(defaultCreateProfile([native,hi3d],native.id,'game_d'),hi3d.id);
  assert.equal(defaultCreateProfile([native,{...hi3d,workflow:{available:false}}],native.id,'game_d'),native.id);
  assert.equal(defaultCreateProfile([native],native.id,'game_d'),native.id);
});
