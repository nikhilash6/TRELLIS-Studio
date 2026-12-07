import {createWorkflowGraph, groupWorkflowStages} from './workflow-graph.js?v=hi3d-editable-1';
import {standardWorkflowDefinition} from './standard-workflow-graph.js?v=hi3d-atlas-sync-1';
import {createWorkflowVisuals, generationVisualStages, generationVisuals} from './workflow-visuals.js?v=hi3d-previews-1';
import {timingSnapshot} from './workflow-timings.js';
import {icon} from './card-menu.js';
import {generationSupportDownload} from './diagnostics.js?v=hd-generation-support';
import {hi3dWorkflows, isHi3dWorkflow, hi3dRunningNode} from './hi3d-workflow.js?v=hi3d-previews-1';

const nativeProfiles = ['game_asset_native', 'high_detail_native', ...hi3dWorkflows];
// Retired recipes remain valid for saved jobs and API requests, including the
// historical API default. Their graphs use the same standard worker stages.
const standardProfiles = ['game_d', 'high_detail', 'figure_master', 'humanoid_experimental',
  'dense_master', 'fast', 'balanced', 'detail', 'character_pixal'];
const workflowId = settings => settings?.workflow_id || (isHi3dWorkflow(settings?.preset) ? settings.preset : undefined);

export function hasGenerationGraph(job) {
  const settings = job?.settings;
  return Boolean(settings && !settings.source_kind && !job.operation &&
    (workflowId(settings) ? nativeProfiles.includes(workflowId(settings)) : standardProfiles.includes(settings.preset)));
}

// Match reports emitted by the workers. Several operators share a percentage;
// elapsed time or a percentage by itself cannot identify the running operator.
const gameStages = [
  [/^Removing the reference background/, '193'], [/^Estimating the reference camera/, '56'],
  [/^Extracting DINOv3/, '15'], [/^Sampling the sparse structure/, '3'],
  [/^Decoding the sparse structure/, '119'], [/^Sampling the first shape latent/, '18'],
  [/^Subdividing the shape latent/, '94'], [/^Sampling the high-resolution shape/, '23'],
  [/^Decoding the high-resolution surface/, 'decode'],
  [/^(Reconstructing the (mesh|surface) with QuadDC|Filtering inner faces with QuadDC)/, '325'],
  [/^(Closing the mesh with WTiVo|WTiVo · )/, '327'],
  [/^(Preparing (high- and low-poly|the Character 05 high and low) meshes|Reducing the dense donor)/, '328'],
  [/^Reducing the game mesh/, '335'], [/^Preparing the (Character 05 )?UV layout/, '337'],
  [/^Smoothing the unwrapped/, '338'], [/^Baking the (Character 05 )?(normal map|surface maps)/, '341'],
  [/^Merging (vertices|the textured Character 05 surface)/, '342'],
  [/^(Verifying six pinned UltraTex|Starting the UltraTex runtime|Loading the UltraTex (albedo|mr) diffusion model)/, '354'],
  [/^Loading native UltraTex reference/, '375'], [/^Loading the UltraTex VAE/, '355'],
  [/^(Encoding the UltraTex text prompts|Loading the UltraTex text encoder)/, '356'], [/^(Preparing albedo at|albedo )/, '358'],
  [/^(Preparing mr at|mr )/, '364'], [/^UltraTex memory estimate/, '387'],
  [/^Baking the \d+px UltraTex/, '377'], [/^Assembling the UltraTex material/, '384'],
];

const standardStages = [
  [/^(Saving reusable finishing source|Finishing mesh and baking textures)$/, 'finish'],
  [/^Reconstructing the (HD surface at 768|surface (to close holes|with (WTiVo 1024|QuadDC \d+)))$/, 'finish'],
  [/^Reducing the QuadDC surface( and closing holes with MeshLib)?$/, 'finish'],
  [/^(Measuring detail against the master mesh|Refining the decoded surface with Hi3D \d+)$/, 'finish'],
  [/^(Trimming the dense WTiVo surface in Blender|Finishing the WTiVo master|Reducing and baking the WTiVo mesh)$/, 'finish'],
  [/^Unwrapping (decoded mesh|the surface) and baking native materials$/, 'uv'],
  [/^Generating (materials( for the final surface)?|TRELLIS\.2 materials for the refined surface)$/, 'texture'],
  [/^(Preparing the fixed surface for UltraTex|Generating six UltraTex (albedo|material) views|Baking UltraTex materials onto the existing UVs)$/, 'texture'],
  [/^(Aligning the reference for texture refinement|Generating six geometry-guided texture views|Harmonizing colors and baking the texture)$/, 'texture'],
  [/^(Baking native materials onto the refined mesh|Transferring master detail to the normal map|Reprojecting the original face)$/, 'texture'],
];

const standardTrellisStages = [
  [/^Loading model weights$/, 'weights'],
  [/^(Preparing image|Analysing image)$/, 'reference'],
  [/^Building volume$/, 'structure'],
  [/^(Generating geometry|Extracting mesh)$/, 'shape'],
];

const standardPixalStages = [
  [/^(Estimating a single camera with MoGe-2|Preparing Pixal3D reference( views)?|Encoding Pixal3D reference views)$/, 'reference'],
  [/^(Loading Pixal3D model|Building Pixal3D volume|Reconstructing Pixal3D geometry)$/, 'pixal3d'],
  [/^Generating Pixal3D materials$/, 'texture'],
];

const match = (rules, stage) => rules.find(([pattern]) => pattern.test(stage))?.[1];

function geometryBackend(settings) {
  if (settings.geometry_backend) return settings.geometry_backend;
  if (!settings.workflow_id) return settings.engine || 'trellis2';
  if (settings.workflow_id === 'high_detail_native') return settings.workflow_options?.['44']?.geometry_backend;
  const trellis = settings.workflow_options?.['316']?.value;
  if (typeof trellis === 'boolean') return trellis ? 'trellis2' : 'pixal3d';
}

const textureMethod = settings => settings.texture_method || settings.workflow_options?.['25']?.texture_method;

// Pixal3D prepares its own input from the original image, before the separate
// TRELLIS.2 reference preparation (node 12) used by refinement and texturing.
const highDetailPixalStages = [
  [/^(Preparing (the )?Pixal3D reference|Encoding Pixal3D reference|Removing the reference background|Estimating (the reference camera|a single camera)|Extracting DINOv3)/, 'reference'],
  [/^(Loading native (structure_model|img2shape)|Loading Pixal3D model|Sampling the (sparse structure|first shape latent|high-resolution shape)|Decoding the (sparse structure|high-resolution surface)|Subdividing the shape latent|Building Pixal3D volume|Reconstructing Pixal3D geometry|Saving decoded Pixal3D geometry|Pixal3D multi-view geometry ready)/, 'pixal'],
];

function reportNode(settings, {stage = '', progress}) {
  if (isHi3dWorkflow(workflowId(settings))) return hi3dRunningNode(stage);
  if (/^(Finalizing model|Writing the Studio GLB)/.test(stage)) return 'export';
  if (settings.workflow_id === 'game_asset_native') {
    if (settings.view_mode === 'multi') {
      const node = match(highDetailPixalStages, stage);
      if (node) return node;
      if (stage === 'Preparing the UltraTex front reference mask') return '375';
    }
    if (/^Loading native (structure_model|img2shape(_512)?) weights$/.test(stage)) {
      return {pixal3d: '319', trellis2: '40'}[geometryBackend(settings)];
    }
    return match(gameStages, stage);
  }
  if (settings.workflow_id === 'high_detail_native') {
    if (stage === 'Restoring the saved mesh and UV atlas') return '25';
    if (stage.startsWith('Unwrapping the mesh for UltraTex')) return '25';
    if (stage === 'Preparing the reference image') return '12';
    if (stage === 'Loading TRELLIS.2 GGUF model weights') return '44';
    if (stage === 'Generating dense TRELLIS.2 geometry') return '17';
    if (stage === 'Reconstructing the surface with QuadDC · first pass') return '41';
    if (stage === 'Reconstructing the surface with QuadDC · second pass') return '42';
    if (stage === 'Reducing triangles and repairing holes · first pass') return '11';
    if (stage === 'Reducing triangles and repairing holes · second pass') return '22';
    // Workers started before this update report the same text for the two passes.
    if (stage === 'Reconstructing the surface with QuadDC') return ({43: '41', 72: '42'})[progress];
    if (stage === 'Reducing triangles and repairing holes') return ({48: '11', 77: '22'})[progress];
    if (stage === 'Orienting the mesh · first pass') return '14';
    if (stage === 'Orienting the mesh · second pass') return '23';
    if (stage === 'Refining the TRELLIS.2 mesh') return '20';
    if (['Generating TRELLIS.2 materials', 'Unwrapping and baking TRELLIS.2 materials',
      'Baking TRELLIS.2 vertex materials'].includes(stage)) return '25';
    if (stage === 'Packaging the mesh and its UV atlas') return textureMethod(settings) === 'ultratex' ? '25' : 'export';
    if (/UltraTex|^(Preparing (mr|albedo) at|mr |albedo )/.test(stage)) return 'hd-ultratex';
    if (geometryBackend(settings) === 'pixal3d' || settings.view_mode === 'multi') return match(highDetailPixalStages, stage);
    return null;
  }
  const sampler = geometryBackend(settings) === 'pixal3d' ? standardPixalStages : standardTrellisStages;
  return match(sampler, stage) ?? match(standardStages, stage);
}

export function runningNode(job) {
  if (job?.state !== 'running' || !hasGenerationGraph(job)) return null;
  return reportNode(job.settings, job);
}

export function runTimings(job) {
  return timingSnapshot(job, entry => reportNode(job.settings, entry));
}

const settingKeys = {
  removeBg: 'remove_bg', denseMasterFinishing: 'master_finishing', textureMethod: 'texture_method',
  textureSize: 'texture_size', retextureAfterRefinement: 'retexture_after_refinement',
  reprojectFace: 'reproject_face', height: 'height_m', keepFinishingSource: 'keep_finishing_source',
};

function savedValues(rows) {
  const list = document.createElement('dl');
  list.className = 'workflow-saved-values';
  for (const [label, value] of rows) {
    if (value === undefined || value === null) continue;
    const name = document.createElement('dt'), item = document.createElement('dd');
    name.textContent = label;
    item.textContent = typeof value === 'boolean' ? (value ? 'On' : 'Off') : String(value);
    list.append(name, item);
  }
  return list;
}

function pixalSamplingValues(job) {
  const options = job.settings.generation_options || job.generation_options;
  const applied = job.result?.sampler_options;
  const lower = applied?.shape_low?.steps ?? options?.shape_steps;
  const upper = applied?.shape_high?.steps ?? ((job.settings.settings_version ?? 2) >= 3 ? lower : 12);
  return [
    ['Structure · steps', applied?.structure?.steps ?? options?.structure_steps],
    ['Geometry · steps (low / high)', lower == null ? undefined : lower + ' / ' + upper],
    ['Materials · steps', applied?.texture?.steps ?? options?.texture_steps],
  ];
}

export function savedWorkflowRows(stage, settings) {
  return (stage.fields || []).map(field => {
    const saved = settings.workflow_options?.[stage.id]?.[field.name];
    // Historical Hi3D jobs used an exact fixed recipe and stored {}. Its
    // schema defaults are that same recipe; newer saved overrides take priority.
    const value = saved ?? (isHi3dWorkflow(workflowId(settings)) ? field.default : undefined);
    const choice = field.choices?.find(item => Object.is(item.value, value));
    return [field.label, choice?.label ?? value];
  });
}

export function createRunGraph(workspace, job, nativeStages, fields, openModel, nativeTopology) {
  const settings = job.settings;
  const name = [job.metadata?.display_name || settings.name,
    settings.profile?.name || settings.profile_snapshot?.name ||
      ({high_detail: 'High Detail (Props)', figure_master: 'Figure Master', high_detail_native: 'High Detail', game_asset_native: 'Game Asset'})[settings.preset]
  ].filter(Boolean).join(' · ');
  let groups, topology, rows;
  if (workflowId(settings)) {
    if (!nativeStages?.length) return null;
    groups = groupWorkflowStages(nativeStages);
    topology = nativeTopology;
    rows = stage => savedWorkflowRows(stage, settings);
  } else {
    const standard = standardWorkflowDefinition(settings.preset, fields);
    const pixal = settings.engine === 'pixal3d' && standard.topology.stages.pixal3d;
    const stages = pixal ? [...standard.stages, {id: 'pixal3d', ...pixal}] : standard.stages;
    groups = [{stages}];
    topology = standard.topology;
    rows = stage => stage.id === 'pixal3d' ? pixalSamplingValues(job) : stage.fields.map(([key, label]) => [label, key.startsWith('option_')
      ? (settings.generation_options || job.generation_options)?.[key.slice(7)] : settings[settingKeys[key] || key]]);
  }
  groups = groups.map(group => ({...group, stages: group.stages.map(stage => {
    const entries = rows(stage).filter(([, value]) => value != null);
    return {...stage, fields: entries, open: stage.id === 'reference' || stage.id === 'pixal3d' || stage.id === 'export'};
  })}));
  const media = createWorkflowVisuals(generationVisualStages(settings), {openModel: openModel && (() => {
    graph.close(false);
    openModel();
  })});
  const support=document.createElement('a');
  support.className='secondary workflow-support-download';
  support.setAttribute('download','');
  support.setAttribute('aria-label','Download support ZIP');
  support.title='Redacted log and generation details. Source images are excluded. Review before sharing.';
  const supportLabel=document.createElement('span');supportLabel.textContent='Download support ZIP';
  support.append(icon('download'),supportLabel);support.hidden=true;
  const graph = createWorkflowGraph(workspace, groups, name, stage => savedValues(stage.fields), topology,
    {monitor: true, media, actions:[support]});
  graph.sync(geometryBackend(settings), textureMethod(settings));
  return {
    ...graph,
    get visible() { return graph.visible; },
    setRun(run, node, timings) {
      const url=generationSupportDownload(run);support.hidden=!url;
      if(url)support.href=url;else support.removeAttribute('href');
      media.update(generationVisuals(run));
      graph.setRun(run, node, timings);
    },
  };
}

export function createGenerationMonitor(workspace, {getStages, getTopology = () => undefined, fields, openModel}) {
  const button = document.createElement('button');
  button.type = 'button';
  button.id = 'generationGraph';
  button.className = 'secondary workflow-graph-open';
  button.textContent = 'View generation graph';
  button.prepend(icon('grid'));
  button.setAttribute('aria-expanded', 'false');
  workspace.querySelector('.generation-wait-card').append(button);
  const saved = workspace.querySelector('#savedGenerationGraph');
  let current, graph;

  function close() {
    graph?.close(false);
    graph = null;
  }
  function available(job) {
    return hasGenerationGraph(job) && (!workflowId(job.settings) || Boolean(getStages(workflowId(job.settings), job.settings)?.length));
  }
  function update(job) {
    if (current?.id !== job?.id || !available(job)) close();
    current = job;
    const enabled = available(job);
    const inProgress = job?.state === 'queued' || job?.state === 'running';
    button.hidden = !enabled || !inProgress;
    if (saved) saved.hidden = !enabled || inProgress;
    if (graph?.visible) graph.setRun(job, runningNode(job), runTimings(job));
  }
  function open(trigger = button) {
    if (!available(current)) return;
    graph = createRunGraph(workspace, current, getStages(workflowId(current.settings), current.settings), fields, openModel,
      getTopology(workflowId(current.settings), current.settings));
    graph.setRun(current, runningNode(current), runTimings(current));
    graph.open(trigger);
  }
  button.onclick = () => open();
  if (saved) saved.onclick = () => open(saved);
  button.hidden = true;
  return {available, close, open, update};
}
