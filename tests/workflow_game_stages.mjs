import assert from 'node:assert/strict';
import {test} from 'node:test';
import {runningNode, runTimings} from '../web/workflow-run.js';

const game = {workflow_id: 'game_asset_native'};
const activeNode = (settings, stage, progress) => runningNode({state: 'running', settings, stage, progress});

test('Game Asset multi-view distinguishes real reference preparation, geometry and the unchanged finishing stages', () => {
  const settings = {...game, view_mode:'multi', geometry_backend:'pixal3d'};
  for (const stage of ['Preparing the Pixal3D reference views','Removing the reference background with BiRefNet',
    'Extracting DINOv3 image features']) assert.equal(activeNode(settings,stage,12),'reference');
  for (const stage of ['Loading Pixal3D model weights','Sampling the sparse structure (1/12)',
    'Sampling the first shape latent (2/20)','Sampling the high-resolution shape latent (3/20)',
    'Decoding the high-resolution surface','Pixal3D multi-view geometry ready']) {
    assert.equal(activeNode(settings,stage,40),'pixal',stage);
  }
  assert.equal(activeNode(settings,'Preparing the UltraTex front reference mask',52),'375');
  assert.equal(activeNode(settings,'Reconstructing the mesh with QuadDC',55),'325');
  assert.equal(activeNode(settings,'Preparing the UV layout',74),'337');
});

test('Game Asset routes foreground, model weights, sampling and decoding for each geometry backend', () => {
  const stages = [
    ['Removing the reference background with BiRefNet', 8, '193'],
    ['Extracting DINOv3 image features', 14, '15'],
    ['Sampling the sparse structure (1/12)', 22, '3'],
    ['Decoding the sparse structure', 29, '119'],
    ['Sampling the first shape latent (4/20)', 33, '18'],
    ['Subdividing the shape latent with the VAE', 40, '94'],
    ['Sampling the high-resolution shape latent (4/20)', 43, '23'],
    ['Decoding the high-resolution surface', 51, 'decode'],
  ];
  for (const [backend, checkpoint] of [['pixal3d', '319'], ['trellis2', '40']]) {
    const settings = {...game, geometry_backend: backend};
    for (const [stage, progress, node] of stages) {
      assert.equal(activeNode(settings, stage, progress), node, `${backend}: ${stage}`);
    }
    for (const name of ['structure_model', 'img2shape_512', 'img2shape']) {
      assert.equal(activeNode(settings, `Loading native ${name} weights`, 30), checkpoint);
    }
  }
  assert.equal(activeNode(game, 'Estimating the reference camera with MoGe-2', 12), '56');
  const olderSettings = {...game, workflow_options: {'316': {value: false}}};
  assert.equal(activeNode(olderSettings, 'Loading native structure_model weights', 20), '319');
});

test('Game Asset distinguishes reconstruction, closure, baking and welding by operation', () => {
  const stages = [
    ['Reconstructing the mesh with QuadDC', 55, '325'],
    ['Filtering inner faces with QuadDC (5/21 batches complete, about 2 min 25 s remaining)', 55, '325'],
    ['Closing the mesh with WTiVo', 61, '327'],
    ['WTiVo · Tetrahedralization · 8m 42s elapsed · 40m limit', 61, '327'],
    ['Reducing the dense donor with LODTailor', 67, '328'],
    ['Preparing high- and low-poly meshes with LODTailor', 67, '328'],
    ['Reducing the game mesh with LODTailor', 70, '335'],
    ['Preparing the UV layout', 74, '337'],
    ['Smoothing the unwrapped mesh normals', 76, '338'],
    ['Baking the normal map', 78, '341'],
    ['Baking the surface maps', 78, '341'],
    ['Merging vertices on the textured mesh', 81, '342'],
    ['Merging the textured Character 05 surface with WTiVo', 81, '342'],
  ];
  for (const [stage, progress, node] of stages) {
    assert.equal(activeNode(game, stage, progress), node, stage);
  }
  assert.equal(activeNode(game, 'Skipping surface map baking', 78), undefined);
  assert.equal(activeNode(game, 'Writing the Studio GLB', 98), 'export');
});

test('Game Asset routes each UltraTex milestone at 84% and maps saved timing labels consistently', () => {
  const stages = [
    ['Starting the UltraTex runtime', '354'],
    ['Verifying six pinned UltraTex checkpoints', '354'],
    ['Loading native UltraTex reference and six-view camera rigs', '375'],
    ['Loading the UltraTex text encoder', '356'],
    ['Encoding the UltraTex text prompts', '356'],
    ['Loading the UltraTex VAE', '355'],
    ['Loading the UltraTex albedo diffusion model', '354'],
    ['Preparing albedo at 0 degrees', '358'],
    ['albedo 0 degrees, step 1/6', '358'],
    ['Loading the UltraTex mr diffusion model', '354'],
    ['Preparing mr at 45 degrees', '364'],
    ['mr 45 degrees, step 1/6', '364'],
    ['Baking the 2048px UltraTex albedo and material maps', '377'],
    ['Assembling the UltraTex material', '384'],
  ];
  for (const [stage, node] of stages) assert.equal(activeNode(game, stage, 84), node, stage);
  assert.equal(activeNode(game, 'UltraTex memory estimate 2000 MiB, available 8000 MiB', 84), '387');

  const timed = stages.filter(([stage]) => !stage.includes(', step '));
  const job = {state: 'running', settings: game, stage_timings: {
    version: 1, elapsed_s: timed.length,
    entries: timed.map(([stage], index) => ({stage, start_s: index, progress: 84,
      duration_s: index === timed.length - 1 ? null : 1})),
  }};
  assert.deepEqual(runTimings(job).entries.map(entry => entry.node), timed.map(([, node]) => node));
  assert.equal(runTimings(job).entries.at(-1).state, 'running');
});
