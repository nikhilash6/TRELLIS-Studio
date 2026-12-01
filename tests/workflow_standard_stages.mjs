import assert from 'node:assert/strict';
import {test} from 'node:test';
import {standardWorkflowDefinition} from '../web/standard-workflow-graph.js';
import {runningNode, runTimings} from '../web/workflow-run.js';
import {timingTotals} from '../web/workflow-timings.js';
import {workflowTopology} from '../web/workflow-topology.js';

const activeNode = (settings, stage) => runningNode({settings, stage, state: 'running', progress: 84});

test('standard TRELLIS.2 separates image preparation, loading, decoding and Figure Master finishing', () => {
  // Standard TRELLIS.2 saves no engine key. Personal copies retain their base preset.
  const settings = {preset: 'figure_master', profile: {id: 'user_figure_fixture'}};
  const stages = [
    ['Preparing image', 'reference'], ['Loading model weights', 'weights'],
    ['Analysing image', 'reference'], ['Building volume', 'structure'],
    ['Generating geometry', 'shape'], ['Generating materials', 'texture'],
    ['Extracting mesh', 'shape'], ['Saving reusable finishing source', 'finish'],
    ['Finishing mesh and baking textures', 'finish'], ['Reconstructing the surface with QuadDC 1024', 'finish'],
    ['Reducing the QuadDC surface and closing holes with MeshLib', 'finish'],
    ['Unwrapping the surface and baking native materials', 'uv'],
    ['Generating six geometry-guided texture views', 'texture'], ['Finalizing model', 'export'],
  ];
  const definition = standardWorkflowDefinition(settings.preset, []);
  const {nodes} = workflowTopology(definition.stages, definition.topology);
  for (const [label, expected] of stages) {
    const node = activeNode(settings, label);
    assert.equal(node, expected, label);
    assert.ok(nodes.has(node), label);
  }
  assert.ok(!activeNode(settings, 'Building Pixal3D volume'));
  assert.ok(!activeNode(settings, 'Reconstructing the unknown stage'));
});

for (const [viewMode, prepare] of [
  ['single', 'Estimating a single camera with MoGe-2'],
  ['multi', 'Preparing Pixal3D reference views'],
]) {
  test(`standard Pixal3D ${viewMode} counts reference, geometry, UV and material intervals separately`, () => {
    const single = viewMode === 'single';
    const settings = {preset: 'high_detail', engine: 'pixal3d', view_mode: viewMode,
      texture_method: single ? 'ultratex' : 'trellis', profile: {id: 'user_props_fixture'}};
    const finalizeSurface = single ? [
      ['Unwrapping decoded mesh and baking native materials', 'uv', 23],
      ['Preparing the fixed surface for UltraTex', 'texture', 29],
      ['Generating six UltraTex albedo views', 'texture', 31],
      ['Generating six UltraTex material views', 'texture', 37],
      ['Baking UltraTex materials onto the existing UVs', 'texture', 41],
    ] : [
      ['Saving reusable finishing source', 'finish', 19],
      ['Finishing mesh and baking textures', 'finish', 23],
    ];
    const stages = [
      ['Starting generation', undefined, 1],
      [prepare, 'reference', 3], ['Encoding Pixal3D reference views', 'reference', 5],
      ['Loading Pixal3D model', 'pixal3d', 7], ['Building Pixal3D volume', 'pixal3d', 11],
      ['Reconstructing Pixal3D geometry', 'pixal3d', 13],
      ['Generating Pixal3D materials', 'texture', 17], ...finalizeSurface,
      ['Finalizing model', 'export', null],
    ];
    const definition = standardWorkflowDefinition(settings.preset, []);
    const {nodes} = workflowTopology(definition.stages, definition.topology);
    let start = 0;
    const entries = stages.map(([stage, expected, duration_s]) => {
      const node = activeNode(settings, stage);
      assert.equal(node, expected, stage);
      if (node) assert.ok(nodes.has(node), stage);
      const entry = {stage, start_s: start, duration_s, progress: 84};
      start += duration_s ?? 0;
      return entry;
    });
    const {entries: mapped, elapsed} = runTimings({settings, state: 'running',
      stage_timings: {version: 1, elapsed_s: start + 2, entries}});
    assert.deepEqual(mapped.map(entry => entry.node), stages.map(([, expected]) => expected));
    assert.deepEqual([...timingTotals(mapped, elapsed, entry => entry.node)], [
      ['reference', {seconds: 8, state: 'done'}], ['pixal3d', {seconds: 31, state: 'done'}],
      ['texture', {seconds: single ? 155 : 17, state: 'done'}],
      single ? ['uv', {seconds: 23, state: 'done'}] : ['finish', {seconds: 42, state: 'done'}],
      ['export', {seconds: 2, state: 'running'}],
    ]);
    assert.ok(!activeNode(settings, 'Loading model weights'));
    assert.ok(!activeNode(settings, 'Generating geometry'));
  });
}
