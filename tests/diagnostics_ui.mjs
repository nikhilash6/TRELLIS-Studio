import assert from 'node:assert/strict';
import test from 'node:test';
import {diagnosticThinness, generationSupportDownload} from '../web/diagnostics.js';

test('the first recorded thin stage is identified without inventing a missing decoded stage', () => {
  const report={geometry_stages:[
    {stage:'textured',near_planar:true,min_to_max_extent:.002225},
    {stage:'first_repair',near_planar:true,min_to_max_extent:.002174},
  ]};
  assert.deepEqual(diagnosticThinness(report), {stage:'First repair',ratio:.002174});
});

test('an earlier volumetric measurement stays distinct from a later thin handoff', () => {
  const report={geometry_stages:[
    {stage:'decoded',near_planar:false,min_to_max_extent:.22},
    {stage:'first_repair',near_planar:true,min_to_max_extent:.0022},
  ]};
  assert.equal(diagnosticThinness(report).stage, 'First repair');
  assert.equal(diagnosticThinness({geometry_stages:[report.geometry_stages[0]]}), null);
});

test('historical thinness uses the measured final report and does not mislabel line-like objects', () => {
  const report={issues:[{code:'thin_extent',severity:'info'}],summary:{dimensions_m:[1,1,.002225]}};
  assert.deepEqual(diagnosticThinness(report),{stage:null,ratio:.002225});
  assert.equal(diagnosticThinness({...report,summary:{dimensions_m:[1,.001,.001]}}),null);
  assert.equal(diagnosticThinness({...report,summary:{dimensions_m:[0,0,0]}}),null);
  assert.equal(diagnosticThinness({...report,summary:{dimensions_m:[1,1,NaN]}}),null);
  assert.equal(diagnosticThinness({summary:report.summary}),null);
});

test('malformed stage values never masquerade as measured thin geometry', () => {
  for(const stage of [
    {stage:'decoded',near_planar:true,min_to_max_extent:NaN},
    {stage:'decoded',near_planar:true,min_to_max_extent:-1},
    {stage:'decoded',near_planar:true,min_to_max_extent:'0.001'},
    {stage:'decoded',near_planar:false,min_to_max_extent:.001},
    {stage:'unrecorded',near_planar:true,min_to_max_extent:.001},
  ])assert.equal(diagnosticThinness({geometry_stages:[stage]}),null);
});

test('support downloads are opt-in and bound to the selected job endpoint', () => {
  const id='a'.repeat(32);
  for(const url of [`/api/jobs/${id}/support`,`/api/v1/models/${id}/support`]){
    assert.equal(generationSupportDownload({id,generation_support:{available:true,url}}),url);
    assert.equal(generationSupportDownload({id,generation_support:{available:false,url}}),null);
  }
  for(const url of ['/api/jobs/other/support','https://example.test/support','javascript:alert(1)',`/api/jobs/${id}/support?token=private`]){
    assert.equal(generationSupportDownload({id,generation_support:{available:true,url}}),null);
  }
  assert.equal(generationSupportDownload({id}),null);
});
