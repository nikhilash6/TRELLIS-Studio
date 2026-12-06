import assert from 'node:assert/strict';
import test from 'node:test';
import {generationVisuals} from '../web/workflow-visuals.js';

const nativeJob = extra => ({id:'saved-job', state:'running', progress:42,
  settings:{workflow_id:'high_detail_native', view_mode:'single'}, ...extra});

test('native High Detail exposes the exact saved foreground and model input beside the original', () => {
  const visuals=generationVisuals(nativeJob({workflow_previews:[
    {stage:'reference', file:'workflow-reference-cutout.png', group:'Foreground cutout', label:'Foreground cutout'},
    {stage:'reference', file:'workflow-reference-conditioning.png', group:'Model input', label:'Model input'},
    {stage:'17', file:'workflow-decoded-surface.png', group:'Geometry', label:'Decoded geometry'},
  ]}));
  assert.deepEqual(visuals.reference.groups.map(group=>group.label), ['Original','Foreground cutout','Model input']);
  assert.equal(visuals.reference.groups[0].images[0].url, '/api/jobs/saved-job/files/input.png');
  assert.equal(visuals.reference.groups[1].images[0].url, '/api/jobs/saved-job/files/workflow-reference-cutout.png');
  assert.equal(visuals.reference.groups[2].images[0].url, '/api/jobs/saved-job/files/workflow-reference-conditioning.png');
  assert.equal(visuals['17'].groups[0].images[0].url, '/api/jobs/saved-job/files/workflow-decoded-surface.png');
});

test('completed historical High Detail jobs do not invent prepared inputs or raw geometry', () => {
  const visuals=generationVisuals(nativeJob({state:'done', progress:100}));
  assert.deepEqual(visuals.reference.groups.map(group=>group.label), ['Original']);
  assert.equal(visuals['17'], undefined);
});

test('partial preparation shows only the handoff actually saved, including after failure', () => {
  const visuals=generationVisuals(nativeJob({state:'error', workflow_previews:[
    {stage:'reference', file:'workflow-reference-cutout.png', group:'Foreground cutout', label:'Foreground cutout'},
  ]}));
  assert.deepEqual(visuals.reference.groups.map(group=>group.label), ['Original','Foreground cutout']);
  assert.equal(visuals['17'], undefined);
});

test('a measured thin decoded mesh gets an advisory even when no historical image exists', () => {
  const visuals=generationVisuals(nativeJob({state:'error',geometry_stages:[
    {stage:'decoded',near_planar:true,min_to_max_extent:.002225},
    {stage:'first_repair',near_planar:false,min_to_max_extent:.22},
  ]}));
  assert.deepEqual(visuals['17'].groups,[]);
  assert.match(visuals['17'].notice,/0\.223%/);
  assert.match(visuals['17'].notice,/may be intentional/);
  assert.equal(visuals['14'],undefined);
});

test('preview manifests cannot expose traversal paths, remote images or unsupported stages', () => {
  const visuals=generationVisuals(nativeJob({workflow_previews:[
    {stage:'reference', file:'../input.png'},
    {stage:'reference', file:'https://example.test/workflow-reference-cutout.png'},
    {stage:'17', file:'workflow-decoded-surface.png?private=value'},
    {stage:'unknown', file:'workflow-decoded-surface.png'},
    {stage:'reference', file:'settings.json'},
  ]}));
  assert.deepEqual(Object.keys(visuals), ['reference']);
  assert.equal(visuals.reference.groups.length, 1);
});

test('original multiview slots stay distinct when prepared native handoffs become available', () => {
  const visuals=generationVisuals(nativeJob({settings:{workflow_id:'high_detail_native',view_mode:'multi',
    views:[{role:'front',azimuth:0},{role:'back',azimuth:180}]},workflow_previews:[
    {stage:'reference',file:'workflow-reference-conditioning.png',group:'Model input',label:'Front model input'},
  ]}));
  assert.deepEqual(visuals.reference.groups[0].images.map(image=>image.label), ['Front · 0°','Back · 180°']);
  assert.deepEqual(visuals.reference.groups[0].images.map(image=>image.url), ['/api/jobs/saved-job/files/input.png','/api/jobs/saved-job/files/input-back.png']);
  assert.equal(visuals.reference.groups.find(group=>group.label==='Model input').images.length, 1);
});
