import assert from 'node:assert/strict';
import test from 'node:test';
import {BufferAttribute} from 'three';
import {queueSculptUpload} from '../web/sculpt-upload.js';

test('all edits before a render remain in the pending GPU ranges', () => {
  const attribute = new BufferAttribute(new Float32Array(300), 3);
  queueSculptUpload(attribute, new Uint32Array([1, 2]));
  queueSculptUpload(attribute, new Uint32Array([70, 71]));
  assert.deepEqual(attribute.updateRanges, [{start: 3, count: 6}, {start: 210, count: 6}]);
  attribute.onUploadCallback();
  queueSculptUpload(attribute, new Uint32Array([9]));
  assert.deepEqual(attribute.updateRanges, [{start: 27, count: 3}]);
});

test('a pending full upload cannot be narrowed by a later local dab', () => {
  const attribute = new BufferAttribute(new Float32Array(300), 3); let callbacks = 0;
  attribute.onUpload(() => callbacks++);
  queueSculptUpload(attribute);
  queueSculptUpload(attribute, new Uint32Array([70]));
  assert.deepEqual(attribute.updateRanges, []);
  attribute.onUploadCallback(); assert.equal(callbacks, 1);
  queueSculptUpload(attribute, new Uint32Array([5]));
  assert.deepEqual(attribute.updateRanges, [{start: 15, count: 3}]);
  queueSculptUpload(attribute, new Uint32Array(Array.from({length: 50}, (_, i) => i)));
  assert.deepEqual(attribute.updateRanges, []);
});
