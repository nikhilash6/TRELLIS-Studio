import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import {createSculptTangents} from '../web/sculpt-tangents.js';
const values = buffer => Array.from(buffer, value => value === 0 ? 0 : value);

test('cached local tangents equal Three after edits and restoration across mirrored UV seams', async () => {
  const geometry = new THREE.TorusGeometry(1, .25, 17, 21), positions = geometry.attributes.position.array, uv = geometry.attributes.uv.array;
  const indices = new Uint32Array(geometry.index.array);
  for (let vertex = 0; vertex < positions.length / 3; vertex++) uv[vertex * 2] *= -1;
  geometry.computeTangents();
  const target = geometry.attributes.tangent.array.slice(), engine = await createSculptTangents(positions, indices, uv);
  for (let vertex = 0; vertex < positions.length / 3; vertex++) if (positions[vertex * 3 + 1] > .4) positions[vertex * 3] += .1;
  geometry.computeVertexNormals(); geometry.computeTangents();
  engine.update(geometry.attributes.normal.array, target, new Uint32Array(Array.from({length: indices.length / 3}, (_, i) => i)), new Uint32Array());
  for (let i = 0; i < target.length; i++) assert(Math.abs(target[i] - geometry.attributes.tangent.array[i]) < 1e-6, `tangent ${i}`);
  // A local face edit plus its neighbouring normals should not touch unrelated vertices.
  const before = target.slice(), beforePositions = positions.slice(); positions[indices[150] * 3] += .001;
  const faces = [];
  for (let face = 0; face < indices.length / 3; face++) if (indices.subarray(face * 3, face * 3 + 3).includes(indices[150])) faces.push(face);
  const normalVertices = new Uint32Array([...new Set(faces.flatMap(face => [...indices.subarray(face * 3, face * 3 + 3)]))]);
  geometry.computeVertexNormals(); geometry.computeTangents();
  const changed = engine.update(geometry.attributes.normal.array, target, faces, normalVertices), changedSet = new Set(changed);
  for (let vertex = 0; vertex < positions.length / 3; vertex++) for (let axis = 0; axis < 4; axis++) {
    const i = vertex * 4 + axis;
    assert(Math.abs(target[i] - geometry.attributes.tangent.array[i]) < 1e-6);
    if (!changedSet.has(vertex)) assert.equal(target[i], before[i]);
  }
  positions.set(beforePositions); geometry.computeVertexNormals(); geometry.computeTangents();
  engine.update(geometry.attributes.normal.array, target, faces, new Uint32Array(Array.from({length: positions.length / 3}, (_, i) => i)));
  for (let i = 0; i < target.length; i++) assert(Math.abs(target[i] - geometry.attributes.tangent.array[i]) < 1e-6, `restored tangent ${i}`);
  geometry.dispose();
});

test('normal-only switches use cached derivatives without rescanning positions', async () => {
  const geometry = new THREE.TorusGeometry(1, .25, 13, 17), positions = geometry.attributes.position.array;
  let reads = 0;
  const monitored = new Proxy(positions, {get(target, key) { if (typeof key === 'string' && /^\d+$/.test(key)) reads++; return Reflect.get(target, key, target); }});
  const engine = await createSculptTangents(monitored, new Uint32Array(geometry.index.array), geometry.attributes.uv.array);
  const all = new Uint32Array(Array.from({length: positions.length / 3}, (_, i) => i)), target = new Float32Array(all.length * 4);
  for (let i = 0; i < all.length; i++) { geometry.attributes.normal.setXYZ(i, 0, 0, 1); }
  geometry.computeTangents(); reads = 0;
  engine.update(geometry.attributes.normal.array, target, new Uint32Array(), all);
  assert.equal(reads, 0, 'changing authored normals must not scan triangle positions');
  for (let i = 0; i < target.length; i++) assert(Math.abs(target[i] - geometry.attributes.tangent.array[i]) < 1e-6, `normal-only tangent ${i}`);
  geometry.dispose();
});

test('degenerate UVs and isolated vertices use the save validator orthogonal fallback', async () => {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0, 2, 2, 2]);
  const normals = new Float32Array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0]);
  const engine = await createSculptTangents(positions, new Uint32Array([0, 1, 2]), new Float32Array(8));
  const target = new Float32Array(16);
  engine.update(normals, target, [], [0, 1, 2, 3]);
  assert.deepEqual(values(target), [0, 1, 0, 1, 0, 0, 1, 1, 0, 0, -1, 1, 1, 0, 0, 1]);
});

test('tiny UV determinants and tiny projected tangents follow backend thresholds and handedness', async () => {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), indices = new Uint32Array([0, 1, 2]);
  const normals = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), all = [0, 1, 2];
  for (const [determinant, expected] of [[1e-21, [0, 1, 0, 1]], [-1e-21, [0, 1, 0, 1]], [1e-19, [1, 0, 0, 1]], [-1e-19, [1, 0, 0, -1]]]) {
    const engine = await createSculptTangents(positions, indices, new Float32Array([0, 0, 1, 0, 0, determinant])), target = new Float32Array(12);
    engine.update(normals, target, [], all);
    for (const vertex of all) assert.deepEqual(values(target.subarray(vertex * 4, vertex * 4 + 4)), expected);
  }
  positions[4] = 1e-22;
  for (const vertex of all) normals.set([1, 0, 0], vertex * 3);
  const engine = await createSculptTangents(positions, indices, new Float32Array([0, 0, 1, 0, 0, 1])), target = new Float32Array(12);
  engine.update(normals, target, [], all);
  for (const vertex of all) assert.deepEqual(values(target.subarray(vertex * 4, vertex * 4 + 4)), [0, 0, 1, -1]);
});

test('cancelled material preparation fails before creating a tangent cache', async () => {
  const controller = new AbortController(); controller.abort();
  await assert.rejects(createSculptTangents(new Float32Array(9), new Uint32Array([0, 1, 2]), new Float32Array(6), {signal: controller.signal}), {name: 'AbortError'});
});

test('cancellation is also checked after derivative preparation has started', async () => {
  let positionReads = 0;
  const positions = new Proxy(new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), {
    get(target, key) { if (typeof key === 'string' && /^\d+$/.test(key)) positionReads++; return Reflect.get(target, key, target); },
  });
  const signal = {throwIfAborted() { if (positionReads) throw new DOMException('Cancelled preparation', 'AbortError'); }};
  await assert.rejects(createSculptTangents(positions, new Uint32Array([0, 1, 2]), new Float32Array([0, 0, 1, 0, 0, 1]), {signal}), {name: 'AbortError'});
  assert(positionReads > 0);
});
