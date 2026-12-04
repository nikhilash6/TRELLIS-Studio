import assert from 'node:assert/strict';
import test from 'node:test';
import * as THREE from 'three';
import {createSculptRaycast} from '../web/sculpt-raycast.js';

test('hierarchy matches Three on irregular surfaces and refits moved vertices', async () => {
  const source = new THREE.SphereGeometry(1, 73, 51), p = source.attributes.position.array.slice(), indices = new Uint32Array(source.index.array);
  let state = 12345;
  const random = () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 2 ** 32; };
  for (let vertex = 0; vertex < p.length / 3; vertex++) {
    const scale = .95 + random() * .1;
    for (let axis = 0; axis < 3; axis++) p[vertex * 3 + axis] *= scale;
  }
  const hierarchy = await createSculptRaycast(p, indices), geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(p, 3)); geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  const mesh = new THREE.Mesh(geometry, new THREE.MeshBasicMaterial()), ray = new THREE.Raycaster();
  function compare() {
    let tested = 0;
    for (let i = 0; i < 80; i++) {
      const origin = new THREE.Vector3(random() - .5, random() - .5, random() - .5).normalize().multiplyScalar(3);
      const target = new THREE.Vector3((random() - .5) * 2.6, (random() - .5) * 2.6, (random() - .5) * 2.6);
      const direction = target.sub(origin).normalize(); ray.set(origin, direction);
      const expected = ray.intersectObject(mesh)[0], actual = hierarchy.intersect(origin.toArray(), direction.toArray());
      assert.equal(!!actual, !!expected);
      if (actual) { assert(Math.abs(actual.distance - expected.distance) < 1e-8); tested += actual.trianglesTested; }
    }
    assert(tested < indices.length / 3 * 20, 'rays should visit a fraction of triangles');
  }
  compare();
  const changed = [];
  for (let face = 0; face < indices.length / 3; face++) {
    let touched = false;
    for (let corner = 0; corner < 3; corner++) if (p[indices[face * 3 + corner] * 3] > .7) touched = true;
    if (touched) changed.push(face);
  }
  for (let vertex = 0; vertex < p.length / 3; vertex++) if (p[vertex * 3] > .7) p[vertex * 3] += .8;
  hierarchy.refit(changed); geometry.computeBoundingSphere(); compare();
  hierarchy.refit(); compare();
  hierarchy.dispose(); assert.equal(hierarchy.intersect([0, 0, 3], [0, 0, -1]), null);
  source.dispose(); geometry.dispose(); mesh.material.dispose();
});

test('parallel slabs, back faces, coincident centroids and nearest hit', async () => {
  const p = new Float32Array([-1, -1, 0, 1, -1, 0, 0, 1, 0, -1, -1, -1, 1, -1, -1, 0, 1, -1]);
  const indices = new Uint32Array(150 * 3);
  for (let face = 0; face < 150; face++) indices.set(face % 2 ? [0, 1, 2] : [3, 4, 5], face * 3);
  const tree = await createSculptRaycast(p, indices);
  assert.equal(tree.intersect([0, 0, 2], [0, 0, -1]).distance, 2);
  assert.equal(tree.intersect([5, 0, 2], [0, 0, -1]), null);
  assert.equal(tree.intersect([0, 0, -2], [0, 0, 1]), null);
  assert.equal(tree.intersect([0, 0, -2], [0, 0, 1], {backfaces: true}).distance, 1);
  tree.dispose();
});

test('aborted hierarchy construction returns control without an active index', async () => {
  const controller = new AbortController(); controller.abort();
  await assert.rejects(createSculptRaycast(new Float32Array(9), new Uint32Array([0, 1, 2]), {signal: controller.signal}), {name: 'AbortError'});
});
