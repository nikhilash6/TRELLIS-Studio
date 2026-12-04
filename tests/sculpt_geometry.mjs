import assert from 'node:assert/strict';
import test from 'node:test';
import {createSculptGeometry, createSculptGeometryAsync, SCULPT_MAX_VERTICES, SCULPT_MAX_TRIANGLES} from '../web/sculpt-geometry.js';

const near = (actual, expected, tolerance = 1e-6) => assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} != ${expected}`);
const at = (positions, vertex) => Array.from(positions.subarray(vertex * 3, vertex * 3 + 3));
const bytes = array => Buffer.from(array.buffer, array.byteOffset, array.byteLength);

function grid(size = 5, height = () => 0) {
  const positions = [], indices = [], normals = [];
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    positions.push(x - (size - 1) / 2, y - (size - 1) / 2, height(x, y)); normals.push(0, 0, 1);
  }
  for (let y = 0; y < size - 1; y++) for (let x = 0; x < size - 1; x++) {
    const a = y * size + x, b = a + 1, d = a + size, c = d + 1;
    indices.push(a, b, d, b, c, d);
  }
  return {positions: Float32Array.from(positions), indices: Uint32Array.from(indices), normals: Float32Array.from(normals)};
}
function splitTriangles(mesh) {
  return {
    positions: Float32Array.from(Array.from(mesh.indices).flatMap(vertex => at(mesh.positions, vertex))),
    normals: Float32Array.from(Array.from(mesh.indices).flatMap(vertex => at(mesh.normals, vertex))),
    indices: Uint32Array.from(mesh.indices, (_, index) => index),
  };
}
function start(mesh, tool, overrides = {}) {
  mesh.beginStroke({tool, point: [0, 0, 0], viewDirection: [0, 0, 1], radius: .75, strength: 1, ...overrides});
}
function dab(mesh, tool, options = {}, input = {}) {
  start(mesh, tool, options); const result = mesh.stroke(input); mesh.endStroke(); return result;
}
function cube() {
  const positions = [], normals = [], indices = [];
  const faces = [
    [[1, 0, 0], [[1, -1, -1], [1, 1, -1], [1, 1, 1], [1, -1, 1]]],
    [[-1, 0, 0], [[-1, 1, -1], [-1, -1, -1], [-1, -1, 1], [-1, 1, 1]]],
    [[0, 1, 0], [[1, 1, -1], [-1, 1, -1], [-1, 1, 1], [1, 1, 1]]],
    [[0, -1, 0], [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]]],
    [[0, 0, 1], [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]]],
    [[0, 0, -1], [[-1, 1, -1], [1, 1, -1], [1, -1, -1], [-1, -1, -1]]],
  ];
  for (const [normal, corners] of faces) {
    const offset = positions.length / 3;
    positions.push(...corners.flat()); normals.push(...corners.flatMap(() => normal));
    indices.push(offset, offset + 1, offset + 2, offset, offset + 2, offset + 3);
  }
  return {positions: Float32Array.from(positions), normals: Float32Array.from(normals), indices: Uint32Array.from(indices)};
}

test('buffers are owned copies, order stays fixed, and exports are independent Float32 data', () => {
  const source = grid(), original = source.positions.slice(), originalNormals = source.normals.slice(), indices = source.indices.slice();
  const mesh = createSculptGeometry(source);
  source.positions.fill(99); source.normals.fill(-1); source.indices.fill(0);
  assert.deepEqual(mesh.positions(), original);
  assert.deepEqual(mesh.computeNormals(), originalNormals);
  const output = mesh.exportPositions(); assert.ok(output instanceof Float32Array); output.fill(8);
  assert.deepEqual(mesh.positions(), original);
  assert.equal(mesh.stats().triangleCount, indices.length / 3);
  assert.equal(mesh.dirty, false);
});

test('Inflate/Deflate affect only the brushed interior vertex, in the geometric normal direction', () => {
  const source = grid();
  for (const [tool, sign] of [['inflate', 1], ['deflate', -1]]) {
    const mesh = createSculptGeometry(source), result = dab(mesh, tool);
    assert.equal(result.affectedVertices, 1); assert.equal(result.changed, true);
    near(mesh.positions()[12 * 3 + 2], sign * .075);
    for (let vertex = 0; vertex < 25; vertex++) if (vertex !== 12) assert.deepEqual(at(mesh.positions(), vertex), at(source.positions, vertex));
  }
  assert.equal(source.positions[12 * 3 + 2], 0);
});

test('Smooth averages the original dab neighborhood simultaneously and reduces a local peak', () => {
  const source = grid(5, (x, y) => x === 2 && y === 2 ? .8 : 0), mesh = createSculptGeometry(source);
  dab(mesh, 'smooth', {point: [0, 0, .8]});
  near(mesh.positions()[12 * 3 + 2], .4);
  for (let vertex = 0; vertex < 25; vertex++) if (vertex !== 12) assert.deepEqual(at(mesh.positions(), vertex), at(source.positions, vertex));
});

test('welded topology protects actual boundaries and permits an explicit boundary override', () => {
  const source = grid(), mesh = createSculptGeometry(source);
  assert.equal(dab(mesh, 'inflate', {point: [-2, -2, 0], radius: .2}).changed, false);
  assert.deepEqual(mesh.positions(), source.positions);
  assert.equal(dab(mesh, 'inflate', {point: [-2, -2, 0], radius: .2, protectBoundary: false}).changed, true);
  near(mesh.positions()[2], .02);
});

test('front-face protection excludes the reverse layer without confusing it with the brush radius', () => {
  const front = grid(), back = grid();
  for (let index = 2; index < back.positions.length; index += 3) back.positions[index] = -.2;
  const reverse = Array.from(back.indices); for (let index = 0; index < reverse.length; index += 3) [reverse[index + 1], reverse[index + 2]] = [reverse[index + 2], reverse[index + 1]];
  const mesh = createSculptGeometry({positions: Float32Array.from([...front.positions, ...back.positions]),
    indices: Uint32Array.from([...front.indices, ...reverse.map(value => value + 25)])});
  const result = dab(mesh, 'inflate'); assert.equal(result.affectedVertices, 1);
  near(mesh.positions()[12 * 3 + 2], .075); near(mesh.positions()[(25 + 12) * 3 + 2], -.2);
  const opposite = createSculptGeometry(front);
  assert.equal(dab(opposite, 'inflate', {viewDirection: [0, 0, -1]}).changed, false);
  assert.equal(dab(opposite, 'inflate', {viewDirection: [0, 0, -1], frontFacesOnly: false}).changed, true);
});

test('all originally coincident UV vertices move together and do not become false boundaries', () => {
  const source = splitTriangles(grid()), mesh = createSculptGeometry(source);
  const aliases = Array.from(source.indices).filter(vertex => at(source.positions, vertex).every(value => value === 0));
  assert.ok(aliases.length > 1); assert.equal(mesh.stats().groupCount, 25);
  const result = dab(mesh, 'inflate'); assert.equal(result.affectedVertices, aliases.length);
  for (const vertex of aliases) assert.deepEqual(at(mesh.positions(), vertex), at(mesh.positions(), aliases[0]));
  near(mesh.positions()[aliases[0] * 3 + 2], .075);
  assert.equal(mesh.stats().historyBytes, 28, 'History stores one geometric seam group, not every UV duplicate.');
  assert.ok(mesh.undo()); assert.deepEqual(bytes(mesh.positions()), bytes(source.positions));
});

test('normal recomputation shares UV seams while preserving original hard edges', () => {
  const source = splitTriangles(grid()), mesh = createSculptGeometry(source); dab(mesh, 'inflate');
  const output = mesh.computeNormals(), groups = new Map();
  for (let vertex = 0; vertex < source.positions.length / 3; vertex++) {
    const key = at(source.positions, vertex).join(',');
    if (groups.has(key)) assert.deepEqual(at(output, vertex), groups.get(key)); else groups.set(key, at(output, vertex));
    near(Math.hypot(...at(output, vertex)), 1);
  }
  const hard = cube(), sculpt = createSculptGeometry(hard);
  assert.equal(sculpt.stats().groupCount, 8); assert.equal(sculpt.stats().normalGroupCount, 24);
  const hit = [1, 1, 1];
  dab(sculpt, 'grab', {point: hit, viewDirection: [1, 1, 1], radius: .4}, {displacement: [0, 0, .2]});
  const normals = sculpt.computeNormals();
  const corner = Array.from({length: 24}, (_, index) => index).filter(index => at(hard.positions, index).every((value, axis) => value === hit[axis]));
  assert.equal(corner.length, 3);
  for (const vertex of corner) {
    const original = at(hard.normals, vertex), current = at(normals, vertex);
    assert.ok(current.reduce((sum, value, axis) => sum + value * original[axis], 0) > .9);
  }
  const [a, b] = corner.map(vertex => at(normals, vertex));
  assert.ok(a.reduce((sum, value, axis) => sum + value * b[axis], 0) < .7, 'A cube corner must not become one smooth UV normal.');
  assert.ok(sculpt.undo()); assert.deepEqual(sculpt.computeNormals(), hard.normals);
});

test('Grab uses total displacement from one frozen influence, and a return to the start is not an edit', () => {
  const source = grid(), mesh = createSculptGeometry(source); start(mesh, 'grab');
  mesh.stroke({displacement: [.2, 0, 0]}); mesh.stroke({point: [20, 20, 20], displacement: [.3, 0, 0]});
  near(mesh.positions()[36], .3); assert.equal(mesh.stats().undoCount, 0);
  mesh.stroke({displacement: [0, 0, 0]}); assert.equal(mesh.endStroke(), false);
  assert.equal(mesh.dirty, false); assert.equal(mesh.canUndo, false); assert.deepEqual(mesh.positions(), source.positions);
});

test('one multi-dab stroke has one exact undo/redo entry and an active stroke cannot undo history', () => {
  const source = grid(), mesh = createSculptGeometry(source); start(mesh, 'inflate');
  mesh.stroke(); mesh.stroke(); assert.equal(mesh.canUndo, false); assert.equal(mesh.undo(), false);
  assert.equal(mesh.endStroke(), true); const after = mesh.exportPositions();
  assert.equal(mesh.stats().undoCount, 1); assert.equal(mesh.canUndo, true);
  assert.equal(mesh.undo(), true); assert.deepEqual(bytes(mesh.positions()), bytes(source.positions));
  assert.equal(mesh.dirty, false); assert.equal(mesh.canRedo, true);
  assert.equal(mesh.redo(), true); assert.deepEqual(bytes(mesh.positions()), bytes(after));
});

test('cancel restores the current stroke only and preserves an existing redo chain', () => {
  const source = grid(), mesh = createSculptGeometry(source); dab(mesh, 'inflate'); const after = mesh.exportPositions(); mesh.undo();
  start(mesh, 'grab'); mesh.stroke({displacement: [.2, 0, 0]}); assert.equal(mesh.cancelStroke(), true);
  assert.deepEqual(mesh.positions(), source.positions); assert.equal(mesh.canRedo, true);
  mesh.redo(); assert.deepEqual(mesh.positions(), after);
  start(mesh, 'inflate'); mesh.stroke(); mesh.endStroke(); assert.equal(mesh.canRedo, false);
});

test('the spatial grid follows moved groups without merging new coincidences', () => {
  const base = grid(), source = {positions: Float32Array.from([...base.positions, .6, 0, .2, .7, 0, .2, .6, .1, .2]),
    normals: Float32Array.from([...base.normals, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
    indices: Uint32Array.from([...base.indices, 25, 26, 27])}, mesh = createSculptGeometry(source);
  // Coincidence with a separate component is valid. Collapsing an adjacent
  // triangle is now intentionally prevented by the surface safeguard.
  dab(mesh, 'grab', {}, {displacement: [.6, 0, .2]});
  assert.deepEqual(at(mesh.positions(), 12), at(mesh.positions(), 25));
  const result = dab(mesh, 'grab', {point: [.6, 0, .2], radius: .05, protectBoundary: false}, {displacement: [0, 0, .1]});
  assert.equal(result.affectedVertices, 2, 'The moved center must be found in its new grid cell.');
  mesh.undo(); mesh.undo(); assert.deepEqual(mesh.positions(), source.positions);
  assert.equal(mesh.stats().groupCount, 28);
});

test('the Float32 displacement cap is enforced even at large coordinate offsets', () => {
  for (const shift of [0, 1000000]) {
    const source = grid(); if (shift) for (let index = 0; index < source.positions.length; index++) source.positions[index] += shift;
    const mesh = createSculptGeometry(source);
    const result = dab(mesh, 'grab', {point: [shift, shift, shift]}, {displacement: [1000, 1000, 1000]});
    assert.ok(result.clampedVertices > 0);
    assert.ok(mesh.stats().maxDisplacement <= mesh.stats().displacementLimit);
    assert.ok(mesh.exportPositions().every(Number.isFinite));
  }
});

test('brush capacity failure is atomic and failed Grab admission does not leave a stroke open', () => {
  const source = grid(), mesh = createSculptGeometry({...source, maxBrushVertices: 1});
  start(mesh, 'inflate', {radius: 2}); assert.throws(() => mesh.stroke(), /too many vertices/);
  assert.deepEqual(mesh.positions(), source.positions); assert.equal(mesh.endStroke(), false);
  assert.throws(() => start(mesh, 'grab', {radius: 2}), /too many vertices/);
  start(mesh, 'inflate'); assert.equal(mesh.stroke().affectedVertices, 1); mesh.endStroke();
  start(mesh, 'inflate', {radius: 2});
  assert.throws(() => mesh.stroke(), error => error instanceof RangeError && error.code === 'SCULPT_BRUSH_CAPACITY');
  mesh.cancelStroke();
});

test('history evicts whole strokes within byte/count limits and an oversized stroke clears unsafe older history', () => {
  const source = grid(), mesh = createSculptGeometry({...source, historyBytes: 56});
  dab(mesh, 'inflate'); const first = mesh.exportPositions(); dab(mesh, 'inflate'); dab(mesh, 'inflate');
  assert.equal(mesh.stats().undoCount, 2); assert.equal(mesh.stats().historyBytes, 56);
  mesh.undo(); mesh.undo(); assert.equal(mesh.undo(), false); assert.deepEqual(mesh.positions(), first);
  assert.equal(mesh.stats().historyBytes, 56, 'Redo storage also counts towards the same byte limit.');
  dab(mesh, 'deflate'); assert.equal(mesh.stats().redoCount, 0); assert.equal(mesh.stats().historyBytes, 28);
  const small = createSculptGeometry({...source, historyBytes: 55, historyStrokes: 1});
  dab(small, 'inflate'); dab(small, 'grab', {point: [.5, 0, 0]}, {displacement: [0, 0, .1]});
  assert.equal(small.canUndo, false); assert.equal(small.stats().historyBytes, 0); assert.equal(small.stats().historyDropped, true);
  assert.equal(small.dirty, true); small.reset(); assert.deepEqual(small.positions(), source.positions);
  assert.equal(small.stats().historyDropped, false);
});

test('zero strength and zero displacement budgets are no-ops; signed-zero source bytes survive undo/reset', () => {
  const source = splitTriangles(grid());
  const center = Array.from(source.indices).find(vertex => at(source.positions, vertex).every(value => value === 0));
  source.positions[center * 3] = -0;
  const mesh = createSculptGeometry(source); assert.equal(dab(mesh, 'inflate', {strength: 0}).changed, false);
  const locked = createSculptGeometry({...source, maxDisplacement: 0}); assert.equal(dab(locked, 'inflate').changed, false);
  dab(mesh, 'inflate'); mesh.undo(); assert.deepEqual(bytes(mesh.positions()), bytes(source.positions));
  dab(mesh, 'inflate'); assert.equal(mesh.reset(), true); assert.deepEqual(bytes(mesh.positions()), bytes(source.positions));
  assert.equal(mesh.canUndo, false); assert.equal(mesh.canRedo, false);
});

test('large and empty brush queries remain bounded, and nonmanifold edges stay protected', () => {
  const source = grid(40), mesh = createSculptGeometry({...source, maxBrushVertices: 1600});
  dab(mesh, 'inflate', {radius: mesh.stats().sourceDiagonal * 2, protectBoundary: false});
  assert.ok(mesh.stats().lastQueryVisited <= mesh.stats().groupCount);
  assert.equal(dab(mesh, 'inflate', {point: [Number.MAX_VALUE, 0, 0]}).changed, false);
  assert.equal(mesh.stats().lastQueryVisited, 0);
  const positions = Float32Array.from([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, -1, 0]);
  const malformed = createSculptGeometry({positions, indices: Uint32Array.from([0, 1, 2, 1, 0, 3, 0, 1, 4])});
  assert.equal(dab(malformed, 'inflate', {point: [0, 0, 0], radius: .1, frontFacesOnly: false}).changed, false);
});

test('invalid buffers, excessive geometry, invalid options and disposed objects fail clearly', () => {
  const source = grid();
  assert.throws(() => createSculptGeometry({...source, maxVertices: 24}), /at most/);
  assert.throws(() => createSculptGeometry({...source, maxVertices: SCULPT_MAX_VERTICES + 1}), /range/);
  assert.throws(() => createSculptGeometry({positions: new Float32Array((SCULPT_MAX_VERTICES + 1) * 3), indices: Uint32Array.from([0, 1, 2])}), /at most/);
  assert.throws(() => createSculptGeometry({...source, indices: Uint32Array.from([0, 1, 999])}), /outside/);
  const bad = source.positions.slice(); bad[0] = NaN; assert.throws(() => createSculptGeometry({...source, positions: bad}), /finite/);
  assert.throws(() => createSculptGeometry({...source, normals: new Float32Array(2)}), /normals/);
  const mesh = createSculptGeometry(source);
  assert.throws(() => start(mesh, 'unsupported'), /Choose/);
  assert.throws(() => start(mesh, 'inflate', {radius: 0}), /radius/);
  assert.throws(() => start(mesh, 'inflate', {viewDirection: [0, 0, 0]}), /direction/);
  assert.throws(() => mesh.stroke(), /Begin/);
  start(mesh, 'grab'); assert.throws(() => mesh.stroke({displacement: [Infinity, 0, 0]}), /finite/); mesh.cancelStroke();
  mesh.dispose(); mesh.dispose(); assert.equal(mesh.canUndo, false); assert.equal(mesh.dirty, false);
  assert.throws(() => mesh.exportPositions(), /disposed/); assert.throws(() => mesh.stats(), /disposed/);
});

// Deliberately independent, small-mesh oracle: regroup source corners, accumulate
// every current triangle, and normalize once, without the engine's CSR/cache.
function referenceNormals(source, positions, dirty) {
  if (!dirty && source.normals) return source.normals.slice();
  const keys = [], sums = new Map(), fallback = new Map();
  for (let vertex = 0; vertex < positions.length / 3; vertex++) {
    const key = at(source.positions, vertex).join(',') + ':' + (source.normals ? at(source.normals, vertex).join(',') : '');
    keys.push(key); if (!sums.has(key)) { sums.set(key, [0, 0, 0]); fallback.set(key, source.normals ? at(source.normals, vertex) : [0, 0, 0]); }
  }
  for (let cursor = 0; cursor < source.indices.length; cursor += 3) {
    const ids = Array.from(source.indices.subarray(cursor, cursor + 3));
    const [a, b, c] = ids.map(vertex => at(positions, vertex));
    const u = b.map((value, axis) => value - a[axis]), v = c.map((value, axis) => value - a[axis]);
    const area = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    for (const vertex of ids) for (let axis = 0; axis < 3; axis++) sums.get(keys[vertex])[axis] += area[axis];
  }
  const result = new Float32Array(positions.length);
  for (let vertex = 0; vertex < keys.length; vertex++) {
    const sum = sums.get(keys[vertex]), length = Math.hypot(...sum);
    result.set(length ? sum.map(value => value / length) : fallback.get(keys[vertex]), vertex * 3);
  }
  return result;
}

test('incremental normals equal an independent full recomputation across long seam/hard-edge edit histories', () => {
  for (const source of [splitTriangles(grid(12, (x, y) => .1 * Math.sin(x) * Math.cos(y))), cube()]) {
    const mesh = createSculptGeometry(source), buffer = mesh.normals();
    const check = () => {
      assert.equal(mesh.computeNormals(), buffer, 'The GPU normal attribute keeps its buffer.');
      assert.deepEqual(buffer, referenceNormals(source, mesh.positions(), mesh.dirty));
    };
    check();
    for (let step = 0; step < 64; step++) {
      const tool = ['inflate', 'deflate', 'smooth', 'grab'][step % 4];
      const point = source.positions.length === 72 ? [1, 1, 1] : [(step % 3) - 1, (step % 5) * .3 - .6, 0];
      start(mesh, tool, {point, viewDirection: [1, 1, 3], radius: source.positions.length === 72 ? 1.5 : 2.2, strength: .15});
      for (let dab = 0; dab < 3; dab++) { mesh.stroke({displacement: [.002 * (dab + 1), 0, .003 * (dab + 1)]}); check(); }
      mesh.endStroke(); check();
      if (step % 3 === 0) { mesh.undo(); check(); mesh.redo(); check(); }
      if (step % 7 === 0) {
        const incremental = buffer.slice(); assert.equal(mesh.computeNormals({full: true}), buffer); assert.deepEqual(buffer, incremental);
      }
      if (step % 9 === 0) { start(mesh, 'inflate', {point, radius: 2, strength: .1}); mesh.stroke(); mesh.cancelStroke(); check(); }
    }
    mesh.reset(); check(); assert.deepEqual(buffer, source.normals);
  }
});

test('mutation/BVH views stay independent of normal dirtiness and only local normals change after the initial transition', () => {
  const source = grid(30, (x, y) => .02 * Math.sin(x + y)), mesh = createSculptGeometry(source);
  const before = mesh.exportPositions(); dab(mesh, 'inflate', {point: [.5, .5, 0], radius: .8});
  const expectedVertices = [];
  for (let vertex = 0; vertex < before.length / 3; vertex++) if (at(before, vertex).some((value, axis) => value !== mesh.positions()[vertex * 3 + axis])) expectedVertices.push(vertex);
  assert.deepEqual(Array.from(mesh.updatedVertices()).sort((a, b) => a - b), expectedVertices);
  const affected = new Set(expectedVertices), expectedFaces = [];
  for (let face = 0; face < source.indices.length / 3; face++) if (source.indices.subarray(face * 3, face * 3 + 3).some(vertex => affected.has(vertex))) expectedFaces.push(face);
  const faces = mesh.updatedFaces().slice();
  assert.deepEqual(Array.from(faces).sort((a, b) => a - b), expectedFaces);
  mesh.computeNormals(); assert.deepEqual(mesh.updatedFaces(), faces);
  assert.equal(mesh.updatedNormalVertices().length, source.positions.length / 3, 'Authored normals enter geometric mode once.');
  dab(mesh, 'deflate', {point: [.5, .5, 0], radius: .8});
  mesh.computeNormals();
  assert.ok(mesh.stats().normalFacesUpdated > 0 && mesh.stats().normalFacesUpdated < source.indices.length / 6);
  assert.ok(mesh.updatedNormalVertices().length > 0 && mesh.updatedNormalVertices().length < source.positions.length / 12);
  assert.equal(new Set(mesh.updatedNormalVertices()).size, mesh.updatedNormalVertices().length);
  assert.deepEqual(mesh.normals(), referenceNormals(source, mesh.positions(), mesh.dirty));
  mesh.computeNormals(); assert.equal(mesh.updatedNormalVertices().length, 0); assert.equal(mesh.stats().normalFacesUpdated, 0);
  // Two mutations without a normal call retain their combined pending work.
  dab(mesh, 'inflate', {point: [2.5, 2.5, 0], radius: .8});
  dab(mesh, 'inflate', {point: [-2.5, -2.5, 0], radius: .8});
  mesh.computeNormals(); assert.deepEqual(mesh.normals(), referenceNormals(source, mesh.positions(), mesh.dirty));
  mesh.undo(); assert.ok(mesh.updatedFaces().length); mesh.computeNormals();
  mesh.redo(); assert.ok(mesh.updatedFaces().length); mesh.computeNormals();
  mesh.reset(); assert.ok(mesh.updatedFaces().length); mesh.computeNormals(); assert.deepEqual(mesh.normals(), source.normals);
});

test('the indexed displacement maximum stays exact when maxima shrink, strokes cancel, and history branches', () => {
  const source = grid(14), mesh = createSculptGeometry(source);
  function check() {
    let maximum = 0;
    for (let vertex = 0; vertex < source.positions.length / 3; vertex++) maximum = Math.max(maximum,
      Math.hypot(...at(mesh.positions(), vertex).map((value, axis) => value - source.positions[vertex * 3 + axis])));
    assert.equal(mesh.stats().maxDisplacement, maximum); assert.equal(mesh.dirty, maximum > 0);
  }
  for (let step = 0; step < 40; step++) {
    const point = [(step % 7) - 3.5, (step % 5) - 2.5, 0];
    dab(mesh, step % 2 ? 'deflate' : 'inflate', {point, radius: 1.5, strength: .6}); check();
    if (step % 3 === 0) { mesh.undo(); check(); mesh.redo(); check(); }
    if (step % 7 === 0) { start(mesh, 'grab', {point, radius: 2}); mesh.stroke({displacement: [.1, 0, .2]}); check(); mesh.cancelStroke(); check(); }
  }
  while (mesh.canUndo) { mesh.undo(); check(); }
  mesh.reset(); check(); assert.equal(mesh.updatedVertices().length > 0, true);
});

test('async construction yields, matches the sync engine, and cancels without returning partial geometry', async () => {
  const source = grid(130), phases = [], controller = new AbortController(); let ranTimer = false;
  const timer = setTimeout(() => { ranTimer = true; }, 0);
  const mesh = await createSculptGeometryAsync(source, {onProgress: event => phases.push(event.phase)});
  clearTimeout(timer); assert.ok(ranTimer); assert.ok(phases.includes('seams') && phases.includes('spatial_grid'));
  const sync = createSculptGeometry(source);
  for (const current of [mesh, sync]) { dab(current, 'inflate', {radius: 2}); current.computeNormals(); }
  assert.deepEqual(mesh.positions(), sync.positions()); assert.deepEqual(mesh.normals(), sync.normals());
  await assert.rejects(createSculptGeometryAsync(source, {signal: controller.signal, onProgress() { controller.abort(); }}), {name: 'AbortError'});
  const aborted = new AbortController(); aborted.abort();
  await assert.rejects(createSculptGeometryAsync(source, {signal: aborted.signal}), {name: 'AbortError'});
  await assert.rejects(createSculptGeometryAsync(source, {onProgress() { throw new Error('Progress callback failed.'); }}), /callback failed/);
  assert.equal(SCULPT_MAX_VERTICES, 2200000); assert.equal(SCULPT_MAX_TRIANGLES, 2200000);
  mesh.dispose(); sync.dispose();
});

test('a dab backtracks locally before collapsing or inverting a meaningful source triangle', () => {
  const source = {positions: Float32Array.from([0, 0, 0, .01, 0, 0, 0, 1, 0, 4, 4, 0]), indices: Uint32Array.from([0, 1, 2])};
  const mesh = createSculptGeometry(source), before = mesh.exportPositions();
  const result = dab(mesh, 'grab', {point: [.01, 0, 0], radius: .002, protectBoundary: false}, {displacement: [-.02, 0, 0]});
  assert.equal(result.changed, true); assert.equal(result.surfaceScale, .25);
  near(mesh.positions()[3], .005); assert.ok(mesh.positions()[3] > 0);
  assert.equal(mesh.stats().surfaceLimitedDabs, 1); assert.equal(mesh.stats().lastSurfaceScale, .25);
  mesh.computeNormals(); assert.deepEqual(mesh.normals(), referenceNormals(source, mesh.positions(), true));
  assert.equal(mesh.stats().undoCount, 1); mesh.undo(); assert.deepEqual(bytes(mesh.positions()), bytes(before));
  mesh.redo(); assert.ok(mesh.positions()[3] > 0);
  // Large movement normal to the triangle retains its positive source dot.
  const free = createSculptGeometry(source);
  const safe = dab(free, 'grab', {point: [.01, 0, 0], radius: .002, protectBoundary: false}, {displacement: [0, 0, .2]});
  assert.equal(safe.surfaceScale, 1); near(free.positions()[5], .2);
});

test('one fine triangle only limits its incident groups while a healthy region keeps its full brush movement', () => {
  const source = {positions: Float32Array.from([0, 0, 0, .01, 0, 0, 0, 1, 0,
    .01, 0, .001, 1, 0, .001, .01, 1, .001]), indices: Uint32Array.from([0, 1, 2, 3, 4, 5])};
  const mesh = createSculptGeometry(source);
  const result = dab(mesh, 'grab', {point: [.01, 0, 0], radius: .005, protectBoundary: false}, {displacement: [-.02, 0, 0]});
  assert.equal(result.changed, true); assert.equal(result.surfaceLimitedVertices, 1);
  assert.equal(result.surfaceScale, .25); near(mesh.positions()[3], .005);
  const falloff = (1 - (.001 / .005) ** 2) ** 2;
  near(mesh.positions()[9], .01 - .02 * falloff, 1e-8);
  assert.ok(mesh.positions()[9] < 0, 'The healthy triangle must not inherit the fine triangle’s 1/4 global amplitude.');
  assert.ok(mesh.positions()[12] - mesh.positions()[9] > 0);
  mesh.computeNormals(); assert.deepEqual(mesh.normals(), referenceNormals(source, mesh.positions(), true));
  const after = mesh.exportPositions(); mesh.undo(); assert.deepEqual(bytes(mesh.positions()), bytes(source.positions));
  mesh.redo(); assert.deepEqual(bytes(mesh.positions()), bytes(after));
});

test('freezing a very fine incident group does not block a healthy group in the same dab', () => {
  const source = {positions: Float32Array.from([0, 0, 0, 1e-8, 0, 0, 0, 1, 0,
    1e-8, 0, 1e-10, 1, 0, 1e-10, 1e-8, 1, 1e-10]), indices: Uint32Array.from([0, 1, 2, 3, 4, 5])};
  const mesh = createSculptGeometry(source);
  const result = dab(mesh, 'grab', {point: [1e-8, 0, 0], radius: 1e-9, protectBoundary: false}, {displacement: [-.1, 0, 0]});
  assert.equal(result.changed, true); assert.equal(result.surfaceScale, 0); assert.equal(result.surfaceLimitedVertices, 1);
  assert.equal(mesh.positions()[3], source.positions[3], 'The unsafe group is frozen at the last accepted position.');
  assert.ok(mesh.positions()[9] < -.09, 'The healthy group still advances.');
  assert.equal(mesh.stats().undoCount, 1); assert.ok(mesh.updatedVertices().length);
});

test('surface backtracking is bounded and atomic, and follows the backend original-area threshold', () => {
  const source = {positions: Float32Array.from([0, 0, 0, 1e-8, 0, 0, 0, 1, 0]), indices: Uint32Array.from([0, 1, 2])};
  const mesh = createSculptGeometry(source), before = mesh.exportPositions();
  const blocked = dab(mesh, 'grab', {point: [1e-8, 0, 0], radius: 1e-9, protectBoundary: false}, {displacement: [-.1, 0, 0]});
  assert.equal(blocked.changed, false); assert.equal(blocked.surfaceScale, 0);
  assert.deepEqual(bytes(mesh.positions()), bytes(before)); assert.equal(mesh.canUndo, false);
  assert.equal(mesh.updatedFaces().length, 0); assert.equal(mesh.updatedVertices().length, 0);
  mesh.computeNormals(); assert.equal(mesh.stats().normalFacesUpdated, 0);
  const tiny = {positions: Float32Array.from([0, 0, 0, 1e-14, 0, 0, 0, 1, 0]), indices: Uint32Array.from([0, 1, 2])};
  const ignored = createSculptGeometry(tiny);
  const result = dab(ignored, 'grab', {point: [1e-14, 0, 0], radius: 1e-15, protectBoundary: false}, {displacement: [-.1, 0, 0]});
  assert.equal(result.surfaceScale, 1, 'Original area below diagonal²×1e-12 is not tested, matching the backend.');
  assert.ok(ignored.positions()[3] < 0);
});

test('a blocked later dab preserves the active stroke, pending normals, indexed maximum and undo history', () => {
  const source = {positions: Float32Array.from([0, 0, 0, 1e-8, 0, 0, 0, 1, 0]), indices: Uint32Array.from([0, 1, 2])};
  const mesh = createSculptGeometry(source);
  start(mesh, 'grab', {point: [1e-8, 0, 0], radius: 1e-9, protectBoundary: false});
  assert.equal(mesh.stroke({displacement: [0, 0, .0001]}).changed, true);
  const edited = mesh.exportPositions(), maximum = mesh.stats().maxDisplacement;
  const blocked = mesh.stroke({displacement: [-.1, 0, 0]});
  assert.equal(blocked.surfaceScale, 0); assert.deepEqual(mesh.positions(), edited);
  assert.equal(mesh.stats().maxDisplacement, maximum); assert.equal(mesh.updatedFaces().length, 0);
  mesh.computeNormals(); assert.deepEqual(mesh.normals(), referenceNormals(source, edited, true));
  assert.equal(mesh.endStroke(), true); assert.equal(mesh.stats().undoCount, 1);
  mesh.undo(); assert.deepEqual(bytes(mesh.positions()), bytes(source.positions));
  mesh.redo(); assert.deepEqual(bytes(mesh.positions()), bytes(edited));
  mesh.computeNormals(); assert.deepEqual(mesh.normals(), referenceNormals(source, edited, true));
});

test('Float32 quantization during surface backtracking cannot publish a collapsed triangle or ghost mutation', () => {
  const shift = 1000000;
  const source = {positions: Float32Array.from([shift, shift, shift, shift + .0625, shift, shift, shift, shift + 1, shift]), indices: Uint32Array.from([0, 1, 2])};
  const mesh = createSculptGeometry(source), before = mesh.exportPositions();
  const result = dab(mesh, 'grab', {point: [shift + .0625, shift, shift], radius: .01, protectBoundary: false}, {displacement: [-.125, 0, 0]});
  assert.equal(result.changed, false); assert.ok(result.surfaceScale < 1);
  assert.deepEqual(bytes(mesh.positions()), bytes(before)); assert.equal(mesh.stats().maxDisplacement, 0);
  assert.equal(mesh.dirty, false); assert.equal(mesh.canUndo, false); assert.equal(mesh.stats().historyBytes, 0);
  assert.equal(mesh.updatedFaces().length, 0); assert.equal(mesh.updatedVertices().length, 0);
  mesh.computeNormals(); assert.equal(mesh.stats().normalFacesUpdated, 0);
});

test('a NumPy limit rounded one ULP higher opens while the effective JavaScript displacement cap stays strict', () => {
  const source = {positions: Float32Array.from([0, 0, 0, 1, 0, 0, 0, 2, 3]), indices: Uint32Array.from([0, 1, 2])};
  const numpyLimit = .9354143466934853, localLimit = Math.hypot(1, 2, 3) * .25;
  assert.ok(numpyLimit > localLimit);
  const mesh = createSculptGeometry({...source, maxDisplacement: numpyLimit});
  assert.equal(mesh.stats().displacementLimit, localLimit);
  const lower = createSculptGeometry({...source, maxDisplacement: localLimit / 2});
  assert.equal(lower.stats().displacementLimit, localLimit / 2);
  assert.throws(() => createSculptGeometry({...source, maxDisplacement: localLimit * (1 + 1e-10)}), /Displacement limit/);
  assert.throws(() => createSculptGeometry({...source, maxDisplacement: Infinity}), /Displacement limit/);
  assert.throws(() => createSculptGeometry({...source, maxDisplacement: -Number.EPSILON}), /Displacement limit/);
});

test('Inflate keeps advancing a healthy area through 12 distinct strokes beside fine uneven triangles', () => {
  // A tiny concave dent next to ordinary faces. The previous whole-dab guard
  // changes 6, then 2, then 0 dabs on the first three strokes of this fixture.
  // Keeping the actual repeated gesture here catches that cumulative plateau.
  const coordinates = [-1, -.8, -.6, -.4, -.2, -.1, -.01, -.0001, 0, .0001, .01, .1, .2, .4, .6, .8, 1];
  const positions = [], normals = [], indices = [], side = coordinates.length;
  for (const y of coordinates) for (const x of coordinates) {
    positions.push(x, y, -.0002 * Math.exp(-(x * x + y * y) / .00015 ** 2)); normals.push(0, 0, 1);
  }
  for (let y = 0; y < side - 1; y++) for (let x = 0; x < side - 1; x++) {
    const a = y * side + x, b = a + 1, d = a + side, c = d + 1; indices.push(a, b, d, b, c, d);
  }
  const source = {positions: Float32Array.from(positions), normals: Float32Array.from(normals), indices: Uint32Array.from(indices)};
  const original = source.positions.slice(), originalNormals = source.normals.slice(), originalIndices = source.indices.slice();
  const mesh = createSculptGeometry(source), radius = mesh.stats().sourceDiagonal * .08;
  const healthy = coordinates.indexOf(.1) * side + coordinates.indexOf(.1);
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const subtract = (a, b) => a.map((value, axis) => value - b[axis]);
  function checkOrientation() {
    for (let face = 0; face < source.indices.length; face += 3) {
      const vertices = Array.from(source.indices.subarray(face, face + 3));
      const before = vertices.map(vertex => at(original, vertex)), after = vertices.map(vertex => at(mesh.positions(), vertex));
      const oldArea = cross(subtract(before[1], before[0]), subtract(before[2], before[0]));
      if (Math.hypot(...oldArea) <= mesh.stats().sourceDiagonal ** 2 * 1e-12) continue;
      const newArea = cross(subtract(after[1], after[0]), subtract(after[2], after[0]));
      assert.ok(oldArea.reduce((sum, value, axis) => sum + value * newArea[axis], 0) > 0, `Source face ${face / 3} inverted.`);
    }
  }
  let protectedVertices = 0, previousHistoryBytes = 0;
  for (let stroke = 0; stroke < 12; stroke++) {
    const beforeHealthy = mesh.positions()[healthy * 3 + 2];
    mesh.beginStroke({tool: 'inflate', point: [0, 0, 0], viewDirection: [0, 0, 1], radius, strength: .2});
    for (let dab = 0; dab < 6; dab++) {
      const result = mesh.stroke();
      assert.equal(result.changed, true, `Stroke ${stroke + 1}, dab ${dab + 1} stalled.`);
      protectedVertices += result.surfaceLimitedVertices; mesh.computeNormals(); checkOrientation();
    }
    assert.equal(mesh.endStroke(), true);
    assert.ok(mesh.positions()[healthy * 3 + 2] > beforeHealthy, `Healthy area stalled on stroke ${stroke + 1}.`);
    const stats = mesh.stats(); assert.equal(stats.undoCount, stroke + 1); assert.equal(stats.redoCount, 0);
    assert.ok(stats.historyBytes > previousHistoryBytes); previousHistoryBytes = stats.historyBytes;
    const savedPositions = mesh.exportPositions();
    assert.ok(savedPositions instanceof Float32Array); assert.notEqual(savedPositions.buffer, mesh.positions().buffer);
    assert.equal(savedPositions.length, source.positions.length); assert.equal(savedPositions.byteLength, side * side * 3 * 4);
    assert.equal(stats.vertexCount, side * side); assert.equal(stats.triangleCount, source.indices.length / 3);
  }
  assert.ok(protectedVertices > 0, 'This fixture must exercise the local surface guard.');
  assert.deepEqual(mesh.normals(), referenceNormals(source, mesh.positions(), true));
  const edited = mesh.exportPositions();
  for (let stroke = 0; stroke < 12; stroke++) assert.equal(mesh.undo(), true);
  assert.deepEqual(bytes(mesh.positions()), bytes(original)); assert.equal(mesh.canUndo, false);
  assert.equal(mesh.stats().redoCount, 12);
  for (let stroke = 0; stroke < 12; stroke++) assert.equal(mesh.redo(), true);
  assert.deepEqual(bytes(mesh.positions()), bytes(edited)); assert.equal(mesh.stats().undoCount, 12);
  assert.deepEqual(bytes(source.positions), bytes(original)); assert.deepEqual(source.normals, originalNormals);
  assert.deepEqual(source.indices, originalIndices);
});

test('mask paint/erase own one stable seam-welded buffer and never dirty geometry or normal/BVH updates', () => {
  const source = splitTriangles(grid()), mesh = createSculptGeometry(source), buffer = mesh.mask();
  const aliases = Array.from(source.indices).filter(vertex => at(source.positions, vertex).every(value => value === 0));
  assert.equal(mesh.hasMask, false); assert.equal(mesh.hasUnsavedSessionChanges, false);
  const painted = dab(mesh, 'mask');
  assert.equal(painted.changed, true); assert.equal(painted.maskChanged, true); assert.equal(painted.positionsChanged, false);
  assert.equal(mesh.mask(), buffer); for (const vertex of aliases) assert.equal(buffer[vertex], 1);
  assert.deepEqual(Array.from(mesh.maskUpdatedVertices()).sort((a, b) => a - b), aliases.sort((a, b) => a - b));
  assert.equal(mesh.stats().maskedGroups, 1); assert.equal(mesh.stats().maskedVertices, aliases.length);
  assert.equal(mesh.stats().historyBytes, 12, 'Mask history stores one Float32 before/after per geometric seam group.');
  assert.equal(mesh.dirty, false); assert.equal(mesh.hasMask, true); assert.equal(mesh.hasUnsavedSessionChanges, true);
  assert.equal(mesh.updatedFaces().length, 0); assert.equal(mesh.updatedVertices().length, 0);
  assert.deepEqual(mesh.computeNormals(), source.normals); assert.equal(mesh.stats().normalFacesUpdated, 0);
  assert.equal(dab(mesh, 'mask').changed, false); assert.equal(mesh.stats().undoCount, 1, 'Saturated paint is a no-op.');
  dab(mesh, 'erase', {strength: .25}); for (const vertex of aliases) assert.equal(buffer[vertex], .75);
  dab(mesh, 'erase'); assert.equal(mesh.hasMask, false); assert.equal(mesh.hasUnsavedSessionChanges, false);
  assert.deepEqual(bytes(mesh.exportPositions()), bytes(source.positions));
});

test('mask paint can protect boundary vertices, respects front-facing selection, and keeps capacity failures atomic', () => {
  const source = grid(), mesh = createSculptGeometry(source);
  assert.equal(dab(mesh, 'mask', {point: [-2, -2, 0], radius: .2}).changed, true);
  assert.equal(mesh.mask()[0], 1, 'Painting a mask does not move or exclude protected boundaries.');
  assert.deepEqual(mesh.positions(), source.positions);
  const lower = source.positions.slice(); for (let cursor = 2; cursor < lower.length; cursor += 3) lower[cursor] = -.1;
  const reversed = [];
  for (let cursor = 0; cursor < source.indices.length; cursor += 3) reversed.push(25 + source.indices[cursor], 25 + source.indices[cursor + 2], 25 + source.indices[cursor + 1]);
  const layers = createSculptGeometry({positions: Float32Array.from([...source.positions, ...lower]), indices: Uint32Array.from([...source.indices, ...reversed])});
  dab(layers, 'mask'); assert.equal(layers.mask()[12], 1); assert.equal(layers.mask()[37], 0);
  const bounded = createSculptGeometry({...source, maxBrushVertices: 1});
  start(bounded, 'mask', {radius: 2});
  assert.throws(() => bounded.stroke(), error => error.code === 'SCULPT_BRUSH_CAPACITY');
  assert.equal(bounded.endStroke(), false); assert.equal(bounded.hasMask, false); assert.equal(bounded.canUndo, false);
});

test('every shape brush including Restore respects complete and partial masks', () => {
  for (const tool of ['smooth', 'grab', 'inflate', 'deflate', 'restore']) {
    function prepare(mask) {
      const source = grid(5, (x, y) => x === 2 && y === 2 ? .2 : 0), mesh = createSculptGeometry(source);
      if (tool === 'restore') dab(mesh, 'inflate', {point: [0, 0, .2], radius: .3});
      if (mask) dab(mesh, 'mask', {point: at(mesh.positions(), 12), radius: .3, strength: mask});
      return mesh;
    }
    const free = prepare(0), partial = prepare(.5), protectedMesh = prepare(1);
    const baseline = protectedMesh.exportPositions(), previous = free.positions()[38];
    for (const mesh of [free, partial, protectedMesh]) {
      const point = at(mesh.positions(), 12);
      dab(mesh, tool, {point, radius: .3}, {displacement: [0, 0, .2]});
    }
    assert.deepEqual(bytes(protectedMesh.positions()), bytes(baseline), `${tool} changed a protected vertex.`);
    const movement = free.positions()[38] - previous;
    assert.ok(Math.abs(movement) > 0, `${tool} fixture must actually deform.`);
    near(partial.positions()[38] - previous, movement * .5);
    assert.equal(partial.mask()[12], .5);
    assert.equal(partial.maskUpdatedVertices().length, 0, 'Shape mutations clear the previous mask upload view.');
  }
});

test('local Restore returns toward the original source, not a prior stroke, and leaves distant edits intact', () => {
  const source = grid(), mesh = createSculptGeometry(source);
  for (let stroke = 0; stroke < 3; stroke++) dab(mesh, 'inflate', {point: at(mesh.positions(), 12)});
  const peak = mesh.positions()[38];
  dab(mesh, 'inflate', {point: [1, 0, 0], radius: .2}); const distant = at(mesh.positions(), 13);
  dab(mesh, 'restore', {point: at(mesh.positions(), 12), strength: .5}); near(mesh.positions()[38], peak * .5);
  dab(mesh, 'restore', {point: at(mesh.positions(), 12)}); assert.deepEqual(at(mesh.positions(), 12), at(source.positions, 12));
  assert.deepEqual(at(mesh.positions(), 13), distant); assert.equal(mesh.dirty, true);
  assert.deepEqual(mesh.computeNormals(), referenceNormals(source, mesh.positions(), true));
  assert.equal(mesh.undo(), true); near(mesh.positions()[38], peak * .5);
});

test('Restore uses the same local topology protection as other shape brushes', () => {
  const source = {positions: Float32Array.from([0, 0, 0, 1, 0, 0, 0, 1, 0, 4, 4, 0]), indices: Uint32Array.from([0, 1, 2])};
  const mesh = createSculptGeometry(source);
  dab(mesh, 'grab', {point: [1, 0, 0], radius: .1, protectBoundary: false}, {displacement: [1, 0, 0]});
  dab(mesh, 'grab', {point: [0, 0, 0], radius: .1, protectBoundary: false}, {displacement: [1.3, 0, 0]});
  const result = dab(mesh, 'restore', {point: [2, 0, 0], radius: .1, protectBoundary: false});
  assert.equal(result.changed, true); assert.equal(result.surfaceLimitedVertices, 1);
  near(mesh.positions()[3], 1.5); assert.ok(mesh.positions()[3] > mesh.positions()[0]);
});

test('mixed mask/shape history replays both buffers and invalidates redo only after an effective new edit', () => {
  const source = grid(), mesh = createSculptGeometry(source);
  dab(mesh, 'mask', {strength: .5}); dab(mesh, 'inflate'); dab(mesh, 'erase', {point: at(mesh.positions(), 12), strength: .25});
  const position = mesh.exportPositions(), mask = mesh.mask().slice();
  assert.equal(mesh.stats().historyBytes, 52); assert.equal(mesh.stats().undoCount, 3);
  mesh.undo(); assert.equal(mesh.mask()[12], .5); assert.deepEqual(mesh.positions(), position);
  mesh.undo(); assert.deepEqual(mesh.positions(), source.positions); assert.equal(mesh.hasMask, true); assert.equal(mesh.dirty, false);
  mesh.undo(); assert.equal(mesh.hasUnsavedSessionChanges, false);
  for (let index = 0; index < 3; index++) assert.equal(mesh.redo(), true);
  assert.deepEqual(bytes(mesh.positions()), bytes(position)); assert.deepEqual(mesh.mask(), mask);
  mesh.undo(); const redoCount = mesh.stats().redoCount;
  assert.equal(dab(mesh, 'mask', {strength: 0}).changed, false); assert.equal(mesh.stats().redoCount, redoCount);
  assert.equal(mesh.clearMask(), true); assert.equal(mesh.canRedo, false); assert.equal(mesh.mask()[12], 0);
  mesh.undo(); assert.equal(mesh.mask()[12], .5); assert.deepEqual(mesh.positions(), position);
});

test('clear/invert mask are independent undoable bulk edits with bounded shared history', () => {
  const source = grid(), mesh = createSculptGeometry(source);
  dab(mesh, 'mask', {strength: .25});
  assert.equal(mesh.invertMask(), true); assert.equal(mesh.mask()[12], .75); assert.equal(mesh.stats().maskedVertices, 25);
  mesh.undo(); assert.equal(mesh.mask()[12], .25); assert.equal(mesh.stats().maskedVertices, 1);
  mesh.redo(); assert.equal(mesh.clearMask(), true); assert.equal(mesh.hasMask, false); assert.equal(mesh.dirty, false);
  mesh.undo(); assert.equal(mesh.mask()[12], .75); assert.equal(mesh.stats().maskedVertices, 25);
  assert.deepEqual(mesh.positions(), source.positions);
  const bounded = createSculptGeometry({...source, historyBytes: 40});
  dab(bounded, 'mask', {strength: .5}); dab(bounded, 'inflate'); dab(bounded, 'erase', {point: at(bounded.positions(), 12), strength: .25});
  assert.equal(bounded.stats().historyBytes, 40); assert.equal(bounded.stats().undoCount, 2);
  bounded.undo(); bounded.undo(); assert.equal(bounded.canUndo, false); assert.equal(bounded.mask()[12], .5);
  assert.deepEqual(bounded.positions(), source.positions); assert.equal(bounded.stats().historyBytes, 40);
  assert.equal(bounded.invertMask(), true, 'An oversized bulk operation completes atomically and drops unsafe older history.');
  assert.equal(bounded.canUndo, false); assert.equal(bounded.canRedo, false); assert.equal(bounded.stats().historyBytes, 0);
  assert.equal(bounded.stats().historyDropped, true); assert.equal(bounded.stats().maskedVertices, 25);
});

test('mask cancellation preserves previous history/redo, and reset restores shape while retaining the mask', () => {
  const source = grid(), mesh = createSculptGeometry(source);
  dab(mesh, 'mask', {strength: .5}); dab(mesh, 'inflate'); mesh.undo();
  start(mesh, 'erase'); mesh.stroke(); assert.equal(mesh.hasMask, false);
  assert.equal(mesh.cancelStroke(), true); assert.equal(mesh.mask()[12], .5); assert.equal(mesh.canRedo, true);
  assert.equal(mesh.updatedFaces().length, 0); assert.ok(mesh.maskUpdatedVertices().length);
  mesh.redo(); assert.equal(mesh.reset(), true); assert.deepEqual(mesh.positions(), source.positions);
  assert.equal(mesh.mask()[12], .5); assert.equal(mesh.hasUnsavedSessionChanges, true); assert.equal(mesh.dirty, false);
  assert.equal(mesh.canUndo, false); assert.equal(mesh.canRedo, false);
  start(mesh, 'mask'); assert.throws(() => mesh.invertMask(), /Finish or cancel/); assert.throws(() => mesh.reset(), /Finish or cancel/);
  mesh.cancelStroke(); mesh.clearMask(); assert.equal(mesh.hasUnsavedSessionChanges, false);
});

test('comparison getters return independent original copies and never change after shape or mask edits', () => {
  const source = grid(), mesh = createSculptGeometry(source), original = mesh.originalPositions(), normal = mesh.originalNormals();
  assert.deepEqual(original, source.positions); assert.deepEqual(normal, source.normals);
  original.fill(99); normal.fill(-1); dab(mesh, 'mask', {strength: .5}); dab(mesh, 'inflate');
  assert.deepEqual(mesh.originalPositions(), source.positions); assert.deepEqual(mesh.originalNormals(), source.normals);
  assert.notDeepEqual(mesh.positions(), source.positions); assert.equal(mesh.mask()[12], .5);
  const withoutNormals = createSculptGeometry({positions: source.positions, indices: source.indices});
  assert.equal(withoutNormals.originalNormals(), null);
  mesh.dispose(); assert.equal(mesh.hasMask, false); assert.equal(mesh.hasUnsavedSessionChanges, false);
  assert.throws(() => mesh.mask(), /disposed/); assert.throws(() => mesh.originalPositions(), /disposed/);
});
