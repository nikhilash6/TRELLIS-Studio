import assert from 'node:assert/strict';
import test from 'node:test';
import {createSculptGeometry, SCULPT_MAX_VERTICES} from '../web/sculpt-geometry.js';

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
  const source = grid(), mesh = createSculptGeometry(source);
  dab(mesh, 'grab', {}, {displacement: [1, 0, 0]});
  assert.deepEqual(at(mesh.positions(), 12), at(mesh.positions(), 13));
  const result = dab(mesh, 'grab', {point: [1, 0, 0], radius: .2}, {displacement: [0, .1, 0]});
  assert.equal(result.affectedVertices, 2, 'The moved center must be found in its new grid cell.');
  mesh.undo(); mesh.undo(); assert.deepEqual(mesh.positions(), source.positions);
  assert.equal(mesh.stats().groupCount, 25);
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
