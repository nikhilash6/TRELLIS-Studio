// Pure local-coordinate sculpt maths. Vertex/index order and all non-position
// attributes stay owned by the caller; this module never changes topology.
export const SCULPT_MAX_VERTICES = 250000;
export const SCULPT_MAX_TRIANGLES = 500000;
const MAX_GRID_CELLS = 32768;
const TOOLS = new Set(['smooth', 'grab', 'inflate', 'deflate']);

function integer(value, low, high, label) {
  if (!Number.isInteger(value) || value < low || value > high) throw new RangeError(`${label} is outside the supported range.`);
  return value;
}
function vector(value, label) {
  if (!value || value.length !== 3 || !Array.from(value).every(Number.isFinite)) throw new TypeError(`${label} must contain three finite local coordinates.`);
  return Array.from(value);
}
function direction(value) {
  const result = vector(value, 'View direction'), largest = Math.max(...result.map(Math.abs));
  if (!largest) throw new RangeError('View direction must point from the surface towards the camera.');
  const scaled = result.map(value => value / largest), length = Math.hypot(...scaled);
  return scaled.map(value => value / length);
}
function prefix(counts) {
  for (let index = 1; index < counts.length; index++) counts[index] += counts[index - 1];
  return counts;
}

export function createSculptGeometry({positions: input, indices: sourceIndices, normals,
  maxVertices = SCULPT_MAX_VERTICES, historyBytes = 32 * 1024 * 1024, historyStrokes = 32,
  maxBrushVertices = Math.min(50000, maxVertices), maxDisplacement} = {}) {
  integer(maxVertices, 3, SCULPT_MAX_VERTICES, 'Vertex limit');
  integer(historyBytes, 0, 256 * 1024 * 1024, 'History byte limit');
  integer(historyStrokes, 0, 128, 'History stroke limit');
  integer(maxBrushVertices, 1, maxVertices, 'Brush vertex limit');
  if (!(input instanceof Float32Array) || input.length % 3 || input.length < 9) throw new TypeError('Positions must be a flat Float32Array of at least three vertices.');
  const vertexCount = input.length / 3;
  if (vertexCount > maxVertices) throw new RangeError(`Sculpt supports at most ${maxVertices} source vertices.`);
  if (!(sourceIndices instanceof Uint32Array || sourceIndices instanceof Uint16Array)
      || !sourceIndices.length || sourceIndices.length % 3) throw new TypeError('Indices must contain complete indexed triangles.');
  const triangleCount = sourceIndices.length / 3;
  if (triangleCount > SCULPT_MAX_TRIANGLES) throw new RangeError(`Sculpt supports at most ${SCULPT_MAX_TRIANGLES} triangles.`);
  if (normals !== undefined && (!(normals instanceof Float32Array) || normals.length !== input.length
      || !normals.every(Number.isFinite))) throw new TypeError('Optional normals must match the finite position buffer.');
  if (!input.every(Number.isFinite)) throw new TypeError('Source positions must be finite.');
  for (const index of sourceIndices) if (index >= vertexCount) throw new RangeError('A source triangle index is outside the position buffer.');

  const original = input.slice(), positions = input.slice(), indices = new Uint32Array(sourceIndices);
  const originalNormals = normals ? normals.slice() : null;
  const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  for (let index = 0; index < original.length; index++) {
    const axis = index % 3; low[axis] = Math.min(low[axis], original[index]); high[axis] = Math.max(high[axis], original[index]);
  }
  const sourceDiagonal = Math.hypot(...high.map((value, axis) => value - low[axis]));
  if (!sourceDiagonal || !Number.isFinite(sourceDiagonal)) throw new RangeError('The source requires a finite nonzero extent.');
  const displacementLimit = maxDisplacement ?? sourceDiagonal * .25;
  if (!Number.isFinite(displacementLimit) || displacementLimit < 0 || displacementLimit > sourceDiagonal * .25) {
    throw new RangeError('Displacement limit must be between zero and one quarter of the source diagonal.');
  }

  // Exact original coordinates define seam groups. Never merge nearby vertices
  // by a tolerance, or regroup after a deformation crosses another surface.
  const groupOf = new Uint32Array(vertexCount), heads = new Int32Array(vertexCount).fill(-1);
  const next = new Int32Array(vertexCount).fill(-1), sizes = new Uint32Array(vertexCount);
  let groups = new Map(), groupCount = 0;
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    const offset = vertex * 3, key = `${original[offset]},${original[offset + 1]},${original[offset + 2]}`;
    let group = groups.get(key);
    if (group === undefined) { group = groupCount++; groups.set(key, group); }
    groupOf[vertex] = group; next[vertex] = heads[group]; heads[group] = vertex; sizes[group]++;
  }
  groups = null;
  const points = new Float32Array(groupCount * 3), rest = new Float32Array(groupCount * 3);
  const normalFallback = new Float64Array(groupCount * 3);
  for (let group = 0; group < groupCount; group++) {
    const vertex = heads[group]; points.set(original.subarray(vertex * 3, vertex * 3 + 3), group * 3);
    if (originalNormals) for (let current = vertex; current !== -1; current = next[current]) {
      for (let axis = 0; axis < 3; axis++) normalFallback[group * 3 + axis] += originalNormals[current * 3 + axis];
    }
  }
  rest.set(points);

  // UV splits with the same original normal share shading; hard edges retain
  // separate normal groups. Grouping never depends on deformed coordinates.
  const normalOf = new Uint32Array(vertexCount), normalBuffer = originalNormals ? originalNormals.slice() : new Float32Array(input.length);
  let normalGroups = new Map(), normalGroupCount = 0;
  const normalHeads = new Int32Array(vertexCount).fill(-1);
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    const offset = vertex * 3, key = originalNormals ? `${groupOf[vertex]}:${originalNormals[offset]},${originalNormals[offset + 1]},${originalNormals[offset + 2]}` : groupOf[vertex];
    let group = normalGroups.get(key);
    if (group === undefined) { group = normalGroupCount++; normalGroups.set(key, group); normalHeads[group] = vertex; }
    normalOf[vertex] = group;
  }
  normalGroups = null;
  const normalSums = new Float64Array(normalGroupCount * 3);
  function computeNormals() {
    alive();
    if (!dirtyCount && originalNormals) { normalBuffer.set(originalNormals); return normalBuffer; }
    normalSums.fill(0);
    for (let face = 0; face < triangleCount; face++) {
      const offset = face * 3, a = indices[offset], b = indices[offset + 1], c = indices[offset + 2];
      const ai = a * 3, bi = b * 3, ci = c * 3;
      const ux = positions[bi] - positions[ai], uy = positions[bi + 1] - positions[ai + 1], uz = positions[bi + 2] - positions[ai + 2];
      const vx = positions[ci] - positions[ai], vy = positions[ci + 1] - positions[ai + 1], vz = positions[ci + 2] - positions[ai + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (const vertex of [a, b, c]) {
        const group = normalOf[vertex] * 3; normalSums[group] += nx; normalSums[group + 1] += ny; normalSums[group + 2] += nz;
      }
    }
    for (let group = 0; group < normalGroupCount; group++) {
      const offset = group * 3, length = Math.hypot(normalSums[offset], normalSums[offset + 1], normalSums[offset + 2]);
      for (let axis = 0; axis < 3; axis++) normalSums[offset + axis] = length ? normalSums[offset + axis] / length
        : originalNormals ? originalNormals[normalHeads[group] * 3 + axis] : 0;
    }
    for (let vertex = 0; vertex < vertexCount; vertex++) {
      for (let axis = 0; axis < 3; axis++) normalBuffer[vertex * 3 + axis] = normalSums[normalOf[vertex] * 3 + axis];
    }
    return normalBuffer;
  }

  let edges = new Map();
  const faceOffsets = new Uint32Array(groupCount + 1);
  function faceGroups(face) {
    const offset = face * 3;
    return [groupOf[indices[offset]], groupOf[indices[offset + 1]], groupOf[indices[offset + 2]]];
  }
  for (let face = 0; face < triangleCount; face++) {
    const [a, b, c] = faceGroups(face);
    if (a === b || b === c || c === a) continue;
    for (const group of [a, b, c]) faceOffsets[group + 1]++;
    for (const [first, second] of [[a, b], [b, c], [c, a]]) {
      const key = Math.min(first, second) * groupCount + Math.max(first, second);
      edges.set(key, (edges.get(key) || 0) + 1);
    }
  }
  prefix(faceOffsets);
  const groupFaces = new Uint32Array(faceOffsets[groupCount]), faceCursor = faceOffsets.slice(0, groupCount);
  for (let face = 0; face < triangleCount; face++) {
    const [a, b, c] = faceGroups(face);
    if (a === b || b === c || c === a) continue;
    for (const group of [a, b, c]) groupFaces[faceCursor[group]++] = face;
  }
  const neighborOffsets = new Uint32Array(groupCount + 1), boundary = new Uint8Array(groupCount);
  for (const [key, count] of edges) {
    const a = Math.floor(key / groupCount), b = key % groupCount;
    neighborOffsets[a + 1]++; neighborOffsets[b + 1]++;
    if (count !== 2) boundary[a] = boundary[b] = 1;
  }
  prefix(neighborOffsets);
  const neighbors = new Uint32Array(neighborOffsets[groupCount]), neighborCursor = neighborOffsets.slice(0, groupCount);
  for (const key of edges.keys()) {
    const a = Math.floor(key / groupCount), b = key % groupCount;
    neighbors[neighborCursor[a]++] = b; neighbors[neighborCursor[b]++] = a;
  }
  edges = null;
  for (let group = 0; group < groupCount; group++) if (faceOffsets[group] === faceOffsets[group + 1]) boundary[group] = 1;

  const cellSize = sourceDiagonal * 1.5 / Math.max(4, Math.cbrt(groupCount));
  const grid = new Map(), keys = new Array(groupCount);
  const cell = (value, axis) => Math.floor((value - low[axis]) / cellSize);
  const cellKey = (x, y, z) => `${x},${y},${z}`;
  function place(group) {
    const offset = group * 3, key = cellKey(cell(points[offset], 0), cell(points[offset + 1], 1), cell(points[offset + 2], 2));
    if (keys[group] === key) return;
    if (keys[group] !== undefined) {
      const previous = grid.get(keys[group]); previous.delete(group);
      if (!previous.size) grid.delete(keys[group]);
    }
    let bucket = grid.get(key);
    if (!bucket) { bucket = new Set(); grid.set(key, bucket); }
    bucket.add(group); keys[group] = key;
  }
  for (let group = 0; group < groupCount; group++) place(group);

  const dirtyFlags = new Uint8Array(groupCount);
  const snapshot = new Float32Array(groupCount * 3), stamps = new Uint32Array(groupCount), captured = new Uint32Array(groupCount);
  let dirtyCount = 0, serial = 0, captureCount = 0, stroke = null, disposed = false;
  let undo = [], redo = [], historyUsed = 0, historyDropped = false, lastQueryVisited = 0, gridFallbacks = 0;
  function alive() { if (disposed) throw new Error('This Sculpt geometry has been disposed.'); }
  function normal(group) {
    let x = 0, y = 0, z = 0;
    for (let index = faceOffsets[group]; index < faceOffsets[group + 1]; index++) {
      const [a, b, c] = faceGroups(groupFaces[index]).map(value => value * 3);
      const ux = points[b] - points[a], uy = points[b + 1] - points[a + 1], uz = points[b + 2] - points[a + 2];
      const vx = points[c] - points[a], vy = points[c + 1] - points[a + 1], vz = points[c + 2] - points[a + 2];
      x += uy * vz - uz * vy; y += uz * vx - ux * vz; z += ux * vy - uy * vx;
    }
    let length = Math.hypot(x, y, z);
    if (!length) { [x, y, z] = normalFallback.subarray(group * 3, group * 3 + 3); length = Math.hypot(x, y, z); }
    return length ? [x / length, y / length, z / length] : [0, 0, 0];
  }
  function select(point, view, config) {
    const selected = [], weights = []; let vertices = 0; lastQueryVisited = 0;
    if (point.some((value, axis) => value < low[axis] - displacementLimit - config.radius || value > high[axis] + displacementLimit + config.radius)) {
      return {ids: selected, weights};
    }
    const first = point.map((value, axis) => cell(value - config.radius, axis));
    const last = point.map((value, axis) => cell(value + config.radius, axis));
    const volume = first.reduce((size, value, axis) => size * (last[axis] - value + 1), 1);
    function consider(group) {
      lastQueryVisited++;
      if (config.protectBoundary && boundary[group] || faceOffsets[group] === faceOffsets[group + 1]) return;
      const offset = group * 3;
      const distance = Math.hypot(points[offset] - point[0], points[offset + 1] - point[1], points[offset + 2] - point[2]);
      if (distance >= config.radius) return;
      if (config.frontFacesOnly) {
        const n = normal(group);
        if (n[0] * view[0] + n[1] * view[1] + n[2] * view[2] <= 1e-6) return;
      }
      vertices += sizes[group];
      if (vertices > maxBrushVertices) throw new RangeError('This brush covers too many vertices. Reduce its radius.');
      selected.push(group); weights.push((1 - (distance / config.radius) ** 2) ** 2);
    }
    if (volume <= MAX_GRID_CELLS && first.every(Number.isSafeInteger) && last.every(Number.isSafeInteger)) {
      for (let x = first[0]; x <= last[0]; x++) for (let y = first[1]; y <= last[1]; y++) for (let z = first[2]; z <= last[2]; z++) {
        for (const group of grid.get(cellKey(x, y, z)) || []) consider(group);
      }
    } else {
      // Large brushes scan at most the bounded source group count, never an
      // unbounded box of empty cells.
      gridFallbacks++;
      for (let group = 0; group < groupCount; group++) consider(group);
    }
    return {ids: selected, weights};
  }
  function constrain(group, x, y, z) {
    const offset = group * 3, origin = rest.subarray(offset, offset + 3);
    const delta = [x - origin[0], y - origin[1], z - origin[2]], length = Math.hypot(...delta);
    const scale = length > displacementLimit ? displacementLimit / length : 1;
    const at = amount => delta.map((value, axis) => Math.fround(origin[axis] + value * amount));
    const safe = values => values.every(Number.isFinite) && Math.hypot(...values.map((value, axis) => value - origin[axis])) <= displacementLimit;
    let values = at(scale), clamped = scale < 1;
    if (!safe(values)) {
      // Quantization near large coordinates must not make an otherwise clamped
      // Float32 export exceed the server's displacement cap.
      let lower = 0, upper = scale; values = Array.from(origin); clamped = true;
      for (let step = 0; step < 32; step++) {
        const middle = (lower + upper) / 2, candidate = at(middle);
        if (safe(candidate)) { lower = middle; values = candidate; } else upper = middle;
      }
    }
    return {values, clamped};
  }
  function setPoint(group, values) {
    const offset = group * 3;
    for (let axis = 0; axis < 3; axis++) points[offset + axis] = values[axis];
    const dirty = values.some((value, axis) => value !== rest[offset + axis]);
    if (dirty !== Boolean(dirtyFlags[group])) { dirtyCount += dirty ? 1 : -1; dirtyFlags[group] = Number(dirty); }
    for (let vertex = heads[group]; vertex !== -1; vertex = next[vertex]) {
      // Restoring the source also restores its original signed-zero bytes.
      for (let axis = 0; axis < 3; axis++) positions[vertex * 3 + axis] = dirty ? values[axis] : original[vertex * 3 + axis];
    }
    place(group);
  }
  function remember(group) {
    if (stamps[group] === serial) return;
    stamps[group] = serial; captured[captureCount++] = group;
    snapshot.set(points.subarray(group * 3, group * 3 + 3), group * 3);
  }
  function clearHistory() { undo = []; redo = []; historyUsed = 0; }
  function restore(entry, which) {
    for (let index = 0; index < entry.ids.length; index++) setPoint(entry.ids[index], entry[which].subarray(index * 3, index * 3 + 3));
  }

  return {
    positions() { alive(); return positions; },
    exportPositions() { alive(); return positions.slice(); },
    normals() { alive(); return normalBuffer; },
    computeNormals,
    beginStroke({tool, point, viewDirection, radius, strength = .35, protectBoundary = true, frontFacesOnly = true} = {}) {
      alive(); if (stroke) throw new Error('Finish or cancel the current stroke first.');
      if (!TOOLS.has(tool)) throw new RangeError('Choose Smooth, Grab, Inflate or Deflate.');
      if (!Number.isFinite(radius) || radius <= 0 || radius > sourceDiagonal * 2) throw new RangeError('Brush radius must be positive and no larger than twice the source diagonal.');
      if (!Number.isFinite(strength) || strength < 0 || strength > 1) throw new RangeError('Brush strength must be between zero and one.');
      if (typeof protectBoundary !== 'boolean' || typeof frontFacesOnly !== 'boolean') throw new TypeError('Brush protections must be on or off.');
      const start = vector(point, 'Stroke point');
      const view = viewDirection === undefined && !frontFacesOnly ? [0, 0, 1] : direction(viewDirection);
      const config = {tool, radius, strength, protectBoundary, frontFacesOnly, point: start, view};
      if (tool === 'grab') {
        config.selection = strength ? select(start, view, config) : {ids: [], weights: []};
        config.start = new Float32Array(config.selection.ids.length * 3);
        config.selection.ids.forEach((group, index) => config.start.set(points.subarray(group * 3, group * 3 + 3), index * 3));
      }
      serial = (serial + 1) >>> 0; if (!serial) { stamps.fill(0); serial = 1; }
      captureCount = 0; stroke = config;
    },
    stroke({point, viewDirection, displacement = [0, 0, 0]} = {}) {
      alive(); if (!stroke) throw new Error('Begin a stroke before applying a brush.');
      const config = stroke, hit = point === undefined ? config.point : vector(point, 'Brush point');
      const view = viewDirection === undefined ? config.view : direction(viewDirection);
      const movement = config.tool === 'grab' ? vector(displacement, 'Grab displacement') : null;
      if (!config.strength) return {changed: false, affectedVertices: 0, clampedVertices: 0};
      const selection = config.tool === 'grab' ? config.selection : select(hit, view, config);
      const changes = []; let affectedVertices = 0, clampedVertices = 0;
      selection.ids.forEach((group, index) => {
        const offset = group * 3, weight = selection.weights[index];
        let candidate;
        if (config.tool === 'grab') candidate = movement.map((value, axis) => config.start[index * 3 + axis] + value * config.strength * weight);
        else if (config.tool === 'smooth') {
          const average = [0, 0, 0], count = neighborOffsets[group + 1] - neighborOffsets[group];
          if (!count) return;
          for (let cursor = neighborOffsets[group]; cursor < neighborOffsets[group + 1]; cursor++) {
            const neighbor = neighbors[cursor] * 3;
            for (let axis = 0; axis < 3; axis++) average[axis] += points[neighbor + axis] / count;
          }
          candidate = average.map((value, axis) => points[offset + axis] + (value - points[offset + axis]) * .5 * config.strength * weight);
        } else {
          const n = normal(group), amount = config.radius * .1 * config.strength * weight * (config.tool === 'deflate' ? -1 : 1);
          candidate = n.map((value, axis) => points[offset + axis] + value * amount);
        }
        const constrained = constrain(group, ...candidate);
        if (constrained.clamped) clampedVertices += sizes[group];
        if (constrained.values.every((value, axis) => value === points[offset + axis])) return;
        changes.push([group, constrained.values]); affectedVertices += sizes[group];
      });
      // Selection and every candidate are validated before any position changes.
      for (const [group, values] of changes) { remember(group); setPoint(group, values); }
      return {changed: changes.length > 0, affectedVertices, clampedVertices};
    },
    endStroke() {
      alive(); if (!stroke) return false;
      stroke = null;
      const changed = [];
      for (let index = 0; index < captureCount; index++) {
        const group = captured[index], offset = group * 3;
        if ([0, 1, 2].some(axis => points[offset + axis] !== snapshot[offset + axis])) changed.push(group);
      }
      if (!changed.length) return false;
      for (const entry of redo) historyUsed -= entry.bytes; redo = [];
      const bytes = changed.length * 28;
      if (!historyStrokes || bytes > historyBytes) { clearHistory(); historyDropped = true; return true; }
      const entry = {ids: Uint32Array.from(changed), before: new Float32Array(changed.length * 3), after: new Float32Array(changed.length * 3), bytes};
      changed.forEach((group, index) => { entry.before.set(snapshot.subarray(group * 3, group * 3 + 3), index * 3); entry.after.set(points.subarray(group * 3, group * 3 + 3), index * 3); });
      while (undo.length && (undo.length >= historyStrokes || historyUsed + entry.bytes > historyBytes)) historyUsed -= undo.shift().bytes;
      undo.push(entry); historyUsed += entry.bytes; return true;
    },
    cancelStroke() {
      alive(); if (!stroke) return false;
      const changed = captureCount > 0;
      for (let index = 0; index < captureCount; index++) { const group = captured[index]; setPoint(group, snapshot.subarray(group * 3, group * 3 + 3)); }
      stroke = null; captureCount = 0; return changed;
    },
    undo() {
      alive(); if (stroke || !undo.length) return false;
      const entry = undo.pop(); restore(entry, 'before'); redo.push(entry); return true;
    },
    redo() {
      alive(); if (stroke || !redo.length) return false;
      const entry = redo.pop(); restore(entry, 'after'); undo.push(entry); return true;
    },
    reset() {
      alive(); const changed = dirtyCount > 0;
      stroke = null; captureCount = 0; positions.set(original); points.set(rest); dirtyFlags.fill(0); dirtyCount = 0;
      grid.clear(); keys.fill(undefined); for (let group = 0; group < groupCount; group++) place(group);
      clearHistory(); historyDropped = false; return changed;
    },
    get canUndo() { return !disposed && !stroke && undo.length > 0; },
    get canRedo() { return !disposed && !stroke && redo.length > 0; },
    get dirty() { return !disposed && dirtyCount > 0; },
    stats() {
      alive(); let max = 0;
      for (let group = 0; group < groupCount; group++) if (dirtyFlags[group]) {
        const offset = group * 3; max = Math.max(max, Math.hypot(points[offset] - rest[offset], points[offset + 1] - rest[offset + 1], points[offset + 2] - rest[offset + 2]));
      }
      return {vertexCount, triangleCount, groupCount, normalGroupCount, sourceDiagonal, maxDisplacement: max, displacementLimit,
        undoCount: undo.length, redoCount: redo.length, historyBytes: historyUsed, historyLimit: historyBytes, historyDropped,
        gridCells: grid.size, lastQueryVisited, gridFallbacks, maximumGridQueryCells: MAX_GRID_CELLS, maxBrushVertices};
    },
    dispose() { if (!disposed) { disposed = true; stroke = null; clearHistory(); grid.clear(); keys.fill(undefined); } },
  };
}
