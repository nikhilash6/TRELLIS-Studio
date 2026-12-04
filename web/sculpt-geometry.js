// Pure local-coordinate sculpt maths. Vertex/index order and all non-position
// attributes stay owned by the caller; this module never changes topology.
export const SCULPT_MAX_VERTICES = 2200000;
export const SCULPT_MAX_TRIANGLES = 2200000;
const MAX_GRID_CELLS = 32768;
const BUILD_CHUNK = 16384;
const TOOLS = new Set(['smooth', 'grab', 'inflate', 'deflate', 'mask', 'erase', 'restore']);
const MASK_TOOLS = new Set(['mask', 'erase']);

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

function drain(iterator) {
  let step; do { step = iterator.next(); } while (!step.done); return step.value;
}
export function createSculptGeometry(options) { return drain(buildSculptGeometry(options)); }

// MessageChannel yields to input/render tasks without the nested-timer clamp.
// Every listener/port belongs to this one construction and is closed on exit.
export async function createSculptGeometryAsync(options, {signal, onProgress} = {}) {
  const iterator = buildSculptGeometry(options), channel = typeof MessageChannel === 'function' ? new MessageChannel() : null;
  let resume;
  if (channel) channel.port1.onmessage = () => { const next = resume; resume = null; next?.(); };
  const pause = () => channel ? new Promise(resolve => { resume = resolve; channel.port2.postMessage(null); })
    : new Promise(resolve => setTimeout(resolve, 0));
  try {
    for (;;) {
      if (signal?.aborted) throw signal.reason || new DOMException('Sculpt preparation cancelled.', 'AbortError');
      const step = iterator.next();
      if (step.done) return step.value;
      onProgress?.(step.value); await pause();
    }
  } finally { iterator.return(); channel?.port1.close(); channel?.port2.close(); }
}

function* buildSculptGeometry({positions: input, indices: sourceIndices, normals,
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
  if (normals !== undefined && (!(normals instanceof Float32Array) || normals.length !== input.length)) {
    throw new TypeError('Optional normals must match the finite position buffer.');
  }
  for (let index = 0; index < input.length; index++) {
    if (!Number.isFinite(input[index])) throw new TypeError('Source positions must be finite.');
    if (normals && !Number.isFinite(normals[index])) throw new TypeError('Optional normals must match the finite position buffer.');
    if (index && index % (BUILD_CHUNK * 3) === 0) yield {phase: 'validate', completed: index, total: input.length};
  }
  for (let cursor = 0; cursor < sourceIndices.length; cursor++) {
    if (sourceIndices[cursor] >= vertexCount) throw new RangeError('A source triangle index is outside the position buffer.');
    if (cursor && cursor % (BUILD_CHUNK * 3) === 0) yield {phase: 'indices', completed: cursor, total: sourceIndices.length};
  }

  const original = input.slice(), positions = input.slice(), indices = new Uint32Array(sourceIndices);
  const originalNormals = normals ? normals.slice() : null;
  const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
  for (let index = 0; index < original.length; index++) {
    const axis = index % 3; low[axis] = Math.min(low[axis], original[index]); high[axis] = Math.max(high[axis], original[index]);
    if (index && index % (BUILD_CHUNK * 3) === 0) yield {phase: 'bounds', completed: index, total: original.length};
  }
  const sourceDiagonal = Math.hypot(...high.map((value, axis) => value - low[axis]));
  if (!sourceDiagonal || !Number.isFinite(sourceDiagonal)) throw new RangeError('The source requires a finite nonzero extent.');
  const localLimit = sourceDiagonal * .25, requestedLimit = maxDisplacement ?? localLimit;
  // NumPy's norm and Math.hypot can differ by a few final rounding bits. Accept
  // that transport difference, then keep the stricter effective local bound.
  const limitRounding = localLimit * Number.EPSILON * 4;
  if (!Number.isFinite(requestedLimit) || requestedLimit < 0 || requestedLimit - localLimit > limitRounding) {
    throw new RangeError('Displacement limit must be between zero and one quarter of the source diagonal.');
  }
  const displacementLimit = Math.min(requestedLimit, localLimit);

  // Exact original coordinates define seam groups. Never merge nearby vertices
  // by a tolerance, or regroup after a deformation crosses another surface.
  const groupOf = new Uint32Array(vertexCount), heads = new Int32Array(vertexCount).fill(-1);
  const next = new Int32Array(vertexCount).fill(-1), sizes = new Uint32Array(vertexCount);
  // A bounded typed hash table replaces millions of coordinate strings. Exact
  // Float32 comparisons remain authoritative; signed zero is one numeric key.
  let tableSize = 1; while (tableSize < vertexCount * 2) tableSize *= 2;
  let groupTable = new Uint32Array(tableSize), groupOverflow = new Map(), groupCount = 0, groupHashFallbacks = 0;
  const bits = new Uint32Array(original.buffer, original.byteOffset, original.length), mask = tableSize - 1;
  function groupHash(offset) {
    let hash = 2166136261;
    for (let axis = 0; axis < 3; axis++) {
      const raw = bits[offset + axis], key = (raw & 0x7fffffff) === 0 ? 0 : raw;
      hash = Math.imul(hash ^ key, 16777619);
    }
    hash ^= hash >>> 16; hash = Math.imul(hash, 0x7feb352d); hash ^= hash >>> 15;
    return hash & mask;
  }
  for (let vertex = 0; vertex < vertexCount; vertex++) {
    const offset = vertex * 3; let slot = groupHash(offset), group, probe = 0;
    for (; probe < 64; probe++, slot = (slot + 1) & mask) {
      const stored = groupTable[slot];
      if (!stored) { group = groupCount++; groupTable[slot] = group + 1; break; }
      const representative = heads[stored - 1] * 3;
      if (original[representative] === original[offset] && original[representative + 1] === original[offset + 1]
          && original[representative + 2] === original[offset + 2]) { group = stored - 1; break; }
    }
    if (probe === 64) {
      const key = `${original[offset]},${original[offset + 1]},${original[offset + 2]}`;
      group = groupOverflow.get(key);
      if (group === undefined) { group = groupCount++; groupOverflow.set(key, group); groupHashFallbacks++; }
    }
    groupOf[vertex] = group; next[vertex] = heads[group]; heads[group] = vertex; sizes[group]++;
    if (vertex && vertex % BUILD_CHUNK === 0) yield {phase: 'seams', completed: vertex, total: vertexCount};
  }
  groupTable = null; groupOverflow = null;
  const points = new Float32Array(groupCount * 3), rest = new Float32Array(groupCount * 3);
  const normalFallback = new Float64Array(groupCount * 3);
  for (let group = 0; group < groupCount; group++) {
    const vertex = heads[group]; points.set(original.subarray(vertex * 3, vertex * 3 + 3), group * 3);
    if (originalNormals) for (let current = vertex; current !== -1; current = next[current]) {
      for (let axis = 0; axis < 3; axis++) normalFallback[group * 3 + axis] += originalNormals[current * 3 + axis];
    }
    if (group && group % BUILD_CHUNK === 0) yield {phase: 'points', completed: group, total: groupCount};
  }
  rest.set(points);

  // UV splits with the same original normal share shading; hard edges retain
  // separate normal groups. Grouping never depends on deformed coordinates.
  const normalOf = new Uint32Array(vertexCount), normalBuffer = originalNormals ? originalNormals.slice() : new Float32Array(input.length);
  let normalGroupCount = 0;
  const normalHeads = new Int32Array(vertexCount).fill(-1), normalNext = new Int32Array(vertexCount).fill(-1);
  for (let geometric = 0; geometric < groupCount; geometric++) {
    const head = heads[geometric];
    if (next[head] === -1 || !originalNormals) {
      const group = normalGroupCount++; normalHeads[group] = head;
      for (let vertex = head; vertex !== -1; vertex = next[vertex]) { normalOf[vertex] = group; normalNext[vertex] = next[vertex]; }
    } else {
      // Only seam groups with multiple source vertices need a small local map.
      const groups = new Map();
      for (let vertex = head; vertex !== -1; vertex = next[vertex]) {
        const offset = vertex * 3, key = `${originalNormals[offset]},${originalNormals[offset + 1]},${originalNormals[offset + 2]}`;
        let group = groups.get(key);
        if (group === undefined) { group = normalGroupCount++; groups.set(key, group); }
        normalOf[vertex] = group; normalNext[vertex] = normalHeads[group]; normalHeads[group] = vertex;
      }
    }
    if (geometric && geometric % BUILD_CHUNK === 0) yield {phase: 'normal_seams', completed: geometric, total: groupCount};
  }
  const normalCache = new Float32Array(input.length), normalFaceOffsets = new Uint32Array(normalGroupCount + 1);
  for (let cursor = 0; cursor < indices.length; cursor++) {
    normalFaceOffsets[normalOf[indices[cursor]] + 1]++;
    if (cursor && cursor % (BUILD_CHUNK * 3) === 0) yield {phase: 'normal_adjacency', completed: cursor, total: indices.length};
  }
  prefix(normalFaceOffsets);
  const normalFaces = new Uint32Array(indices.length), normalCursor = normalFaceOffsets.slice(0, normalGroupCount);
  for (let cursor = 0; cursor < indices.length; cursor++) {
    const group = normalOf[indices[cursor]]; normalFaces[normalCursor[group]++] = Math.floor(cursor / 3);
    if (cursor && cursor % (BUILD_CHUNK * 3) === 0) yield {phase: 'normal_adjacency', completed: cursor, total: indices.length};
  }
  function writeNormal(group, x, y, z) {
    const length = Math.hypot(x, y, z), representative = normalHeads[group] * 3;
    x = length ? x / length : originalNormals ? originalNormals[representative] : 0;
    y = length ? y / length : originalNormals ? originalNormals[representative + 1] : 0;
    z = length ? z / length : originalNormals ? originalNormals[representative + 2] : 0;
    for (let vertex = normalHeads[group]; vertex !== -1; vertex = normalNext[vertex]) {
      const offset = vertex * 3; normalCache[offset] = x; normalCache[offset + 1] = y; normalCache[offset + 2] = z;
    }
  }
  function* rebuildNormalCache() {
    const sums = new Float64Array(normalGroupCount * 3);
    for (let face = 0; face < triangleCount; face++) {
      const offset = face * 3, a = indices[offset], b = indices[offset + 1], c = indices[offset + 2];
      const ai = a * 3, bi = b * 3, ci = c * 3;
      const ux = positions[bi] - positions[ai], uy = positions[bi + 1] - positions[ai + 1], uz = positions[bi + 2] - positions[ai + 2];
      const vx = positions[ci] - positions[ai], vy = positions[ci + 1] - positions[ai + 1], vz = positions[ci + 2] - positions[ai + 2];
      const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      for (const vertex of [a, b, c]) {
        const group = normalOf[vertex] * 3; sums[group] += nx; sums[group + 1] += ny; sums[group + 2] += nz;
      }
      if (face && face % BUILD_CHUNK === 0) yield {phase: 'normal_cache', completed: face, total: triangleCount};
    }
    for (let group = 0; group < normalGroupCount; group++) {
      const offset = group * 3; writeNormal(group, sums[offset], sums[offset + 1], sums[offset + 2]);
      if (group && group % BUILD_CHUNK === 0) yield {phase: 'normal_cache', completed: group, total: normalGroupCount};
    }
  }
  yield* rebuildNormalCache();
  if (!originalNormals) normalBuffer.set(normalCache);

  // Bounded open addressing avoids a large Map resize pausing HD preparation.
  // Counts only need to distinguish boundary(1), manifold(2), and nonmanifold(3+).
  let edgeTableSize = 1; while (edgeTableSize < indices.length * 2) edgeTableSize *= 2;
  let edgeKeys = new Float64Array(edgeTableSize), edgeCounts = new Uint8Array(edgeTableSize);
  let edgeSlots = new Uint32Array(indices.length), edgeOverflow = new Map(), edgeCount = 0, edgeHashFallbacks = 0;
  const edgeMask = edgeTableSize - 1;
  function recordEdge(first, second) {
    const key = Math.min(first, second) * groupCount + Math.max(first, second);
    let hash = Math.imul((key >>> 0) ^ Math.floor(key / 4294967296), 0x7feb352d);
    hash ^= hash >>> 16; hash = Math.imul(hash, 0x846ca68b); hash ^= hash >>> 16;
    let slot = hash & edgeMask;
    for (let probe = 0; probe < 64; probe++, slot = (slot + 1) & edgeMask) {
      if (!edgeCounts[slot]) { edgeKeys[slot] = key; edgeCounts[slot] = 1; edgeSlots[edgeCount++] = slot; return; }
      if (edgeKeys[slot] === key) { if (edgeCounts[slot] < 3) edgeCounts[slot]++; return; }
    }
    if (!edgeOverflow.has(key)) edgeHashFallbacks++;
    edgeOverflow.set(key, Math.min(3, (edgeOverflow.get(key) || 0) + 1));
  }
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
      recordEdge(first, second);
    }
    if (face && face % BUILD_CHUNK === 0) yield {phase: 'topology', completed: face, total: triangleCount};
  }
  prefix(faceOffsets);
  const groupFaces = new Uint32Array(faceOffsets[groupCount]), faceCursor = faceOffsets.slice(0, groupCount);
  for (let face = 0; face < triangleCount; face++) {
    const [a, b, c] = faceGroups(face);
    if (a === b || b === c || c === a) continue;
    for (const group of [a, b, c]) groupFaces[faceCursor[group]++] = face;
    if (face && face % BUILD_CHUNK === 0) yield {phase: 'face_adjacency', completed: face, total: triangleCount};
  }
  const neighborOffsets = new Uint32Array(groupCount + 1), boundary = new Uint8Array(groupCount);
  function countNeighbors(key, count) {
    const a = Math.floor(key / groupCount), b = key % groupCount;
    neighborOffsets[a + 1]++; neighborOffsets[b + 1]++;
    if (count !== 2) boundary[a] = boundary[b] = 1;
  }
  for (let cursor = 0; cursor < edgeCount; cursor++) {
    const slot = edgeSlots[cursor]; countNeighbors(edgeKeys[slot], edgeCounts[slot]);
    if (cursor && cursor % BUILD_CHUNK === 0) yield {phase: 'neighbors', completed: cursor, total: edgeCount};
  }
  for (const [key, count] of edgeOverflow) countNeighbors(key, count);
  prefix(neighborOffsets);
  const neighbors = new Uint32Array(neighborOffsets[groupCount]), neighborCursor = neighborOffsets.slice(0, groupCount);
  function writeNeighbors(key) {
    const a = Math.floor(key / groupCount), b = key % groupCount;
    neighbors[neighborCursor[a]++] = b; neighbors[neighborCursor[b]++] = a;
  }
  for (let cursor = 0; cursor < edgeCount; cursor++) {
    writeNeighbors(edgeKeys[edgeSlots[cursor]]);
    if (cursor && cursor % BUILD_CHUNK === 0) yield {phase: 'neighbors', completed: cursor, total: edgeCount};
  }
  for (const key of edgeOverflow.keys()) writeNeighbors(key);
  edgeKeys = null; edgeCounts = null; edgeSlots = null; edgeOverflow = null;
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
  for (let group = 0; group < groupCount; group++) {
    place(group);
    if (group && group % BUILD_CHUNK === 0) yield {phase: 'spatial_grid', completed: group, total: groupCount};
  }

  const dirtyFlags = new Uint8Array(groupCount);
  const snapshot = new Float32Array(groupCount * 3), stamps = new Uint32Array(groupCount), captured = new Uint32Array(groupCount);
  const maskValues = new Float32Array(groupCount), maskBuffer = new Float32Array(vertexCount), maskSnapshot = new Float32Array(groupCount);
  const changedMaskVertices = new Uint32Array(vertexCount);
  let maskedGroups = 0, maskedVertices = 0, changedMaskVertexCount = 0;
  let dirtyCount = 0, serial = 0, captureCount = 0, stroke = null, disposed = false;
  let undo = [], redo = [], historyUsed = 0, historyDropped = false, lastQueryVisited = 0, gridFallbacks = 0;
  const displacement = new Float64Array(groupCount), displacementHeap = new Uint32Array(groupCount);
  const heapPosition = new Int32Array(groupCount).fill(-1);
  let heapCount = 0;
  // Mutation views are borrowed and stay valid until the next mutation. Normal
  // dirtiness accumulates independently, so BVH refitting cannot consume it.
  const changedFaces = new Uint32Array(triangleCount), faceStamps = new Uint32Array(triangleCount);
  const changedVertices = new Uint32Array(vertexCount);
  const pendingFaces = new Uint32Array(triangleCount), pendingFlags = new Uint8Array(triangleCount);
  const changedNormalGroups = new Uint32Array(normalGroupCount), normalFlags = new Uint8Array(normalGroupCount);
  const changedNormalVertices = new Uint32Array(vertexCount);
  let mutationSerial = 0, changedFaceCount = 0, changedVertexCount = 0, pendingFaceCount = 0;
  let normalVertexCount = 0, normalFacesUpdated = 0, normalGroupsUpdated = 0, normalsOriginal = !!originalNormals;
  let lastSurfaceScale = 1, surfaceLimitedDabs = 0;
  const meaningfulArea = sourceDiagonal ** 2 * 1e-12;
  function alive() { if (disposed) throw new Error('This Sculpt geometry has been disposed.'); }
  function beginMutation() {
    changedFaceCount = 0; changedVertexCount = 0; changedMaskVertexCount = 0;
    mutationSerial = (mutationSerial + 1) >>> 0;
    if (!mutationSerial) { faceStamps.fill(0); mutationSerial = 1; }
  }
  function heapSwap(a, b) {
    const first = displacementHeap[a], second = displacementHeap[b];
    displacementHeap[a] = second; displacementHeap[b] = first;
    heapPosition[first] = b; heapPosition[second] = a;
  }
  function repairHeap(at) {
    while (at > 0) {
      const parent = (at - 1) >>> 1;
      if (displacement[displacementHeap[parent]] >= displacement[displacementHeap[at]]) break;
      heapSwap(at, parent); at = parent;
    }
    for (;;) {
      const left = at * 2 + 1; if (left >= heapCount) break;
      const right = left + 1, largest = right < heapCount && displacement[displacementHeap[right]] > displacement[displacementHeap[left]] ? right : left;
      if (displacement[displacementHeap[at]] >= displacement[displacementHeap[largest]]) break;
      heapSwap(at, largest); at = largest;
    }
  }
  function updateDisplacement(group, value) {
    displacement[group] = value; let at = heapPosition[group];
    if (!value) {
      if (at < 0) return;
      heapPosition[group] = -1; const last = --heapCount;
      if (at !== last) { displacementHeap[at] = displacementHeap[last]; heapPosition[displacementHeap[at]] = at; repairHeap(at); }
    } else {
      if (at < 0) { at = heapCount++; displacementHeap[at] = group; heapPosition[group] = at; }
      repairHeap(at);
    }
  }
  function fullNormalUpdates() {
    normalVertexCount = vertexCount;
    for (let vertex = 0; vertex < vertexCount; vertex++) changedNormalVertices[vertex] = vertex;
  }
  function computeNormals({full = false} = {}) {
    alive();
    if (typeof full !== 'boolean') throw new TypeError('The full normal update flag must be boolean.');
    normalVertexCount = 0; normalFacesUpdated = 0; normalGroupsUpdated = 0;
    if (full) {
      drain(rebuildNormalCache());
      for (let cursor = 0; cursor < pendingFaceCount; cursor++) pendingFlags[pendingFaces[cursor]] = 0;
      pendingFaceCount = 0; normalFacesUpdated = triangleCount; normalGroupsUpdated = normalGroupCount;
      normalsOriginal = !dirtyCount && !!originalNormals;
      normalBuffer.set(normalsOriginal ? originalNormals : normalCache); fullNormalUpdates();
      return normalBuffer;
    }
    let count = 0;
    normalFacesUpdated = pendingFaceCount;
    for (let cursor = 0; cursor < pendingFaceCount; cursor++) {
      const face = pendingFaces[cursor]; pendingFlags[face] = 0;
      for (let corner = 0; corner < 3; corner++) {
        const group = normalOf[indices[face * 3 + corner]];
        if (!normalFlags[group]) { normalFlags[group] = 1; changedNormalGroups[count++] = group; }
      }
    }
    pendingFaceCount = 0; normalGroupsUpdated = count;
    for (let cursor = 0; cursor < count; cursor++) {
      const group = changedNormalGroups[cursor]; let x = 0, y = 0, z = 0;
      // CSR order matches the full face/corner traversal exactly. Resumming the
      // local one-ring avoids cumulative subtraction drift over long sessions.
      for (let at = normalFaceOffsets[group]; at < normalFaceOffsets[group + 1]; at++) {
        const face = normalFaces[at] * 3, a = indices[face] * 3, b = indices[face + 1] * 3, c = indices[face + 2] * 3;
        const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
        const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
        x += uy * vz - uz * vy; y += uz * vx - ux * vz; z += ux * vy - uy * vx;
      }
      writeNormal(group, x, y, z); normalFlags[group] = 0;
    }
    const sourceMode = !dirtyCount && !!originalNormals;
    if (sourceMode !== normalsOriginal) {
      // Preserve authored source normals when there are no edits. Entering or
      // leaving sculpt mode needs one linear Float32 copy, never a face scan.
      normalBuffer.set(sourceMode ? originalNormals : normalCache); fullNormalUpdates(); normalsOriginal = sourceMode;
    } else if (!sourceMode) {
      for (let cursor = 0; cursor < count; cursor++) {
        for (let vertex = normalHeads[changedNormalGroups[cursor]]; vertex !== -1; vertex = normalNext[vertex]) {
          const offset = vertex * 3; normalBuffer[offset] = normalCache[offset]; normalBuffer[offset + 1] = normalCache[offset + 1]; normalBuffer[offset + 2] = normalCache[offset + 2];
          changedNormalVertices[normalVertexCount++] = vertex;
        }
      }
    }
    return normalBuffer;
  }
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
      const paintingMask = MASK_TOOLS.has(config.tool);
      if ((!paintingMask && config.protectBoundary && boundary[group]) || faceOffsets[group] === faceOffsets[group + 1]) return;
      if (!paintingMask && maskValues[group] === 1) return;
      const offset = group * 3;
      const distance = Math.hypot(points[offset] - point[0], points[offset + 1] - point[1], points[offset + 2] - point[2]);
      if (distance >= config.radius) return;
      if (config.frontFacesOnly) {
        const n = normal(group);
        if (n[0] * view[0] + n[1] * view[1] + n[2] * view[2] <= 1e-6) return;
      }
      vertices += sizes[group];
      if (vertices > maxBrushVertices) {
        const error = new RangeError('This brush covers too many vertices. Reduce its radius.');
        error.code = 'SCULPT_BRUSH_CAPACITY'; throw error;
      }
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
  function collectFaces(group) {
    for (let cursor = faceOffsets[group]; cursor < faceOffsets[group + 1]; cursor++) {
      const face = groupFaces[cursor];
      if (faceStamps[face] !== mutationSerial) { faceStamps[face] = mutationSerial; changedFaces[changedFaceCount++] = face; }
    }
  }
  function validSurface(proposed, badGroups, checkFaces = changedFaces.subarray(0, changedFaceCount)) {
    let foundBad = false;
    for (const changedFace of checkFaces) {
      const face = changedFace * 3, a = indices[face], b = indices[face + 1], c = indices[face + 2];
      const ai = a * 3, bi = b * 3, ci = c * 3;
      const ux = original[bi] - original[ai], uy = original[bi + 1] - original[ai + 1], uz = original[bi + 2] - original[ai + 2];
      const vx = original[ci] - original[ai], vy = original[ci + 1] - original[ai + 1], vz = original[ci + 2] - original[ai + 2];
      const ox = uy * vz - uz * vy, oy = uz * vx - ux * vz, oz = ux * vy - uy * vx;
      if (Math.hypot(ox, oy, oz) <= meaningfulArea) continue;
      const ag = groupOf[a], bg = groupOf[b], cg = groupOf[c];
      const av = proposed.get(ag), bv = proposed.get(bg), cv = proposed.get(cg);
      const ax = av ? av[0] : points[ag * 3], ay = av ? av[1] : points[ag * 3 + 1], az = av ? av[2] : points[ag * 3 + 2];
      const bx = bv ? bv[0] : points[bg * 3], by = bv ? bv[1] : points[bg * 3 + 1], bz = bv ? bv[2] : points[bg * 3 + 2];
      const cx = cv ? cv[0] : points[cg * 3], cy = cv ? cv[1] : points[cg * 3 + 1], cz = cv ? cv[2] : points[cg * 3 + 2];
      const nx = (by - ay) * (cz - az) - (bz - az) * (cy - ay);
      const ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az);
      const nz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
      // Exactly the backend's original-area dot test, using final Float32
      // coordinates. This is not a self-intersection or artistic validator.
      if (!(ox * nx + oy * ny + oz * nz > 0)) {
        if (!badGroups) return false;
        foundBad = true;
        for (const group of [ag, bg, cg]) if (proposed.has(group)) badGroups.add(group);
      }
    }
    return !foundBad;
  }
  function setPoint(group, values) {
    const offset = group * 3;
    if (values.every((value, axis) => value === points[offset + axis])) return;
    for (let axis = 0; axis < 3; axis++) points[offset + axis] = values[axis];
    const dirty = values.some((value, axis) => value !== rest[offset + axis]);
    if (dirty !== Boolean(dirtyFlags[group])) { dirtyCount += dirty ? 1 : -1; dirtyFlags[group] = Number(dirty); }
    updateDisplacement(group, dirty ? Math.hypot(points[offset] - rest[offset], points[offset + 1] - rest[offset + 1], points[offset + 2] - rest[offset + 2]) : 0);
    for (let cursor = faceOffsets[group]; cursor < faceOffsets[group + 1]; cursor++) {
      const face = groupFaces[cursor];
      if (faceStamps[face] !== mutationSerial) { faceStamps[face] = mutationSerial; changedFaces[changedFaceCount++] = face; }
      if (!pendingFlags[face]) { pendingFlags[face] = 1; pendingFaces[pendingFaceCount++] = face; }
    }
    for (let vertex = heads[group]; vertex !== -1; vertex = next[vertex]) {
      // Restoring the source also restores its original signed-zero bytes.
      for (let axis = 0; axis < 3; axis++) positions[vertex * 3 + axis] = dirty ? values[axis] : original[vertex * 3 + axis];
      changedVertices[changedVertexCount++] = vertex;
    }
    place(group);
  }
  function setMask(group, value) {
    value = Math.fround(Math.max(0, Math.min(1, value)));
    const previous = maskValues[group]; if (previous === value) return;
    if (!previous && value) { maskedGroups++; maskedVertices += sizes[group]; }
    if (previous && !value) { maskedGroups--; maskedVertices -= sizes[group]; }
    maskValues[group] = value;
    for (let vertex = heads[group]; vertex !== -1; vertex = next[vertex]) {
      maskBuffer[vertex] = value; changedMaskVertices[changedMaskVertexCount++] = vertex;
    }
  }
  function remember(group, mask = false) {
    if (stamps[group] === serial) return;
    stamps[group] = serial; captured[captureCount++] = group;
    if (mask) maskSnapshot[group] = maskValues[group];
    else snapshot.set(points.subarray(group * 3, group * 3 + 3), group * 3);
  }
  function clearHistory() { undo = []; redo = []; historyUsed = 0; }
  function restore(entry, which) {
    for (let index = 0; index < entry.ids.length; index++) {
      if (entry.kind === 'mask') setMask(entry.ids[index], entry[which][index]);
      else setPoint(entry.ids[index], entry[which].subarray(index * 3, index * 3 + 3));
    }
  }
  function beginCapture() {
    serial = (serial + 1) >>> 0; if (!serial) { stamps.fill(0); serial = 1; }
    captureCount = 0;
  }
  function finishActiveStroke() {
    alive(); if (!stroke) return false;
    const paintingMask = MASK_TOOLS.has(stroke.tool); stroke = null;
    const changed = [];
    for (let index = 0; index < captureCount; index++) {
      const group = captured[index], offset = group * 3;
      if (paintingMask ? maskValues[group] !== maskSnapshot[group]
        : [0, 1, 2].some(axis => points[offset + axis] !== snapshot[offset + axis])) changed.push(group);
    }
    if (!changed.length) return false;
    for (const entry of redo) historyUsed -= entry.bytes; redo = [];
    const width = paintingMask ? 1 : 3, bytes = changed.length * (4 + width * 8);
    if (!historyStrokes || bytes > historyBytes) { clearHistory(); historyDropped = true; return true; }
    const entry = {kind: paintingMask ? 'mask' : 'shape', ids: Uint32Array.from(changed),
      before: new Float32Array(changed.length * width), after: new Float32Array(changed.length * width), bytes};
    changed.forEach((group, index) => {
      if (paintingMask) { entry.before[index] = maskSnapshot[group]; entry.after[index] = maskValues[group]; }
      else { entry.before.set(snapshot.subarray(group * 3, group * 3 + 3), index * 3); entry.after.set(points.subarray(group * 3, group * 3 + 3), index * 3); }
    });
    while (undo.length && (undo.length >= historyStrokes || historyUsed + entry.bytes > historyBytes)) historyUsed -= undo.shift().bytes;
    undo.push(entry); historyUsed += entry.bytes; return true;
  }
  function changeWholeMask(invert) {
    alive(); if (stroke) throw new Error('Finish or cancel the current stroke first.');
    if (!invert && !maskedGroups) return false;
    beginCapture(); stroke = {tool: 'mask'}; beginMutation();
    for (let group = 0; group < groupCount; group++) {
      const value = invert ? Math.fround(1 - maskValues[group]) : 0;
      if (value !== maskValues[group]) { remember(group, true); setMask(group, value); }
    }
    return finishActiveStroke();
  }

  return {
    positions() { alive(); return positions; },
    exportPositions() { alive(); return positions.slice(); },
    // Copies are intentional: typed-array views cannot be made readonly, and
    // comparison code must never gain write access to the private source.
    originalPositions() { alive(); return original.slice(); },
    originalNormals() { alive(); return originalNormals ? originalNormals.slice() : null; },
    normals() { alive(); return normalBuffer; },
    mask() { alive(); return maskBuffer; },
    maskUpdatedVertices() { alive(); return changedMaskVertices.subarray(0, changedMaskVertexCount); },
    clearMask() { return changeWholeMask(false); },
    invertMask() { return changeWholeMask(true); },
    updatedFaces() { alive(); return changedFaces.subarray(0, changedFaceCount); },
    updatedVertices() { alive(); return changedVertices.subarray(0, changedVertexCount); },
    updatedNormalVertices() { alive(); return changedNormalVertices.subarray(0, normalVertexCount); },
    computeNormals,
    beginStroke({tool, point, viewDirection, radius, strength = .35, protectBoundary = true, frontFacesOnly = true} = {}) {
      alive(); if (stroke) throw new Error('Finish or cancel the current stroke first.');
      if (!TOOLS.has(tool)) throw new RangeError('Choose Smooth, Grab, Inflate, Deflate, Restore, Mask or Erase.');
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
      beginCapture(); stroke = config;
    },
    stroke({point, viewDirection, displacement = [0, 0, 0]} = {}) {
      alive(); if (!stroke) throw new Error('Begin a stroke before applying a brush.');
      const config = stroke, hit = point === undefined ? config.point : vector(point, 'Brush point');
      const view = viewDirection === undefined ? config.view : direction(viewDirection);
      const movement = config.tool === 'grab' ? vector(displacement, 'Grab displacement') : null;
      if (!config.strength) return {changed: false, affectedVertices: 0, clampedVertices: 0, positionsChanged: false, maskChanged: false};
      const selection = config.tool === 'grab' ? config.selection : select(hit, view, config);
      if (MASK_TOOLS.has(config.tool)) {
        const changes = []; let affected = 0;
        selection.ids.forEach((group, index) => {
          const amount = config.strength * selection.weights[index] * (config.tool === 'erase' ? -1 : 1);
          const value = Math.fround(Math.max(0, Math.min(1, maskValues[group] + amount)));
          if (value !== maskValues[group]) changes.push([group, value]);
        });
        beginMutation(); lastSurfaceScale = 1;
        for (const [group, value] of changes) { remember(group, true); setMask(group, value); affected += sizes[group]; }
        return {changed: changes.length > 0, affectedVertices: affected, clampedVertices: 0,
          positionsChanged: false, maskChanged: changes.length > 0, surfaceScale: 1, surfaceLimitedVertices: 0};
      }
      const changes = []; let affectedVertices = 0, clampedVertices = 0;
      selection.ids.forEach((group, index) => {
        const offset = group * 3, weight = selection.weights[index] * (1 - maskValues[group]);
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
        } else if (config.tool === 'restore') {
          candidate = [0, 1, 2].map(axis => points[offset + axis] + (rest[offset + axis] - points[offset + axis]) * config.strength * weight);
        } else {
          const n = normal(group), amount = config.radius * .1 * config.strength * weight * (config.tool === 'deflate' ? -1 : 1);
          candidate = n.map((value, axis) => points[offset + axis] + value * amount);
        }
        const constrained = constrain(group, ...candidate);
        if (constrained.clamped) clampedVertices += sizes[group];
        if (constrained.values.every((value, axis) => value === points[offset + axis])) return;
        changes.push([group, constrained.values]); affectedVertices += sizes[group];
      });
      // Only a failed face's incident groups are softened. A single tiny or
      // already constrained triangle must not freeze the whole brush. Removing
      // one proposal can affect its neighbors, so revalidate the complete
      // affected one-ring after every local pass and once before publication.
      beginMutation();
      const proposed = new Map(changes), targets = new Map(changes), localScales = new Map(), protectedGroups = new Set();
      lastSurfaceScale = 1;
      for (const [group] of changes) collectFaces(group);
      let checkFaces;
      for (let pass = 0; changes.length && pass < 16; pass++) {
        const bad = new Set();
        if (validSurface(proposed, bad, checkFaces)) break;
        if (!bad.size) break;
        const neighbors = new Set();
        for (const group of bad) {
          // Other faces were valid in the preceding pass and cannot change
          // unless one of these incident groups changes. The final check below
          // still validates the entire original affected region before commit.
          for (let cursor = faceOffsets[group]; cursor < faceOffsets[group + 1]; cursor++) neighbors.add(groupFaces[cursor]);
          protectedGroups.add(group);
          if (pass >= 8) { proposed.delete(group); localScales.set(group, 0); lastSurfaceScale = 0; continue; }
          const scale = (localScales.get(group) ?? 1) * .5, offset = group * 3, target = targets.get(group);
          const values = target.map((value, axis) => points[offset + axis] + (value - points[offset + axis]) * scale);
          const constrained = constrain(group, ...values).values;
          if (constrained.every((value, axis) => value === points[offset + axis])) { proposed.delete(group); localScales.set(group, 0); lastSurfaceScale = 0; }
          else {
            proposed.set(group, constrained); localScales.set(group, scale);
            lastSurfaceScale = Math.min(lastSurfaceScale, scale);
          }
        }
        checkFaces = neighbors;
      }
      let surfaceLimitedVertices = 0;
      for (const group of protectedGroups) surfaceLimitedVertices += sizes[group];
      if (protectedGroups.size) surfaceLimitedDabs++;
      if (changes.length && !validSurface(proposed)) {
        lastSurfaceScale = 0; beginMutation();
        return {changed: false, affectedVertices: 0, clampedVertices, surfaceScale: 0, surfaceLimitedVertices, positionsChanged: false, maskChanged: false};
      }
      let changed = 0; affectedVertices = 0;
      for (const [group, values] of proposed) {
        const offset = group * 3;
        if (values.every((value, axis) => value === points[offset + axis])) continue;
        remember(group); setPoint(group, values); changed++; affectedVertices += sizes[group];
      }
      if (!changed) beginMutation();
      return {changed: changed > 0, affectedVertices, clampedVertices, surfaceScale: lastSurfaceScale, surfaceLimitedVertices,
        positionsChanged: changed > 0, maskChanged: false};
    },
    endStroke: finishActiveStroke,
    cancelStroke() {
      alive(); if (!stroke) return false;
      beginMutation();
      const changed = captureCount > 0, paintingMask = MASK_TOOLS.has(stroke.tool);
      for (let index = 0; index < captureCount; index++) {
        const group = captured[index];
        if (paintingMask) setMask(group, maskSnapshot[group]);
        else setPoint(group, snapshot.subarray(group * 3, group * 3 + 3));
      }
      stroke = null; captureCount = 0; return changed;
    },
    undo() {
      alive(); if (stroke || !undo.length) return false;
      beginMutation();
      const entry = undo.pop(); restore(entry, 'before'); redo.push(entry); return true;
    },
    redo() {
      alive(); if (stroke || !redo.length) return false;
      beginMutation();
      const entry = redo.pop(); restore(entry, 'after'); undo.push(entry); return true;
    },
    reset() {
      alive(); if (stroke && MASK_TOOLS.has(stroke.tool)) throw new Error('Finish or cancel the current stroke first.');
      const changed = dirtyCount > 0;
      stroke = null; captureCount = 0; beginMutation();
      while (heapCount) { const group = displacementHeap[0]; setPoint(group, rest.subarray(group * 3, group * 3 + 3)); }
      clearHistory(); historyDropped = false; return changed;
    },
    get canUndo() { return !disposed && !stroke && undo.length > 0; },
    get canRedo() { return !disposed && !stroke && redo.length > 0; },
    get dirty() { return !disposed && dirtyCount > 0; },
    get hasMask() { return !disposed && maskedGroups > 0; },
    get hasUnsavedSessionChanges() { return !disposed && (dirtyCount > 0 || maskedGroups > 0); },
    stats() {
      alive(); const max = heapCount ? displacement[displacementHeap[0]] : 0;
      return {vertexCount, triangleCount, groupCount, normalGroupCount, sourceDiagonal, maxDisplacement: max, displacementLimit,
        undoCount: undo.length, redoCount: redo.length, historyBytes: historyUsed, historyLimit: historyBytes, historyDropped,
        gridCells: grid.size, lastQueryVisited, gridFallbacks, maximumGridQueryCells: MAX_GRID_CELLS, maxBrushVertices,
        normalFacesUpdated, normalGroupsUpdated, normalVerticesUpdated: normalVertexCount, changedFaces: changedFaceCount,
        changedVertices: changedVertexCount, groupHashFallbacks, edgeHashFallbacks, lastSurfaceScale, surfaceLimitedDabs,
        maskedGroups, maskedVertices, maskVerticesUpdated: changedMaskVertexCount};
    },
    dispose() { if (!disposed) { disposed = true; stroke = null; clearHistory(); grid.clear(); keys.fill(undefined); } },
  };
}
