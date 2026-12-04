// A refittable triangle hierarchy for the sculpt preview. It owns only lookup
// arrays: source vertex/index order and all material attributes stay untouched.
export async function createSculptRaycast(positions, indices, {signal, yieldTask = () => new Promise(resolve => setTimeout(resolve, 0))} = {}) {
  if (!(positions instanceof Float32Array) || !(indices instanceof Uint32Array) || indices.length % 3) throw new TypeError('Expected indexed Float32 geometry.');
  const faces = indices.length / 3, leafSize = 32;
  if (!faces) throw new RangeError('Triangle hierarchy requires a nonempty mesh.');
  const capacity = 2 ** (Math.ceil(Math.log2(Math.ceil(faces / leafSize))) + 1);
  const bounds = new Float64Array(capacity * 6), left = new Int32Array(capacity).fill(-1), right = left.slice();
  const parent = left.slice(), start = new Uint32Array(capacity), count = new Uint32Array(capacity);
  const order = new Uint32Array(faces), leafOf = new Uint32Array(faces), centers = new Float32Array(faces * 3);
  let nodeCount = 1, deadline = performance.now() + 10, disposed = false;
  async function pause() { signal?.throwIfAborted(); if (performance.now() > deadline) { await yieldTask(); deadline = performance.now() + 10; signal?.throwIfAborted(); } }
  for (let face = 0; face < faces; face++) {
    order[face] = face;
    for (let axis = 0; axis < 3; axis++) centers[face * 3 + axis] = (positions[indices[face * 3] * 3 + axis] + positions[indices[face * 3 + 1] * 3 + axis] + positions[indices[face * 3 + 2] * 3 + axis]) / 3;
    if (!(face & 8191)) await pause();
  }
  function leafBounds(node) {
    const b = node * 6;
    bounds.fill(Infinity, b, b + 3); bounds.fill(-Infinity, b + 3, b + 6);
    for (let cursor = start[node], end = cursor + count[node]; cursor < end; cursor++) {
      const face = order[cursor] * 3;
      for (let corner = 0; corner < 3; corner++) {
        const vertex = indices[face + corner] * 3;
        for (let axis = 0; axis < 3; axis++) { const value = positions[vertex + axis]; bounds[b + axis] = Math.min(bounds[b + axis], value); bounds[b + 3 + axis] = Math.max(bounds[b + 3 + axis], value); }
      }
    }
  }
  function combine(node) {
    const b = node * 6, a = left[node] * 6, c = right[node] * 6;
    for (let axis = 0; axis < 3; axis++) { bounds[b + axis] = Math.min(bounds[a + axis], bounds[c + axis]); bounds[b + axis + 3] = Math.max(bounds[a + axis + 3], bounds[c + axis + 3]); }
  }
  // Median quickselect avoids object allocation and guarantees balanced depth,
  // including coincident triangle centroids and very long thin models.
  async function partition(first, end, middle, axis) {
    let low = first, high = end - 1;
    while (low < high) {
      const pivot = centers[order[(low + high) >>> 1] * 3 + axis];
      let a = low, b = high;
      while (a <= b) {
        while (centers[order[a] * 3 + axis] < pivot) a++;
        while (centers[order[b] * 3 + axis] > pivot) b--;
        if (a <= b) { const swap = order[a]; order[a++] = order[b]; order[b--] = swap; }
        if (!(a & 8191)) await pause();
      }
      if (middle <= b) high = b; else if (middle >= a) low = a; else break;
      await pause();
    }
  }
  const stack = [[0, 0, faces]];
  while (stack.length) {
    const [node, first, end] = stack.pop(); start[node] = first; count[node] = end - first;
    if (end - first <= leafSize) { leafBounds(node); for (let i = first; i < end; i++) leafOf[order[i]] = node; }
    else {
      const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
      for (let i = first; i < end; i++) {
        const offset = order[i] * 3;
        for (let axis = 0; axis < 3; axis++) { low[axis] = Math.min(low[axis], centers[offset + axis]); high[axis] = Math.max(high[axis], centers[offset + axis]); }
        if (!(i & 8191)) await pause();
      }
      const spans = high.map((value, axis) => value - low[axis]), axis = spans.indexOf(Math.max(...spans)), middle = (first + end) >>> 1;
      await partition(first, end, middle, axis);
      const a = nodeCount++, b = nodeCount++; left[node] = a; right[node] = b; parent[a] = parent[b] = node;
      stack.push([b, middle, end], [a, first, middle]);
    }
    if (!(node & 255)) await pause();
  }
  for (let node = nodeCount - 1; node >= 0; node--) if (left[node] >= 0) combine(node);
  const marked = new Uint32Array(nodeCount); let revision = 0;
  function refit(changedFaces) {
    if (disposed) return;
    if (!changedFaces) { for (let node = nodeCount - 1; node >= 0; node--) { if (left[node] < 0) leafBounds(node); else combine(node); } return; }
    if (++revision === 0xffffffff) { marked.fill(0); revision = 1; }
    const touched = [];
    for (const face of changedFaces) {
      if (face >= faces) throw new RangeError('Changed triangle is outside the hierarchy.');
      for (let node = leafOf[face]; node >= 0 && marked[node] !== revision; node = parent[node]) { marked[node] = revision; touched.push(node); }
    }
    touched.sort((a, b) => b - a);
    for (const node of touched) { if (left[node] < 0) leafBounds(node); else combine(node); }
  }
  function intersect(origin, direction, {backfaces = false} = {}) {
    if (disposed) return null;
    let closest = Infinity, faceHit = -1, tested = 0;
    const pending = [0];
    while (pending.length) {
      const node = pending.pop(), offset = node * 6;
      let near = 0, far = closest;
      for (let axis = 0; axis < 3 && far >= near; axis++) {
        if (direction[axis] === 0) { if (origin[axis] < bounds[offset + axis] || origin[axis] > bounds[offset + axis + 3]) far = -1; }
        else { let a = (bounds[offset + axis] - origin[axis]) / direction[axis], b = (bounds[offset + axis + 3] - origin[axis]) / direction[axis]; if (a > b) [a, b] = [b, a]; near = Math.max(near, a); far = Math.min(far, b); }
      }
      if (far < near) continue;
      if (left[node] >= 0) { pending.push(right[node], left[node]); continue; }
      for (let cursor = start[node], end = cursor + count[node]; cursor < end; cursor++) {
        tested++;
        const face = order[cursor], a = indices[face * 3] * 3, b = indices[face * 3 + 1] * 3, c = indices[face * 3 + 2] * 3;
        const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
        const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
        const px = direction[1] * vz - direction[2] * vy, py = direction[2] * vx - direction[0] * vz, pz = direction[0] * vy - direction[1] * vx;
        const det = ux * px + uy * py + uz * pz;
        if (backfaces ? Math.abs(det) < 1e-20 : det < 1e-20) continue;
        const tx = origin[0] - positions[a], ty = origin[1] - positions[a + 1], tz = origin[2] - positions[a + 2];
        const u = (tx * px + ty * py + tz * pz) / det; if (u < 0 || u > 1) continue;
        const qx = ty * uz - tz * uy, qy = tz * ux - tx * uz, qz = tx * uy - ty * ux;
        const v = (direction[0] * qx + direction[1] * qy + direction[2] * qz) / det; if (v < 0 || u + v > 1) continue;
        const distance = (vx * qx + vy * qy + vz * qz) / det;
        if (distance >= 0 && distance < closest) { closest = distance; faceHit = face; }
      }
    }
    return faceHit < 0 ? null : {face: faceHit, distance: closest, point: origin.map((value, axis) => value + direction[axis] * closest), trianglesTested: tested};
  }
  return {intersect, refit, dispose() { disposed = true; }, stats: () => ({faces, nodes: nodeCount})};
}
