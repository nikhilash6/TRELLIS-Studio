// UV seams stay separate. Cache each vertex's ordered derivative sums so an
// authored/geometric normal switch does not rescan every incident triangle.
export async function createSculptTangents(positions, indices, uv, {signal} = {}) {
  const vertices = positions.length / 3, offsets = new Uint32Array(vertices + 1);
  let deadline = performance.now() + 8;
  async function pause() {
    signal?.throwIfAborted();
    if (performance.now() >= deadline) {
      await new Promise(resolve => setTimeout(resolve, 0)); deadline = performance.now() + 8; signal?.throwIfAborted();
    }
  }
  signal?.throwIfAborted();
  for (let i = 0; i < indices.length; i++) { offsets[indices[i] + 1]++; if (!(i & 16383)) await pause(); }
  for (let vertex = 1; vertex <= vertices; vertex++) { offsets[vertex] += offsets[vertex - 1]; if (!(vertex & 16383)) await pause(); }
  const faces = new Uint32Array(indices.length), cursor = offsets.slice(0, vertices);
  for (let i = 0; i < indices.length; i++) { faces[cursor[indices[i]]++] = Math.floor(i / 3); if (!(i & 16383)) await pause(); }
  const sums = new Float64Array(vertices * 6);
  function rebuild(vertex) {
    let sx = 0, sy = 0, sz = 0, tx = 0, ty = 0, tz = 0;
    // Resum in source-face order instead of accumulating subtraction drift.
    for (let j = offsets[vertex]; j < offsets[vertex + 1]; j++) {
      const face = faces[j] * 3, a = indices[face], b = indices[face + 1], c = indices[face + 2];
      const x1 = positions[b * 3] - positions[a * 3], x2 = positions[c * 3] - positions[a * 3];
      const y1 = positions[b * 3 + 1] - positions[a * 3 + 1], y2 = positions[c * 3 + 1] - positions[a * 3 + 1];
      const z1 = positions[b * 3 + 2] - positions[a * 3 + 2], z2 = positions[c * 3 + 2] - positions[a * 3 + 2];
      const s1 = uv[b * 2] - uv[a * 2], s2 = uv[c * 2] - uv[a * 2], t1 = uv[b * 2 + 1] - uv[a * 2 + 1], t2 = uv[c * 2 + 1] - uv[a * 2 + 1];
      const det = s1 * t2 - s2 * t1;
      if (Math.abs(det) <= 1e-20) continue;
      sx += (t2 * x1 - t1 * x2) / det; sy += (t2 * y1 - t1 * y2) / det; sz += (t2 * z1 - t1 * z2) / det;
      tx += (s1 * x2 - s2 * x1) / det; ty += (s1 * y2 - s2 * y1) / det; tz += (s1 * z2 - s2 * z1) / det;
    }
    const at = vertex * 6;
    sums[at] = sx; sums[at + 1] = sy; sums[at + 2] = sz; sums[at + 3] = tx; sums[at + 4] = ty; sums[at + 5] = tz;
  }
  for (let vertex = 0; vertex < vertices; vertex++) { rebuild(vertex); if (!(vertex & 2047)) await pause(); }
  signal?.throwIfAborted();
  const touched = new Uint32Array(vertices), marks = new Uint32Array(vertices); let revision = 0;
  return {
    update(normals, target, changedFaces, normalVertices) {
      if (++revision === 0xffffffff) { marks.fill(0); revision = 1; }
      let size = 0;
      const add = vertex => { if (marks[vertex] !== revision) { marks[vertex] = revision; touched[size++] = vertex; } };
      for (const face of changedFaces) for (let corner = 0; corner < 3; corner++) add(indices[face * 3 + corner]);
      for (let i = 0; i < size; i++) rebuild(touched[i]);
      for (const vertex of normalVertices) add(vertex);
      for (let i = 0; i < size; i++) {
        const vertex = touched[i], at = vertex * 6, p = vertex * 3;
        const sx = sums[at], sy = sums[at + 1], sz = sums[at + 2], tx = sums[at + 3], ty = sums[at + 4], tz = sums[at + 5];
        const nx = normals[p], ny = normals[p + 1], nz = normals[p + 2], dot = nx * sx + ny * sy + nz * sz;
        let x = sx - nx * dot, y = sy - ny * dot, z = sz - nz * dot, length = Math.sqrt(x * x + y * y + z * z);
        if (!(Number.isFinite(length) && length > 1e-20)) {
          // Match the save validator for degenerate UVs or projected sums.
          const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz);
          if (ax <= ay && ax <= az) { x = 0; y = nz; z = -ny; }
          else if (ay <= az) { x = -nz; y = 0; z = nx; }
          else { x = ny; y = -nx; z = 0; }
          length = Math.sqrt(x * x + y * y + z * z);
          if (!(Number.isFinite(length) && length > 1e-20)) { x = 1; y = z = 0; length = 1; }
        }
        x /= length; y /= length; z /= length;
        const output = vertex * 4;
        target[output] = x; target[output + 1] = y; target[output + 2] = z;
        target[output + 3] = (ny * z - nz * y) * tx + (nz * x - nx * z) * ty + (nx * y - ny * x) * tz < 0 ? -1 : 1;
      }
      return touched.subarray(0, size);
    },
  };
}
