// Pointer events and undo can mutate buffers more than once between renders.
// Keep every pending range until Three confirms the upload has completed.
const pending = new WeakMap();
export function queueSculptUpload(attribute, vertices) {
  let state = pending.get(attribute);
  if (!state) {
    state = {queued: false, full: false}; pending.set(attribute, state);
    const previous = attribute.onUploadCallback;
    attribute.onUpload(() => { state.queued = state.full = false; attribute.clearUpdateRanges(); previous?.call(attribute); });
  }
  if (!state.queued) attribute.clearUpdateRanges();
  state.queued = true;
  if (!vertices?.length || vertices.length >= attribute.count / 4) { state.full = true; attribute.clearUpdateRanges(); }
  else if (!state.full) {
    const sorted = vertices.slice().sort(); let first = sorted[0], last = first;
    for (let i = 1; i <= sorted.length; i++) {
      if (i < sorted.length && sorted[i] <= last + 1) { last = sorted[i]; continue; }
      attribute.addUpdateRange(first * attribute.itemSize, (last - first + 1) * attribute.itemSize); first = last = sorted[i];
    }
  }
  attribute.needsUpdate = true;
}
