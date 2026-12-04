# Sculpt workshop

Open a completed static model and choose **Prepare → Sculpt workshop**.
The workshop edits an independent preview. **Save sculpted copy** creates a
linked model in the collection; the source model is never overwritten.

Use **Orbit** to inspect the model, then choose a brush:

- **Smooth** softens local surface irregularities.
- **Grab** moves the surface inside the brush radius.
- **Inflate** pushes the surface outward along its normals.
- **Deflate** pushes the surface inward.

Adjust radius and strength, use Undo/Redo to review strokes, and switch between
textured and clay views to judge the shape. Frame view fits the current model;
Expand gives the viewport more room. Reset returns to the source geometry.
Save only after inspecting the result from several angles.
Closing or reloading the workshop asks for confirmation while edits are unsaved.
The active brush is highlighted in the toolbar and named in the inspector.

## First-version limits

This version accepts a single static indexed triangle primitive with at most
250,000 vertices and a supported uniform positive scale/translation placement.
Game Asset models are a suitable starting point. Use a lighter game copy for
larger models. Skins, animations, morph targets and unsupported layouts are
rejected before editing. The support check explains why a model is unavailable.

Brushes preserve the face indices and UV coordinates. Coincident source
vertices at UV seams move together, and boundary protection is enabled by
default. Large deformations can still stretch textures or intersect surfaces.
The total displacement of a vertex is limited to 25% of the source bounding-box
diagonal. Undo memory is bounded; older strokes may leave the history.

The workshop does not add or delete faces. Cutting, opening a sealed passage,
filling a hole, remeshing, rebaking textures and editing a rig require separate
operations. Inspect these features in clay view before choosing another repair
or finishing tool.

Saving rechecks the source SHA-256, vertex count, finite values, seam continuity
and displacement limit. Normals and existing tangents are rebuilt for the edited
surface. Existing indices, UVs, embedded materials and the scene placement are
retained. A stale source is rejected without discarding the editor's changes.
Server saves remain private to the account and use its disk quota; sculpting
does not consume generation credits.
