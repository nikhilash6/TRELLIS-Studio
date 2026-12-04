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
The floating command dock highlights the active brush; its settings appear in
the inspector. The graphite panels and lime controls follow the Studio theme.

## Supported models and HD editing

The workshop accepts one static indexed triangle primitive with up to
**2,200,000 vertices and 2,200,000 triangles**, in a GLB up to 256 MiB, with a
supported uniform positive scale/translation placement. Vertices at UV seams
count separately toward the limit. Skins, animations, morph targets and
unsupported layouts are rejected before editing; the support check explains why.

HD preparation yields to the browser while it builds the brush data and a
refittable triangle hierarchy. Brush picking, normals and GPU buffer uploads
update the affected region. The original mesh remains at full resolution;
sculpting does not silently decimate it. A brush can affect up to 50,000 source
vertices per dab. Reduce its radius if a dense region exceeds that budget;
earlier valid dabs remain in the current stroke when this limit is reached.
Performance still depends on the mesh, brush size, browser and hardware. Use a
lighter Game Copy on devices that cannot comfortably display the full model.

Brushes preserve the face indices and UV coordinates. Coincident source
vertices at UV seams move together, and boundary protection is enabled by
default. Large deformations can still stretch textures or intersect surfaces.
The total displacement of a vertex is limited to 25% of the source bounding-box
diagonal. Surface protection reduces or stops only the vertices around a
fragile triangle, allowing the rest of the brush to keep moving through
successive strokes. Feedback appears over the preview without resizing it.
This protection does not detect every possible self-intersection. Undo memory
is limited to 32 MiB and 32 strokes; older strokes may
leave the history.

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

## API uploads

`GET /api/v1/models/{id}/sculpt` reports compatibility, source SHA-256, bounds
and upload limits. The same endpoint accepts a POST with
`Content-Type: application/octet-stream` and
`X-Trellis-Source-SHA256: <source hash>`. Its body must contain exactly three
little-endian Float32 local coordinates per source vertex, in POSITION order.
The maximum binary body is 26,400,000 bytes. This avoids converting an HD mesh
into millions of JSON numbers.

Existing JSON uploads containing only `source_sha256` and a flat `positions`
array remain supported up to 250,000 vertices and 24 MiB. Both paths use the
same source, topology, isolation and quota checks and return a linked copy.
