# Selected mesh repair: implementation study

Status: design study, 4 December 2026. This document proposes future repair
operations; it does not add repair buttons, routes or automatic processing.
The current [Sculpt workshop](SCULPT_WORKSHOP.md) changes positions while keeping
topology. Repair operations need a separate contract and qualification.

## Three different operations

| User intent | Actual operation | Material consequences |
| --- | --- | --- |
| Fill an unwanted surface hole | Add faces across a selected, real boundary loop | New faces need deliberate UV/material data. |
| Open a passage that generation sealed | Remove a selected cap, or cut a volume through the object | Deleting a cap does not construct tunnel walls or reveal missing interior detail. Boolean cuts create additional surfaces and material work. |
| Remove a floating fragment | Delete one explicitly selected connected component | Retained faces can keep their existing indices, UVs and embedded images; compaction must preserve a mapping. |

A closed handle or the centre of a torus can be an intentional opening without
any boundary edges. Hole filling cannot infer the user's intended passage.
Connected components can also be legitimate separate parts; size alone must not
decide which component to delete.

## Existing foundations and tool choice

- `model_diagnostics.py` measures boundaries, nonmanifold edges, loose vertices
  and connected shells. Its eight-decimal positional welding and sampled edge
  overlay are useful for inspection, but cannot provide authoritative editable
  loop IDs. Repair must build an exact source-bound map of oriented half-edges,
  geometric POSITION groups and original corner/UV/material identities.
- `sculpt_geometry.py` and `sculpt_api.py` provide useful source hashing,
  ordinary-file checks, static-layout validation and immutable linked-copy
  publication patterns. Their position-only upload must remain independent.
- Trimesh 4.12.2 and PyMeshLab 2025.7.post1 are already pinned in the common
  Windows/Linux requirements. Trimesh's default fill handles triangle/quad
  holes; arbitrary fans are unsuitable as a general concave-loop solution.
  [Trimesh repair documentation](https://trimesh.org/trimesh.repair.html).
- PyMeshLab's `meshing_close_holes` supports selected boundary-adjacent faces,
  edge-count limits and disabling refinement. Its intersection prevention is
  documented as a heuristic. Use it as a candidate generator, then independently
  verify the candidate and the exact loop that changed.
  [PyMeshLab filter parameters](https://pymeshlab.readthedocs.io/en/latest/filter_list.html#meshing-close-holes).
- `native_high_detail._repair` and `figure_master_repair._close_holes` already
  use MeshLib, but operate before finished UV/material preservation. MeshLib is
  in an optional runtime with a separate license acknowledgement and pinned
  NumPy ABI, so it should not become an implicit requirement of this first CPU
  workshop feature. [MeshLib selected-hole API example](https://meshlib.io/feature/fill-holes/).
- Blender is already discovered by `studio_import.find_blender`. BMesh can fill
  selected boundary edges; the existing `baked_game_copy.py` /
  `game_bake_blender.py` use an isolated CPU Blender process for UV preparation,
  PBR transfer and a hit mask. These are building blocks for an optional later
  bake, rather than a reason to remesh every repair.
  [BMesh operators](https://docs.blender.org/api/current/bmesh.ops.html),
  [Blender baking](https://docs.blender.org/manual/en/latest/render/cycles/baking.html).

No additional dependency is proposed for the first candidate generator. The
small installed-dependency proof closed one selected square hole while leaving
the second open. It retained source positions and the original face prefix.
That observation does not establish general GLB attribute retention, material
quality, intersection freedom or HD performance.

## Proposed first workflow

Start with static, indexed, uncompressed triangle geometry. Keep current
skinning, animation and morph exclusions. Do not silently simplify the source.

1. Inspect on an isolated CPU worker. List complete connected components and
   closed boundary loops with counts, extent and a source-bound identifier.
   Distinguish real geometry boundaries from UV/normal splits using exact
   POSITION groups; refuse ambiguous branches and nonmanifold junctions.
2. Let the user select one component or loop in the preview. Show the affected
   region, neighboring faces and proposed added/deleted faces in a distinct
   colour. Nothing is selected merely because it is small.
3. Generate a candidate for one operation. For the first fill pilot, restrict
   admission to small, simple, near-planar loops. A 32-edge ceiling and a lighter
   input pilot are proposed qualification limits, not measured product limits.
   No global "close every hole" fallback is allowed.
4. Review the candidate in clay and textured views. Make the patch material
   explicit. Cancel discards the candidate; accepting publishes a new linked
   copy. Original files, rigs, images and saved sculpt edits are never replaced.
5. Show measured before/after topology and a material warning if applicable.
   A watertight result alone does not establish a correct shape or usable asset.

Repair first needs a saved source revision. An unsaved sculpt must be saved as
a copy before planning topology changes; old face IDs, masks and undo entries
must not be applied to a different topology.

## UV strategy and interoperability

For fragment removal, retain all surviving attribute bytes and embedded images;
change the selected index subset only. Keeping unreferenced vertices initially
can avoid unnecessary remapping. Rebuild bounds and local normals as needed.

For filling, existing UVs do not define reliable colour for the missing surface.
Do not stretch a random atlas area over the new patch or overwrite the donor's
textures. The first honest material option is a visibly identified neutral
patch material, optionally followed by a dedicated patch atlas and explicit
texture transfer. Existing surfaces retain their material/UV data. Projection
and baking cannot recover unseen interior detail; missed or ambiguous transfers
must remain visible in a coverage report.

A separate patch material normally requires another GLB primitive. Current
Sculpt and Native UltraTex existing-mesh admission require one primitive. Before
shipping that option, choose and test one of these contracts:

- qualify multi-primitive static re-entry and preserve material boundaries; or
- publish a repair copy with a precise compatibility reason for tools that
  cannot reopen it, rather than stripping the second material automatically.

A later optional full UV/bake copy can consolidate materials, at the explicit
cost of new UVs and texture transfer. The current game bake includes reduction
and therefore cannot be reused wholesale for an exact repair. Extract and
qualify a topology-preserving bake path first. Retained normal/AO maps also need
review around a newly closed surface; changing geometry can invalidate baked
lighting/detail relationships.

## Proposed API and execution contract

These are proposed routes, not existing endpoints:

- `GET /api/v1/models/{id}/repair-options`: admission, source SHA-256 and bounded
  component/loop descriptors. Paginate large lists; never use sampled display
  edges as operation IDs.
- `POST /api/v1/models/{id}/repair-plans`: source SHA-256, server-issued selection
  ID, operation and explicit surface policy. Return a queued CPU operation ID.
- `POST /api/v1/models/{id}/repair-plans/{plan}/commit`: exact source and plan
  hashes. Publish the verified candidate as an immutable linked copy.
- A scoped cancellation/discard operation removes only the account's plan.

Use the normal job queue, cancellation and ownership checks in both Desktop and
Server. New plan directories/job kinds need explicit registration in job lookup,
snapshots, quota accounting, rollback, cleanup and transfer/export handling.
Do not bypass `ServerRuntime.submit` or its final actual-size quota check.
Include temporary candidates and optional bakes in storage reservations.

Bind the plan to source bytes, exact selection, algorithm/version, parameters,
candidate GLB hash and measured changes. Recheck source identity before and after
publication. Hash these inputs for idempotent retries and refuse altered existing
outputs. Record fresh derivative settings and provenance, not stale generation
recipes. Expired, cancelled or changed-source plans cannot be committed.

## Delivery order and qualification

1. Exact boundary/component inspection and explicit fragment-removal copies.
2. Selected small-loop fill preview, GLB-preserving patch writer and the chosen
   material/interoperability contract.
3. Optional patch texture transfer with coverage and visual review.
4. Selected-cap removal to expose a surface opening. Explain thin-shell results.
5. Through-cuts/boolean passages with interior walls, UVs and texture work.

Test each stage on procedural fixtures before user assets: UV-split closed
meshes, one/two holes, concave/nonplanar loops, branched boundaries, nearby thin
walls, nonmanifold edges, intentional handles and legitimate detached parts.
Verify exact untouched channels, source/output immutability, winding, index
validity, bounds and expected changed regions. Reject a selected fill that
modifies another loop. Independently test nearby intersections; a library flag
is not sufficient evidence. Keep whole-mesh self-intersection and artistic
quality limits explicit.

Desktop and Server HTTP/MCP coverage must include stale plans, concurrent
commits, cross-account IDs, cancellation, quota refusal/rollback, retries and
unsupported rigs/material layouts. Measure memory and latency on representative
HD inputs before raising the repair pilot's admission limits. Texture seams,
silhouette and intended openings require human review.
