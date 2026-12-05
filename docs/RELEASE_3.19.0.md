# TRELLIS Studio 3.19.0

Studio adds a Sculpt workshop for compatible static models, with local brushes,
protection masks, restoration and comparison with the original. This release
also improves the Create and retexturing controls and makes Collection previews
recover more reliably after Windows restarts and transient image failures.

![Sculpt workshop with local brushes, a protection mask and original comparison controls](screenshots/sculpt-workshop-3.19.0.png)

## Shape a separate copy

- Open a completed model and choose **Prepare → Sculpt workshop**. Use **Smooth**,
  **Grab**, **Inflate**, **Deflate** and **Restore**, with adjustable radius and
  strength, clay/textured views, an expandable viewport and Undo/Redo.
- **Save sculpted copy** creates a linked model in the collection. The original
  is never overwritten. The copy keeps the face indices, UV coordinates,
  embedded textures, materials and supported scene placement; normals and
  existing tangents are rebuilt for the edited surface.
- Static models can contain up to **2,200,000 vertices and 2,200,000 triangles**
  in a GLB up to **256 MiB**. Vertices duplicated at UV seams count toward the
  vertex limit. The workshop keeps the source resolution and does not silently
  decimate it. Preparation yields to the browser, and brush picking, shading
  updates and buffer uploads work on the affected region.
- Brush protection keeps coincident UV-seam vertices together and limits total
  movement to 25% of the original model diagonal. Fragile triangles constrain
  their local area while the rest of the brush can continue through successive
  strokes. Feedback stays over the preview without resizing the viewport.
- Closing or reloading warns before discarding unsaved edits. A failed save
  leaves the editing session available for another attempt. Server copies stay
  private to the account, count toward disk quota and use no generation credits.
  [Workshop guide and API upload limits](SCULPT_WORKSHOP.md)

## Protect, restore and compare

- Paint **Mask** to protect an area; **Erase**, **Clear** and **Invert** adjust
  that protection. Soft mask edges reduce brush strength. **Show mask** controls
  the blue overlay only: a hidden mask still protects the shape. Mask and shape
  brushes remember their strengths separately.
- **Restore** brings the brushed area towards the session's original shape and
  respects the current mask. Undo/Redo includes mask operations and shape
  strokes in their actual order. **Reset sculpt** restores the whole shape and
  clears undo history while keeping the mask.
- Hold **C** or **Hold to compare** to view the original at the same camera
  position. Release to return to the edited shape. Comparison preserves the
  chosen clay/textured view, positions, mask and history; editing and saving are
  disabled while the original is displayed.
- **Masks belong to the editing session and are not saved in the GLB.** A
  mask-only session cannot create a sculpted copy until the shape changes.
  Closing or reloading also warns before discarding an active mask.

## Clearer controls and reliable Collection previews

- **Start with a goal** uses compact rows with function-specific icons, starts
  collapsed and keeps profile application explicit. Existing saved recipes,
  startup choices and advanced controls remain available.
- Reference retexturing has a clearer image picker with the selected filename,
  readable action states, crop controls and a more compact list of texture
  copies to compare. Its generation settings and input limits are unchanged.
- Fix Windows Collection preview rendering when inherited compatibility
  settings cause the background browser to exit before producing images.
  Transient failures at the same image URLs can retry on later visible-card
  refreshes, with a cooldown and a bounded number of attempts. Cards outside
  the viewport are not repeatedly loaded. Textured/clay comparison remains
  available by pointer and keyboard.
- The README now links a narrated product overview with optional English
  captions. [Product demo](https://github.com/yoslo59/TRELLIS-Studio#product-demo)

## Limits and updating

Sculpt requires one compatible static indexed triangle primitive with supported
uniform positive scale/translation placement. Skins, animations, morph targets
and unsupported layouts are rejected with an explanation. The workshop does
not add or delete faces: cutting, opening a sealed passage, filling a hole,
remeshing, rebaking textures and rig editing remain separate operations.

Large deformations can stretch textures or intersect surfaces; the local
triangle protection does not detect every self-intersection. A brush can affect
up to 50,000 source vertices per dab. Undo history is bounded to 32 MiB and
32 strokes, so older strokes can leave the history. HD responsiveness depends
on the mesh, brush size, browser and hardware. Inspect the saved copy from
several angles; successful processing does not certify visual quality.

Desktop and Server share the workshop with their respective ownership and
storage controls. **Game - Default** (`game_d`), existing saved recipes and
startup choices are preserved. No new generation model or component download
is introduced by these workshop controls. Optional component terms and hardware
requirements continue to apply. Update with an idle queue and follow the
[Windows Setup guide](WINDOWS_SETUP.md).
