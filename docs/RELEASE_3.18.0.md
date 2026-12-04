# TRELLIS Studio 3.18.0

Studio adds restart points for eligible long High Detail jobs, a goal-based entry into Create, new-reference retexturing for compatible static GLBs and an experimental Game Asset Pixal3D multi-view profile. Motion workshop editing is available in both Desktop and Server, and embedded skeletal clips can be saved for reuse on the same rest skeleton.

## Recover UV and material work

- New **opaque High Detail jobs using UltraTex and a UV atlas** retain a verified private checkpoint before UV processing and a completed UV donor before material synthesis. After failure or cancellation, open **Queue → Edit and retry** and select **Resume UV and materials** or **Resume materials** when available.
- A resumed attempt creates a linked card with its original geometry, references, seeds, height and recipe. It avoids rerunning geometry generation; only queue priority can change. The failed or cancelled attempt remains available for review.
- Recovery from the pre-UV checkpoint restarts xatlas chart calculation. It does **not** resume inside the solver or guarantee a shorter unwrap. Other workflows and older jobs without a checkpoint explain why stage recovery is unavailable and retain full retry.
- Checkpoints count toward Server disk quota and follow the existing generation-credit rules. Recovery data is removed after successful output. [Native profiles](NATIVE_PROFILES.md)

## Start with a goal and inspect generation evidence

- The optional **Start with a goal** panel suggests an existing profile for a game asset, detailed model or character to animate. **Use profile** explicitly applies the suggestion; saved recipes, the startup selection and advanced controls remain available. A character still needs mesh review and a separate rigging step.
- **Model diagnostics → Geometry through generation** compares measured triangle counts and the smallest-to-largest extent ratio at existing CPU handoffs. The downloadable report includes limited generation context without model names, local paths, prompts or logs. Older models retain their final geometry measurements.
- A thin-surface finding is informational and does not block export. These measurements help investigate cases such as [issue #46](https://github.com/yoslo59/TRELLIS-Studio/issues/46); they do not establish or fix its reported root cause, and do not certify visual quality.

## Retexture a static model from a new image

- Supply a new reference and optional crop to create a **separate linked copy** with new 2K color and metallic/roughness maps. Studio verifies the original positions, normals, triangle indices, UV bytes and scene placement before publishing the copy. An existing normal map is retained.
- The initial workflow accepts **one static indexed mesh surface with UV0 and an embedded square 1K, 2K or 4K color atlas**. Its output atlas is 2K. Skins, animations, morph targets and multiple surfaces are rejected before generation; supported scene placement is checked as well.
- **Low VRAM · 768 px views** is the default, using smaller internal views and 1024-token chunks. It may soften fine texture detail. **Balanced · 1024 px views** retains the standard internal view resolution and 4096-token chunks. Both keep the final 2K atlas, view count, steps, guidance, seed and checkpoint precision. Neither mode guarantees a VRAM ceiling or identical generated pixels.
- The new reference, crop, selected mode and effective settings are retained. The selected model is the base, including an already retextured copy. Server uses its existing ownership checks, global queue and disk reservation; this finishing operation uses zero generation credits. Inspect unseen sides, seams and material fidelity. The installed UltraTex component and its private, non-commercial evaluation terms still apply. [API and input limits](API.md#retexture-from-a-new-image)

## Experimental Game Asset Pixal3D multi-view

- Choose **Game Asset · Pixal3D Multi-view** and supply **two to four matching references**. Pixal3D generates the initial geometry at 1024, followed by Game Asset finishing, UV and normal-baking stages, targeting 12,000 triangles and 2K textures.
- This experimental profile has its own defaults: QuadDC at 1024, WTiVo working grids at 768, four million WTiVo proxy samples, a relative voxel size of 0.0015 for the dense donor, and 768 px internal UltraTex views before the final 2K atlas. These settings use less working memory and can soften fine geometry or texture detail. Inspect openings, recesses, thin parts and smooth curves against the references; successful execution does not guarantee their shape is preserved. The monoview defaults and explicitly saved overrides are preserved; higher advanced settings can require more memory.
- The additional views guide the **initial geometry only**. UltraTex materials use the front image and synthesize their own material views. Use consistent pose, scale and framing, with subject-relative side roles and the matching side angle. Copies, saved recipes and retries retain the supplied views and settings.
- This combination remains **experimental and unavailable until a complete local GPU test succeeds**. Installing or verifying the monoview workflow does not enable it. A Desktop owner or Server administrator must explicitly run the documented qualification command using the installed components and an idle compute queue.
- A completed, structurally valid textured output with baked normals writes a separate recipe-bound multi-view qualification receipt. Failure or interruption preserves the previous receipt. This is technical execution evidence, not visual acceptance or support for every GPU. [Administrator qualification guide](NATIVE_PROFILES.md#game-asset-multi-view-qualification)
- Fix a false WTiVo failure on Windows when stage progress is enabled: line endings in its final report are now read consistently with the ordinary subprocess path. Existing mesh checks and component pins are preserved.

## Edit and reuse motions

- **Motion workshop** edits authored clips in Desktop and Server. Server queues edits privately, reserves disk space for processing and the checkpoint, and uses zero generation credits. The selected model keeps its previous published clip set until the update succeeds; failure, cancellation or a conflicting source change preserves the previous model.
- In **Animate → Added**, use **Save to My animations** on an embedded skeletal clip. Its independent **Imported** card can be applied to another completed model with the **same rest skeleton**: joint names, hierarchy and rest transforms must match. Mesh and material variants are allowed; this does not retarget across different skeletons or morphologies.
- Joint translation, rotation and scale tracks retain their times and interpolation. Morph-target tracks, non-joint object tracks, motion-only imports and BVH are outside this workflow. Imported clips keep their original root motion. Saving and applying them uses disk quota and no generation credits. Review contacts, feet, hands, clothing and proportions after application. [Motion library and limits](MOTION_GENERATION.md#save-an-embedded-clip-for-reuse)

## Comparison and known limits

The product-qualification protocol and `benchmark_assets.py` support comparisons from saved diagnostic reports with reference and output hashes. Geometry counts are measured evidence, not an automatic visual ranking. A three-case comparison kit has been prepared, but no comparative benchmark results are measured or claimed in this release. No superiority over another product is established. [Qualification protocol](PRODUCT_QUALIFICATION.md)

Long xatlas chart calculations can still take several minutes without a visible percentage change. Stage recovery preserves a restart point; it does not fix that cost or resume an interrupted solver. Neural generation, material detail, topology, rig deformation and contacts still need review on the actual asset. Optional component terms and hardware requirements remain in effect.

**Game - Default** (`game_d`) remains the API default. Existing saved recipes and startup choices are retained. Desktop and Server share the new workflows with their respective ownership, queue and storage controls; this does not establish a new qualification for every hardware or operating-system configuration. Consult the [Windows Setup guide](WINDOWS_SETUP.md) before updating an installation with an idle queue.

Server exports remain **Finalizing export** until worker exit and quota reconciliation make the download available, so the interface, REST and MCP report completion only after publication.

![Four reference views and an intermediate geometry preview in the generation graph](screenshots/pixal3d-multiview-live-graph.png)

*Previously approved 3.17.0 High Detail example. This image illustrates the existing reference/graph workflow; it is not evidence for the new Game Asset or retexturing results.*
