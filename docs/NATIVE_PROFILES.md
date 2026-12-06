# Standalone generation profiles

In **Create**, the optional **Start with a goal** panel suggests an existing built-in profile for a game asset, a detailed model or a character to animate. Selecting a goal previews the suggestion; **Use profile** explicitly applies it to the current form. Saved profiles, history and the startup profile keep their existing controls. The selected recipe's observed times remain in **Generation Settings**, and **Advanced settings & current graph** opens its usual editor. A character still needs a reviewed mesh and a separate rigging step in **Animate**.

**Improve an existing model** opens the same import dialog as the collection, or takes you to models already in your collection. Component readiness and missing-component explanations come from Studio's current catalogue. Native UltraTex recipes link to the existing component notices and distinguish the separate **UltraTex · 2K (local preview)** compatibility option.

Select **High Detail** or **Game Asset** in **Create → Generation profile**. Both profiles organise **Advanced Settings** into Reference, Geometry, Mesh finishing and Texturing. Each stage has its own settings and contextual help. **Reset workflow settings** restores the tested recipe. The batch and retry editors use the same groups.

Create opens with **High Detail** when its local geometry runtime is ready, with **High Detail (Props)** as the fallback. **Use at startup** saves a browser-specific choice.

**High Detail · Pixal3D Multi-view** is an additional built-in profile for every workspace in Desktop and Server. Selecting it opens multi-view input: supply a front image and at least one matching side or back image, with up to four views in total. Its 1024 Pixal3D geometry is followed by the native High Detail refinement and a 2K UltraTex material pass, targeting 2,000,000 triangles. The additional images guide the initial geometry; native refinement and UltraTex use the front reference. The default profile and startup selection remain unchanged. **Save a copy** creates an editable personal multi-view recipe.

**Game Asset · Pixal3D Multi-view** is an additional **experimental** profile.
It uses two to four matching images for Pixal3D geometry at 1024. Its distinct
multi-view defaults use QuadDC at 1024, WTiVo input/output grids at 768 and
4,000,000 WTiVo proxy points, followed by Game Asset reduction, PEC UV and normal
baking. Dense donor reduction keeps voxel rebuilding and triangulation enabled,
with a relative voxel size of 0.0015 instead of the single-image recipe's 0.001.
This coarser donor voxel can soften fine geometry and the detail transferred into
normal maps. The 12,000-triangle game-reduction settings are unchanged. UltraTex uses 768 px
internal color and metallic/roughness views, baked to a 2K atlas. The triangle
target remains 12,000 and texture token chunks remain 4096. Materials use the front image;
UltraTex synthesizes its own material views. The graph exposes the active finishing
and material controls. Single-image geometry controls are unavailable for this
profile and changed values are rejected rather than ignored. **Save a copy**,
**Reuse settings** and **Retry** retain multi-view mode, references and angles.
Installed components and full GPU qualification are separate states. The owner
or Server administrator can explicitly enable an unqualified combination in
**Components → Experimental workflows**, after reviewing its warning. This does
not create a qualification receipt or bypass missing dependencies. Compared with the
single-image Game Asset defaults (1536 grids, 12,000,000 WTiVo proxy points and
1024 px texture views), the smaller grids, fewer proxy samples, coarser donor voxels and smaller views
may soften geometry, surface closure and texture detail. They do not
guarantee a VRAM ceiling or a successful run on every GPU. The single-image
recipe, `game_d` and startup selection remain unchanged. Existing explicit
settings in personal recipes and saved jobs take precedence over the new
multi-view defaults; copying the builtin or filling missing fields uses its
distinct defaults. Reset restores the selected recipe. No general quality or
runtime improvement is claimed.

Select **Open workflow graph** to display connected nodes in the central workspace. Drag the grid to pan, scroll to zoom, and expand a node to edit its parameters directly. The graph and the form share the same values. Escape or **Close workflow graph** returns to the 3D preview. **Figure Master** and **High Detail (Props)** have a shorter graph with the sections used by Studio's standard pipeline. Their nodes edit the same settings as Advanced Settings, and **Save a copy** stores the resulting recipe.

Pixal3D reconstructs in the input camera's frame, so an elevated or tilted reference can produce an inclined model. Studio's Pixal3D reference brief recommends a level front camera and consistent framing across separate multi-view images. See the [Pixal3D coordinate convention](https://arxiv.org/html/2605.10922v1#S3.SS2.SSS1).

For a completed static model, use **Prepare → Orientation & ground** to preview pitch, yaw and roll, choose the pivot and create an oriented copy. Compatible static GLBs use a lightweight CPU operation that preserves topology, UVs and embedded material images. Ground placement uses actual rotated vertices. The original model stays available for comparison. Rotation adjusts the whole object; uneven feet or other shape defects can still require mesh editing. This tool is available in Desktop and Server.

During generation, open **View generation graph** on the selected job or open its graph from the queue. The graph shows the job’s saved settings, the stage reported by the worker and overall progress. Phase buttons and **Follow stage** help navigate long workflows.

High Detail saves small images of the first repaired surface, the refined surface and a checker projected with the generated UVs. As UltraTex finishes its views, the graph adds front, back and top thumbnails grouped into **Base color** and **Metallic & roughness**, followed by the **Baked atlas**. Each image appears only after that result exists. Click an image to enlarge it. Completed jobs show the previews they retained, including after an error or cancellation. The images use CPU rendering or already-generated views.

During UV preparation, the stage label also reports xatlas **Computing charts**, **Packing charts** and **Building output meshes**, with the native counter for each phase. Overall progress stays at 90% until the UV work completes; the phase counter is not an estimate of remaining time.

For new opaque High Detail jobs using UltraTex and a UV atlas, Studio saves a
verified private restart point before UV processing and a completed UV donor
before materials. After failure or cancellation, open **Queue → Edit and retry**
and choose **Resume UV and materials** or **Resume materials** when available.
Recovery creates a linked attempt with the original references, seeds, height and
recipe; only priority can change. Pre-UV recovery restarts chart calculation and
does not resume inside xatlas. It loads no GGUF/DINO generation models. Other
workflows and historical jobs without a checkpoint retain full retry and explain
why recovery is unavailable. Checkpoints count toward Server disk quota, follow
the existing generation credit rules and are removed after successful output.

New native generations retain small geometry measurements at existing CPU handoffs. **Model diagnostics → Geometry through generation** compares triangle counts and the smallest-to-largest extent ratio without retaining additional meshes. The downloadable diagnostic report includes these measurements and a limited generation context, excluding names, paths, prompts and logs. A very thin measured surface is an informational finding: it can be intentional and does not prevent export. Older models only have their final geometry measurements. These checks do not identify a generation defect's cause or certify visual quality.

High Detail also saves the effective geometry cutout, model conditioning image,
and a decoded-surface preview before reconstruction. UltraTex exposes its own
reference preparation separately. See [reference and generation diagnostics](GENERATION_REFERENCE_DIAGNOSTICS.md)
for inspecting these stages and downloading a private support ZIP.

Use **Save a copy** to name your own **Game Asset** or **High Detail** recipe. It stores the geometry engine and workflow settings. The reference image, model name, height and seeds belong to each generation. Select the saved recipe to restore its settings, or choose **Edit this profile** to update it. Existing jobs retain the recipe they used.

**High Detail** uses TRELLIS.2 4B GGUF Q4_K_M, 1024 cascade, a second shape pass, two QuadDC and MeshLib iterations, and a target of 2,000,000 triangles. **Geometry engine** selects the first mesh generator. For single-image jobs using PiXal3D, Studio generates the first mesh at 1536 and uses the same QuadDC, refinement and material stages afterward. Seed values are saved per stage. Model scale and ground placement are applied as a scene transform to the completed GLB. When UltraTex is installed, new runs default to the same 2K multiview pass as Game Asset, applied to the finished High Detail mesh and its existing UVs. Under **Texturing → Texture generation**, **TRELLIS.2 PBR** uses a 4K atlas and 25 texture steps by default. Saved generations retain the method in their recorded recipe.

With **UltraTex**, High Detail prepares its foreground mask on the CPU while the geometry pipeline runs. For opaque meshes that need UVs, Studio unwraps the finished surface and sends its UVs and normals directly to UltraTex. UltraTex generates the final colour, roughness and metallic maps at the selected atlas size.

**High Detail · Characters** is a built-in single-image character recipe with
BiRefNet foreground isolation and UltraTex 4K materials. It keeps High Detail's
geometry settings and requires the installed BiRefNet and UltraTex components.
Inspect hair, crowns and accessories in the saved cutout before judging the final
model. The original **High Detail** remains selected at startup. Profile copies,
object-specific seeds and saved generation recipes keep their existing behavior.

Characters also enables **Texturing → Reference facial colors**. After UltraTex,
this optional CPU pass matches one clear frontal face in the original image and
the generated model, then blends local reference colors into the existing atlas.
It preserves geometry, UVs, placement, alpha and other PBR channels. It can retain
the reference image's lighting; compare the result under the same viewing light.
Turn the option off to keep the generated UltraTex colors. Ordinary High Detail
and older recipes keep it off.

An unavailable local face detector, uncertain or nonfrontal face, unsupported
surface or failed safety check leaves the generated materials intact and records
an explicit skipped result. No component is downloaded by this step. It can add
CPU processing time after the materials pass; the progress text reports the
current substep. This changes appearance only and does not correct facial shape.

High Detail completes geometry and UV preparation in a separate process that exits before UltraTex starts. This releases its model weights, CUDA context and native allocation pools at the phase boundary. During native UltraTex, only the active VAE encoder or decoder occupies GPU memory; both are offloaded during diffusion. These changes preserve the saved sampling settings, seeds, geometry and material recipe.

High Detail runs in the Studio worker with an optional portable GGUF component and local model weights. The component uses the CUDA backend. The settings mark unavailable backends and inputs ignored by the upstream recipe. **High Detail (Props)** uses the earlier Studio recipe for objects.

**Game Asset** takes an image through PiXal3D or TRELLIS.2 at 1536, QuadDC, WTiVo, LOD Tailor, PEC UV unwrapping and a 2K normal bake. UltraTex generates twelve colour views and six metal/roughness views by default. The target is 12,000 triangles. Advanced controls include reference framing, shape sampling, reconstruction, UVs, normal baking, and UltraTex settings for prompts, views, atlas and memory. Component names and options specific to the original graph host show the values required by the installed native runtime.

During WTiVo, Studio shows the current operation, elapsed time and the 40-minute limit for that step. The full generation also includes shape generation, reduction, baking and texturing.

The profile picker shows the availability of each verified local component. Game Asset uses an isolated Python environment, optional native geometry and UltraTex packages, local weights and the Blender installation already detected by Studio. Existing standard generation methods have their own component requirements.

For completed native models, **Prepare → Texture Projection** uses the model's scene placement and its existing UVs. **Finishing board** can create an UltraTex 2K texture copy from the saved reference. **Game Copy from HD** can bake a separate lower-detail model. **HD Master Finishing** appears for assets with a reusable generation cache.

## Windows Setup

Select **TRELLIS.2 image-to-3D**, then **High Detail and Game Asset**. After you accept the FLUX.2 Klein 9B and MeshLib terms, Setup prepares PiXal3D and TRELLIS.2 geometry, mesh finishing and the native UltraTex runtime. The Studio worker runs these workflows locally. The **UltraTex · 2K preview** entry in Setup is a separate six-view compatibility component. Use **Repair or resume components** to finish an interrupted native installation. See the [Windows Setup guide](WINDOWS_SETUP.md#standalone-generation-profiles).

## Runtime configuration

Studio reports the availability of each locally verified engine and texture method in the profile picker. The following files describe the native runtimes for diagnostics or manual installation.

On Windows, `"interactive_compute": true` in `config/runtime.json` enables background CPU/GPU scheduling and four-thread CPU budgets for generation workers. Sampling uses its normal loop and the saved recipe and seeds. Native UltraTex also applies this CPU budget to its raster workers and math pools.

For local diagnostics, `TRELLIS_PIXAL3D_TRACE=1` enables synchronized timings of DINO, NAF and the diffusion attention/MLP modules. The worker records aggregated durations in `pixal3d-timing.json` in its job folder. This diagnostic synchronization adds overhead and is enabled separately from interactive scheduling.

### Game Asset multi-view qualification

By default this experimental combination requires a complete local GPU test of
the current multi-view recipe, or an explicit host opt-in in **Components**.
Required runtime/component checks still apply with opt-in. The command uses the same distinct
1024 QuadDC, 768 WTiVo grids, 4,000,000 proxy points, relative donor voxel size
0.0015 and 768 px UltraTex defaults as the builtin profile, not the
single-image recipe. Installing the monoview components does not qualify it. A local Desktop
owner or Server administrator can run the following command from the installation
folder in PowerShell, with two matching references and the installed components:

```powershell
.\.venv\Scripts\python.exe installer\install_native_workflows.py --qualify-game-multiview "front.png" "left.png" --side-angle 90 --seed 42
```

The second image depicts the subject's left side; use `--side-angle 40` for a
matching three-quarter view. Keep other Studio/Server computations idle. This
command is an explicit full GPU generation outside the Server queue and credit
system. It reuses installed runtimes and weights and downloads nothing. The
normal FLUX.2 Klein 9B and other component terms still apply.

Inputs, effective recipe, progress log, exported GLB and the technical result
remain in a new private `temp/game-multiview-qualification-*` folder for review.
Use `--qualification-output temp/my-qualification` to choose another new private
subfolder of `temp` or `qa`. Existing output folders are never overwritten.
Only a completed generation with a structurally valid textured GLB and baked
normal map records the separate `pixal3d_multiview` entry and its recipe-bound
receipt in `config/native-game-asset-verified.json`. Failure or interruption
preserves the previous receipt. Reload Studio's profile catalogue afterward.
The recorded hash is computed from the effective recipe passed to the worker.
An older receipt for different defaults does not qualify this recipe, and a
geometry-only finishing replay never activates the complete workflow.

This qualifies technical execution, not visual quality. Review silhouette,
openings, UVs, baked normals and material fidelity in the retained GLB. The profile
remains experimental. A guided qualification through the normal product queue is
a future ergonomics improvement. A component repair that recreates the native
verification receipt can require qualification again. Experimental consent is
stored separately in `config/native-workflow-opt-ins.json`, scoped to the
geometry backend, view mode and current default recipe. It is revocable and does
not accept any model licence. A changed default recipe requires a new opt-in.

### High Detail geometry

Run `python native_high_detail_portable.py PIPELINE_SOURCE GGUF_OPERATORS_SOURCE INSTALLATION` with local copies of the pinned source trees. The command verifies the source files it adapts. The required revisions are declared in the script. It produces a standalone Python package and preserves the upstream license files.

The `config/native-high-detail.json` file uses schema `1` and defines `package` for the generated package, `models` for the weights root and `u2net` for the directory containing `u2net.onnx`. The weights root contains `Trellis2` and the local DINOv3 files. Optional `python_paths` points to local dependency directories where needed. All paths can be relative to the configuration directory.

### Game Asset and standalone UltraTex

- Geometry uses `config/native-pixal3d.json` for the isolated Python interpreter, portable shape architecture, BiRefNet source, MoGe source, dependencies and the weights root. The standalone UltraTex foreground step uses the configured Python, local BiRefNet source and its checkpoint.
- Game Asset finishing uses `runtime/native-game-geometry/runtime.json` and its adjacent `character-05-recipe.json`. This runtime points to the verified QuadDC and CuMesh dependencies, UV operators, and the mesh finishing toolkit. It also requires WTiVo and a Blender installation detected by Studio.
- Standalone UltraTex uses the isolated Python under `.tools/wtivo/runtime` and the pinned operators in `runtime/native-game-texture`. It reads compatible Game Asset Python packages from their installed paths. Setup adds any UltraTex packages that are missing from those paths. The worker checks its sources and checkpoints before inference.
- The native and compatibility components can use the same PiXal3D or UltraTex checkpoint when their manifests pin the same path, size and SHA-256. Both readers use the installed weight directly. New shared downloads use `models/native-pixal3d` or `models/native-game-texture`, and existing compatible weights can stay at their original locations.
- Game Asset readiness depends on local engine verification and installed prerequisites. Full workflow qualification remains distinct from explicit experimental opt-in; enabling an unqualified workflow never marks it qualified. The native adapters do not launch a ComfyUI server.

### Optional High Detail background model

In a High Detail profile copy, **Advanced Settings → Reference preparation → Background removal model**
can select U2Net or BiRefNet. U2Net remains the default, including for saved recipes
that predate this choice. The setting is ignored when Remove Background is off.
BiRefNet currently requires TRELLIS.2 GGUF geometry, UltraTex materials and the
installed native BiRefNet CPU mask component; other combinations are rejected
with an explanation. No automatic fallback or component download is performed.
The one CPU mask is shared by geometry preparation and UltraTex, so geometry waits
for it before loading its model weights. Existing geometry/material settings do
not otherwise change. Inspect the captured cutout and conditioning image: masks
can still remove fine features. Save a profile copy to retain an explicit choice.
