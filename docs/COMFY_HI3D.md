# Hi3D ComfyUI high detail component

This optional component runs the pinned ComfyUI implementation of TRELLIS.2, Hi3D and UltraTex in four sequential Python processes: geometry, UV preparation, prompt encoding, then materials. Each owned process tree must exit completely before the next starts. It keeps the complete refined surface for UV preparation and texturing. It does not use the older native Hi3D port, reduce the result to a low-poly target, or silently fall back to another generator.

The two recipes are `hi3d_comfy_1024` and `hi3d_comfy_1536`. They use the actual ComfyUI nodes; the higher resolution has a larger memory and processing cost. Availability of a recipe is not a GPU qualification, a guarantee of anatomical fidelity, or evidence that every resolution has completed a full textured generation on the local machine. Source images with small faces, hidden fingers or ambiguous shapes still require review.

## Editing and following a generation

Both profiles provide editable advanced settings and their full operator graph. Seeds, sampling steps, guidance, reference cropping, remeshing, UV layout, texture prompts, views, atlas baking and texture memory settings are validated and sent to the actual nodes. Model/resource paths and the profile's cascade stages remain pinned. Personal copies retain their named settings, and retrying an older job hydrates missing settings from its original defaults. Reset restores the upstream defaults without changing graph connections.

Editing Texture Size also updates UV Atlas Size, and editing UV Atlas Size to a supported texture size updates Texture Size. This works in the form and graph, including personal copies; the original defaults remain 2K. The schema API continues to reject recipes whose UV preparation and texture baking atlas sizes differ.

The monitor follows the actual operator IDs and saved values, including historical jobs that stored an empty options dictionary. Available previews come from the actual reference crops, decoded surfaces, UV layout, aligned reference, generated texture views and base-color atlas. They appear only after their nodes produce an image; a failed run keeps the previews it actually reached. Preview creation is optional and cannot fail the generation.

Complete geometry is checkpointed before UV/material execution and retained with diagnostic logs if a later stage fails, subject to the account's storage quota. Cross-process transport uses validated, hashed NumPy tensor files without pickle, mesh conversion or normalization. The prompt encoder exits before diffusion weights load; offloading it to CPU alone does not release its memory. Positions, indices, normals, UVs, prompt conditioning and reference image/mask tensors retain their values and dtypes across each handoff. Copy-on-write reads protect the checkpoint from later edits. Handoff files are removed after success and retained after failure, subject to quota cleanup. This is a checkpoint, not an automatic texture-resume feature.

Windows workers keep up to 24 GiB committed memory, four CPU cores and below-normal priority. The free-RAM stop threshold is 4 GiB on a 32 GiB PC; a stop records the exact available and reserved bytes. The UV packer uses the pinned Numba CPU backend when installed; small packing fixtures validate compatibility, not full HD hardware capacity.

## Installation status

**Manual optional component. It is not currently offered or provisioned by Windows Setup.** The current local installation can be configured independently, and an installation-wide configuration makes the profiles usable by Studio accounts when the shared runtime is available. This document and the manifest do not install dependencies, download weights, accept model terms or change account permissions.

The source and asset inventory is [comfy-hi3d-manifest.json](../installer/comfy-hi3d-manifest.json). [requirements-comfy-hi3d.txt](../installer/requirements-comfy-hi3d.txt) pins the installed dependency versions for Windows x64, CPython 3.11 and PyTorch 2.11 CUDA 13.0. It is a **version lock**, not a complete wheel artifact hash lock or a qualified clean installer. Install it only into a dedicated environment after reviewing the dependencies; do not replace Studio's shared Python packages.

Required source revisions:

| Source | Revision |
|---|---|
| ComfyUI 0.45.4 | `2aa4d535a76e4b6acf6a94f263bc482430c396dd` |
| Aero-Ex Hi3D | `227d18f4fb8938e73ef5f4675a3656aa8d337f76` |
| UltraTex ComfyUI nodes | `4dea3ff0c61e0ec0aa82808ffe2299f14089db92` |
| ComfyUI-GGUF | `4dfc025e4be06ba9c210bd1189546f7af67f445d` |
| ComfyUI-Memory-Cleaner | `3357282290278c96ffa0da180d43bc5eac5f2286` |

Keep the upstream licence and notice files inside each source checkout. The manifest records those files and their hashes. A similarly named node pack or the older VisualBruno Hi3D runtime is not interchangeable with these revisions.

## Models and storage

The manifest lists fifteen required model files, with exact sizes and SHA-256 values:

- Six geometry/vision files reuse `models/native-pixal3d`, as pinned by `native-game-geometry-manifest.json`.
- DINOv2 and CLIP reuse `models/hi3d`, as pinned by `hi3d-manifest.json`.
- Hi3D uses `models/hi3d-comfy/checkpoints/hi3d_v1_int8.safetensors`, revision `10e577aabc5c3c748f56b1fcc91178f581039312` from Aero-Ex. The older separate transformer files are not this checkpoint.
- Six texture files reuse `models/native-game-texture`, as pinned by `native-ultratex-manifest.json`.

Use ComfyUI's `extra_model_paths.yaml` to reference the real model directories. Do not copy model stores into job or QA folders, create filesystem aliases, or infer readiness from an unrelated cached file. Selector values must match the relative filenames ComfyUI reports, including the two encoder subdirectories. Verify the manifest hashes before creating or updating the runtime configuration.

## Manual runtime configuration

An administrator provides `config/comfy-hi3d-runtime.json`. Paths are resolved relative to that configuration file. Its shape is:

```json
{
  "schema": 1,
  "python": "../.tools/comfy-hi3d/venv/Scripts/python.exe",
  "comfy": "../runtime/comfy-hi3d/ComfyUI",
  "model_paths": "comfy-hi3d-model-paths.yaml",
  "weights": []
}
```

This illustrates the path fields, not a ready configuration: **populate `weights` with every manifest model record**, using paths relative to `config`, and retain each record's exact `bytes` and `sha256`. Existing canonical runtime locations may be referenced directly instead of moving a working installation. Keep this configuration outside version control; do not put account information or credentials in it. A correct configuration points only to an installed, verified runtime and weights, never to private QA artifacts.

The backend checks the configured executable, ComfyUI source revisions, model files and recipe before execution. Each phase uses separate temporary input, output, cache and scratch directories and records its executable graph, log, process ID, completion and sampled resource usage. Only the successful material phase publishes a validated final GLB. Cancellation terminates the owned process tree. Windows resource limits apply to that tree: four cores, below-normal priority and a memory ceiling up to 24 GiB, bounded further by installed RAM. A free-RAM guard can stop a run. These controls do not establish that a small GPU or a busy computer will complete every recipe.

### Windows runtime path qualification

A Server material run failed when UltraTex attempted to create an atomic workset JSON temporary file. The cache directory existed and RAM was available. A real Windows CPU filesystem reproduction isolated the long temporary filename at the legacy path-length boundary; this was not evidence of Server cleanup or a memory stop. The final JSON filename can fit while its added UUID and `.tmp` suffix do not.

The material phase binds node 387's `spill_directory` internally to `c` inside its private phase workspace. This resource path is locked rather than inherited from editable profile settings. Cache files remain inside the job's storage boundary and Server quota accounting; model paths, sampling parameters and upstream node sources remain unchanged. No filesystem aliases or global Windows registry changes are required.

Before qualifying a new or changed Windows runtime, reproduce its complete Server path on the real filesystem: the actual installation root, a 32-character account ID, a 32-character job ID, the real phase temporary directory, and the longest cache hash, metadata extension, UUID and atomic-write suffix. Exercise the same writer through a CPU regression before GPU inference, including a case where the final path fits but the temporary path does not. A short QA directory or successful Desktop run does not qualify the Server layout. The shorter cache directory is not a guarantee for arbitrarily long installation roots.

The filesystem regression and an end-to-end textured generation are separate checks. The path correction still requires a fresh complete GPU run and visual review; neither successful recovery nor general hardware compatibility is claimed here.

## Terms and attribution

**Powered by Hi3D 1.0.** Review the existing [Hi3D agreement](../licenses/Hi3D-1.0-LICENSE.md), [DINOv3 agreement](../licenses/DINOv3-LICENSE.md) and [FLUX.2 Klein non-commercial terms](../licenses/FLUX.2-klein-base-9B-LICENSE.md) before use. Hi3D's terms and the texture model's terms are separate. A permissive Studio licence does not replace them, and installing files does not establish a recorded consent.

The UltraTex branch uses the FLUX.2 Klein base 9B non-commercial model licence. Do not describe the complete textured pipeline as commercially unrestricted because Hi3D itself permits commercial use subject to its own conditions. Source licences also remain separate; see [third-party notices](../licenses/COMFY_HI3D_THIRD_PARTY_NOTICES.md).

## Work remaining before Setup distribution

After local visual approval, integrate this component into Windows Setup. Download missing pinned weights (including the unified Hi3D INT8 checkpoint), verify their SHA-256 values, reuse already verified shared models, and support interrupted-download resume and repair. Keep component selection and model terms explicit.

A supported installer still needs an install/repair/resume entrypoint with explicit terms review, complete source-archive and wheel hashes, absent-dependency and clean-install qualification, component status and selection wiring, payload verification, and release review. No automatic installation or repair action should be advertised until that path exists and is tested.


## Experimental Hi3D 1024 Low Poly profile

The separately named Low Poly profile reduces the generated mesh before UVs and UltraTex.
It defaults to 12,000 target triangles and 2K textures; the target is editable in the
profile and in the LODTailor node. The dense Hi3D profiles do not change. On Server,
only administrators can use Low Poly. As with the dense profiles, Windows Setup does
not provision the optional Hi3D runtime or download its dependencies.

An existing Hi3D runtime must also have the three revisions pinned in
[`LOW_POLY_PINS`](../hi3d_comfy.py) in its ComfyUI custom nodes: LODTailor Mesh
Trimmer, LODTailor Bake Forger and WTiVo Fast Merge by Distance. Configure
`low_poly.blender` in the private `config/comfy-hi3d-runtime.json` to point to a
Blender executable, using a path relative to that configuration file or an
absolute local path. Do not commit the runtime configuration.

The reduction, normal baking and merge stages follow PixelArtistry Hi3D04, linked in
[recipe provenance](COMFY_HI3D_PROVENANCE.md). The authored upstream changes
retain their [MIT notice](../comfy_workflows/PIXELARTISTRY-HI3D-MIT-LICENSE.txt);
external code and weights retain their own terms. A triangle target is not a
guarantee of watertight geometry, rig readiness or engine compatibility.
