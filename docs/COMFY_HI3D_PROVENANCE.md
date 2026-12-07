# Comfy Hi3D with UltraTex: recipe provenance

These recipes use the original ComfyUI workflow, not Studio's standalone Hi3D
bridge. They keep the dense Hi3D mesh and add UV preparation and UltraTex
materials. They do not use LODTailor, Bake Forger, Fast Merge, or decimation.

## Pinned upstream recipes

- Generation: [PixelArtistry Hi3D01](https://github.com/pixelartistry/PixelArtistry-Hi3D/blob/44acae07ac383914808ac6f899a6f5cc53590f44/workflows/PixelArtistry_Hi3D_01_Image_to_Hi3D.json),
  SHA256 `f8c2cabbbacc4b41502e6d0db48b788ea65721cef5aee98a18b8efeea939335d`.
- UV and materials: [PixelArtistry Hi3D04](https://github.com/pixelartistry/PixelArtistry-Hi3D/blob/44acae07ac383914808ac6f899a6f5cc53590f44/workflows/PixelArtistry_Hi3D_04_Image_to_LowPoly_TRELLIS2_Hi3D_UltraTex.json),
  SHA256 `7fe151d2e324f06fbe43cf8da4d7c27fdbd57a66cde1eaff75dd37472cd151d0`.

The 1024 recipe retains the 48 generation nodes through `VAEDecodeHi3D`47.
The 1536 recipe adds the original nodes 49--52 and uses decoded mesh 51. The
additional pass retains its original seed 42 and 25 steps. Input-image filenames,
relative installed model filenames, output prefixes, and empty viewer widgets
are runtime/UI bindings, not sampling changes. Existing High Detail recipes are
separate from these workflows.

These are reset defaults. Named advanced edits are validated against the installed
node schemas and applied only to scalar inputs; graph connections and resource
bindings stay unchanged. Jobs retain the executable prompt and its hash so an
edited recipe can be distinguished from the upstream default.

## Dense mesh texture append

The final decoded MESH connects directly to the authored UV chain: `UnwrapMesh`
337 (`pec`, resolution 1536, padding 2, weld distance 0.0002), `MeshSmoothNormals`
338 (180 degrees), a pass-through memory-clean gate, and `UTXUnwrapMeshUVV25`
374 (atlas 2048, `keep_existing`, padding 16). The upstream file-to-mesh import is
unnecessary because the Hi3D decoder already returns a native MESH.

Preparation uses the original full image and its existing BiRefNet mask; no
second segmentation is introduced. Camera alignment remains `front` with
`native_mesh_fit`, reference zoom 1.0, and 1024 px normal views. UltraTex uses the
original Klein 9B base Q4_0 and Qwen3-8B Q4_K_M models, empty text prompts,
12 albedo/6 metallic-roughness views at 1024 px, seed 0, and 4 sampling steps. The guided
additional albedo pass retains 4 steps and denoise 0.55. The atlas is 2048 with
`surface_fill` and `sharp_anchor_v2`. These texture settings do not become
25 steps merely because the Hi3D sampling stage uses 25 steps.

Materials are applied to the same UV-ready dense mesh and exported through the
standard ComfyUI 3D exporter. The authored cache-cleaner node follows export;
execution must use an isolated output/cache directory.

Execution partitions the authored operators into geometry, UV, prompt-encoding and material
processes without changing their scalar settings. Every original operator is
retained exactly once. Cross-phase mesh/reference links use private checkpoint
nodes; all other links stay unchanged. These nodes serialize the original tensor
values and dtypes, not an intermediate GLB import or a resampled mesh. Internal
preview nodes consume actual outputs without changing them. The canonical full
prompt and each executed phase prompt are saved separately with SHA256 receipts.

This process boundary is deliberate: unloading a model or emptying a GPU cache
does not release CPU tensors still referenced by an execution cache or graph.
The owned geometry process must drain before UV starts, and the UV process must
drain before the prompt encoder loads. That encoder then exits completely
before material diffusion weights load. The memory-cleaner operator remains in the prompt graph for recipe parity; it is not the memory
isolation guarantee.

## Geometry and resource limits

UV seams can duplicate and reorder vertices. The authored nonzero UV weld can
merge nearby vertices or remove degenerate faces. Therefore these recipes do
not promise identical vertex/index buffers, triangle counts, or topology after
UV preparation. Before/after bounds, triangle-position correspondence,
components, boundaries, and degenerate faces must be checked on actual outputs.
Normals and materials also require visual review.

Installation and schema checks do not prove that a dense 1024 or 1536 workflow
fits every GPU or PC. The 1536 variant has greater geometry and UV costs. A
complete guarded run is required before claiming hardware or output quality
qualification; no automatic reduction or hidden alternate recipe is implied.

## External code and model terms

The external runtime pins Aero-Ex Hi3D, UltraTex, ComfyUI-GGUF, and Memory
Cleaner separately. UltraTex uses
[`4dea3ff`](https://github.com/Mstafa-awad/UltraTex-ComfyUI-nodes/tree/4dea3ff0c61e0ec0aa82808ffe2299f14089db92),
ComfyUI-GGUF uses
[`4dfc025`](https://github.com/city96/ComfyUI-GGUF/tree/4dfc025e4be06ba9c210bd1189546f7af67f445d),
and Memory Cleaner uses
[`3357282`](https://github.com/Mstafa-awad/ComfyUI-Memory-Cleaner/tree/3357282290278c96ffa0da180d43bc5eac5f2286).
Their upstream license files remain authoritative: ComfyUI/UltraTex/Memory
Cleaner are GPL3, ComfyUI-GGUF is Apache2, and Hi3D has its own model agreement.
FLUX Klein 9B base weights have separate non-commercial/non-production model
terms. GGUF quantization does not remove those terms. This workflow does not
grant additional permissions for its external components or weights.
