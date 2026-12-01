# TRELLIS Studio 3.17.0

Studio adds a built-in High Detail Pixal3D multi-view profile, richer generation graphs and a way to correct a static model's orientation on a separate copy. Generation workers release more memory between phases, and the graph distinguishes image preparation, geometry, UV processing and material synthesis more accurately.

## Pixal3D multi-view in High Detail

- Choose **High Detail · Pixal3D Multi-view**, an additional built-in profile in the Windows Desktop and Server editions, from the profile picker. Supply a front image and at least one matching side or back image, with up to four references. The default recipe uses Pixal3D geometry at 1024, native High Detail refinement and a 2K UltraTex material pass, targeting two million triangles.
- **Save a copy** creates an editable personal multi-view profile. Retry, history and collection transfer retain its native workflow options and original references. REST and MCP requests can select the built-in profile and supply its workflow options.
- The additional views guide the initial geometry. Native refinement and UltraTex use the front reference, and UltraTex synthesizes its own material views. Running the default recipe requires the optional Pixal3D multi-view and native High Detail and UltraTex runtimes. The FLUX.2 Klein 9B and MeshLib licence terms still apply. [Native profiles](https://github.com/yoslo59/TRELLIS-Studio/blob/v3.17.0/docs/NATIVE_PROFILES.md) · [Third-party notices](https://github.com/yoslo59/TRELLIS-Studio/blob/v3.17.0/THIRD_PARTY_NOTICES.md)

![Four reference views and an intermediate geometry preview in the generation graph](https://raw.githubusercontent.com/yoslo59/TRELLIS-Studio/v3.17.0/docs/screenshots/pixal3d-multiview-live-graph.png)

*Four reference images, the decoded surface and stage timings, shown while native geometry refinement is running.*

## Visual workflow graphs

- Inspect original and prepared references, the decoded Pixal3D surface, repaired and refined meshes, a checker on the actual UVs, UltraTex views and the final color atlas as those files become available. Small previews reuse existing pipeline outputs; they do not generate new reference images.
- Open grouped color and metallic/roughness views, enlarge previews and navigate the graph with **Follow stage**. Saved previews remain available after an error or cancellation.
- Live highlighting and recorded durations distinguish reference processing from shape generation, both repair passes, UV preparation and UltraTex. UV progress reports the real chart calculation, packing and output counters. Saved custom profiles and older standard recipes use the corresponding graph.

## Orientation and memory

- **Prepare → Orientation & ground** previews pitch, yaw and roll on a completed static model and saves a linked copy. Compatible GLBs are adjusted on CPU while preserving triangle topology, UVs and embedded material images. Both the CPU and Blender preparation paths use the actual rotated vertices to place the model on the ground.
- Pixal3D can inherit the input camera's tilt. The reference brief now recommends a level front camera and consistent framing across separate multi-view images. The orientation tool rotates the entire object. Uneven feet or other shape defects may still require mesh editing.
- High Detail exits its geometry/UV process before starting UltraTex. UltraTex moves the VAE between the CPU and GPU as its phase requires and releases intermediate conditions between material passes. Standard cascade workers and native Pixal3D also release sampling and conditioning data earlier. Multi-view conditioning avoids keeping every dense view projection in memory simultaneously.
- Pixal3D sampling runs without inserted pauses. Synchronized timing is available as an opt-in diagnostic.

## Known limits and updating

Complex meshes can spend several minutes at the same xatlas chart-calculation percentage, and the remaining time depends on the mesh. Intensive Pixal3D GPU work can still slow other desktop applications.

Download **TRELLIS-Studio-3.17.0-Setup-x64.exe** and verify it with **SHA256SUMS.txt**. Once the queue is idle, close Desktop or stop Server, then run Setup in the existing installation folder and select your edition. Existing model runtimes can be reused. [Windows Setup guide](https://github.com/yoslo59/TRELLIS-Studio/blob/v3.17.0/docs/WINDOWS_SETUP.md)
