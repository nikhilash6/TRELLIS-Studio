# Product qualification

Studio aims to make useful 3D assets accessible on local hardware. Compare a complete user workflow: choosing inputs, installation, generation, inspection, correction and export. A successful process or a dense mesh does not establish a good asset.

## A repeatable comparison

Use the same original reference, subject, target use and output budget for every tool. Retain the original image hash, supplied views, masks, framing, settings, tool/model versions and dates. Use only inputs and outputs that can be shared under their applicable terms. Keep personal configuration and full private logs out of public evidence.

For stochastic generation, use at least three recorded seeds or takes. Report the median and the worst observed result alongside selected examples. Matching a seed number across different engines does not make their random samples equivalent. Retain failures instead of quietly replacing them with successful takes.

Compare these cases separately:

| Case | What to inspect |
|---|---|
| Solid prop | Proportions, reference fidelity, surface and material boundaries |
| Thin or hollow prop | Cables, handles, grille openings, intentional holes and disconnected parts |
| Humanoid | Face, hands, limbs, pose, silhouette and reduction around joints |
| Creature | Anatomy, wings/legs/tail, skinning, contacts and motion timing |
| Two/four matching views | Front/back consistency, left/right convention and disagreement between references |
| Imported textured GLB | A new reference changes materials while geometry, UVs and placement remain intact |
| Detailed master to game copy | Target triangle budget, silhouette, UV seams and baked detail |
| Animation reuse | One clip on two compatible rigs with different proportions, before and after transfer |

Render the same cameras with the same lighting, exposure, material settings and ground plane. Include clay, textured and wireframe views. Show face/hands, small parts and rear views where relevant. Review animations at normal speed and in slow motion. Name the source of each take only after an initial blind visual comparison when practical.

## Record user-visible costs

Measure time from a usable input to a usable export, including preprocessing, queue delay and correction. Keep first-load and warm-run results separate. Record physical GPU model, driver, VRAM and system RAM for local runs, together with the whole-board GPU peak and worker/system RAM observations. Sampling intervals can miss short peaks; state the interval and gaps.

For cloud tools, report user-visible wait and any known settings. Unknown server hardware prevents a claim about equivalent per-GPU efficiency. Record the downloaded geometry count and actual texture atlas size rather than relying only on a product preset name.

Also record whether a failed attempt retained useful output, whether cancellation worked, and how much work had to be repeated. Score installation and first export on a clean supported machine separately from a developer's configured workstation.

## Measured reports

Import an externally generated GLB into a separate Studio collection, then use **Model diagnostics → Report JSON**. Run the same checks for the Studio candidate. The original GLB is preserved by import. These reports measure stored geometry and materials, not artistic quality or production readiness.

Create a neutral comparison with the standard-library command:

```powershell
python benchmark_assets.py --reference reference.png --entry "Studio=studio-report.json" --entry "Other tool=other-report.json" --output comparison.json
```

The output includes reference/report/source hashes and selected measured counts. It excludes paths, names from model metadata, prompts, logs and edge overlays. Duration, memory and human review remain explicitly unmeasured; the command never generates a winner from polygon counts or diagnostics alone. Confirm that both reports actually belong to runs made from the common reference: the tool cannot prove that relationship from a final mesh report.

## Release qualification

Maintain a matrix of **tested**, **experimental**, **unavailable** and **not tested** configurations. Qualify Windows Desktop and Server on the same inputs and changed operations. Keep Linux native qualification distinct from WSL. Use a disposable library for UI/API tests; preserve an upgrade fixture containing models, profiles, clips and account state.

For each changed operation, check a successful case, an unsupported input, cancellation/failure, recovery and original preservation. On Server also check two-account isolation, queue admission, credit accounting and disk limits. Use targeted dependency tests when the installed components have not changed.

Publish only measured results, shareable examples and known limits. Include a short tutorial for the completed workflow and an export that can be inspected independently. Product parity with another tool requires these comparisons; a feature inventory alone does not demonstrate it.
