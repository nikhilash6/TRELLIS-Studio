# Inspect the reference and geometry used by High Detail

New High Detail generations keep previews of the actual preparation steps.
Open the generation graph and expand **Reference** to compare the original,
the foreground cutout used for geometry and the RGB image passed to the geometry
model. These are saved outputs of the preparation, not recreated illustrations.
Open an image to inspect or download it at its saved resolution.

Geometry and UltraTex can prepare different foreground masks. Under UltraTex,
the graph also shows its foreground cutout preview and the aligned first-view
conditioning image actually used after reference fitting. The cutout preview is
bounded to the sampling resolution; the aligned conditioning image retains that
resolution exactly. A missing or wrongly removed accessory should be checked in
both inputs before adjusting geometry or material sampling.

The geometry node now retains a preview and small measurements immediately after
decoding, before the first reconstruction, reduction and repair. Compare it with
the first repaired surface, refined surface and final model to locate where a
shape changes. The raw preview uses the export coordinate frame for display;
its source geometry and sampling settings are unchanged. Extra raw meshes are
not retained by default.

**Very thin geometry detected** is an informational finding. Flat objects can be
intentional. The message does not block generation, saving or export, and it does
not establish the cause of an unwanted flat result. Older generations display
only the inputs and measurements they actually retained.

## Download support information

Use **Download support ZIP** from the generation graph or Model diagnostics.
It also works for an interrupted or failed generation when support information
exists. The download contains a bounded log snapshot, limited generation
settings, geometry measurements and reference preparation metadata when present.
Missing data is listed explicitly. It does not contain reference images, the
model, account configuration or a complete personal recipe.

The log receives automatic redaction of recognized paths, credentials and other
private fields. Review it before sharing: automatic redaction cannot recognize
every private detail in arbitrary component output. Downloading never publishes
or sends the ZIP. Original images and a GLB can be shared separately by choice.
On Server, the download belongs to the selected model's private workspace and
uses no generation credits or persistent ZIP storage.

These additions improve inspection and reproducibility. They do not change the
High Detail defaults or certify facial fidelity, material quality or topology.
Keep a control recipe and change one factor at a time when comparing results.
