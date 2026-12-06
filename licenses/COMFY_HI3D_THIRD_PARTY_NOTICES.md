# Hi3D ComfyUI component — third-party notices

This inventory identifies the optional external runtime. It does not relicense third-party software or models, supply missing consent, or declare the component included in Windows Setup. Preserve each upstream licence, NOTICE and third-party notice file in its original source checkout. Exact metadata hashes are recorded in [the component manifest](../installer/comfy-hi3d-manifest.json).

| Material | Pinned source and applicable notice |
|---|---|
| ComfyUI | [Comfy-Org/ComfyUI at 2aa4d535](https://github.com/Comfy-Org/ComfyUI/tree/2aa4d535a76e4b6acf6a94f263bc482430c396dd), GNU GPL v3 text in its `LICENSE` |
| Hi3D ComfyUI implementation and checkpoint | [Aero-Ex/ComfyUI-Hi3D at 227d18f4](https://github.com/Aero-Ex/ComfyUI-Hi3D/tree/227d18f4fb8938e73ef5f4675a3656aa8d337f76), `LICENSE`, `NOTICE`, `THIRD_PARTY_LICENSES.md`; Hi3D Open License Agreement Version 1.0, OCEANO HK HOLDING LIMITED |
| UltraTex ComfyUI nodes | [Mstafa-awad/UltraTex-ComfyUI-nodes at 4dea3ff0](https://github.com/Mstafa-awad/UltraTex-ComfyUI-nodes/tree/4dea3ff0c61e0ec0aa82808ffe2299f14089db92), GPL-3.0-only in upstream metadata; preserve its `LICENSE` |
| ComfyUI-GGUF | [city96/ComfyUI-GGUF at 4dfc025e](https://github.com/city96/ComfyUI-GGUF/tree/4dfc025e4be06ba9c210bd1189546f7af67f445d), Apache License 2.0 in its `LICENSE` |
| Memory Cleaner | [Mstafa-awad/ComfyUI-Memory-Cleaner at 33572822](https://github.com/Mstafa-awad/ComfyUI-Memory-Cleaner/tree/3357282290278c96ffa0da180d43bc5eac5f2286), GNU GPL v3 text in its `LICENSE` |

The Python dependency versions are listed separately in [requirements-comfy-hi3d.txt](../installer/requirements-comfy-hi3d.txt). Their own licences continue to apply. This version inventory is not a replacement for the complete dependency notices needed by a future redistributable installer.

The optional CPU atlas packer uses Numba 0.67.0 and llvmlite 0.49.0. Preserve the licence and bundled third-party notices shipped in those distributions (`numba-0.67.0.dist-info/licenses/LICENSE`, `LICENSES.third-party`, and `llvmlite-0.49.0.dist-info/LICENSE`, `LICENSE.thirdparty`). llvmlite's third-party notice includes the Apache License 2.0 with LLVM Exceptions. Their exact wheel and notice hashes are recorded in the component manifest. Small CPU fixture validation does not establish that a complete HD UV workload fits available memory.

## Existing model licence documents

These documents are already present in Studio and are referenced rather than duplicated:

- [Hi3D Open License Agreement Version 1.0](Hi3D-1.0-LICENSE.md), including its Acceptable Use Policy. The Aero-Ex node and modified INT8 checkpoint retain these terms. **Powered by Hi3D 1.0.** Outputs and a service incorporating the model have different conditions; consult the agreement for attribution and scale requirements.
- [DINOv3 model agreement](DINOv3-LICENSE.md), for the geometry conditioning encoder.
- [FLUX.2 Klein base 9B non-commercial licence](FLUX.2-klein-base-9B-LICENSE.md), for the texture branch's base model and associated terms. Hi3D's commercial permission does not remove this restriction.

DINOv2 and CLIP keep their Apache-2.0 and MIT notices documented in Aero-Ex's pinned `THIRD_PARTY_LICENSES.md`. The remaining reused TRELLIS.2, Pixal3D, MoGe, BiRefNet, Qwen and UltraTex assets retain their own licences and provenance in the referenced existing manifests. Quantization, conversion to GGUF or execution through ComfyUI does not replace those original model terms.

No images, generated user models, account data or private benchmark files are part of this notice or component manifest.
