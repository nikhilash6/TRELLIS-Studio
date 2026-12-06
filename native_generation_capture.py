"""Bounded, optional evidence of the actual native generation inputs and mesh."""

import hashlib
import json
import os
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile


REFERENCE_FILE = 'reference-preparation.json'
CUTOUT_FILE = 'workflow-reference-cutout.png'
CONDITIONING_FILE = 'workflow-reference-conditioning.png'
DECODED_FILE = 'workflow-decoded-surface.png'


def _image(folder, name, image):
    temporary = None
    try:
        with NamedTemporaryFile(dir=folder, suffix='.png', delete=False) as stream:
            temporary = Path(stream.name)
            image.save(stream, format='PNG')
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        os.replace(temporary, folder / name)
        return digest
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def capture_reference(folder, cutout, conditioning, *, source_size, source_had_alpha,
                      foreground_bounds, foreground_fraction, background_removed, padding, max_size):
    """Keep the exact pixels, without paths or source names; never change generation."""
    temporary = None
    try:
        folder = Path(folder)
        bounds = [int(value) for value in foreground_bounds]
        touches = bounds[0] == 0 or bounds[1] == 0 or bounds[2] == cutout.width or bounds[3] == cutout.height
        warnings = []
        if touches:
            warnings.append('foreground_touches_border')
        if not background_removed and not source_had_alpha:
            warnings.append('opaque_background_retained')
        report = dict(version=1, source_size=list(source_size), prepared_size=list(cutout.size),
                      conditioning_size=list(conditioning.size), foreground_bounds=bounds,
                      foreground_fraction=float(foreground_fraction), padding=int(padding), max_size=int(max_size),
                      background_removed=bool(background_removed), source_had_alpha=bool(source_had_alpha),
                      touches_border=touches, warnings=warnings,
                      cutout_sha256=_image(folder, CUTOUT_FILE, cutout),
                      conditioning_sha256=_image(folder, CONDITIONING_FILE, conditioning))
        with NamedTemporaryFile(dir=folder, mode='w', encoding='utf-8', suffix='.json', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(report, stream, indent=2, allow_nan=False)
        os.replace(temporary, folder / REFERENCE_FILE)
    except Exception as error:
        print(f'Reference preparation evidence unavailable ({type(error).__name__}).', flush=True)
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def capture_decoded(folder, mesh, orientation):
    """Measure before repair; render a view in the later export frame, without editing the mesh."""
    try:
        import numpy as np
        from generation_geometry import record
        from workflow_previews import decoded_surface, save_preview

        vertices = np.asarray(mesh.vertices.detach().cpu().numpy())
        faces = np.asarray(mesh.faces.detach().cpu().numpy())
        record(folder, 'decoded', vertices, faces, frame='stage_local')
        # A retained raw mesh is diagnostic opt-in, bounded by the existing checkpoint writer.
        if (Path(folder) / '.capture-native-geometry').is_file():
            try:
                from pixal3d_worker import save_geometry_checkpoint
                save_geometry_checkpoint(folder, 'native-decoded', vertices, faces)
            except Exception as error:
                print(f'Decoded mesh checkpoint unavailable ({type(error).__name__}).', flush=True)
        display = vertices.copy()
        direction = orientation['reorient_vertices']
        if direction == '90 degrees':
            display[:, 1], display[:, 2] = vertices[:, 2], -vertices[:, 1]
        elif direction == '-90 degrees':
            display[:, 1], display[:, 2] = -vertices[:, 2], vertices[:, 1]
        save_preview(folder, DECODED_FILE, decoded_surface, display, faces)
    except Exception as error:
        print(f'Decoded geometry evidence unavailable ({type(error).__name__}).', flush=True)
