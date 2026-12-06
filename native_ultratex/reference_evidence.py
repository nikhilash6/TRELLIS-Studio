"""Optional bounded previews of the actual UltraTex reference, without inference."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image


CUTOUT_FILE = 'workflow-ultratex-reference-cutout.png'
CONDITIONING_FILE = 'workflow-ultratex-reference-conditioning.png'
REPORT_FILE = 'workflow-ultratex-reference-evidence.json'


def _pixels(values):
    """Match upstream pixels_u8, limiting floating-point temporaries to rows."""
    result = np.empty(values.shape, dtype=np.uint8)
    for start in range(0, len(values), 64):
        chunk = values[start:start + 64]
        if not np.isfinite(chunk).all():
            raise ValueError('Non-finite reference pixels.')
        result[start:start + 64] = np.clip(chunk * 255 + .5, 0, 255).astype(np.uint8)
    return result


def save_reference_evidence(job, image, mask, reference, *, max_side, polarity):
    """Save the real aligned input and a labelled-by-metadata cutout preview.

    Caller selects its actual yaw-zero reference at the largest branch sample
    resolution. Images and metadata contain no source paths, prompts or accounts.
    A preview failure must never fail or alter texture generation.
    """
    pending = []
    try:
        job = Path(job)
        if not job.is_dir() or job.is_symlink():
            raise ValueError('The preview job must be an existing directory.')
        if type(max_side) is not int or not 1 <= max_side <= 4096:
            raise ValueError('Unsupported reference preview resolution.')
        rgb, alpha = np.asarray(image), np.asarray(mask)
        if (rgb.ndim != 4 or rgb.shape[0] != 1 or rgb.shape[-1] != 3
                or alpha.shape != rgb.shape[:3] or polarity not in ('foreground', 'background')):
            raise ValueError('Reference pixels and mask must match.')
        height, width = rgb.shape[1:3]
        if not height or not width or height * width > 40_000_000:
            raise ValueError('Reference preview exceeds the source image limit.')
        alpha = alpha[0] if polarity == 'foreground' else 1 - alpha[0]
        cutout = Image.fromarray(_pixels(rgb[0]), mode='RGB')
        cutout.putalpha(Image.fromarray(_pixels(alpha), mode='L'))
        source_size = cutout.size
        cutout.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        aligned = np.asarray(reference.rgba.read())
        if (aligned.dtype != np.uint8 or aligned.ndim != 3 or aligned.shape[2] != 4
                or aligned.shape[0] != max_side or aligned.shape[1] != max_side):
            raise ValueError('Aligned conditioning must match the actual sample resolution.')
        conditioning = Image.fromarray(aligned, mode='RGBA')
        images = ((CUTOUT_FILE, cutout), (CONDITIONING_FILE, conditioning))
        # Publish complete PNGs atomically. Metadata is written last.
        for filename, pixels in images:
            with NamedTemporaryFile(dir=job, suffix='.png', delete=False) as stream:
                path = Path(stream.name)
                pending.append(path)
                pixels.save(stream, format='PNG')
            os.replace(path, job / filename)
            pending.remove(path)
        report = dict(version=1, source_size=list(source_size), cutout_size=list(cutout.size),
                      cutout_downscaled=cutout.size != source_size,
                      cutout_label='Reference cutout preview', mask_polarity=polarity,
                      conditioning_size=list(conditioning.size), conditioning_exact=True,
                      conditioning_label='Aligned conditioning: actual first-view input',
                      selected_view='canonical_yaw_0', max_side=max_side)
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=job, suffix='.json', delete=False) as stream:
            path = Path(stream.name)
            pending.append(path)
            json.dump(report, stream, allow_nan=False, indent=2)
        os.replace(path, job / REPORT_FILE)
        pending.remove(path)
        return True
    except Exception as error:
        print(f'UltraTex reference previews unavailable ({type(error).__name__}).', flush=True)
        return False
    finally:
        for path in pending:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
