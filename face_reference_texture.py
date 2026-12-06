"""Optional CPU reference-face color projection onto an unchanged static GLB.

Produces a candidate inside the caller's private working directory. It never
replaces the input model, downloads components, or uses stored face coordinates.
"""
from copy import deepcopy
import hashlib
import math
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
from PIL import Image, ImageOps

from face_projection import ProjectionSkipped, _find_face
from glb_data import accessor, image, placed_vertices, read, static_placement
from pixal3d_runtime import verified_face_detector
from texture_projection import (MAX_REFERENCE_PIXELS, TextureProjectionCancelled,
                                normalize_projection_options, project_texture, render_projection_preview)

ROOT = Path(__file__).resolve().parent
MAX_MODEL_BYTES = 512 * 1024**2
MAX_SOURCE_PIXELS = 40_000_000
PREVIEW_SIZE = 768


def _regular(path, *, directory=False):
    path = Path(path)
    if not path.is_absolute() or '..' in path.parts:
        raise ValueError('Use absolute, non-aliased local paths.')
    for parent in (path, *path.parents):
        info = parent.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError('Aliased paths are excluded from face texture projection.')
    info = path.stat()
    if not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode) and info.st_nlink == 1):
        raise ValueError('Choose an ordinary private file or directory.')
    return path


def _snapshot(path):
    path = _regular(path)
    info = path.stat()
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, digest


def head_camera(vertices):
    """Humanoid heuristic only: the subsequently detected target face must validate it."""
    vertices = np.asarray(vertices)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ProjectionSkipped('No finite model bounds are available for the head view.')
    low, high = vertices.min(0), vertices.max(0)
    height = float(high[1] - low[1])
    if height <= 0:
        raise ProjectionSkipped('The model has no usable upright height.')
    middle = float((low[0] + high[0]) / 2)
    head = vertices[(vertices[:, 1] >= low[1] + .68 * height)
                    & (np.abs(vertices[:, 0] - middle) < .18 * height)]
    if not len(head):
        raise ProjectionSkipped('The upright head region is empty.')
    lower, upper = head.min(0), head.max(0)
    span = max(.38 * height, 1.08 * float(upper[2] - lower[2]), 1.08 * float(upper[0] - lower[0]))
    center_y = float(low[1] + .85 * height)
    return dict(view='front', frame=[middle - span / 2, center_y - span / 2,
                                    middle + span / 2, center_y + span / 2])


def _four_points(detection):
    box, points, score = detection
    box, points = np.asarray(box, float), np.asarray(points, float)
    if (box.shape != (4,) or points.shape != (5, 2) or not np.isfinite(box).all()
            or not np.isfinite(points).all() or np.any(box[2:] <= 0) or not math.isfinite(score) or score < .80):
        raise ProjectionSkipped('The facial landmarks are not reliable.')
    return box, np.vstack((points[:3], points[3:].mean(axis=0))), float(score)


def _source_crop(original, detection):
    box, points, score = _four_points(detection)
    x, y, width, height = box
    roi = np.array([x + .10 * width, y + .12 * height, x + .90 * width, y + .92 * height])
    roi = np.clip(roi, [0, 0, 0, 0], [original.width, original.height] * 2)
    if np.any(roi[2:] <= roi[:2]) or np.any(points < roi[:2]) or np.any(points > roi[2:]):
        raise ProjectionSkipped('Detected features leave the conservative source face region.')
    # Keep original pixels and a small interpolation margin; never detect again
    # on this tight crop, which would discard the full-image detection context.
    bounds = (max(0, math.floor(roi[0]) - 2), max(0, math.floor(roi[1]) - 2),
              min(original.width, math.ceil(roi[2]) + 3), min(original.height, math.ceil(roi[3]) + 3))
    crop = original.crop(bounds)
    if min(crop.size) < 16 or crop.width * crop.height > MAX_REFERENCE_PIXELS:
        raise ProjectionSkipped('The detected portrait crop exceeds the supported size.')
    origin, size = np.array(bounds[:2]), np.array(crop.size)
    rect = np.clip((roi - np.tile(origin, 2) + .5) / np.tile(size, 2), 0, 1)
    return crop, rect, (points - origin + .5) / size, score, bounds


def _neutral(picture):
    backdrop = Image.new('RGB', picture.size, (74, 74, 74))
    backdrop.paste(picture, mask=picture.getchannel('A'))
    return np.asarray(backdrop)


def verify_color_copy(source, candidate):
    """Only a new base-color image/index and its appended storage may differ."""
    original, old = read(source)
    finished, new = read(candidate)
    allowed = {'materials', 'textures', 'images', 'bufferViews', 'buffers'}
    if ({key: value for key, value in original.items() if key not in allowed}
            != {key: value for key, value in finished.items() if key not in allowed} or not new.startswith(old)):
        raise ValueError('The face candidate changed geometry, UVs or scene data.')
    for key in ('textures', 'images', 'bufferViews'):
        if len(finished[key]) != len(original[key]) + 1 or finished[key][:-1] != original[key]:
            raise ValueError('The face candidate changed an original texture or buffer descriptor.')
    left, right = deepcopy(original['buffers']), deepcopy(finished['buffers'])
    old_length = left[0].pop('byteLength', None) if len(left) == 1 else None
    new_length = right[0].pop('byteLength', None) if len(right) == 1 else None
    if (type(old_length) is not int or not 0 <= len(old) - old_length <= 3
            or new_length != len(new) or left != right):
        raise ValueError('The face candidate changed the source buffer contract.')
    index = original['meshes'][0]['primitives'][0]['material']
    left, right = deepcopy(original['materials']), deepcopy(finished['materials'])
    a = left[index]['pbrMetallicRoughness']['baseColorTexture'].pop('index')
    b = right[index]['pbrMetallicRoughness']['baseColorTexture'].pop('index')
    if left != right or b != len(original['textures']):
        raise ValueError('The face candidate changed another material or PBR map.')
    old_texture, new_texture = deepcopy(original['textures'][a]), deepcopy(finished['textures'][b])
    old_image, new_image = old_texture.pop('source'), new_texture.pop('source')
    if old_texture != new_texture or new_image != len(original['images']):
        raise ValueError('The face candidate changed the UV channel or sampler.')
    expected_image = dict(bufferView=len(original['bufferViews']), mimeType='image/png')
    if finished['images'][new_image] != expected_image:
        raise ValueError('The face candidate has an unexpected color image.')
    before, after = image(original, old, old_image).convert('RGBA'), image(finished, new, new_image).convert('RGBA')
    if before.size != after.size or max(before.size) > 4096:
        raise ValueError('The face candidate changed the atlas size.')
    changed = 0
    for row in range(0, before.height, 64):
        bounds = (0, row, before.width, min(row + 64, before.height))
        a, b = np.asarray(before.crop(bounds)), np.asarray(after.crop(bounds))
        if not np.array_equal(a[..., 3], b[..., 3]):
            raise ValueError('The face candidate changed source alpha.')
        changed += int(np.any(a[..., :3] != b[..., :3], axis=2).sum())
    if not changed:
        raise ProjectionSkipped('The face projection did not change any color texels.')
    return dict(geometry_uv_scene_equal=True, other_materials_equal=True, alpha_equal=True,
                atlas=list(before.size), modified_texels=changed)


def refine_face_reference(source, reference, output, work, *, progress=None, cancelled=None):
    """Create a private candidate, or report a safe skip. Cancellation propagates.

    output must be a new .glb directly in work. This helper never publishes over
    source; the generation pipeline can adopt the verified candidate afterwards.
    """
    started, threads = time.monotonic(), cv2.getNumThreads()
    report, snapshots = {'state': 'skipped', 'method': 'reference_face_color_v3', 'gpu_used': False}, {}
    phase = 'inputs'

    def check():
        if cancelled is not None and cancelled():
            raise TextureProjectionCancelled('Reference face projection cancelled.')

    try:
        source, reference, work = _regular(source), _regular(reference), _regular(work, directory=True)
        output = Path(output)
        if (not output.is_absolute() or '..' in output.parts or output.suffix.lower() != '.glb'
                or output.parent != work or output in (source, reference) or os.path.lexists(output)):
            raise ValueError('Choose a new candidate GLB inside the private working directory.')
        if not 0 < source.stat().st_size <= MAX_MODEL_BYTES:
            raise ValueError('The source model exceeds the face pass size budget.')
        snapshots = {source: _snapshot(source), reference: _snapshot(reference)}
        report.update(source_sha256=snapshots[source][-1], reference_sha256=snapshots[reference][-1])
        check()
        phase = 'component'
        detector_path = verified_face_detector(ROOT)
        report['detector_sha256'] = _snapshot(detector_path)[-1]
        cv2.setNumThreads(min(4, max(1, threads)))
        detector = cv2.FaceDetectorYN.create(str(detector_path), '', (320, 320), .65, .3, 20)
        phase = 'source_detection'
        with Image.open(reference) as opened:
            if opened.format not in ('PNG', 'JPEG', 'WEBP') or not 0 < opened.width * opened.height <= MAX_SOURCE_PIXELS:
                raise ProjectionSkipped('The full source image exceeds the face detection size budget.')
            original = ImageOps.exif_transpose(opened).convert('RGBA')
        detection = _find_face(detector, _neutral(original), 'original image', 1024)
        crop, source_rect, source_points, source_score, crop_bounds = _source_crop(original, detection)
        del original
        check()
        phase = 'model_view'
        document, binary = read(source)
        primitive = document['meshes'][0]['primitives'][0]
        vertices = accessor(document, binary, primitive['attributes']['POSITION'])
        camera = head_camera(placed_vertices(vertices, static_placement(document, allow_identity=True)))
        del document, binary, vertices
        with TemporaryDirectory(prefix='.face-reference-', dir=work) as directory:
            scratch = Path(directory)
            cropped, preview, candidate = scratch / 'reference.png', scratch / 'front.png', scratch / 'candidate.glb'
            crop.save(cropped, format='PNG')
            del crop
            preview_info = render_projection_preview(source, preview, camera=camera, size=PREVIEW_SIZE)
            check()
            phase = 'target_detection'
            with Image.open(preview) as opened:
                target = opened.convert('RGBA')
            target_box, target_points, target_score = _four_points(
                _find_face(detector, _neutral(target), 'generated model', 736))
            size = np.array(target.size)
            target_rect = np.clip((np.r_[target_box[:2], target_box[:2] + target_box[2:]] + .5) / np.tile(size, 2), 0, 1)
            target_points = (target_points + .5) / size
            if np.any(target_points < target_rect[:2]) or np.any(target_points > target_rect[2:]):
                raise ProjectionSkipped('Detected features leave the target face region.')
            del target
            options = normalize_projection_options(dict(camera=preview_info['camera'],
                source_rect=source_rect.tolist(), target_rect=target_rect.tolist(),
                source_points=source_points.tolist(), target_points=target_points.tolist(),
                linked_selection=True, mask_shape='ellipse', opacity=.65, feather=.14))
            report.update(source_confidence=source_score, model_confidence=target_score,
                          source_crop_pixels=list(crop_bounds), camera=options['camera'], options=options)
            check()
            phase = 'projection'
            projection = project_texture(source, cropped, candidate, options=options, progress=progress, cancelled=cancelled)
            check()
            phase = 'input_changed'
            if any(_snapshot(path) != value for path, value in snapshots.items()):
                raise ValueError('A source changed during face projection.')
            phase = 'verification'
            preservation = verify_color_copy(source, candidate)
            candidate_snapshot = _snapshot(candidate)
            check()
            phase = 'input_changed'
            if any(_snapshot(path) != value for path, value in snapshots.items()):
                raise ValueError('A source changed before face candidate publication.')
            phase = 'publication'
            if os.path.lexists(output):
                raise ValueError('The private candidate destination is already occupied.')
            candidate.rename(output)
            report.update(state='applied', output_sha256=candidate_snapshot[-1],
                          output_bytes=candidate_snapshot[2], preservation=preservation, projection=projection)
    except (TextureProjectionCancelled, InterruptedError):
        raise
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, IndexError, MemoryError, cv2.error, Image.DecompressionBombError) as error:
        report.update(reason_code=phase, reason=str(error) if isinstance(error, ProjectionSkipped) else {
            'component': 'The verified local YuNet face component is unavailable.',
            'input_changed': 'A source changed; the face candidate was not published.',
            'verification': 'The face candidate did not preserve the source geometry and materials.',
            'publication': 'The private face candidate could not be published.',
        }.get(phase, 'The optional face color pass could not be completed safely.'), error_type=type(error).__name__)
    finally:
        cv2.setNumThreads(threads)
        for path, value in snapshots.items():
            try: preserved = _snapshot(path) == value
            except (OSError, ValueError): preserved = False
            report['source_preserved' if path == source else 'reference_preserved'] = preserved
        report['seconds'] = round(time.monotonic() - started, 3)
    return report
