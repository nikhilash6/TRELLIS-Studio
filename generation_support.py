"""Bounded, local-only support ZIPs. The caller must resolve the job's account first."""

import io
import json
import math
import os
from pathlib import Path
import re
import stat
import unicodedata
from zipfile import ZIP_DEFLATED, ZipFile

from generation_geometry import generation_context

MAX_LOG_BYTES = 1024 * 1024
MAX_JSON_BYTES = 256 * 1024
MAX_PREPARATION_BYTES = 32768
MAX_ZIP_BYTES = 2 * 1024 * 1024
PREPARATION_FILE = 'reference-preparation.json'
INPUT_FILES = ('generation.log', 'settings.json', 'geometry-stages.json', PREPARATION_FILE)
WARNINGS = {'foreground_touches_border', 'opaque_background_retained'}

README = '''TRELLIS Studio — private generation support export

This ZIP was created locally for the selected job. It is not uploaded or posted.
It excludes source/prepared images, meshes, account configuration and credentials.

generation.log: a best-effort redacted snapshot of up to the final 1 MiB.
settings.json: limited, typed generation settings; names/prompts/paths are omitted.
geometry-stages.json: saved measured fields only; no mesh is included.
reference-preparation.json: measured preparation metadata only; no image is included.
support.json: availability, truncation and redaction information.

Older or interrupted jobs may have no log, geometry measurements or preparation
metadata. Missing data is reported; it is not reconstructed or claimed as measured.
A running job's log is a bounded snapshot and may not include its final stages.

Review the redacted log before sharing this ZIP: automatic filters cannot recognize
every possible private detail in unstructured output. Share original images or a
GLB separately only when you choose to do so. No export certifies model quality.
'''


def _plain(info):
    return (stat.S_ISREG(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400
            and getattr(info, 'st_nlink', 1) == 1)


def _folder(folder):
    path = Path(folder).absolute()
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise FileNotFoundError('Support data is unavailable.')
    return path


def _read_file(folder, name, maximum, *, tail=False):
    """Fixed filenames only, no aliases, bounded reads and no file writes."""
    if name not in INPUT_FILES:
        raise ValueError('Unknown support input.')
    path = folder / name
    result = dict(available=False, truncated=False)
    try:
        before = path.lstat()
        if not _plain(before):
            return None, result
        if not tail and before.st_size > maximum:
            return None, result | {'omitted': 'size_limit'}
        descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0))
        with os.fdopen(descriptor, 'rb') as stream:
            opened = os.fstat(stream.fileno())
            if not _plain(opened) or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
                return None, result
            if not tail and opened.st_size > maximum:
                return None, result | {'omitted': 'size_limit'}
            start = max(0, opened.st_size - maximum) if tail else 0
            stream.seek(start)
            data = stream.read(min(maximum, opened.st_size - start))
            after = path.lstat()
            if not _plain(after) or (after.st_dev, after.st_ino) != (opened.st_dev, opened.st_ino):
                return None, result
        if start:
            # Do not publish a partial token or path from a truncated first line.
            newline = data.find(b'\n')
            data = data[newline + 1:] if newline >= 0 else b''
        return data, dict(available=True, truncated=bool(start))
    except (OSError, ValueError):
        return None, result


def _json(data):
    try:
        value = json.loads(data.decode('utf-8-sig')) if data is not None else None
        return value if isinstance(value, dict) else {}
    except (ValueError, UnicodeError, RecursionError):
        return {}


def _number(value, low=0, high=2**64 - 1, *, integer=False):
    if type(value) not in ((int,) if integer else (int, float)):
        return False
    return low <= value <= high and math.isfinite(value)


def preparation_context(content):
    """Never echo arbitrary preparation strings, filenames or nested properties."""
    if not isinstance(content, dict) or type(content.get('version')) is not int or content['version'] != 1:
        return {}
    result = {'version': 1}
    for key in ('source_size', 'prepared_size', 'conditioning_size'):
        value = content.get(key)
        if isinstance(value, list) and len(value) == 2 and all(_number(x, 1, 1000000, integer=True) for x in value):
            result[key] = value
    value = content.get('foreground_bounds')
    if (isinstance(value, list) and len(value) == 4 and all(_number(x, 0, 1000000, integer=True) for x in value)
            and value[0] <= value[2] and value[1] <= value[3]):
        result['foreground_bounds'] = value
    for key, limit in (('padding', 1000), ('max_size', 8192)):
        if _number(content.get(key), 0 if key == 'padding' else 1, limit, integer=True):
            result[key] = content[key]
    if _number(content.get('foreground_fraction'), 0, 1):
        result['foreground_fraction'] = content['foreground_fraction']
    for key in ('background_removed', 'source_had_alpha', 'touches_border'):
        if type(content.get(key)) is bool:
            result[key] = content[key]
    for key in ('conditioning_sha256', 'cutout_sha256'):
        value = content.get(key)
        if isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value):
            result[key] = value
    value = content.get('warnings')
    if isinstance(value, list):
        result['warnings'] = sorted({item for item in value[:32] if isinstance(item, str) and item in WARNINGS})
    return result


NUMERIC_OPTIONS = {
    'seed', 'sparse_structure_steps', 'sparse_structure_guidance_strength', 'sparse_structure_guidance_rescale',
    'sparse_structure_rescale_t', 'sparse_structure_resolution', 'shape_steps', 'shape_guidance_strength',
    'shape_guidance_rescale', 'shape_rescale_t', 'texture_steps', 'texture_guidance_strength',
    'texture_guidance_rescale', 'texture_rescale_t', 'max_num_tokens', 'max_views',
    'sparse_structure_guidance_interval_start', 'sparse_structure_guidance_interval_end',
    'shape_guidance_interval_start', 'shape_guidance_interval_end', 'texture_guidance_interval_start',
    'texture_guidance_interval_end', 'hole_iterations', 'sparse_hole_size', 'dino_lock', 'dino_substeps',
    'dino_foundation_cap', 'resolution', 'downsampling', 'target_face_num', 'remesh_band',
    'padding', 'max_size', 'texture_size', 'ultratex_size',
}
BOOLEAN_OPTIONS = {'low_vram', 'keep_models_loaded', 'generate_texture_slat', 'use_tiled_decoder',
    'sparse_structure_postprocessing', 'fill_holes', 'keep_only_shell', 'remove_floaters',
    'remove_inner_faces', 'remove_background', 'bake_on_vertices', 'double_side_material', 'face_reference'}
ENUM_OPTIONS = {
    'background_model': {'u2net', 'birefnet'},
    'geometry_backend': {'trellis2_gguf', 'pixal3d'}, 'modelname': {'TRELLIS.2-4B'},
    'model_format': {'GGUF Q4_K_M'}, 'device': {'cuda'},
    'backend': {'xformers', 'sdpa', 'flash_attn', 'flash_attn_3'},
    'pipeline_type': {'512', '1024', '1024_cascade', '1536_cascade'},
    'sampler': {'euler', 'heun'}, 'texture_method': {'native', 'trellis', 'multiview', 'ultratex'},
    'method': {'Cumesh', 'Meshlib'}, 'texture_alpha_mode': {'OPAQUE', 'MASK', 'BLEND'},
    'hole_fill_algorithm': {'flood_fill', 'morphological'},
    'reorient_vertices': {'0 degrees', '90 degrees', '180 degrees', '270 degrees'},
}


def settings_context(settings):
    result = generation_context(settings)
    if _number(settings.get('height_m'), .000001, 1000000):
        result['height_m'] = settings['height_m']
    if isinstance(settings.get('geometry_backend'), str) and settings['geometry_backend'] in ENUM_OPTIONS['geometry_backend']:
        result['geometry_backend'] = settings['geometry_backend']
    options = settings.get('workflow_options')
    if isinstance(options, dict):
        stages = {}
        for identifier in ('11', '12', '14', '17', '20', '22', '23', '25', '41', '42', '44'):
            stage = options.get(identifier)
            if not isinstance(stage, dict):
                continue
            safe = {}
            for key, value in stage.items():
                if key in NUMERIC_OPTIONS and _number(value):
                    safe[key] = value
                elif key in BOOLEAN_OPTIONS and type(value) is bool:
                    safe[key] = value
                elif key in ENUM_OPTIONS and isinstance(value, str) and value in ENUM_OPTIONS[key]:
                    safe[key] = value
            if safe:
                stages[identifier] = safe
        if stages:
            result['workflow_options'] = stages
    return result


def sanitize_log(text, *, private_values=()):
    """Best-effort redaction of unstructured text, with no raw-match diagnostics."""
    text = ''.join(char for char in text if char in '\n\t' or unicodedata.category(char) not in {'Cc', 'Cf'})
    counts = {}
    def redact(pattern, replacement, category, flags=0):
        nonlocal text
        text, count = re.subn(pattern, replacement, text, flags=flags)
        if count:
            counts[category] = counts.get(category, 0) + count
    redact(r'-----BEGIN [^-\r\n]+-----.*?(?:-----END [^-\r\n]+-----|\Z)', '[redacted key or certificate]', 'credentials', re.S)
    redact(r'^.*\b(?:authorization|proxy-authorization|cookie|set-cookie|prompt|negative_prompt|reference_prompt)\b[\"\x27]?\s*[:=].*$',
           '[redacted private field]', 'credentials', re.I | re.M)
    value = r'(?:"[^"\r\n]*"|\x27[^\x27\r\n]*\x27|[^\s,;}]+)'
    key = r'(?:[A-Za-z][A-Za-z0-9_-]*[_-](?:token|secret|password|api[_-]?key)|api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|password|passwd|secret|client[_-]?secret|session(?:[_-]?id)?|credentials?|token)'
    redact(r'(\b' + key + r'\b[\"\x27]?\s*[:=]\s*)' + value, r'\1[redacted secret]', 'credentials', re.I)
    redact(r'(--(?:api-key|token|password|secret|access-token)\s+)' + value, r'\1[redacted secret]', 'credentials', re.I)
    redact(r'\bBearer\s+[^\s,;\"\x27]+', 'Bearer [redacted secret]', 'credentials', re.I)
    redact(r'\b(?:github_pat_[A-Za-z0-9_]{12,}|gh[pousr]_[A-Za-z0-9_]{16,}|hf_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{16,})\b',
           '[redacted token]', 'credentials')
    redact(r'\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b', '[redacted token]', 'credentials')
    redact(r'\b(?:https?|ftp|file)://[^\s<>\"\x27]+', '[redacted URL]', 'urls', re.I)
    redact(r'\b[\w.%+-]+@[\w.-]+\b', '[redacted email]', 'emails')
    redact(r'([\"\x27])(?:[A-Za-z]:[\\/]|\\\\|~[\\/]|/)[^\r\n]*?\1', '[redacted path]', 'paths')
    redact(r'(?<!\w)(?:[A-Za-z]:[\\/]|\\\\|~[\\/]|/(?!/))[^\r\n\t\"\x27<>|]*', '[redacted path]', 'paths')
    # Relative paths are also private; preserve common progress/unit notation.
    relative = r'(?<![\w])(?:\.?\.?[\\/]|[A-Za-z_.-][\w.-]*[\\/])[^\s<>\"\x27\[\](){},;]+'
    def relative_path(match):
        if match[0].upper() in {'CPU/GPU', 'GPU/CPU', 'CUDA/CPU', 'MB/S', 'GB/S', 'IT/S'}:
            return match[0]
        counts['paths'] = counts.get('paths', 0) + 1
        return '[redacted path]'
    text = re.sub(relative, relative_path, text)
    for value in private_values:
        if isinstance(value, str) and 4 <= len(value) <= MAX_JSON_BYTES:
            redact(re.escape(value), '[redacted private value]', 'private_values', re.I)
    lines = []
    for line in text.splitlines():
        if len(line) > 4096 or re.fullmatch(r'[A-Za-z0-9+/=_-]{64,}', line.strip()):
            lines.append('[long or opaque log line omitted]')
            counts['omitted_lines'] = counts.get('omitted_lines', 0) + 1
        else:
            lines.append(line)
    result = '\n'.join(lines)
    if result:
        result += '\n'
    return result, counts


def support_available(folder):
    try:
        folder = _folder(folder)
        return any(_plain((folder / name).lstat()) for name in ('generation.log', 'geometry-stages.json', PREPARATION_FILE)
                   if (folder / name).exists())
    except OSError:
        return False


def build_support(folder, *, studio_version=None):
    """Return a small ZIP in memory; no uploads, persistent files or account access."""
    folder = _folder(folder)
    if not support_available(folder):
        raise FileNotFoundError('No saved generation support data is available.')
    raw_settings, settings_info = _read_file(folder, 'settings.json', MAX_JSON_BYTES)
    settings = _json(raw_settings)
    settings_safe = settings_context(settings)
    raw_log, log_info = _read_file(folder, 'generation.log', MAX_LOG_BYTES, tail=True)
    private = [str(folder), folder.as_posix()] + [settings.get(key) for key in
        ('name', 'prompt', 'negative_prompt', 'reference_prompt', 'source_path', 'workflow_input')]
    log, redactions = sanitize_log(raw_log.decode('utf-8-sig', errors='replace') if raw_log is not None else '', private_values=private)
    encoded_log = log.encode('utf-8')
    if len(encoded_log) > MAX_LOG_BYTES:
        encoded_log = encoded_log[-MAX_LOG_BYTES:].decode('utf-8', errors='replace').encode('utf-8')
        log_info['truncated'] = True
    if log_info['truncated']:
        encoded_log = b'[Log truncated to a bounded redacted tail.]\n' + encoded_log
    if not log_info['available']:
        encoded_log = b'No readable generation log was saved for this job.\n'
    raw_geometry, geometry_info = _read_file(folder, 'geometry-stages.json', 32768)
    # Reuse the established field allowlist, but never let it follow an alias or
    # read a different unbounded file after our checked snapshot.
    stages = []
    if raw_geometry is not None:
        content = _json(raw_geometry)
        from generation_geometry import STAGES, FRAMES
        if type(content.get('version')) is int and content['version'] == 1 and isinstance(content.get('stages'), list):
            for row in content['stages'][:32]:
                if (not isinstance(row, dict) or not isinstance(row.get('stage'), str) or row['stage'] not in STAGES
                        or not isinstance(row.get('frame'), str) or row['frame'] not in FRAMES):
                    continue
                keys = ('vertices', 'triangles', 'min_to_max_extent')
                vectors = ('bounds_min', 'bounds_max', 'dimensions')
                if not all(_number(row.get(key)) for key in keys):
                    continue
                if not all(isinstance(row.get(key), list) and len(row[key]) == 3
                           and all(_number(x, -1e15, 1e15) for x in row[key]) for key in vectors):
                    continue
                stages.append({key: row[key] for key in ('stage', 'frame', *keys, *vectors)}
                              | {'near_planar': row.get('near_planar') is True})
    raw_preparation, preparation_info = _read_file(folder, PREPARATION_FILE, MAX_PREPARATION_BYTES)
    preparation = preparation_context(_json(raw_preparation))
    manifest = dict(version=1, local_only=True, source_images_included=False, meshes_included=False,
                    automatic_redaction='best_effort', log=log_info | {'redactions': redactions},
                    settings=settings_info, geometry=geometry_info | {'measured_stages': len(stages)},
                    preparation=preparation_info | {'measured_metadata': bool(preparation)})
    if isinstance(studio_version, str) and re.fullmatch(r'\d{1,3}\.\d{1,3}\.\d{1,3}(?:[-+][A-Za-z0-9.-]{1,48})?', studio_version):
        manifest['studio_version'] = studio_version
    output = io.BytesIO()
    def encoded(value):return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n').encode('utf-8')
    with ZipFile(output, 'w', compression=ZIP_DEFLATED, compresslevel=6) as archive:
        for name, data in [('README.txt', README.encode('utf-8')), ('support.json', encoded(manifest)),
                           ('generation.log', encoded_log), ('settings.json', encoded(settings_safe)),
                           ('geometry-stages.json', encoded(dict(version=1, stages=stages))),
                           (PREPARATION_FILE, encoded(preparation))]:
            archive.writestr(name, data)
    result = output.getvalue()
    if len(result) > MAX_ZIP_BYTES:
        raise ValueError('The support export exceeds its size limit.')
    return result
