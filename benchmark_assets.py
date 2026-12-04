"""Compare saved Studio diagnostic reports without copying or changing any asset."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
import os


METRICS = ('triangles', 'vertices', 'meshes', 'materials', 'textures', 'bones', 'clips',
           'boundary_edges', 'nonmanifold_edges', 'degenerate_faces', 'degenerate_uv_faces',
           'invalid_stored_normals', 'connected_shells')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def candidate(label, path):
    if not label.strip() or len(label) > 80 or any(ord(char) < 32 for char in label):
        raise ValueError('Choose a short, single-line candidate label.')
    path = Path(path).resolve()
    if path.stat().st_size > 8 * 1024**2:
        raise ValueError('Choose a diagnostic JSON report below 8 MiB.')
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    summary = data['summary']
    dimensions = summary['dimensions_m']
    if (not isinstance(dimensions, list) or len(dimensions) != 3
            or not all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in dimensions)):
        raise ValueError('The report needs three finite, non-negative dimensions in metres.')
    metrics = {}
    for key in METRICS:
        value = summary.get(key)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError('Diagnostic counts must be non-negative integers.')
        metrics[key] = value
    if metrics['triangles'] is None or metrics['vertices'] is None:
        raise ValueError('The report needs measured triangle and vertex counts.')
    ordered = sorted(dimensions)
    return dict(label=label.strip(), report_sha256=sha256(path),
                source_sha256=data.get('source_sha256') if isinstance(data.get('source_sha256'), str)
                    and len(data['source_sha256']) == 64
                    and all(char in '0123456789abcdef' for char in data['source_sha256']) else None,
                metrics={**metrics, 'dimensions_m': dimensions,
                         'min_to_max_extent': ordered[0] / ordered[-1] if ordered[-1] else None},
                human_review='not_recorded', elapsed_seconds=None, peak_vram_mib=None,
                peak_system_ram_mib=None)


def compare(entries, reference):
    if not 2 <= len(entries) <= 8:
        raise ValueError('Compare between two and eight candidate reports.')
    if len({label.strip().casefold() for label, _ in entries}) != len(entries):
        raise ValueError('Each candidate needs a distinct label.')
    reference = Path(reference).resolve()
    return dict(schema=1, reference_sha256=sha256(reference),
                candidates=[candidate(label, path) for label, path in entries],
                ranking=None, scope='Measured stored geometry only. No automatic visual ranking.',
                not_measured=['Reference fidelity', 'Silhouette and small details', 'Texture quality',
                              'Self-intersections', 'UV overlaps', 'Rig deformation and contacts',
                              'Actual workflow duration', 'Peak GPU and system memory',
                              'Installation effort', 'Third-party component terms'])


def write_report(destination, result, protected):
    destination = Path(destination).resolve()
    if destination in {Path(path).resolve() for path in protected}:
        raise ValueError('The output must not overwrite an input report or reference.')
    temporary = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=destination.parent,
                                suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(result, stream, indent=2, allow_nan=False)
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True, help='The common original reference image.')
    parser.add_argument('--entry', action='append', required=True, metavar='LABEL=REPORT.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        entries = []
        for value in args.entry:
            label, separator, path = value.partition('=')
            if not separator:
                raise ValueError('Each entry must be LABEL=REPORT.json.')
            entries.append((label, Path(path)))
        result = compare(entries, args.reference)
        write_report(args.output, result, [args.reference, *(path for _, path in entries)])
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f'Comparison could not be written: {type(error).__name__}. Check the supplied reports.\n')
    print('Comparison saved. Visual quality, duration and memory still require measured review.')


if __name__ == '__main__':
    main()
