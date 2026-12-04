"""Provision and verify the native Windows generation profiles managed by Setup."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from uuid import uuid4


SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))

from gpu_runtime import select_gpu
from installer.native_workflow_install_common import write_json
from installer.native_workflow_python import install_runtime, verify_runtime


GAME_RECEIPT = 'config/native-game-asset-verified.json'
BACKENDS = ('pixal3d', 'trellis2')


def _hash(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _qualified_output(path):
    """Check the exported static PBR result; this is not visual acceptance."""
    import numpy as np
    from glb_data import accessor, read
    from studio_import import validate_glb
    validate_glb(path)
    document, binary = read(path)
    triangles = 0
    for mesh in document.get('meshes', []):
        for primitive in mesh.get('primitives', []):
            if primitive.get('mode', 4) != 4:
                raise ValueError('The qualification result is not a triangular mesh.')
            positions = accessor(document, binary, primitive['attributes']['POSITION'])
            if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
                raise ValueError('The qualification result has invalid vertex positions.')
            for name, width in (('NORMAL', 3), ('TEXCOORD_0', 2)):
                if name not in primitive['attributes']:
                    raise ValueError('The qualification result is missing normals or UV coordinates.')
                values = accessor(document, binary, primitive['attributes'][name])
                if values.shape != (len(positions), width) or not np.isfinite(values).all():
                    raise ValueError('The qualification result has invalid normals or UV coordinates.')
            indices = accessor(document, binary, primitive['indices'])
            if indices.size % 3 or not indices.size or indices.min() < 0 or indices.max() >= len(positions):
                raise ValueError('The qualification result has invalid triangle indices.')
            triangles += indices.size // 3
            material = document['materials'][primitive['material']]
            pbr = material.get('pbrMetallicRoughness', {})
            if not all(name in pbr for name in ('baseColorTexture', 'metallicRoughnessTexture')) or 'normalTexture' not in material:
                raise ValueError('The qualification result is missing a PBR channel or its baked normal map.')
    if not triangles or not document.get('images'):
        raise ValueError('The qualification result is empty or untextured.')
    return dict(triangles=triangles, bytes=path.stat().st_size, sha256=_hash(path))


def _qualification_worker(target):
    import native_game_profile as game
    request = json.loads((target / 'qualification-request.json').read_text(encoding='utf-8'))
    result = game.run_profile(target / 'input.png', target / 'model.glb', target, request['recipe'],
                              lambda label, percent: print(f'{percent}% {label}', flush=True),
                              pixal_multiview=request['request'])
    write_json(SOURCE, target / 'qualification-worker-result.json', result)


def _run_qualification_worker(target):
    """Keep the CLI parent free of CUDA and terminate only its own computation tree."""
    from native_high_detail import _stop_donor
    command = [sys.executable, '-B', '-u', str(SOURCE / 'installer/install_native_workflows.py'),
               '--qualification-worker', str(target)]
    with (target / 'qualification.log').open('w', encoding='utf-8') as log:
        with subprocess.Popen(command, cwd=SOURCE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace',
                              env=dict(os.environ, PYTHONIOENCODING='utf-8'),
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
            try:
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                if process.wait():
                    raise RuntimeError('The Game Asset multi-view qualification failed. Its log and inputs are retained.')
            except BaseException as error:
                if process.poll() is None:
                    _stop_donor(process)
                log.write(f'QUALIFICATION DID NOT COMPLETE: {type(error).__name__}: {error}\n')
                raise
    return json.loads((target / 'qualification-worker-result.json').read_text(encoding='utf-8'))


def qualify_game_multiview(root, front, left, *, side_angle=90, seed=42, output=None):
    """Run the actual default two-view pipeline, then record technical qualification."""
    from PIL import Image, ImageOps
    import native_game_profile as game
    from native_workflow_options import settings
    from generation_options import GAME_D_ADVANCED

    root = Path(root).resolve(strict=True)
    if root != SOURCE:
        raise ValueError('Run the copy of the qualification command in the installation being configured.')
    if side_angle not in (40, 90) or type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError('Choose a side angle of 40 or 90 and a seed from 0 to 2147483647.')
    if not (capability := game.multiview_components_status())['available']:
        raise ValueError(capability['reason'])
    receipt = root / GAME_RECEIPT
    if receipt.is_symlink() or receipt.resolve() != receipt:
        raise ValueError('The existing qualification receipt cannot be a link.')
    previous = json.loads(receipt.read_text(encoding='utf-8-sig')) if receipt.is_file() else {}
    if not isinstance(previous, dict):
        raise ValueError('The existing native workflow receipt is invalid and has been preserved.')
    sources = [Path(front).resolve(strict=True), Path(left).resolve(strict=True)]
    if sources[0] == sources[1]:
        raise ValueError('Supply two independently prepared views of the same subject.')
    images = []
    for source in sources:
        if source.stat().st_size > 25 * 1024**2:
            raise ValueError('Each qualification reference must be at most 25 MB.')
        with Image.open(source) as image:
            if image.format not in ('PNG', 'JPEG', 'WEBP'):
                raise ValueError('Use PNG, JPEG or WebP references.')
            converted = ImageOps.exif_transpose(image).convert('RGBA')
            if converted.getchannel('A').getextrema()[1] == 0:
                raise ValueError('A qualification reference is fully transparent.')
            images.append(converted)
    target = Path(output) if output is not None else root / 'temp' / ('game-multiview-qualification-' + uuid4().hex)
    if not target.is_absolute():
        target = root / target
    target = target.resolve()
    if not any(target.is_relative_to(root / directory) and target != root / directory for directory in ('temp', 'qa')):
        raise ValueError('Keep qualification outputs in a new private subfolder of temp or qa in this installation.')
    target.mkdir(parents=True, exist_ok=False)
    for image, name in zip(images, ('input.png', 'input-left.png')):
        image.save(target / name)
    recipe = settings('game_asset_native', view_mode='multi')
    request = dict(seed=seed, settings_version=4, views=[
        dict(role='front', file='input.png', azimuth=0), dict(role='left', file='input-left.png', azimuth=side_angle)],
        generation_options=dict(GAME_D_ADVANCED, structure_steps=12, shape_steps=20, texture_steps=12, texture_guidance=1.0))
    inputs = [dict(role=role, sha256=_hash(source), prepared_sha256=_hash(target / filename))
              for role, source, filename in zip(('front', 'left'), sources, ('input.png', 'input-left.png'))]
    write_json(root, target / 'qualification-request.json', dict(recipe=recipe, references=inputs, request=request))
    select_gpu(root)
    print('Running the full experimental Game Asset multi-view workflow. Keep Studio and Server queues idle.', flush=True)
    started = perf_counter()
    model = target / 'model.glb'
    result = _run_qualification_worker(target)
    measured = _qualified_output(model)
    record = dict(schema=1, recipe_sha256=game.multiview_recipe_sha256(recipe), references=inputs,
                  output=measured, elapsed_seconds=round(perf_counter() - started, 3), result=result,
                  visual_acceptance=False, experimental=True)
    write_json(root, target / 'qualification-result.json', record)
    if not game.valid_multiview_qualification(record):
        raise ValueError('The completed qualification receipt is incomplete or inconsistent; the previous activation is preserved.')
    write_json(root, GAME_RECEIPT, previous | {'pixal3d_multiview': True, 'pixal3d_multiview_qualification': record})
    print(f'Technical qualification completed. Output retained at {model}. Review it visually; the profile remains experimental.', flush=True)
    return record


def _verify_profile_availability():
    from native_game_profile import runtime_status as game_status
    from native_high_detail import runtime_status as high_detail_status, ultratex_status

    availability = [
        ('Game Asset / PiXal3D', game_status('pixal3d')),
        ('Game Asset / TRELLIS.2', game_status('trellis2')),
        ('High Detail / PiXal3D', high_detail_status(geometry_backend='pixal3d')),
        ('High Detail / TRELLIS.2 GGUF', high_detail_status()),
        ('High Detail / UltraTex', ultratex_status()),
    ]
    for name, status in availability:
        if not status['available']:
            raise RuntimeError(f'{name}: {status["reason"]}')


def run(root, *, verify_only=False, accept_ultratex=False, accept_meshlib=False):
    if os.name != 'nt':
        raise RuntimeError('Native workflow Setup requires Windows x64.')
    if not verify_only:
        if not accept_ultratex:
            raise RuntimeError('Accept the FLUX.2 license before installing the UltraTex checkpoints.')
        if not accept_meshlib:
            raise RuntimeError('Accept the MeshLib terms before installing the High Detail runtime.')
    select_gpu(root)
    os.environ['UV_LINK_MODE'] = 'copy'
    os.environ['UV_NO_CACHE'] = '1'
    from installer import install_native_game_geometry, install_native_high_detail, install_native_ultratex

    if verify_only:
        verify_runtime(root)
        install_native_game_geometry.verify(root)
        install_native_ultratex.verify(root)
        install_native_high_detail.verify(root)
    else:
        install_runtime(root)
        verified = install_native_game_geometry.install(root)
        if not all(verified.get(backend) is True for backend in BACKENDS):
            raise RuntimeError('Both Game Asset geometry engines must pass verification.')
        install_native_ultratex.install(root)
        write_json(root, GAME_RECEIPT, verified)
        install_native_high_detail.install(root)
    _verify_profile_availability()
    print('Native workflow Setup verification succeeded.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=SOURCE)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--accept-ultratex-license', action='store_true')
    parser.add_argument('--accept-meshlib-license', action='store_true')
    parser.add_argument('--qualify-game-multiview', type=Path, nargs=2, metavar=('FRONT', 'LEFT'),
                        help='Run one full experimental two-view generation using installed components; no downloads.')
    parser.add_argument('--side-angle', type=int, choices=(40, 90), default=90)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--qualification-output', type=Path, help='New private output folder under this installation temp or qa.')
    parser.add_argument('--qualification-worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if root != SOURCE:
        parser.error('Run the copy of this script in the installation being configured.')
    try:
        if args.qualification_worker:
            target = args.qualification_worker.resolve(strict=True)
            if not any(target.is_relative_to(root / directory) and target != root / directory for directory in ('temp', 'qa')):
                parser.error('Qualification worker storage must be a private temp or qa subfolder.')
            _qualification_worker(target)
            return
        if args.qualify_game_multiview:
            if args.verify_only or args.accept_ultratex_license or args.accept_meshlib_license:
                parser.error('Qualification uses existing components; do not combine it with install/verify options.')
            qualify_game_multiview(root, *args.qualify_game_multiview, side_angle=args.side_angle, seed=args.seed,
                                  output=args.qualification_output)
            return
        run(root, verify_only=args.verify_only, accept_ultratex=args.accept_ultratex_license,
            accept_meshlib=args.accept_meshlib_license)
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'NATIVE WORKFLOWS SETUP STOPPED: {error}\n')


if __name__ == '__main__':
    main()
