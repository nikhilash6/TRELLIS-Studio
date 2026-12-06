"""Pixal3D recipe compatibility and D protection, without torch or inference."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from weakref import ref

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from generation_options import DEFAULT_GENERATION, DEFAULT_PROFILE, normalize_options, options_for_job
from pixal3d_runtime import SINGLE_IMAGE_MARKER, runtime_status, single_image_marker, source_path
from pixal3d_worker import (GEOMETRY_CHECKPOINT_MARKER, NafFeatureViews, PixalTiming, generate_source,
                            prepared_single_view, prepared_views, sampling_options, save_geometry_checkpoint)
from reference_preparation import frame_pixal_single
from workflow_previews import SIZE, baked_color_atlas

# Native material copies may retain an unused neutral material ahead of the baked atlas.
document = {
    'meshes': [{'primitives': [{'material': 1}]}],
    'materials': [{}, {'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}],
    'textures': [{'source': 3}],
}
with patch('glb_data.read', return_value=(document, b'glb')) as read, \
        patch('glb_data.image', return_value=Image.new('RGB', (SIZE * 2, SIZE), '#a54e23')) as image:
    preview = baked_color_atlas(Path('model.glb'))
    read.assert_called_once_with(Path('model.glb'))
    image.assert_called_once_with(document, b'glb', 3)
    assert preview.mode == 'RGBA' and preview.size == (SIZE, SIZE // 2)

options = normalize_options(dict(structure_steps=12, shape_steps=20, texture_steps=12))
original = deepcopy(options)
legacy = sampling_options(options, 42)
assert legacy == {
    'structure': {'seed': 56, 'steps': 12},
    'shape_low': {'seed': 42, 'steps': 20},
    'shape_high': {'seed': 42, 'steps': 12},
    'texture': {'seed': 43, 'steps': 12},
}
for version in (1, 2):
    assert sampling_options(options, 42, version) == legacy

current = sampling_options(options, 42, settings_version=3)
assert current['shape_high'] == current['shape_low'] == {'seed': 42, 'steps': 20}
assert {k: v for k, v in current.items() if k != 'shape_high'} == {
    k: v for k, v in legacy.items() if k != 'shape_high'
}
assert options == original
custom = sampling_options({**options, 'shape_steps': 28, 'texture_seed': 100}, 2**31 - 1, 3)
assert custom['shape_high']['steps'] == custom['shape_low']['steps'] == 28
assert custom['structure']['seed'] == 13
assert custom['texture'] == {'seed': 100, 'steps': 12}

# Comfy projects slices at the view stride, including for a packed object batch.
calls = []


def upsample(model, features, composites, resolution, target, out_device, compute_device):
    calls.append((model, resolution, target, out_device, compute_device))
    return list(zip(features, composites, strict=True))


feature_views = NafFeatureViews(upsample, 'naf', list(range(8)), list('ABCDEFGH'), 1024, (1024, 1024), 'cpu', 'gpu')
assert calls == []
assert feature_views[2::4] == [(2, 'C'), (6, 'G')]
assert feature_views[0::4] == [(0, 'A'), (4, 'E')]
assert calls == [('naf', 1024, (1024, 1024), 'cpu', 'gpu')] * 2

# Interactive runs do not trace unless explicitly asked. The trace never changes a forward's output.
with TemporaryDirectory(prefix='trellis-pixal-timing-') as directory:
    job = Path(directory)
    trace = job / 'pixal3d-timing.json'
    historical_trace = job / 'pixal3d-interactive.json'
    historical_trace.write_bytes(b'Historical timing receipt')
    with patch.dict(os.environ, {'TRELLIS_INTERACTIVE_COMPUTE': '1'}), \
            patch('pixal3d_worker._generate_source', return_value=object()) as generate:
        os.environ.pop('TRELLIS_PIXAL3D_TRACE', None)
        assert generate_source(None, job, [], {}, {}, None) is generate.return_value
        assert generate.call_args.args[-1] is None
    assert not trace.exists()

    class ObservedModule:
        def __init__(self):
            self.register_forward_pre_hook = Mock()
            self.register_forward_hook = Mock()

    block = type('ModulatedSparseTransformerCrossBlock', (ObservedModule,), {})()
    block.self_attn = ObservedModule()
    block.cross_attn = ObservedModule()
    block.mlp = ObservedModule()
    cuda = SimpleNamespace(synchronize=Mock())
    output = object()

    def trace_generation(*arguments):
        timing = arguments[-1]
        assert isinstance(timing, PixalTiming)
        timing.watch_diffusion(SimpleNamespace(modules=lambda: [block]))
        timing.watch(block.self_attn, 'attention.self', diffusion=True)
        block.register_forward_hook.assert_not_called()
        block.register_forward_pre_hook.assert_not_called()
        for child in (block.self_attn, block.cross_attn, block.mlp):
            child.register_forward_pre_hook.assert_called_once()
            child.register_forward_hook.assert_called_once()

        timing.sampler_pass = 'shape_high'
        before = block.self_attn.register_forward_pre_hook.call_args.args[0]
        after = block.self_attn.register_forward_hook.call_args.args[0]
        assert before(block.self_attn, ()) is None
        assert after(block.self_attn, (), output) is None

        naf = ObservedModule()
        weak_naf = ref(naf)
        timing.watch(naf, 'naf')
        naf.register_forward_pre_hook.call_args.args[0](naf, ())
        naf.register_forward_hook.call_args.args[0](naf, (), object())
        del naf
        assert weak_naf() is None
        return output

    with patch('pixal3d_worker.time.monotonic',
               side_effect=[0, .5, 7., 8., 8.125, 8.25]), \
            patch('pixal3d_worker.time.sleep') as sleep, \
            patch.dict(os.environ, {'TRELLIS_PIXAL3D_TRACE': '1', 'TRELLIS_INTERACTIVE_COMPUTE': '0'}), \
            patch('pixal3d_worker._generate_source', side_effect=trace_generation):
        assert generate_source(SimpleNamespace(cuda=cuda), job, [], {}, {}, None) is output
        assert cuda.synchronize.call_count == 2
        sleep.assert_not_called()
        for child in (block.self_attn, block.cross_attn, block.mlp):
            child.register_forward_pre_hook.return_value.remove.assert_called_once()
            child.register_forward_hook.return_value.remove.assert_called_once()
    assert json.loads(trace.read_text(encoding='utf-8')) == {
        'enabled_by': 'TRELLIS_PIXAL3D_TRACE',
        'phases': {
            'shape_high.attention.self': {'calls': 1, 'work_seconds': 7., 'max_work_seconds': 7.,
                                          'sync_wait_seconds': 6.5},
            'naf': {'calls': 1, 'work_seconds': .25, 'max_work_seconds': .25, 'sync_wait_seconds': .125},
        },
    }
    assert historical_trace.read_bytes() == b'Historical timing receipt'

assert DEFAULT_PROFILE == 'game_d'
assert DEFAULT_GENERATION == dict(preset='game_d', resolution=1024, triangles=28000, texture_size=2048)
d = options_for_job(DEFAULT_GENERATION)
assert [d[key + '_steps'] for key in ('structure', 'shape', 'texture')] == [20, 20, 20]
assert [d[key + '_guidance'] for key in ('structure', 'shape', 'texture')] == [7.5, 7.5, 2]
assert d['mesh_mode'] == 'remesh' and d['pre_simplify'] and d['repair_holes']
assert d['remesh_band'] == 1 and d['remesh_project'] == 0
assert d['qem_edge_weight'] == .01 and d['qem_skinny_weight'] == .001

# The provenance must describe the same PNG bytes and pixels passed to inference.
with TemporaryDirectory(prefix='trellis-pixal-prepared-') as directory:
    folder = Path(directory)
    front, left = folder / 'prepared.png', folder / 'prepared-left.png'
    Image.new('RGBA', (16, 16), (255, 0, 0, 128)).save(front)
    Image.new('RGBA', (16, 16), (0, 255, 0, 64)).save(left)
    views = [{'role': 'front', 'file': 'input.png'}, {'role': 'left', 'file': 'input-left.png'}]
    result = list(prepared_views(folder, views, reviewed=True))
    assert [fingerprint for _, fingerprint in result] == [hashlib.sha256(path.read_bytes()).hexdigest()
                                                          for path in (front, left)]
    assert result[0][0][0, 0, 1:].tolist() == [0, 0]
    assert abs(float(result[0][0][0, 0, 0]) - 128 / 255) < 1e-6
    assert abs(float(result[1][0][0, 0, 1]) - 64 / 255) < 1e-6
    single = Image.new('RGBA', (90, 60))
    single.paste((255, 115, 18, 255), (5, 7, 85, 53))
    framed = frame_pixal_single(single)
    assert framed.size == (86, 86) and framed.getchannel('A').getextrema() == (0, 255)
    framed.save(front)
    single_pixels, single_hash = prepared_single_view(folder, reviewed=True)
    assert single_pixels.shape == (86, 86, 3)
    assert all(abs(float(value) - expected / 255) < 1e-6
               for value, expected in zip(single_pixels[43, 43], (255, 115, 18), strict=True))
    assert single_hash == hashlib.sha256(front.read_bytes()).hexdigest()

# Geometry diagnostics require a local opt-in and retain only asymmetric geometry in stage order.
with TemporaryDirectory(prefix='trellis-geometry-checkpoints-') as directory:
    root = Path(directory).resolve()
    job, destination = root / 'outputs' / ('a' * 32), root / 'diagnostics'
    job.mkdir(parents=True)
    destination.mkdir()
    marker = job / GEOMETRY_CHECKPOINT_MARKER
    vertices = np.array([[.375, .125, -.25], [-.125, .375, .5], [.625, -.375, .25]], dtype=np.float64)
    faces = np.array([[2, 0, 1]], dtype=np.int64)
    assert save_geometry_checkpoint(job, 'pixal3d-decoded', vertices, faces) is None
    assert not list(destination.iterdir())
    marker.write_text(str(job), encoding='utf-8')
    assert save_geometry_checkpoint(job, 'pixal3d-decoded', vertices, faces) is None
    assert not list(destination.iterdir())
    marker.write_text(str(destination), encoding='utf-8')
    original_vertices, original_faces = vertices.tobytes(), faces.tobytes()
    for stage in ('pixal3d-decoded', 'native-decoded', 'native-surface'):
        checkpoint = save_geometry_checkpoint(job, stage, vertices, faces)
        assert checkpoint == destination / job.name / f'{stage}.npz'
        with np.load(checkpoint, allow_pickle=False) as archive:
            assert set(archive.files) == {'vertices', 'faces'}
            assert archive['vertices'].dtype == np.float32 and archive['faces'].dtype == np.int32
            assert np.array_equal(archive['vertices'], vertices) and np.array_equal(archive['faces'], faces)
    decoded_path = destination / job.name / 'native-decoded.npz'
    decoded_before = decoded_path.read_bytes()
    with patch('pixal3d_worker.GEOMETRY_CHECKPOINT_MAX_BYTES', 128):
        assert save_geometry_checkpoint(job, 'native-decoded', vertices, faces) is None
        assert decoded_path.read_bytes() == decoded_before
        assert sorted(path.name for path in (destination / job.name).iterdir()) == [
            'native-decoded.npz', 'native-surface.npz', 'pixal3d-decoded.npz']
    assert save_geometry_checkpoint(job, '../native-decoded', vertices, faces) is None
    assert original_vertices == vertices.tobytes() and original_faces == faces.tobytes()

# A verified multi-view install remains available independently of the optional upgrade.
with TemporaryDirectory(prefix='trellis-pixal-capability-') as directory:
    folder = Path(directory)
    runtime = folder / 'runtime'
    manifest = {
        'comfy': {'commit': 'test', 'sha256': 'source'},
        'weights_revision': 'test',
        'weights': [{'path': 'multi.bin', 'bytes': 1, 'sha256': 'multi'}],
        'single_image_weights': [{'path': 'single.bin', 'bytes': 1, 'sha256': 'single'}],
        'face_detector': {'path': 'missing', 'bytes': 1, 'sha256': 'face'},
    }
    (folder / 'installer').mkdir()
    (folder / 'installer/pixal3d-manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    source = source_path(runtime, manifest)
    (source / 'comfy_extras').mkdir(parents=True)
    (source / 'comfy/ldm/moge').mkdir(parents=True)
    (runtime / 'deps/comfy_kitchen').mkdir(parents=True)
    (runtime / 'models').mkdir()
    (source / 'comfy_extras/nodes_trellis2.py').touch()
    (source / 'comfy/ldm/moge/model.py').touch()
    (runtime / 'verified.json').write_text(json.dumps({
        'schema': 1, 'source_sha256': 'source', 'model_revision': 'test',
    }), encoding='utf-8')
    (runtime / 'models/multi.bin').write_bytes(b'm')
    with patch.dict(os.environ, {'TRELLIS_PIXAL3D_RUNTIME_DIR': str(runtime)}):
        assert runtime_status(folder)['ready'] and not runtime_status(folder)['single_image']['ready']
        (runtime / 'models/single.bin').write_bytes(b's')
        (runtime / SINGLE_IMAGE_MARKER).write_text(json.dumps(single_image_marker(manifest)), encoding='utf-8')
        assert runtime_status(folder)['ready'] and runtime_status(folder)['single_image']['ready']
        (runtime / 'models/single.bin').write_bytes(b'bad')
        assert runtime_status(folder)['ready'] and not runtime_status(folder)['single_image']['ready']
assert 'torch' not in sys.modules
print('Pixal3D sampling, default D, and prepared-reference fingerprints passed without torch.')
