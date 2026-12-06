"""Run the two-pass TRELLIS.2 GGUF High Detail pipeline directly.

The TRELLIS.2 processing sequence follows the MIT-licensed VisualBruno and
Aero-Ex adaptations of Microsoft TRELLIS.2.
"""

from __future__ import annotations

import gc
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

from native_high_detail_portable import MANIFEST, PIPELINE_REVISION, QUANT_REVISION, Progress, configure_models


ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'config' / 'native-high-detail.json'
WEIGHT_REVISION = 'edf81aef93af0823ac8721da3c9cd3c52d539f87'
WORKFLOW_SHA256 = '979137c6a5d8a0e510a638f5ce25879aae3e75a8000d87d6712559b9c5c01575'
TRELLIS_GEOMETRY = 'trellis2_gguf'
PIXAL_GEOMETRY = 'pixal3d'
DINO_DIRECTORY = Path('facebook/dinov3-vitl16-pretrain-lvd1689m')
ENVIRONMENT_KEYS = {'CC', 'CUDA_PATH', 'TRITON_CACHE_DIR'}
UV_PROGRESS = re.compile(r'^\s*xatlas: (Computing charts|Packing charts|Building output meshes):\s*(\d{1,3})%')
MODEL_FILES = (
    'pipeline.json',
    'decoders/Stage1/ss_dec_conv3d_16l8_fp16.safetensors',
    'decoders/Stage2/shape_dec_next_dc_f16c32_fp16.safetensors',
    'decoders/Stage2/tex_dec_next_dc_f16c32_fp16.safetensors',
    'encoders/shape_enc_next_dc_f16c32_fp16.safetensors',
    'refiner/ss_flow_img_dit_1_3B_64_bf16_Q4_K_M.gguf',
    'shape/slat_flow_img2shape_dit_1_3B_512_bf16_Q4_K_M.gguf',
    'shape/slat_flow_img2shape_dit_1_3B_1024_bf16_Q4_K_M.gguf',
    'texture/slat_flow_imgshape2tex_dit_1_3B_1024_bf16_Q4_K_M.gguf',
)
DIFFUSION_SETTINGS = dict(
    seed=12345, max_views=4, sampler='euler', verbose=False,
    dino_lock=0.0, dino_substeps=4, dino_foundation_cap=1.0,
)
SHAPE_SETTINGS = dict(
    shape_guidance_strength=6.5, shape_guidance_rescale=0.2, shape_rescale_t=4,
    shape_guidance_interval_start=0.1, shape_guidance_interval_end=1.0,
)
MATERIAL_SETTINGS = dict(
    texture_guidance_strength=3.0, texture_guidance_rescale=0.2, texture_rescale_t=3,
    texture_guidance_interval_start=0.0, texture_guidance_interval_end=0.9,
)
GEOMETRY_SETTINGS = DIFFUSION_SETTINGS | SHAPE_SETTINGS | MATERIAL_SETTINGS | dict(
    max_num_tokens=999999, use_tiled_decoder=True, generate_texture_slat=False,
)
QUAD_SETTINGS = dict(resolution=1024, remove_floaters=True, remove_inner_faces=True, remesh_band=1)
REDUCTION_SETTINGS = dict(target_face_num=2000000, method='Cumesh')
ORIENTATION_SETTINGS = dict(reorient_vertices='90 degrees')
DEFAULTS = {
    '44': dict(geometry_backend=TRELLIS_GEOMETRY, modelname='TRELLIS.2-4B',
               model_format='GGUF Q4_K_M', backend='xformers',
               device='cuda', low_vram=True, keep_models_loaded=False),
    '12': dict(padding=25, remove_background=True, background_model='u2net', max_size=2048),
    '17': GEOMETRY_SETTINGS | dict(
        pipeline_type='1024_cascade', sparse_structure_steps=50, sparse_structure_guidance_strength=6.5,
        sparse_structure_guidance_rescale=0.2, sparse_structure_rescale_t=4,
        sparse_structure_guidance_interval_start=0.1, sparse_structure_guidance_interval_end=1.0,
        sparse_structure_resolution=32, shape_steps=50, texture_steps=12,
        sparse_structure_postprocessing=False, sparse_hole_size=3,
        fill_holes=True, hole_iterations=1, hole_fill_algorithm='flood_fill', keep_only_shell=True,
    ),
    '41': QUAD_SETTINGS, '11': REDUCTION_SETTINGS, '14': ORIENTATION_SETTINGS,
    '20': GEOMETRY_SETTINGS | dict(resolution=1024, shape_steps=25, texture_steps=25, downsampling=16),
    '42': QUAD_SETTINGS, '22': REDUCTION_SETTINGS, '23': ORIENTATION_SETTINGS,
    '25': DIFFUSION_SETTINGS | MATERIAL_SETTINGS | dict(
        texture_method='trellis', ultratex_size=2048, face_reference=False, texture_steps=25, resolution=1024,
        texture_size=4096, texture_alpha_mode='OPAQUE',
        double_side_material=False, bake_on_vertices=False, use_custom_normals=False,
        mesh_cluster_threshold_cone_half_angle_rad=40, inpainting='telea',
    ),
}


def _runtime(config_path):
    config = Path(config_path or CONFIG).resolve()
    try:
        entry = json.loads(config.read_text(encoding='utf-8-sig'))
        if entry['schema'] != 1:
            raise ValueError
        paths = {key: (config.parent / entry[key]).resolve() for key in ('package', 'models', 'u2net')}
        dino = (config.parent / entry['dinov3']).resolve() if 'dinov3' in entry else None
        paths['python_paths'] = [(config.parent / item).resolve() for item in entry.get('python_paths', ())]
        paths['environment'] = {
            key: str((config.parent / value).resolve())
            for key, value in entry.get('environment', {}).items() if key in ENVIRONMENT_KEYS
        }
    except (OSError, TypeError, KeyError, ValueError, AttributeError) as exc:
        raise ValueError('Configure the optional native High Detail runtime.') from exc
    source = paths['package']
    models = paths['models']
    try:
        provenance = json.loads((source / MANIFEST).read_text(encoding='utf-8'))
        if (provenance['schema'], provenance['trellis_gguf_revision'], provenance['quant_revision']) != (
                1, PIPELINE_REVISION, QUANT_REVISION):
            raise ValueError
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError('The portable High Detail pipeline source is missing or unsupported.') from exc
    dino_paths = (dino,) if dino is not None else (
        models / 'Trellis2/dinov3' / DINO_DIRECTORY, models / DINO_DIRECTORY,
        models / 'Aero-Ex/Dinov3' / DINO_DIRECTORY,
    )
    paths['dinov3'] = next((path for path in dino_paths if (path / 'model.safetensors').is_file()
                           and (path / 'config.json').is_file()), None)
    if paths['dinov3'] is None or not all((models / 'Trellis2' / name).is_file() for name in MODEL_FILES):
        raise ValueError('The native High Detail Q4 weights or local DINOv3 checkpoint are missing.')
    if not (paths['u2net'] / 'u2net.onnx').is_file():
        raise ValueError('The native High Detail background-removal weights are missing.')
    if any(not path.is_dir() for path in paths['python_paths']):
        raise ValueError('A native High Detail dependency folder is missing.')
    return paths


def _check_geometry_backend(backend, *, view_mode='single'):
    if view_mode == 'multi':
        if backend != PIXAL_GEOMETRY:
            raise ValueError('Choose Pixal3D geometry to use multiple High Detail references.')
        from pixal3d_runtime import runtime_status as pixal_status

        status = pixal_status(ROOT)
        if not status['ready']:
            raise ValueError(status['message'])
        return
    if backend == TRELLIS_GEOMETRY:
        return
    if backend != PIXAL_GEOMETRY:
        raise ValueError('Choose a supported High Detail geometry generator.')
    try:
        from native_pixal3d import runtime_status as pixal_status
    except ImportError as exc:
        raise ValueError('The optional standalone Pixal3D geometry runtime could not be imported.') from exc
    status = pixal_status(backend=PIXAL_GEOMETRY)
    if not status['available']:
        raise ValueError(status['reason'] or 'The standalone Pixal3D geometry runtime is not ready.')


def runtime_status(*, config_path=None, geometry_backend=TRELLIS_GEOMETRY, view_mode='single'):
    try:
        _runtime(config_path)
        _check_geometry_backend(geometry_backend, view_mode=view_mode)
    except ValueError as exc:
        return {'available': False, 'reason': str(exc)}
    return {'available': True, 'reason': ''}


def _configure(runtime, backend, work):
    sys.path[:0] = [str(runtime['package']), *(str(path) for path in runtime['python_paths'])]
    configure_models(runtime['models'])
    sparse_backend = 'xformers' if backend == 'sdpa' else backend
    required = {'xformers': 'xformers', 'flash_attn': 'flash_attn', 'flash_attn_3': 'flash_attn_interface'}
    if sparse_backend not in required:
        raise ValueError('Choose a supported High Detail attention backend.')
    if find_spec(required[sparse_backend]) is None:
        raise ValueError(f'The {sparse_backend} attention backend is not installed.')
    os.environ.update({
        'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'U2NET_HOME': str(runtime['u2net']),
        'ATTN_BACKEND': backend, 'SPARSE_ATTN_BACKEND': sparse_backend,
        'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
        'OPENCV_IO_ENABLE_OPENEXR': '1',
        'FLEX_GEMM_AUTOTUNE_CACHE_PATH': str(work / 'flex-gemm-cache.json'),
    })
    os.environ.update(runtime['environment'])


def requires_birefnet_reference(stages):
    """The opt-in first lot keeps the historical mask/default and other engines intact."""
    reference = stages['12']
    model = reference.get('background_model', 'u2net')
    if model not in ('u2net', 'birefnet'):
        raise ValueError('Choose U2Net or BiRefNet background removal.')
    if not reference['remove_background'] or model == 'u2net':
        return False
    if (stages['44']['geometry_backend'] != TRELLIS_GEOMETRY
            or stages['25']['texture_method'] != 'ultratex'):
        raise ValueError('BiRefNet reference preparation currently requires High Detail with '
                         'TRELLIS.2 GGUF geometry and UltraTex materials. Choose U2Net for this recipe.')
    return True


def same_recovery_recipe(left, right):
    """Only the two absent opt-in fields have legacy defaults; keep every other field strict."""
    def comparable(recipe):
        if not isinstance(recipe, dict):
            return recipe
        result = dict(recipe)
        for stage, key, default in (('12', 'background_model', 'u2net'), ('25', 'face_reference', False)):
            if isinstance(recipe.get(stage), dict) and key not in recipe[stage]:
                result[stage] = {key: default} | recipe[stage]
        return result
    for recipe in (left, right):
        material = recipe.get('25') if isinstance(recipe, dict) else None
        if isinstance(material, dict) and 'face_reference' in material and type(material['face_reference']) is not bool:
            return False
    return comparable(left) == comparable(right)


def requires_face_reference(stages):
    """Face colors are an explicit CPU postprocess of the qualified character recipe."""
    enabled = stages['25'].get('face_reference', False)
    if type(enabled) is not bool:
        raise ValueError('Reference facial colors must be on or off.')
    if not enabled:
        return False
    if (stages['44']['geometry_backend'] != TRELLIS_GEOMETRY
            or stages['25']['texture_method'] != 'ultratex'
            or stages['25']['texture_alpha_mode'] != 'OPAQUE' or stages['25']['bake_on_vertices']):
        raise ValueError('Reference facial colors currently require TRELLIS.2 GGUF geometry '
                         'and opaque UltraTex UV materials.')
    return True


def _prepare_image(path, *, padding, remove_background, max_size, capture_folder=None,
                   background_model='u2net', foreground_mask=None):
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert('RGBA')
        source_size = image.size
        source_had_alpha = image.getextrema()[3][0] < 255
    if remove_background:
        if background_model == 'birefnet':
            if foreground_mask is None:
                raise ValueError('The selected BiRefNet geometry mask is missing.')
            mask = np.load(foreground_mask, mmap_mode='r', allow_pickle=False)
            if (mask.dtype != np.float32 or mask.shape != (image.height, image.width)
                    or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1):
                raise ValueError('The BiRefNet geometry mask does not match the saved reference.')
            # Match the qualified full-RGBA candidate exactly, before legacy resize/crop.
            image.putalpha(Image.fromarray(np.clip(mask * 255, 0, 255).astype(np.uint8)))
            del mask
        elif background_model == 'u2net':
            from rembg import remove

            image = remove(image)
        else:
            raise ValueError('Choose U2Net or BiRefNet background removal.')
    scale = min(1, max_size / max(image.size))
    if scale < 1:
        image = image.resize((int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS)
    alpha = np.asarray(image)[:, :, 3]
    rows, columns = np.where(alpha > 0.8 * 255)
    if not len(rows):
        raise ValueError('No foreground remains in the High Detail source image.')
    x = (int(columns.min()) + int(columns.max())) / 2
    y = (int(rows.min()) + int(rows.max())) / 2
    half = max(int(columns.max()) - int(columns.min()), int(rows.max()) - int(rows.min())) // 2
    if half == 0:
        raise ValueError('The High Detail foreground is too small.')
    cropped = np.asarray(image.crop((x - half, y - half, x + half, y + half))).astype(np.float32) / 255
    rgb = Image.fromarray((cropped[:, :, :3] * cropped[:, :, 3:4] * 255).astype(np.uint8))
    conditioning = ImageOps.expand(rgb, border=int(padding), fill=(0, 0, 0))
    if capture_folder is not None:
        from native_generation_capture import capture_reference
        capture_reference(capture_folder, image, conditioning, source_size=source_size,
                          source_had_alpha=source_had_alpha,
                          foreground_bounds=(columns.min(), rows.min(), columns.max() + 1, rows.max() + 1),
                          foreground_fraction=len(rows) / alpha.size, background_removed=remove_background,
                          padding=padding, max_size=max_size)
    return conditioning


def _reset_cuda(torch):
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


def _repair_occupancy(occupied, settings):
    import numpy as np
    from scipy.ndimage import binary_closing, binary_erosion, binary_fill_holes, label

    if settings['fill_holes']:
        method = settings['hole_fill_algorithm']
        width = settings['sparse_hole_size']
        if method == 'remove_small_holes':
            occupied = occupied.copy()
            for plane in occupied:
                components, count = label(~plane)
                sizes = np.bincount(components.ravel(), minlength=count + 1)
                sizes[0] = width ** 2
                plane |= sizes[components] < width ** 2
        elif method in ('morphological_closing', 'flood_fill'):
            occupied = binary_closing(occupied, structure=np.ones((width,) * 3, dtype=bool),
                                      iterations=settings['hole_iterations'], border_value=0)
            if method == 'flood_fill':
                occupied = binary_fill_holes(occupied)
                components, count = label(occupied)
                if count:
                    sizes = np.bincount(components.ravel())
                    sizes[0] = 0
                    occupied = components == sizes.argmax()
        else:
            raise ValueError('Choose a supported sparse hole filling algorithm.')
    if settings['keep_only_shell']:
        interior = binary_erosion(occupied, structure=np.ones((3, 3, 3), dtype=bool), iterations=2)
        occupied = occupied & ~interior
    return occupied


def _repair_structure(coords, resolution, settings):
    import numpy as np

    if settings['sparse_hole_size'] not in (3, 5, 7) or not 1 <= settings['hole_iterations'] <= 9:
        raise ValueError('Choose a supported sparse repair kernel and iteration count.')
    points = coords.detach().cpu().numpy()
    if not len(points):
        raise ValueError('Sparse structure repair requires occupied cells.')
    # A non-divisor target may use the closest coarser decoded grid in the pinned sampler.
    resolution = max(resolution, int(points[:, 1:].max()) + 1)
    repaired = []
    for batch in np.unique(points[:, 0]):
        positions = points[points[:, 0] == batch, 1:]
        # Pad by the maximum closing radius so occupied boundary cells are preserved.
        padding = (settings['sparse_hole_size'] // 2) * settings['hole_iterations']
        shape = (resolution + 2 * padding,) * 3
        occupied = np.zeros(shape, dtype=bool)
        occupied[tuple((positions + padding).T)] = True
        occupied = _repair_occupancy(occupied, settings)[padding:-padding, padding:-padding, padding:-padding]
        positions = np.argwhere(occupied)
        if not len(positions):
            raise ValueError('Sparse structure repair left no occupied cells. Reduce the repair settings.')
        repaired.append(np.column_stack((np.full(len(positions), batch), positions)))
    result = np.concatenate(repaired)
    if settings['verbose']:
        print(f'High Detail sparse structure repair: {len(points)} to {len(result)} cells.', flush=True)
    return coords.new_tensor(result)


class _DinoLockedSampler:
    """The optional VisualBruno DINO velocity schedule for the pinned GGUF sampler."""

    def __init__(self, sampler, settings):
        self.sampler = sampler
        self.lock = settings['dino_lock']
        self.substeps = settings['dino_substeps']
        self.cap = settings['dino_foundation_cap']
        self.verbose = settings['verbose']

    def _strength(self, index, steps):
        foundation_end, ramp_end = int(steps * .4), int(steps * .7)
        if index < foundation_end:
            return self.cap
        if index >= ramp_end:
            return self.lock
        fraction = (index - foundation_end) / max(1, ramp_end - foundation_end)
        return self.cap + (self.lock - self.cap) * .5 * (1 - math.cos(math.pi * fraction))

    def sample(self, model, noise, cond=None, steps=50, rescale_t=1., verbose=True,
               tqdm_desc='Sampling', **kwargs):
        from tqdm import tqdm

        if rescale_t <= 0:
            raise ValueError('DINO Lock requires a positive timestep rescale.')
        if cond is None:
            return self.sampler.sample(model, noise, cond, steps=steps, rescale_t=rescale_t,
                                       verbose=verbose, tqdm_desc=tqdm_desc, **kwargs)
        predict = self.sampler._inference_model
        positive_only = kwargs | {'guidance_strength': 1.0}
        times = [1. - index / steps for index in range(steps + 1)]
        times = [rescale_t * time / (1 + (rescale_t - 1) * time) for time in times]
        sample, previous_velocity = noise, None
        for index in tqdm(range(steps), desc=tqdm_desc, disable=not verbose):
            time, end = times[index:index + 2]
            strength = self._strength(index, steps)
            guided = predict(model, sample, time, cond, **kwargs)
            positive = predict(model, sample, time, cond, **positive_only)
            velocity = (1 - strength) * guided + strength * positive
            if previous_velocity is not None:
                velocity = .85 * velocity + .15 * previous_velocity
            previous_velocity = velocity
            if strength >= .9 and self.substeps > 1:
                step = (time - end) / self.substeps
                for substep in range(self.substeps):
                    sample = sample - step * predict(model, sample, time - substep * step, cond, **kwargs)
            else:
                sample = sample - (time - end) * velocity
        if self.verbose:
            print(f'High Detail DINO Lock: foundation {self.cap:.2f}, guardrail {self.lock:.2f}, '
                  f'{self.substeps} foundation substeps.', flush=True)
        return SimpleNamespace(samples=sample)


def _bind_dino_checkpoint(pipeline, runtime):
    # The pinned upstream loader assumes its own directory layout. Studio's
    # setup can select the same local checkpoint from the shared foundation.
    pipeline._pretrained_args['image_cond_model']['args']['model_name'] = str(runtime['dinov3'])


def _load_model(torch, runtime, settings):
    from trellis2_gguf.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline

    class NativePipeline(Trellis2ImageTo3DPipeline):
        stage_settings = None
        material_atlas_progress = None

        def postprocess_mesh(self, *args, **kwargs):
            if self.material_atlas_progress is not None:
                self.material_atlas_progress()
            return super().postprocess_mesh(*args, **kwargs)

        def sample_sparse_structure(self, cond, resolution, *args, **kwargs):
            coordinates = super().sample_sparse_structure(cond, resolution, *args, **kwargs)
            if self.stage_settings and self.stage_settings.get('sparse_structure_postprocessing'):
                return _repair_structure(coordinates, resolution, self.stage_settings)
            return coordinates

        def _get_sampler(self, sampler_name, default_sampler, **kwargs):
            sampler = super()._get_sampler(sampler_name, default_sampler, **kwargs)
            if self.stage_settings and self.stage_settings['dino_lock'] > 0:
                return _DinoLockedSampler(sampler, self.stage_settings)
            return sampler

    if (settings['modelname'], settings['model_format'], settings['device']) != (
            'TRELLIS.2-4B', 'GGUF Q4_K_M', 'cuda'):
        raise ValueError('High Detail supports the installed TRELLIS.2-4B Q4_K_M CUDA checkpoint.')
    _reset_cuda(torch)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    pipeline = NativePipeline.from_pretrained(
        str(runtime['models'] / 'Trellis2'), keep_models_loaded=settings['keep_models_loaded'],
        enable_gguf=True, gguf_quant='Q4_K_M', precision=None, enable_sdnq=False,
        sdnq_use_quantized_matmul=True, sdnq_torch_compile=False, sdnq_svd_rank=32, isPixal3D=False,
    )
    _bind_dino_checkpoint(pipeline, runtime)
    pipeline.low_vram = settings['low_vram']
    if pipeline.low_vram:
        pipeline.cuda()
    else:
        pipeline.to('cuda')
    return pipeline


def _sampler(settings, stage):
    return dict(
        steps=settings[stage + '_steps'], guidance_strength=settings[stage + '_guidance_strength'],
        guidance_rescale=settings[stage + '_guidance_rescale'], rescale_t=settings[stage + '_rescale_t'],
        guidance_interval=[settings[stage + '_guidance_interval_start'],
                           settings[stage + '_guidance_interval_end']],
    )


def _arguments(settings, *names):
    return {key: settings[key] for key in names}


def _common(settings):
    return _arguments(settings, 'seed', 'max_views', 'sampler', 'verbose',
                      'dino_lock', 'dino_substeps', 'dino_foundation_cap')


def _stage(pipeline, settings, name, *sampler_stages):
    pipeline.stage_settings = settings
    if settings['verbose']:
        samplers = ', '.join(f'{stage}: {settings[stage + "_steps"]} steps' for stage in sampler_stages)
        print(f'High Detail {name}: {settings["sampler"]}, seed {settings["seed"]}, {samplers}.', flush=True)


def _generate(torch, pipeline, reference, settings, progress):
    _reset_cuda(torch)
    _stage(pipeline, settings, 'first pass', 'sparse_structure', 'shape')
    progress('Generating dense TRELLIS.2 geometry', 18)
    return pipeline.run(
        image=reference, sparse_structure_sampler_params=_sampler(settings, 'sparse_structure'),
        shape_slat_sampler_params=_sampler(settings, 'shape'), tex_slat_sampler_params=_sampler(settings, 'texture'),
        pbar=Progress(5 if settings['generate_texture_slat'] else 4,
                      lambda current, total: progress('Generating dense TRELLIS.2 geometry', 18 + 20 * current // total)),
        use_tiled=settings['use_tiled_decoder'], **_common(settings),
        **_arguments(settings, 'pipeline_type', 'max_num_tokens', 'sparse_structure_resolution',
                     'generate_texture_slat', 'fill_holes', 'hole_iterations', 'hole_fill_algorithm', 'keep_only_shell'),
    )[0]


def _generate_pixal_reference(ref, work, progress):
    from native_pixal3d import generate_pixal3d_geometry

    progress('Preparing the Pixal3D reference', 8)
    return generate_pixal3d_geometry(
        ref, progress=lambda label, percent: progress(label, 8 + 33 * int(percent) // 100),
        backend=PIXAL_GEOMETRY, job_dir=work,
    )


def _generate_pixal_multiview(work, settings, progress, *, start=8, span=33):
    import numpy as np
    from pixal3d_worker import multiview_geometry_recipe
    from reference_preparation import PREPARED_VIEWS

    views, _, sampling = multiview_geometry_recipe(settings)
    filenames = [view['file'] for view in views]
    if 'reference_edits' in settings:
        filenames.extend(PREPARED_VIEWS[view['role']] for view in views)
    if any(not (work / name).is_file() or (work / name).is_symlink() for name in filenames):
        raise ValueError('A Pixal3D multi-view reference is missing.')

    progress('Preparing the Pixal3D reference views', start)
    with TemporaryDirectory(prefix='.high-detail-pixal-', dir=work) as directory:
        scratch = Path(directory)
        request = scratch / 'request.json'
        request.write_text(json.dumps(settings), encoding='utf-8')
        output = scratch / 'geometry.npz'
        command = [sys.executable, '-B', '-u', str(ROOT / 'pixal3d_worker.py'), '--geometry-only',
                   str(work), str(request), str(output)]
        with subprocess.Popen(command, cwd=scratch, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace',
                              env=dict(os.environ, PYTHONIOENCODING='utf-8'),
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
            try:
                for line in process.stdout:
                    if line.startswith('GEOMETRY_PROGRESS '):
                        label, percent = json.loads(line.removeprefix('GEOMETRY_PROGRESS '))
                        progress(label, start + span * percent // 100)
                    else:
                        print(line, end='', flush=True)
                if process.wait() or not output.is_file():
                    raise RuntimeError('Pixal3D multi-view geometry failed. See the generation log.')
            finally:
                if process.poll() is None:
                    process.terminate()
        with np.load(output, allow_pickle=False) as arrays:
            mesh = arrays['vertices'], arrays['faces']
    return mesh, dict(views=views, seed=settings['seed'], sampling={key: sampling[key] for key in (
        'structure', 'shape_low', 'shape_high')}, raw_triangles=len(mesh[1]))


def _pixal_mesh_in_trellis_frame(torch, result):
    import numpy as np
    from trellis2_gguf.representations import Mesh

    if not isinstance(result, tuple) or len(result) != 2:
        raise ValueError('Pixal3D did not return an indexed mesh.')
    vertices, faces = (np.asarray(array) for array in result)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.size == 0
            or not np.issubdtype(vertices.dtype, np.floating) or not np.isfinite(vertices).all()):
        raise ValueError('Pixal3D returned invalid geometry positions.')
    if (faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0
            or not np.issubdtype(faces.dtype, np.integer) or faces.min() < 0
            or faces.max() >= len(vertices)):
        raise ValueError('Pixal3D returned invalid triangle indices.')
    # The Pixal3D result is Y-up. Undo the same +90-degree export conversion
    # that the first High Detail repair applies before the common refiner.
    positions = np.ascontiguousarray(vertices[:, (0, 2, 1)], dtype=np.float32)
    positions[:, 1] *= -1
    return Mesh(torch.from_numpy(positions), torch.from_numpy(np.ascontiguousarray(faces, dtype=np.int32)))


def _repair(torch, mesh, quad, reduction, orientation, progress, *, start, pass_name='first pass'):
    import cumesh
    import pymeshlab
    import trimesh
    from meshlib import mrmeshnumpy, mrmeshpy

    _reset_cuda(torch)
    progress(f'Reconstructing the surface with QuadDC · {pass_name}', start)
    vertices, faces = cumesh.remeshing.reconstruct_mesh_dc_quad(
        mesh.vertices.cuda(), mesh.faces.cuda(), quad['resolution'], verbose=True,
        band=quad['remesh_band'], remove_inner_faces=quad['remove_inner_faces'],
    )
    if quad['remove_floaters']:
        mesh_set = pymeshlab.MeshSet()
        mesh_set.add_mesh(pymeshlab.Mesh(vertex_matrix=vertices.cpu().numpy(), face_matrix=faces.cpu().numpy()))
        mesh_set.apply_filter('compute_selection_by_small_disconnected_components_per_face', nbfaceratio=0.005)
        mesh_set.apply_filter('compute_selection_transfer_face_to_vertex', inclusive=False)
        mesh_set.apply_filter('meshing_remove_selected_vertices_and_faces')
        filtered = mesh_set.current_mesh()
        vertices = torch.from_numpy(filtered.vertex_matrix().copy()).contiguous().float()
        faces = torch.from_numpy(filtered.face_matrix().copy()).contiguous().int()
    mesh.vertices = vertices.to(mesh.device)
    mesh.faces = faces.to(mesh.device)
    del vertices, faces
    progress(f'Reducing triangles and repairing holes · {pass_name}', start + 5)
    if reduction['method'] == 'Cumesh':
        mesh.simplify_with_cumesh(target=reduction['target_face_num'])
    elif reduction['method'] == 'Meshlib':
        mesh.simplify_with_meshlib(target=reduction['target_face_num'])
    else:
        raise ValueError('Unknown High Detail simplification method.')

    surface = mrmeshnumpy.meshFromFacesVerts(mesh.faces.detach().cpu().numpy(), mesh.vertices.detach().cpu().numpy())
    holes = list(surface.topology.findHoleRepresentiveEdges())
    for edge in holes:
        fill = mrmeshpy.FillHoleParams()
        fill.metric = mrmeshpy.getUniversalMetric(surface)
        mrmeshpy.fillHole(surface, edge, fill)
    vertices = torch.from_numpy(mrmeshnumpy.getNumpyVerts(surface)).float().numpy()
    faces = torch.from_numpy(mrmeshnumpy.getNumpyFaces(surface.topology)).int().numpy()
    del surface
    progress(f'Orienting the mesh · {pass_name}', start + 8)
    direction = orientation['reorient_vertices']
    if direction == '90 degrees':
        vertices[:, 1], vertices[:, 2] = vertices[:, 2].copy(), -vertices[:, 1]
    elif direction == '-90 degrees':
        vertices[:, 1], vertices[:, 2] = -vertices[:, 2], vertices[:, 1].copy()
    print(f'High Detail MeshLib repaired {len(holes)} boundary loop(s).', flush=True)
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


def _refine(torch, pipeline, reference, mesh, settings):
    _reset_cuda(torch)
    _stage(pipeline, settings, 'geometry refinement', 'shape')
    return pipeline.refine_mesh(
        mesh=mesh, image=reference, use_tiled=settings['use_tiled_decoder'],
        shape_slat_sampler_params=_sampler(settings, 'shape'),
        tex_slat_sampler_params=_sampler(settings, 'texture'),
        **_common(settings), **_arguments(settings, 'resolution', 'max_num_tokens',
                                          'generate_texture_slat', 'downsampling'),
    )[0]


def _texture(pipeline, reference, mesh, settings):
    _stage(pipeline, settings, 'texture generation', 'texture')
    return pipeline.texture_mesh(
        mesh=mesh, image=reference, tex_slat_sampler_params=_sampler(settings, 'texture'),
        **_common(settings),
        **_arguments(settings, 'resolution', 'texture_size', 'texture_alpha_mode',
                     'bake_on_vertices', 'use_custom_normals', 'mesh_cluster_threshold_cone_half_angle_rad', 'inpainting'),
    )[0]


def _unwrap_for_ultratex(pipeline, mesh, settings, *, capture=None):
    """Keep the pinned texture_mesh geometry path up to and including its UV seams."""
    import cumesh
    import numpy as np
    import torch
    import trimesh

    mesh = pipeline.preprocess_mesh(mesh)
    normals = np.asarray(mesh.vertex_normals) if settings['use_custom_normals'] else None
    if capture is not None:
        capture(mesh.vertices, mesh.faces, normals)
    unwrapper = cumesh.CuMesh()
    unwrapper.init(torch.from_numpy(mesh.vertices).float().cuda(), torch.from_numpy(mesh.faces).int().cuda())
    vertices, faces, uvs, vertex_map = unwrapper.uv_unwrap(
        compute_charts_kwargs={
            'threshold_cone_half_angle_rad': np.radians(settings['mesh_cluster_threshold_cone_half_angle_rad']),
            'refine_iterations': 0, 'global_iterations': 1, 'smooth_strength': 1,
        },
        return_vmaps=True, verbose=True,
    )
    del unwrapper
    vertices = vertices.cpu().numpy()
    vertices[:, 1], vertices[:, 2] = vertices[:, 2], -vertices[:, 1]
    if normals is not None:
        normals = normals[vertex_map.cpu().numpy()]
        normals[:, 1], normals[:, 2] = normals[:, 2], -normals[:, 1]
    uvs = uvs.cpu().numpy()
    uvs[:, 1] = 1 - uvs[:, 1]
    # TextureVisuals writes TEXCOORD_0 even though the donor has no texture images.
    material = trimesh.visual.material.PBRMaterial(alphaMode=settings['texture_alpha_mode'], doubleSided=True)
    return trimesh.Trimesh(vertices=vertices, faces=faces.cpu().numpy(), vertex_normals=normals, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uvs, material=material))


def _material_sides(tree, double_sided):
    materials = tree.setdefault('materials', [])
    for primitive in (primitive for mesh in tree['meshes'] for primitive in mesh['primitives']):
        if 'material' not in primitive:
            primitive['material'] = len(materials)
            materials.append({})
        materials[primitive['material']]['doubleSided'] = double_sided


def ultratex_status():
    from native_game_profile import texture_runtime_status
    from native_pixal3d import texture_mask_status

    texture = texture_runtime_status()
    return texture_mask_status() if texture['available'] else texture


def _retexture_ultratex(staging, reference, destination, scratch, mask_future, atlas_size, progress, *, preview_job=None):
    from native_game_profile import texture_mesh
    from native_workflow_options import settings

    joined = perf_counter()
    if not mask_future.done():
        progress('Waiting for the UltraTex reference mask', 94)
    started, finished = mask_future.result()
    seconds = finished - started
    critical = max(0.0, finished - joined)
    recipe = settings('game_asset_native', {'377': {'texture_size': atlas_size}})
    candidate = scratch / 'model.glb'
    result = texture_mesh(staging, reference, scratch / 'foreground.npy', candidate, scratch / 'texture',
                          lambda label: progress(label, 96), options=recipe, preview_job=preview_job)
    result['reference_mask'] = dict(elapsed_seconds=round(seconds, 3), wait_seconds=round(critical, 3),
                                    overlap_seconds=round(seconds - critical, 3))
    os.replace(candidate, destination)
    return result


def _apply_face_reference(model, reference, scratch, progress, *, cancelled=None):
    """Adopt a verified color candidate atomically; optional failures keep the generated GLB."""
    import shutil
    from generation_view_projection import digest
    from texture_projection import TextureProjectionCancelled

    def check():
        if cancelled is not None and cancelled():
            raise TextureProjectionCancelled('Reference facial colors cancelled.')

    check()
    try:
        from face_reference_texture import MAX_MODEL_BYTES, refine_face_reference, verify_color_copy

        if not 0 < model.stat().st_size <= MAX_MODEL_BYTES:
            return dict(state='skipped', method='reference_face_color_v3', reason_code='model_size',
                        reason='The generated model exceeds the optional face pass size budget. Original materials kept.',
                        gpu_used=False)
        source_hash, reference_hash = digest(model), digest(reference)
        with TemporaryDirectory(prefix='.face-reference-', dir=scratch) as directory:
            work = Path(directory)
            source, saved_reference, candidate = work / 'source.glb', work / ('reference' + reference.suffix.lower()), work / 'candidate.glb'
            # The postprocessor receives only ordinary private copies. A failed
            # optional operation cannot overwrite the generated material source.
            shutil.copyfile(model, source)
            shutil.copyfile(reference, saved_reference)
            if digest(source) != source_hash or digest(saved_reference) != reference_hash:
                raise ValueError('A source changed before the optional face pass.')
            progress('Preserving reference facial colors on CPU', 97)
            def notify(label, fraction):
                percent = round(100 * min(1.0, max(0.0, fraction)))
                progress(f'Reference facial colors · {label} ({percent}%)', 97)

            report = refine_face_reference(source, saved_reference, candidate, work,
                                          progress=notify, cancelled=cancelled)
            check()
            if digest(model) != source_hash or digest(reference) != reference_hash:
                raise ValueError('A source changed during the optional face pass.')
            if report.get('state') != 'applied':
                return report
            if (candidate.is_symlink() or not candidate.is_file() or candidate.stat().st_nlink != 1
                    or report.get('source_sha256') != source_hash or report.get('reference_sha256') != reference_hash
                    or report.get('source_preserved') is not True or report.get('reference_preserved') is not True
                    or report.get('output_sha256') != digest(candidate)
                    or report.get('output_bytes') != candidate.stat().st_size
                    or digest(model) != source_hash or digest(reference) != reference_hash):
                raise ValueError('The optional face candidate did not preserve its source binding.')
            preservation = verify_color_copy(model, candidate)
            if any(preservation.get(key) is not True for key in
                   ('geometry_uv_scene_equal', 'other_materials_equal', 'alpha_equal')):
                raise ValueError('The optional face candidate changed protected model data.')
            check()
            os.replace(candidate, model)
            return report | {'preservation': preservation}
    except (TextureProjectionCancelled, InterruptedError):
        raise
    except Exception as error:
        return dict(state='skipped', method='reference_face_color_v3', reason_code='optional_pass_failed',
                    reason='Reference facial colors could not be applied safely. Original materials kept.',
                    error_type=type(error).__name__, gpu_used=False)


def _stop_donor(process):
    # A multi-view donor can still own the Pixal3D geometry child when an
    # early mask error or a failed progress callback interrupts the relay.
    import psutil

    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    process.kill()
    for child in reversed(children):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(children, timeout=5)


def _isolated_ultratex_donor(ref, donor, work, stages, config_path, pixal_multiview, progress, *, resume=False, foreground_mask=None):
    """Exit the GGUF geometry process before starting the UltraTex runtime."""
    request = donor.parent / 'donor-request.json'
    receipt = donor.parent / 'donor-result.json'
    request.write_text(json.dumps({
        'ref': str(ref), 'donor': str(donor), 'work': str(work), 'stages': stages,
        'config': str(Path(config_path or CONFIG).resolve()), 'pixal_multiview': pixal_multiview, 'resume': resume,
        'foreground_mask': None if foreground_mask is None else str(foreground_mask),
    }), encoding='utf-8')
    command = [sys.executable, '-B', '-u', str(ROOT / 'native_high_detail.py'), '--ultratex-donor',
               str(request), str(receipt)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding='utf-8', errors='replace',
                          env=dict(os.environ, PYTHONIOENCODING='utf-8'),
                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
        try:
            uv_percentages = {}
            for line in process.stdout:
                if line.startswith('DONOR_PROGRESS '):
                    label, percent = json.loads(line.removeprefix('DONOR_PROGRESS '))
                    progress(label, percent)
                else:
                    print(line, end='', flush=True)
                    if match := UV_PROGRESS.match(line):
                        phase, value = match.groups()
                        percentage = int(value)
                        if uv_percentages.get(phase, -1) < percentage <= 100:
                            uv_percentages[phase] = percentage
                            progress(f'Unwrapping the mesh for UltraTex · {phase} ({percentage}/100)', 90)
            if process.wait() or not donor.is_file() or not receipt.is_file():
                raise RuntimeError('The High Detail UV donor process failed. See the generation log.')
        finally:
            if process.poll() is None:
                _stop_donor(process)
    return json.loads(receipt.read_text(encoding='utf-8'))


def _run_ultratex_donor(request, receipt):
    from gpu_runtime import configure_interactive_process

    configure_interactive_process()
    data = json.loads(request.read_text(encoding='utf-8'))

    def report(label, percent):
        print('DONOR_PROGRESS ' + json.dumps([label, percent]), flush=True)

    if data.get('resume'):
        result = _resume_uv_donor(Path(data['donor']), Path(data['work']), data['stages'],
                                  _runtime(data['config']), report, perf_counter())
    else:
        result = _run_stages(Path(data['ref']), Path(data['donor']), Path(data['work']), data['stages'],
                             _runtime(data['config']), report, perf_counter(),
                             pixal_multiview=data['pixal_multiview'],
                             foreground_mask=data.get('foreground_mask'))
    receipt.write_text(json.dumps(result), encoding='utf-8')


def run_profile(image_path, output_path, job_dir, options=None, progress=None, *, config_path=None,
                pixal_multiview=None, resume=False, cancelled=None):
    """Generate the native High Detail GLB inside the current job directory."""
    started = perf_counter()
    ref, destination, work = (Path(path).resolve() for path in (image_path, output_path, job_dir))
    if not destination.is_relative_to(work) or destination.suffix.lower() != '.glb' or ref == destination:
        raise ValueError('High Detail needs an output GLB within the current job folder.')
    overrides = options or {}
    if not isinstance(overrides, dict) or overrides.keys() - DEFAULTS.keys():
        raise ValueError('Unknown native High Detail stage.')
    for node, values in overrides.items():
        if not isinstance(values, dict) or values.keys() - DEFAULTS[node].keys():
            raise ValueError(f'Unknown native High Detail setting in stage {node}.')
    stages = {node: defaults | overrides.get(node, {}) for node, defaults in DEFAULTS.items()}
    material = stages['25']
    use_ultratex = material['texture_method'] == 'ultratex'
    use_birefnet = requires_birefnet_reference(stages)
    use_face_reference = requires_face_reference(stages)
    if use_birefnet:
        from native_pixal3d import texture_mask_status
        mask_capability = texture_mask_status()
        if not mask_capability['available']:
            raise ValueError(mask_capability['reason'])
    if use_ultratex:
        if material['bake_on_vertices']:
            raise ValueError('UltraTex needs a UV atlas. Turn off Bake on vertices.')
        capability = ultratex_status()
        if not capability['available']:
            raise ValueError(capability['reason'])
    for node in ('41', '42'):
        if not 0.5 <= stages[node]['remesh_band'] <= 4:
            raise ValueError('The QuadDC remesh band must be between 0.5 and 4.')
    progress = progress or (lambda _label, _percent: None)
    geometry = stages['44']['geometry_backend']
    runtime = _runtime(config_path)
    if not resume:
        _check_geometry_backend(geometry, view_mode='single' if pixal_multiview is None else 'multi')
    if geometry == PIXAL_GEOMETRY and stages['17'] != DEFAULTS['17']:
        raise ValueError('The first TRELLIS.2 pass settings apply only to TRELLIS.2 GGUF geometry.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = None
    if resume:
        from native_recovery import inspect
        from studio_workspace import read
        checkpoint = inspect(work, read(work / 'settings.json', {}))
        if not same_recovery_recipe(checkpoint[0]['recipe'], stages) or not use_ultratex:
            raise ValueError('Resume the unchanged recipe recorded with the native checkpoint.')
    if not use_ultratex:
        return _run_stages(ref, destination, work, stages, runtime, progress, started, pixal_multiview=pixal_multiview)

    from native_pixal3d import pending_texture_mask

    # Studio cancels the process tree and removes the private result directory.
    with TemporaryDirectory(prefix='.high-detail-ultratex-', dir=destination.parent) as directory:
        scratch = Path(directory)
        donor = scratch / 'donor.glb'
        with pending_texture_mask(ref, scratch / 'foreground.npy') as mask_future:
            def geometry_progress(label, percent):
                if mask_future.done():
                    mask_future.result()
                progress(label, percent)

            if checkpoint is not None and checkpoint[0]['stage'] == 'uv_ready':
                import shutil
                progress('Restoring the saved mesh and UV atlas', 92)
                shutil.copyfile(checkpoint[1], donor)
                result = dict(checkpoint[0]['result'])
            elif resume:
                result = _isolated_ultratex_donor(ref, donor, work, stages, config_path, pixal_multiview,
                                                  geometry_progress, resume=True)
            else:
                donor_options = {}
                if use_birefnet:
                    progress('Preparing the shared BiRefNet geometry reference on CPU', 8)
                    mask_future.result()
                    donor_options['foreground_mask'] = scratch / 'foreground.npy'
                result = _isolated_ultratex_donor(ref, donor, work, stages, config_path, pixal_multiview,
                                                  geometry_progress, **donor_options)
            # Keep the environment used by the existing UltraTex launcher without
            # loading any GGUF models or creating a CUDA context in this parent.
            _configure(runtime, stages['44']['backend'], work)
            result['texture'] = _retexture_ultratex(donor, ref, destination, scratch, mask_future,
                                                   material['ultratex_size'], progress, preview_job=work)
    if use_face_reference:
        result['face_reference'] = _apply_face_reference(destination, ref, work, progress, cancelled=cancelled)
        print('FACE_REFERENCE ' + json.dumps(result['face_reference'], ensure_ascii=True), flush=True)
    from workflow_previews import BASE_COLOR_FILE, baked_color_atlas, save_preview

    save_preview(work, BASE_COLOR_FILE, baked_color_atlas, destination)
    result['elapsed_seconds'] = round(perf_counter() - started, 2)
    if resume:
        result['resumed_from'] = checkpoint[0]['stage']
    return result


def recovery_signature():
    return dict(workflow_sha256=WORKFLOW_SHA256, pipeline_revision=PIPELINE_REVISION,
                quant_revision=QUANT_REVISION, checkpoint_version=1)


def _recovery_save(operation, *args):
    # Recovery must not turn a successful original pipeline into a failed generation.
    try:
        operation(*args)
    except (OSError, ValueError, MemoryError) as error:
        print(f'Native recovery checkpoint unavailable: {error}', flush=True)


def _resume_uv_donor(destination, work, stages, runtime, progress, started):
    """Use the already preprocessed mesh; no GGUF/DINO model is constructed."""
    from native_recovery import inspect, load_mesh
    from studio_workspace import read
    manifest, payload = inspect(work, read(work / 'settings.json', {}))
    if manifest['stage'] != 'pre_uv' or not same_recovery_recipe(manifest['recipe'], stages):
        raise ValueError('The native UV checkpoint does not match the saved recipe.')
    _configure(runtime, stages['44']['backend'], work)
    import trimesh
    arrays = load_mesh(payload)
    mesh = trimesh.Trimesh(vertices=arrays['vertices'], faces=arrays['faces'],
                           vertex_normals=arrays.get('normals'), process=False)
    progress('Unwrapping the mesh for UltraTex · saved mesh', 90)
    # preprocess_mesh was captured before CuMesh init; applying it again changes units.
    textured = _unwrap_for_ultratex(SimpleNamespace(preprocess_mesh=lambda mesh: mesh), mesh, stages['25'])
    return _publish_donor(textured, destination, work, stages, progress, started, manifest['result'])


def _run_stages(ref, destination, work, stages, runtime, progress, started, *, pixal_multiview=None, foreground_mask=None):
    from generation_geometry import record as record_geometry
    from workflow_previews import (BASE_COLOR_FILE, FIRST_REPAIR_FILE, REFINED_SURFACE_FILE, UV_CHECKER_FILE,
                                   baked_color_atlas, decoded_surface, save_preview, uv_checker)

    material = stages['25']
    geometry = stages['44']['geometry_backend']
    use_ultratex = material['texture_method'] == 'ultratex'
    use_pixal = geometry == PIXAL_GEOMETRY
    pixal_result = None
    if use_pixal:
        # Pixal3D owns its environment and unloads it before loading this worker's
        # TRELLIS.2 dependencies. The native stages below use the front image.
        if pixal_multiview is None:
            pixal_result = _generate_pixal_reference(ref, work, progress)
        else:
            pixal_result, multiview_receipt = _generate_pixal_multiview(work, pixal_multiview, progress)

    _configure(runtime, stages['44']['backend'], work)

    import torch
    import trimesh

    if not torch.cuda.is_available():
        raise RuntimeError('The native High Detail profile requires CUDA.')
    progress('Preparing the reference image', 42 if use_pixal else 8)
    if requires_birefnet_reference(stages):
        mask = Path(foreground_mask) if foreground_mask is not None else None
        if (mask is None or mask.is_symlink() or not mask.is_file()
                or not mask.resolve().is_relative_to(work.resolve())):
            raise ValueError('The BiRefNet mask must belong to this generation job.')
    reference = _prepare_image(ref, **stages['12'], capture_folder=work, foreground_mask=foreground_mask)
    progress('Loading TRELLIS.2 GGUF model weights', 42 if use_pixal else 13)
    with torch.inference_mode():
        pipeline = _load_model(torch, runtime, stages['44'])
        if use_pixal:
            raw = _pixal_mesh_in_trellis_frame(torch, pixal_result)
            del pixal_result
        else:
            raw = _generate(torch, pipeline, reference, stages['17'], progress)
        from native_generation_capture import capture_decoded
        capture_decoded(work, raw, stages['14'])
        first = _repair(torch, raw, stages['41'], stages['11'], stages['14'], progress, start=43, pass_name='first pass')
        del raw
        record_geometry(work, 'first_repair', first.vertices, first.faces, frame='stage_local')
        save_preview(work, FIRST_REPAIR_FILE, decoded_surface, first.vertices, first.faces)
        progress('Refining the TRELLIS.2 mesh', 56)
        refined = _refine(torch, pipeline, reference, first, stages['20'])
        del first
        surface = _repair(torch, refined, stages['42'], stages['22'], stages['23'], progress, start=72, pass_name='second pass')
        del refined
        record_geometry(work, 'refined_surface', surface.vertices, surface.faces, frame='stage_local')
        if (work / '.capture-native-geometry').is_file():
            from pixal3d_worker import save_geometry_checkpoint

            save_geometry_checkpoint(work, 'native-surface', surface.vertices, surface.faces)
        save_preview(work, REFINED_SURFACE_FILE, decoded_surface, surface.vertices, surface.faces)
        provenance = _provenance(stages, multiview_receipt if pixal_multiview is not None else None)
        if use_ultratex and material['texture_alpha_mode'] == 'OPAQUE' and getattr(surface.visual, 'uv', None) is None:
            from native_recovery import save_mesh
            progress('Unwrapping the mesh for UltraTex', 90)
            textured = _unwrap_for_ultratex(pipeline, surface, material,
                capture=lambda vertices, faces, normals: _recovery_save(
                    save_mesh, work, vertices, faces, normals, stages, provenance))
        else:
            progress('Generating TRELLIS.2 materials', 87)
            atlas_stage = ('Baking TRELLIS.2 vertex materials' if material['bake_on_vertices']
                           else 'Unwrapping and baking TRELLIS.2 materials')
            pipeline.material_atlas_progress = lambda: progress(atlas_stage, 90)
            textured = _texture(pipeline, reference, surface, material)
        del surface, pipeline

    return _publish_donor(textured, destination, work, stages, progress, started, provenance)


def _publish_donor(textured, destination, work, stages, progress, started, provenance):
    import trimesh
    from generation_geometry import record as record_geometry
    from workflow_previews import (BASE_COLOR_FILE, UV_CHECKER_FILE, baked_color_atlas, save_preview, uv_checker)
    material = stages['25']
    use_ultratex = material['texture_method'] == 'ultratex'

    record_geometry(work, 'textured', textured.vertices, textured.faces, frame='gltf_y_up')
    progress('Packaging the mesh and its UV atlas', 92 if use_ultratex else 97)
    if (uvs := getattr(textured.visual, 'uv', None)) is not None:
        save_preview(work, UV_CHECKER_FILE, uv_checker, textured.vertices, textured.faces, uvs)
    if not stages['25']['use_custom_normals']:
        textured.vertex_normals = trimesh.smoothing.get_vertices_normals(textured)
    material_sides = stages['25']['double_side_material']
    export_options = {}
    if material_sides is not False:
        export_options['tree_postprocessor'] = lambda tree: _material_sides(tree, material_sides is True)
    staging = destination.with_name(f'.{destination.stem}-{uuid4().hex}.glb')
    try:
        textured.export(staging, file_type='glb', **export_options)
        os.replace(staging, destination)
    finally:
        staging.unlink(missing_ok=True)
    if not use_ultratex:
        save_preview(work, BASE_COLOR_FILE, baked_color_atlas, destination)
    output_details = provenance | {
        'geometry_backend': stages['44']['geometry_backend'],
        'elapsed_seconds': round(perf_counter() - started, 2), 'resolution': stages['25']['resolution'],
        'texture_method': material['texture_method'],
        'texture_size': material['ultratex_size'] if use_ultratex else 0 if material['bake_on_vertices'] else material['texture_size'],
        'triangles': len(textured.faces), 'vertices': len(textured.vertices),
    }
    if use_ultratex and material['texture_alpha_mode'] == 'OPAQUE' and not material['bake_on_vertices']:
        from native_recovery import save_donor
        _recovery_save(save_donor, work, destination, stages, output_details)
    return output_details


def _provenance(stages, multiview_receipt=None):
    geometry = stages['44']['geometry_backend']
    provenance = (
        {'engine': 'TRELLIS.2 GGUF', 'workflow_sha256': WORKFLOW_SHA256,
         'weights_revision': WEIGHT_REVISION, 'seed': stages['17']['seed']}
        if geometry == TRELLIS_GEOMETRY else
        {'engine': 'Pixal3D + TRELLIS.2 GGUF', 'finishing_workflow_sha256': WORKFLOW_SHA256,
         'finishing_weights_revision': WEIGHT_REVISION, 'refinement_seed': stages['20']['seed'],
         'material_seed': stages['25']['seed']}
    )
    if multiview_receipt is not None:
        provenance.update(engine='Pixal3D Multi-view + TRELLIS.2 GGUF', pixal3d_multiview=multiview_receipt)
    return provenance



if __name__ == '__main__' and len(sys.argv) == 4 and sys.argv[1] == '--ultratex-donor':
    _run_ultratex_donor(Path(sys.argv[2]), Path(sys.argv[3]))
elif __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--options', type=Path, help='JSON settings keyed by stage ID')
    args = parser.parse_args()
    settings = json.loads(args.options.read_text(encoding='utf-8-sig')) if args.options else {}
    receipt = run_profile(args.reference, args.output, args.output.parent, settings,
                          lambda stage, percent: print(f'{percent}% {stage}', flush=True),
                          config_path=args.config)
    print(json.dumps(receipt, indent=2))
