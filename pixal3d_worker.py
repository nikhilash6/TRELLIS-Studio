"""Studio worker for the optional single-image and multi-view Pixal3D pipelines."""
from contextlib import ExitStack, nullcontext, suppress
import gc
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
import time
import traceback
from weakref import WeakSet

from pixal3d_runtime import (
    CAMERA_FOV, VIEW_FILES, SINGLE_IMAGE_SETUP_HINT, camera_matrix, load_manifest, runtime_root, runtime_status,
    source_path, validate_views, weight_path,
)
from gpu_runtime import configure_attention, configure_interactive_process, probe, select_gpu
from studio_workspace import write as write_workspace_json
from workflow_previews import BASE_COLOR_FILE, GEOMETRY_FILE, baked_color_atlas, decoded_surface, save_preview

ROOT = Path(__file__).resolve().parent
RUNTIME = runtime_root(ROOT)
ATTR_LAYOUT = {'base_color': slice(0, 3), 'metallic': slice(3, 4),
               'roughness': slice(4, 5), 'alpha': slice(5, 6)}
SINGLE_DIFFUSION = 'diffusion_models/pixal3d_int8_convrot.safetensors'
MULTIVIEW_DIFFUSION = 'diffusion_models/pixal3d_multiview_int8_convrot.safetensors'
SINGLE_MAX_TOKENS = 49_152


def configure_runtime():
    configure_interactive_process()
    select_gpu(ROOT)
    manifest = load_manifest(ROOT)
    # Comfy and Studio each have an app.py. Keep the isolated backend first.
    sys.path[:0] = [str(source_path(RUNTIME, manifest)), str(RUNTIME / 'deps'),
                   str(ROOT / 'engine' / 'o-voxel'), str(ROOT / 'engine')]
    os.environ.update({
        'HF_HUB_OFFLINE': '1',
        'TRANSFORMERS_OFFLINE': '1',
        'OPENCV_IO_ENABLE_OPENEXR': '1',
        'TRELLIS_UV_RASTERIZER': 'torch',
        'U2NET_HOME': str(ROOT / 'models' / 'rembg'),
        'TORCHINDUCTOR_CACHE_DIR': str(RUNTIME / 'inductor-cache'),
        'TRITON_CACHE_DIR': str(RUNTIME / 'triton-cache'),
        'FLEX_GEMM_AUTOTUNE_CACHE_PATH': str(RUNTIME / 'flex-gemm-cache.json'),
    })
    # The shared Studio worker has already read its own command line.
    reserve = '3.0' if os.environ.get('TRELLIS_INTERACTIVE_COMPUTE') == '1' else '1.1'
    if os.environ.get('TRELLIS_INTERACTIVE_COMPUTE') == '1':
        print(f'Interactive compute: Pixal3D reserves {reserve} GiB of free GPU memory.', flush=True)
    sys.argv = [sys.argv[0], '--lowvram', '--disable-dynamic-vram', '--use-pytorch-cross-attention',
                '--reserve-vram', reserve, '--disable-smart-memory']
    if os.environ.get('TRELLIS_INTERACTIVE_COMPUTE') == '1':
        sys.argv.append('--disable-async-offload')
    import comfy.options
    comfy.options.enable_args_parsing()


def prepared_views(job, views, reviewed=False):
    from PIL import Image, ImageOps
    from reference_preparation import PREPARED_VIEWS, frame_pixal, pixal_silhouette, premultiplied_rgb

    if not reviewed:
        cutouts = {}
        session = None
        for view in views:
            with Image.open(job / view['file']) as original:
                image = ImageOps.exif_transpose(original).convert('RGBA')
            alpha = image.getchannel('A')
            if alpha.getextrema()[0] >= 128:
                if not (ROOT / 'models' / 'rembg' / 'u2net.onnx').is_file():
                    raise RuntimeError('Background removal needs the Studio U2Net model. Use transparent images or reinstall Studio.')
                from rembg import new_session, remove
                if session is None:
                    session = new_session('u2net', providers=['CPUExecutionProvider'])
                image = remove(image, session=session).convert('RGBA')
            cutouts[view['role']] = pixal_silhouette(image, view['role'])
        del session
        for role, frame in frame_pixal(cutouts).items():
            frame.save(job / PREPARED_VIEWS[role])

    for view in views:
        payload = (job / PREPARED_VIEWS[view['role']]).read_bytes()
        with Image.open(BytesIO(payload)) as frame:
            yield premultiplied_rgb(frame.convert('RGBA')), hashlib.sha256(payload).hexdigest()


def prepared_single_view(job, reviewed=False):
    import numpy as np
    from PIL import Image, ImageOps
    from reference_preparation import PREPARED_VIEWS, premultiplied_rgb, prepare_references

    path = job / PREPARED_VIEWS['front']
    if not reviewed:
        with Image.open(job / VIEW_FILES['front']) as original:
            image = ImageOps.exif_transpose(original).convert('RGBA')
        _, frames = prepare_references({'front': image}, {}, 'pixal3d_single', True,
                                       ROOT / 'models' / 'rembg' / 'u2net.onnx')
        frames['front'].save(path)
    payload = path.read_bytes()
    with Image.open(BytesIO(payload)) as frame:
        if frame.mode != 'RGBA' or frame.width != frame.height or not 16 <= frame.width <= 2048:
            raise ValueError('The prepared Pixal3D image must be square with transparency.')
        rgb = (premultiplied_rgb(frame) * 255).astype(np.uint8).astype(np.float32) / 255
        return rgb, hashlib.sha256(payload).hexdigest()


def load_moge_estimator(torch):
    from comfy.ldm.moge.model import MoGeModel

    checkpoint = torch.load(RUNTIME / 'models' / 'depth' / 'moge-2-vitl.pt',
                            map_location='cpu', weights_only=True, mmap=True)
    estimator = MoGeModel(checkpoint['model'])
    if estimator.version != 'v2':
        raise ValueError('The installed Pixal3D camera estimator must be MoGe-2.')
    return estimator


def estimate_single_camera(torch, images):
    import comfy.model_management as mm

    estimator = load_moge_estimator(torch)
    estimate = estimator.infer(images.movedim(-1, -3).contiguous(), resolution_level=9)
    intrinsics = estimate['intrinsics'][0].float().cpu()
    del estimator, estimate
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    focal = float(intrinsics[0, 0])
    if not math.isfinite(focal) or focal <= 0:
        raise ValueError('MoGe could not estimate a positive horizontal focal length.')
    fov = 2 * math.atan(0.5 / focal)
    if not math.radians(2.) <= fov <= math.radians(160.):
        raise ValueError('MoGe estimated an unusable field of view. Try a different reference.')
    transform = camera_matrix(0)
    transform[1][3] = -focal
    return torch.tensor([fov], dtype=torch.float32), torch.tensor([transform], dtype=torch.float32)


def sampling_options(options, seed, settings_version=2):
    # Match the tested structure/shape seed split, with independent materials.
    # Recipes through v2 used 12 high-resolution steps regardless of shape_steps.
    # Preserve those recipes; new jobs apply the shape control to both passes.
    high_steps = options['shape_steps'] if settings_version >= 3 else 12
    texture_seed = options['texture_seed']
    return {
        'structure': {'seed': (seed + 14) % (2**31), 'steps': options['structure_steps']},
        'shape_low': {'seed': seed, 'steps': options['shape_steps']},
        'shape_high': {'seed': seed, 'steps': high_steps},
        'texture': {'seed': texture_seed if texture_seed >= 0 else (seed + 1) % (2**31),
                    'steps': options['texture_steps']},
    }


def multiview_geometry_recipe(settings):
    """Resolve the same cascade settings for a native geometry handoff."""
    from generation_options import GAME_D_ADVANCED, normalize_options

    views = validate_views(settings.get('views'))
    seed = settings.get('seed')
    version = settings.get('settings_version', 3)
    overrides = settings.get('generation_options', {})
    if type(seed) is not int or not 0 <= seed < 2**31 or type(version) is not int or version < 1:
        raise ValueError('Invalid Pixal3D geometry seed or settings version.')
    if not isinstance(overrides, dict):
        raise ValueError('Invalid Pixal3D geometry settings.')
    defaults = dict(GAME_D_ADVANCED, structure_steps=12, shape_steps=20, texture_steps=12, texture_guidance=1.0)
    options = normalize_options(defaults | overrides, base_steps=20)
    return views, options, sampling_options(options, seed, version)


class NafFeatureViews:
    """Materialize only the view slice that Comfy is about to project."""

    def __init__(self, upsample, model, features, composites, resolution, target, out_device, compute_device):
        self.upsample = upsample
        self.model = model
        self.features = features
        self.composites = composites
        self.resolution = resolution
        self.target = target
        self.out_device = out_device
        self.compute_device = compute_device

    def __getitem__(self, selection):
        return self.upsample(self.model, self.features[selection], self.composites[selection], self.resolution,
                             self.target, self.out_device, self.compute_device)


class PixalTiming:
    """Measure completed CUDA work only when explicitly tracing a Pixal3D run."""

    def __init__(self, torch, job):
        self.cuda = torch.cuda
        self.job = job
        self.watched = WeakSet()
        self.hooks = ExitStack()
        self.phases = {}
        self.sampler_pass = None

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.hooks.close()
        try:
            write_workspace_json(self.job / 'pixal3d-timing.json',
                                 dict(enabled_by='TRELLIS_PIXAL3D_TRACE', phases=self.phases))
        except OSError as error:
            print(f'Could not save Pixal3D timings: {error}', flush=True)

    def watch(self, module, phase, *, diffusion=False):
        if module in self.watched:
            return
        self.watched.add(module)
        started = 0.

        def begin(_module, _inputs):
            nonlocal started
            started = time.monotonic()

        def finish(_module, _inputs, _output):
            before_sync = time.monotonic()
            self.cuda.synchronize()
            completed = time.monotonic()
            duration = completed - started
            key = f'{self.sampler_pass}.{phase}' if diffusion and self.sampler_pass else phase
            timing = self.phases.setdefault(key, dict(calls=0, work_seconds=0., max_work_seconds=0.,
                                                       sync_wait_seconds=0.))
            timing['calls'] += 1
            timing['work_seconds'] += duration
            timing['max_work_seconds'] = max(timing['max_work_seconds'], duration)
            timing['sync_wait_seconds'] += completed - before_sync

        self.hooks.callback(module.register_forward_pre_hook(begin).remove)
        self.hooks.callback(module.register_forward_hook(finish).remove)

    def watch_diffusion(self, model):
        names = {'ModulatedSparseTransformerCrossBlock', 'ModulatedTransformerCrossBlock'}
        blocks = [module for module in model.modules() if type(module).__name__ in names]
        for block in blocks:
            self.watch(block.self_attn, 'attention.self', diffusion=True)
            self.watch(block.cross_attn, 'attention.cross', diffusion=True)
            self.watch(block.mlp, 'mlp', diffusion=True)
        print(f'Pixal3D timing enabled for attention and MLP in {len(blocks)} transformer blocks.', flush=True)


def build_multiview_conditioning(torch, vision, images, matrices, fov, scale, view_count):
    from comfy import model_management as mm
    from comfy.ldm.trellis2.model import compute_stage_proj_feats
    from comfy_extras.nodes_trellis2 import _dino_encode_batch, _naf_upsample

    out_device, compute_device = mm.intermediate_device(), mm.get_torch_device()
    encoded = _dino_encode_batch(vision, images, out_device, want_patches=True)
    batch_size = encoded['batch_size'] // view_count

    def stage(resolution, target=None):
        features = encoded[f'patches_{resolution}']
        high_res = None
        if target and vision.naf is not None:
            high_res = NafFeatureViews(_naf_upsample, vision.naf, features, encoded['composites'],
                                       resolution, (target, target), out_device, compute_device)
        return dict(feature_map=features, feature_map_hr=high_res, image_resolution=resolution)

    pack = dict(stages={'ss': stage(512), 'shape_512': stage(512, 512), 'shape_1024': stage(1024, 512),
                        'tex_1024': stage(1024, 1024)},
                transform_matrix=matrices.to(out_device), camera_angle_x=fov.to(out_device),
                mesh_scale=scale.to(out_device), num_views=view_count, patch_size=16)
    global_512 = encoded['global_512'].unflatten(0, (batch_size, view_count)).mean(dim=1)
    global_1024 = encoded['global_1024'].unflatten(0, (batch_size, view_count)).mean(dim=1)
    projected = compute_stage_proj_feats(pack, 'ss', dense_grid_resolution=16, batch_size=batch_size,
                                         device=compute_device)
    extras = dict(embeds=global_1024, proj_feat_pack=pack, trellis2_proj_feats=projected)
    return [[global_512, extras]], [[torch.zeros_like(global_512), dict(extras, embeds=torch.zeros_like(global_1024))]]


def generate_source(torch, job, views, options, sampling, status, reviewed=False, *, single_image=False,
                    geometry_only=False):
    measurement = PixalTiming(torch, job) if os.environ.get('TRELLIS_PIXAL3D_TRACE') == '1' else nullcontext()
    with measurement as timing:
        return _generate_source(torch, job, views, options, sampling, status, reviewed, single_image, geometry_only,
                                timing)


def _generate_source(torch, job, views, options, sampling, status, reviewed, single_image, geometry_only, timing):
    import comfy.clip_vision
    import comfy.model_management as mm
    import comfy.sd
    import comfy.utils
    import numpy as np
    from nodes import common_ksampler
    from comfy_extras.nodes_custom_sampler import CFGOverride
    from comfy_extras.nodes_model_advanced import ModelSamplingSD3, RescaleCFG
    from comfy_extras.nodes_trellis2 import (
        EmptyTrellis2LatentStructure, Trellis2ShapeStage, Trellis2TextureStage,
        Trellis2UpsampleStage, VaeDecodeShapeTrellis, VaeDecodeStructureTrellis2,
        VaeDecodeTextureTrellis, _build_pixal3d_conditioning,
    )

    def model_file(relative):
        return str(weight_path(ROOT, relative))

    def vae(filename):
        state, metadata = comfy.utils.load_torch_file(model_file('vae/' + filename), return_metadata=True)
        model = comfy.sd.VAE(sd=state, metadata=metadata)
        model.throw_exception_if_invalid()
        return model

    def sample(model, positive, negative, latent, pass_name, guidance, scheduler='normal'):
        if timing is not None:
            timing.sampler_pass = pass_name
        recipe = sampling[pass_name]
        return common_ksampler(model, recipe['seed'], recipe['steps'], guidance,
                               'euler', scheduler, positive, negative, latent)[0]

    if single_image:
        status('running', 'Estimating a single camera with MoGe-2', 4)
        pixels, fingerprint = prepared_single_view(job, reviewed)
        images = torch.from_numpy(pixels).unsqueeze(0)
        fingerprints = [fingerprint]
        fov, matrices = estimate_single_camera(torch, images)
    else:
        status('running', 'Preparing Pixal3D reference views', 4)
        prepared = list(prepared_views(job, views, reviewed))
        images = torch.from_numpy(np.stack([pixels for pixels, _ in prepared]))
        fingerprints = [fingerprint for _, fingerprint in prepared]
        del prepared
        matrices = torch.tensor([camera_matrix(view['azimuth']) for view in views], dtype=torch.float32)
        fov = torch.full((len(views),), CAMERA_FOV)
    scale = torch.tensor([1.], dtype=torch.float32)
    calibration = [dict(role=view['role'], azimuth=view['azimuth'], sha256=hash_value,
                        camera_angle_x=angle, transform_matrix=matrix)
                   for view, hash_value, angle, matrix in zip(views, fingerprints, fov.tolist(), matrices.tolist(), strict=True)]
    status('running', 'Encoding Pixal3D reference views', 12)
    vision = comfy.clip_vision.load(model_file('clip_vision/dino_v3_L_naf_fp32.safetensors'))
    if timing is not None:
        timing.watch(vision.model, 'dino')
        if vision.naf is not None:
            timing.watch(vision.naf.model, 'naf')
    if single_image:
        positive, negative = _build_pixal3d_conditioning(vision, images, matrices, fov, scale).result
    else:
        positive, negative = build_multiview_conditioning(torch, vision, images, matrices, fov, scale, len(views))
    del vision, images
    mm.unload_all_models()
    mm.soft_empty_cache()

    status('running', 'Loading Pixal3D model', 22)
    model = comfy.sd.load_diffusion_model(
        model_file(SINGLE_DIFFUSION if single_image else MULTIVIEW_DIFFUSION),
        disable_dynamic=True,
    )
    if model is None:
        raise RuntimeError('The installed Pixal3D checkpoint could not be loaded.')
    if timing is not None:
        timing.watch_diffusion(model.model.diffusion_model)
    shape_vae = vae('trellis_2_shape_vae_bf16.safetensors')

    status('running', 'Building Pixal3D volume', 28)
    structure = ModelSamplingSD3().patch(model, options['structure_rescale_t'])[0]
    structure = RescaleCFG().patch(structure, options['structure_rescale'])[0]
    structure = CFGOverride.execute(structure, 1., .667, 1.).result[0]
    latent = EmptyTrellis2LatentStructure.execute(1).result[0]
    initial = sample(structure, positive, negative, latent, 'structure', options['structure_guidance'])
    voxel = VaeDecodeStructureTrellis2.execute(initial, shape_vae, 32).result[0]
    del structure, latent, initial

    status('running', 'Reconstructing Pixal3D geometry', 44)
    shape = ModelSamplingSD3().patch(model, options['shape_rescale_t'])[0]
    shape = RescaleCFG().patch(shape, options['shape_rescale'])[0]
    shape = CFGOverride.execute(shape, 1., .769, 1.).result[0]
    positive_low, negative_low, latent_low = Trellis2ShapeStage.execute(positive, negative, voxel).result
    del positive, negative, voxel
    low = sample(shape, positive_low, negative_low, latent_low, 'shape_low', options['shape_guidance'])
    positive_high, negative_high, latent_high = Trellis2UpsampleStage.execute(
        positive_low, negative_low, low, shape_vae, 1024,
    ).result
    del positive_low, negative_low, latent_low, low
    if single_image and int(latent_high['coord_counts'].max()) > SINGLE_MAX_TOKENS:
        raise ValueError('The single-image 1024 cascade exceeded its token budget. Try a less detailed reference.')
    high = sample(shape, positive_high, negative_high, latent_high, 'shape_high',
                  options['shape_guidance'], 'simple')
    mesh, subdivisions = VaeDecodeShapeTrellis.execute(high, shape_vae).result
    vertices = mesh.vertices[0].float().cpu().contiguous()
    faces = mesh.faces[0].int().cpu().contiguous()
    del mesh, shape, shape_vae

    save_preview(job, GEOMETRY_FILE, decoded_surface, vertices.numpy(), faces.numpy())
    if geometry_only:
        return {'vertices': vertices, 'faces': faces, 'coordinate_system': 'y_up'}, calibration

    status('running', 'Generating Pixal3D materials', 66)
    texture = ModelSamplingSD3().patch(model, options['texture_rescale_t'])[0]
    if options['texture_rescale']:
        texture = RescaleCFG().patch(texture, options['texture_rescale'])[0]
    positive_tex, negative_tex, latent_tex = Trellis2TextureStage.execute(positive_high, negative_high, high).result
    del positive_high, negative_high, latent_high, high
    texture_latent = sample(texture, positive_tex, negative_tex, latent_tex,
                            'texture', options['texture_guidance'])
    del positive_tex, negative_tex, latent_tex, texture, model
    mm.unload_all_models()
    mm.soft_empty_cache()
    texture_vae = vae('trellis_2_texture_vae_bf16.safetensors')
    color = VaeDecodeTextureTrellis.execute(texture_latent, texture_vae, subdivisions).result[0]
    return {
        'vertices': vertices, 'faces': faces, 'attr_volume': color.voxel_colors.float().cpu().contiguous(),
        'coords': color.data[:, -3:].int().cpu().contiguous(), 'attr_layout': ATTR_LAYOUT,
        'voxel_size': 1. / color.resolution, 'resolution': int(color.resolution),
        'coordinate_system': 'y_up',
    }, calibration


def check_runtime(single_image=False):
    configure_runtime()
    import comfy.clip_vision
    import comfy.sd
    from comfy_extras.nodes_trellis2 import _build_pixal3d_conditioning
    from nodes import common_ksampler
    import cumesh
    import o_voxel
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in the Studio environment.')
    expected = ROOT / 'engine' / 'o-voxel'
    if not Path(o_voxel.__file__).resolve().is_relative_to(expected.resolve()):
        raise RuntimeError('Studio O-Voxel patches are unavailable.')
    if single_image:
        from comfy_extras.nodes_trellis2 import Pixal3DConditioning

        if not weight_path(ROOT, SINGLE_DIFFUSION).is_file():
            raise RuntimeError(SINGLE_IMAGE_SETUP_HINT)
        load_moge_estimator(torch)
    probe()
    print('Pixal3D runtime imports verified on ' + torch.cuda.get_device_name(), flush=True)


GEOMETRY_CHECKPOINT_MARKER = '.capture-native-geometry'
GEOMETRY_CHECKPOINT_MAX_BYTES = 100_000_000


def save_geometry_checkpoint(job, stage, vertices, faces):
    """Optionally keep geometry arrays for one locally selected job, outside its output folder."""
    marker = job / GEOMETRY_CHECKPOINT_MARKER
    pending = None
    try:
        if marker.is_symlink() or not marker.is_file():
            return None
        if (job.resolve() != job or not re.fullmatch(r'[a-f0-9]{32}', job.name)
                or stage not in ('pixal3d-decoded', 'native-decoded', 'native-surface') or marker.stat().st_size > 4096):
            raise ValueError('Invalid geometry checkpoint marker or job.')
        destination = Path(marker.read_text(encoding='utf-8-sig').strip())
        if (not destination.is_absolute() or destination.resolve() != destination or not destination.is_dir()
                or destination.is_relative_to(job) or job.is_relative_to(destination)):
            raise ValueError('Choose an existing absolute diagnostics directory outside the job.')

        import numpy as np

        positions, indices = np.asarray(vertices), np.asarray(faces)
        if (positions.ndim != 2 or positions.shape[1] != 3 or not len(positions) or not np.issubdtype(positions.dtype, np.floating)
                or indices.ndim != 2 or indices.shape[1] != 3 or not len(indices) or not np.issubdtype(indices.dtype, np.integer)):
            raise ValueError('Expected vertex positions and triangle indices.')
        size = (positions.size + indices.size) * 4
        if size >= GEOMETRY_CHECKPOINT_MAX_BYTES:
            raise ValueError('The geometry checkpoint exceeds 100 MB.')
        folder = destination / job.name
        if folder.resolve() != folder:
            raise ValueError('The geometry checkpoint folder cannot be a link.')
        folder.mkdir(exist_ok=True)
        target = folder / (stage + '.npz')
        with NamedTemporaryFile(dir=folder, suffix='.npz', delete=False) as stream:
            pending = Path(stream.name)
            np.savez(stream, vertices=positions.astype(np.float32, copy=False),
                     faces=indices.astype(np.int32, copy=False))
        if pending.stat().st_size > GEOMETRY_CHECKPOINT_MAX_BYTES:
            raise ValueError('The geometry checkpoint exceeds 100 MB.')
        os.replace(pending, target)
        print(f'Saved geometry diagnostic {stage}.npz ({target.stat().st_size} bytes).', flush=True)
        return target
    except (OSError, ValueError, MemoryError) as error:
        print(f'Could not save geometry diagnostic {stage}: {error}', flush=True)
        return None
    finally:
        if pending is not None:
            with suppress(OSError):
                pending.unlink(missing_ok=True)


def run_geometry_job(job, request, output):
    """Run only the standalone Pixal3D geometry cascade for a native workflow."""
    settings = json.loads(request.read_text(encoding='utf-8'))
    views, options, sampling = multiview_geometry_recipe(settings)
    configure_runtime()
    import comfy.model_management  # Initialize Comfy's selected device before inference.
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this environment.')
    torch.set_num_threads(4 if os.environ.get('TRELLIS_INTERACTIVE_COMPUTE') == '1' else 6)
    configure_attention(torch)

    def report(_state, label, percent):
        print('GEOMETRY_PROGRESS ' + json.dumps([label, percent]), flush=True)

    with torch.inference_mode():
        geometry, _ = generate_source(torch, job, views, options, sampling, report,
                                      reviewed='reference_edits' in settings, geometry_only=True)
    report('running', 'Saving decoded Pixal3D geometry', 96)
    vertices, faces = geometry['vertices'].numpy(), geometry['faces'].numpy()
    np.savez(output, vertices=vertices, faces=faces)
    save_geometry_checkpoint(job, 'pixal3d-decoded', vertices, faces)
    report('running', 'Pixal3D multi-view geometry ready', 100)


def run_job():
    # Shared finishing writes the normal Studio GLB and uses standard job telemetry.
    from worker import (JOB, finish_mesh, options, project_requested_face, refine_multiview_texture,
                        save_finishing_source, settings, started, status)
    import time

    single_image = settings.get('view_mode') == 'single'
    try:
        status('running', 'Starting generation', 1)
        if single_image:
            if not runtime_status(ROOT)['single_image']['ready']:
                raise RuntimeError(SINGLE_IMAGE_SETUP_HINT)
            views = [{'role': 'front', 'azimuth': 0, 'file': VIEW_FILES['front']}]
        else:
            views = validate_views(settings['views'])
        if settings.get('resolution') != 1024:
            raise ValueError('Pixal3D generation uses the 1024 cascade.')
        configure_runtime()
        import comfy.model_management as mm
        import torch
        from api_spz.core.state_manage import _apply_patches

        torch.set_num_threads(4 if os.environ.get('TRELLIS_INTERACTIVE_COMPUTE') == '1' else 6)
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable in this environment.')
        configure_attention(torch)
        torch.cuda.reset_peak_memory_stats()
        settings_version = settings.get('settings_version', 2)
        sampling = sampling_options(options, settings['seed'], settings_version)
        with torch.inference_mode():
            source, calibration = generate_source(torch, JOB, views, options, sampling, status,
                                                  reviewed='reference_edits' in settings, single_image=single_image)
        mm.unload_all_models()
        mm.soft_empty_cache()
        gc.collect()
        _apply_patches()
        if settings.get('keep_finishing_source'):
            save_finishing_source(torch, source)
        result = finish_mesh(torch, source)
        save_preview(JOB, BASE_COLOR_FILE, baked_color_atlas, JOB / 'model.glb')
        resolution, raw_triangles = source['resolution'], len(source['faces'])
        del source
        multiview_report = refine_multiview_texture(torch, result, pixal=True)
        face_report = project_requested_face()
        finishing = result.metadata['finishing']
        from generation_options import resolve_texture_method
        texture_method = resolve_texture_method(settings.get('texture_method'), settings.get('multiview_texture_refinement'))
        if multiview_report is not None and texture_method == 'multiview':
            finishing['multiview_texture_refinement'] = multiview_report
        status('running', 'Finalizing model', 99)
        with (JOB / 'model.glb').open('rb') as model_file:
            finishing['model_sha256'] = hashlib.file_digest(model_file, 'sha256').hexdigest()
        from generation_view_projection import save_generation_views
        try:
            if single_image:
                save_generation_views(JOB, finishing['normalization'], calibration, camera_model='moge')
            else:
                save_generation_views(JOB, finishing['normalization'], calibration)
        except (OSError, ValueError) as error:
            print(f'Could not save the optional generation camera provenance ({type(error).__name__}).', flush=True)
        stats = dict(
            name=settings['name'], height_m=settings['height_m'], seed=settings['seed'],
            triangles=len(result.faces), vertices=len(result.vertices), engine='Pixal3D',
            dimensions_m=result.extents.tolist(), resolution=resolution,
            requested_resolution=1024, pipeline_type='pixal3d_1024_monoview' if single_image else 'pixal3d_1024_multiview',
            texture_size=settings['texture_size'], generation_options=options, sampler_options=sampling,
            texture_method=texture_method,
            settings_version=settings_version, neural_inferences=1, raw_triangles=raw_triangles,
            view_count=len(views), views=views, view_mode='single' if single_image else 'multi',
            peak_vram_gib=round(torch.cuda.max_memory_allocated()/1024**3, 2),
            peak_reserved_gib=round(torch.cuda.max_memory_reserved()/1024**3, 2),
            seconds=round(time.time()-started, 1), finishing=finishing,
        )
        if single_image:
            camera = calibration[0]
            stats['camera_estimation'] = {
                'method': 'MoGe-2', 'horizontal_fov_degrees': round(math.degrees(camera['camera_angle_x']), 2),
            }
        if face_report is not None:
            stats['face_projection'] = face_report
        if 'adaptive_finishing' in result.metadata:
            stats['adaptive_finishing'] = result.metadata['adaptive_finishing']
        if 'surface_repair' in result.metadata:
            stats['surface_repair'] = result.metadata['surface_repair']
        ready = 'Pixal3D model ready'
        if multiview_report and multiview_report['state'] == 'skipped':
            ready += ' · multiview texture pass skipped'
        status('done', ready, 100, result=stats)
    except Exception as error:
        traceback.print_exc()
        message = str(error)
        if 'out of memory' in message.lower():
            message = ('Insufficient GPU memory. Close other GPU applications or select TRELLIS.2.'
                       if single_image else
                       'Insufficient GPU memory. Close other GPU applications or use fewer Pixal3D views, then retry.')
        status('error', 'Pixal3D generation failed', 0, error=message[:1400])
        return 1
    return 0


if __name__ == '__main__':
    if sys.argv[1:] in (['--check-runtime'], ['--check-single-image-runtime']):
        check_runtime(sys.argv[1] == '--check-single-image-runtime')
    elif len(sys.argv) == 5 and sys.argv[1] == '--geometry-only':
        run_geometry_job(*(Path(arg).resolve() for arg in sys.argv[2:]))
    elif len(sys.argv) == 2:
        sys.exit(run_job())
    else:
        sys.exit('Usage: pixal3d_worker.py <job-folder> | --check-runtime | --check-single-image-runtime '
                 '| --geometry-only <job-folder> <request-json> <output-npz>')
