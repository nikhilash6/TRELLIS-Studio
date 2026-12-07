"""Execute the pinned PixelArtistry Hi3D graph in its actual ComfyUI runtime.

No native sampler port, surface reduction, or implicit fallback is used here.
Only private reference and cache resource paths are bound at execution time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from functools import lru_cache
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / 'config' / 'comfy-hi3d-runtime.json'
COMFY_VERSION = '0.45.4'
PINS = {
    'comfy': '2aa4d535a76e4b6acf6a94f263bc482430c396dd',
    'Aero-Ex-ComfyUI-Hi3D': '227d18f4fb8938e73ef5f4675a3656aa8d337f76',
    'comfyui_ultratex_modular': '4dea3ff0c61e0ec0aa82808ffe2299f14089db92',
    'ComfyUI-GGUF': '4dfc025e4be06ba9c210bd1189546f7af67f445d',
    'ComfyUI-Memory-Cleaner': '3357282290278c96ffa0da180d43bc5eac5f2286',
}
LOW_POLY = 'hi3d_comfy_lowpoly_1024'
PROFILES = {'hi3d_comfy_1024': 1024, 'hi3d_comfy_1536': 1536, LOW_POLY: 1024}
LOW_POLY_PINS = {
    'LODTailor-The-Mesh-Trimmer-ComfyuiNode': '3d25b7d4aa382fa5dac210eb5d8d0eadc4a4f183',
    'LODTailor-Bake-Forger': 'f13589c22558e3ca49dfa87dce709233eb3cc86b',
    'WTiVo-FastMergeByDistance': '5392949165ceed1e74448b1949d6e0dc9b34dd92',
}
MIN_FREE_RAM_GIB = 4
STAGES = {
    '3': (8, 'Isolating the reference with BiRefNet'),
    '24': (15, 'Sampling the TRELLIS.2 structure'),
    '29': (21, 'Sampling the TRELLIS.2 shape at 512'),
    '31': (28, 'Sampling the TRELLIS.2 shape at 1024'),
    '34': (34, 'Reconstructing the surface'),
    '42': (40, 'Refining the surface with Hi3D 512'),
    '46': (47, 'Refining the surface with Hi3D 1024'),
    '50': (54, 'Refining the surface with Hi3D 1536'),
    '335': (58, 'Reducing the Hi3D mesh with LODTailor'),
    '341': (61, 'Baking the low-poly normal map'),
    '342': (63, 'Merging low-poly vertices without discarding UV seams'),
    '337': (60, 'Unwrapping the complete Hi3D surface'),
    '354': (69, 'Loading UltraTex diffusion weights'),
    '355': (69, 'Loading the UltraTex decoder'),
    '356': (65, 'Loading the UltraTex text encoder'),
    '357': (67, 'Encoding the UltraTex reference prompts'),
    '376': (68, 'Encoding the UltraTex negative prompts'),
    '375': (69, 'Preparing the UltraTex reference and cameras'),
    '358': (70, 'Generating UltraTex color views'),
    '364': (84, 'Generating UltraTex material views'),
    '377': (94, 'Baking the UltraTex atlas'),
}


def _read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def recipe_path(profile_id):
    if profile_id not in PROFILES:
        raise ValueError('Unknown Hi3D profile.')
    return ROOT / 'comfy_workflows' / ('hi3d-lowpoly-1024.json' if profile_id == LOW_POLY
                                    else f'hi3d-ultratex-{PROFILES[profile_id]}.json')


def _revision(folder):
    result = subprocess.run(['git', '-C', str(folder), 'rev-parse', 'HEAD'],
        capture_output=True, text=True, timeout=10,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        return ''
    clean = subprocess.run(['git', '-C', str(folder), 'diff', '--quiet', 'HEAD', '--'],
        capture_output=True, timeout=10, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    return result.stdout.strip() if clean.returncode == 0 else ''


@lru_cache(maxsize=32)
def _verified_weight(path, size, modified, expected):
    return _sha(Path(path)) == expected


def _runtime(profile_id, config_path=None):
    recipe_path(profile_id)
    path = Path(config_path or CONFIG_PATH).resolve()
    if not path.is_file():
        raise ValueError('Install and configure the optional Hi3D component first.')
    try:
        config = _read(path)
        if config['schema'] != 1:
            raise ValueError('Unsupported Hi3D configuration.')
        runtime = {key: str((path.parent / config[key]).resolve())
                   for key in ('python', 'comfy', 'model_paths')}
        if not Path(runtime['python']).is_file() or not Path(runtime['model_paths']).is_file():
            raise ValueError('The Hi3D Python or model-path configuration is missing.')
        comfy = Path(runtime['comfy'])
        if not (comfy / 'main.py').is_file():
            raise ValueError('The pinned Hi3D runtime is missing.')
        pins = dict(PINS)
        if profile_id == LOW_POLY:
            low = config.get('low_poly', {})
            if not isinstance(low, dict) or type(low.get('blender')) is not str:
                raise ValueError('Enable the local Hi3D Low Poly prototype and configure Blender first.')
            blender = (path.parent / low['blender']).resolve()
            if not blender.is_file() or blender.name.lower() not in ('blender', 'blender.exe'):
                raise ValueError('The Hi3D Low Poly Blender executable was not found.')
            runtime['blender'] = str(blender)
            pins.update(LOW_POLY_PINS)
        runtime['nodes'] = [name for name in pins if name != 'comfy']
        for name, revision in pins.items():
            folder = comfy if name == 'comfy' else comfy / 'custom_nodes' / name
            if _revision(folder) != revision:
                raise ValueError('The Hi3D component needs its pinned source revision. Repair the component.')
        manifest = _read(ROOT / 'installer' / 'comfy-hi3d-manifest.json')
        expected_recipe = ((ROOT / 'hi3d_lowpoly_recipe.sha256').read_text(encoding='utf-8').strip()
            if profile_id == LOW_POLY else next(item['sha256'] for item in manifest['recipes'] if item['profile_id'] == profile_id))
        if _sha(recipe_path(profile_id)) != expected_recipe:
            raise ValueError('The Hi3D workflow differs from its pinned recipe.')
        expected = {(path.parent.parent / item['path']).resolve(): item for item in manifest['models']}
        configured = {(path.parent / item['path']).resolve(): item for item in config['weights']}
        if set(configured) != set(expected) or len(config['weights']) != len(expected):
            raise ValueError('The Hi3D component requires its complete pinned model inventory.')
        runtime['verified_weights'] = []
        for weight, item in configured.items():
            if not weight.is_file() or item['bytes'] != expected[weight]['bytes'] or weight.stat().st_size != item['bytes']:
                raise ValueError('A pinned Hi3D or UltraTex weight is missing. Repair the component.')
            runtime['verified_weights'].append((str(weight), item['bytes'], weight.stat().st_mtime_ns,
                                                expected[weight]['sha256']))
        runtime['weights'] = config['weights']
        runtime['verification_cache'] = str(path.with_name('comfy-hi3d-verified.json') if config_path is None
                                      else path.with_suffix('.verified.json'))
        return runtime
    except (OSError, KeyError, TypeError, StopIteration, json.JSONDecodeError) as error:
        raise ValueError('The Hi3D component configuration is incomplete.') from error


def runtime_status(profile_id, *, config_path=None):
    try:
        _runtime(profile_id, config_path)
        if not recipe_path(profile_id).is_file():
            raise ValueError('The pinned Hi3D and UltraTex graph is missing.')
    except (ValueError, subprocess.SubprocessError) as error:
        return {'available': False, 'reason': str(error)}
    return {'available': True, 'reason': ''}


def prepare_prompt(profile_id, filename, workflow_options=None):
    from hi3d_workflow_options import apply
    recipe = _read(recipe_path(profile_id))
    graph = apply(profile_id, recipe['prompt'], workflow_options)
    graph['1']['inputs']['image'] = filename
    return graph


def _environment(work):
    environment = {key: value for key, value in os.environ.items()
        if not key.startswith(('TRELLIS_', 'UTX_')) and key not in {
            'PYTHONPATH', 'PYTHONHOME', 'PYTORCH_CUDA_ALLOC_CONF', 'PYTORCH_ALLOC_CONF',
            'ATTN_BACKEND', 'SPARSE_ATTN_BACKEND', 'TORCHDYNAMO_DISABLE'}}
    environment.update(PYTHONNOUSERSITE='1', PYTHONUTF8='1', PYTHONIOENCODING='utf-8',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
        DO_NOT_TRACK='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
        TMP=str(work / 'scratch'), TEMP=str(work / 'scratch'),
        TRITON_CACHE_DIR=str(work / 'triton'), TORCHINDUCTOR_CACHE_DIR=str(work / 'inductor'))
    return environment


def verify_models(runtime, cancelled=lambda: False):
    """Hash new or changed weights; reuse only unchanged verified local files."""
    cache_path = Path(runtime['verification_cache']) if runtime.get('verification_cache') else None
    try:
        cache = _read(cache_path) if cache_path else {}
    except (OSError, ValueError, TypeError):
        cache = {}
    if not isinstance(cache, dict):
        cache = {}
    verified = {}
    for path, size, modified, expected in runtime.get('verified_weights', []):
        if cancelled():
            raise InterruptedError('Hi3D generation cancelled.')
        stat = Path(path).stat()
        stamp = dict(bytes=size, modified=modified, created=stat.st_ctime_ns, sha256=expected)
        if stat.st_size != size or stat.st_mtime_ns != modified:
            raise ValueError('A Hi3D model changed while checking the component.')
        if cache.get(path) != stamp and not _verified_weight(path, size, modified, expected):
            raise ValueError('A Hi3D or UltraTex weight differs from the pinned model. Repair the component.')
        after = Path(path).stat()
        if (after.st_size, after.st_mtime_ns, after.st_ctime_ns) != (size, modified, stat.st_ctime_ns):
            raise ValueError('A Hi3D model changed during verification.')
        verified[path] = stamp
    if cache_path and verified:
        temporary = cache_path.with_suffix('.' + uuid4().hex + '.tmp')
        temporary.write_text(json.dumps(verified), encoding='utf-8')
        os.replace(temporary, cache_path)


def _checkpoint_geometry(profile_id, work, job):
    """Retain the complete decoded mesh before later UV or material failures."""
    from comfy_profiles import _validate_glb
    target = job / 'hi3d-geometry.glb'
    if target.is_file():
        return
    source = work / 'output' / 'hi3d' / f'refined_{PROFILES[profile_id]}_00001_.glb'
    if not source.is_file():
        return
    try:
        _validate_glb(source)
    except (OSError, ValueError):
        return  # The upstream exporter may still be writing this file.
    pending = job / ('.hi3d-geometry-' + uuid4().hex + '.tmp')
    try:
        shutil.copyfile(source, pending)
        _validate_glb(pending)
        os.replace(pending, target)
        (job / 'hi3d-geometry-receipt.json').write_text(json.dumps(dict(
            resolution=PROFILES[profile_id], sha256=_sha(target), bytes=target.stat().st_size,
            checkpoint='Decoded geometry before UV preparation and materials')), encoding='utf-8')
    finally:
        pending.unlink(missing_ok=True)


def _preflight_cache(work, job):
    """Exercise the longest UltraTex atomic filename before starting any child."""
    work, job = Path(work), Path(job).resolve()
    if work.resolve() != work or work.parent != job:
        raise ValueError('The Hi3D cache must stay inside its private generation folder.')
    cache = work / 'c'
    if cache.resolve() != cache:
        raise ValueError('The Hi3D cache must be an ordinary private directory.')
    probe = cache / ('workset-' + '0'*64 + '.json.' + uuid4().hex + '.tmp')
    try:
        cache.mkdir()
        with probe.open('x', encoding='utf-8') as stream:
            stream.write('{}')
        probe.unlink()
    except OSError as error:
        raise RuntimeError('The Hi3D temporary cache path cannot be written safely. '
                           'Use a shorter Studio data folder and check its permissions and free space.') from error
    finally:
        try:
            probe.unlink(missing_ok=True)
        except OSError:
            pass
    return cache


def _execution_failure(history):
    """Forward only the last node error, never tensor inputs or full history."""
    for event in reversed(history.get('status', {}).get('messages', [])):
        if (isinstance(event, (list, tuple)) and len(event) == 2 and event[0] == 'execution_error'
                and isinstance(event[1], dict)):
            details = event[1]
            message = str(details.get('exception_message', '')).splitlines()
            message = message[0].strip()[:700] if message else ''
            node = str(details.get('node_id', '?'))[:40]
            kind = str(details.get('node_type', 'operator'))[:100]
            exception = str(details.get('exception_type', 'Error'))[:80]
            return f'Hi3D node {node} ({kind}) failed: {exception}: {message}'
    return 'The Hi3D graph stopped. See the generation log.'


def _run_phase(profile_id, image_path, output_path, job_dir, progress=None, *, phase,
               config_path=None, cancelled=None, validate_only=False, workflow_options=None):
    """Run and completely drain one actual-runtime phase before returning."""
    import psutil
    from native_process import owned_process
    from comfy_profiles import _validate_glb, _read_progress
    started = monotonic()
    runtime = _runtime(profile_id, config_path)
    source, destination, job = map(lambda value: Path(value).resolve(), (image_path, output_path, job_dir))
    if not source.is_file() or source.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.webp'}:
        raise ValueError('Use a PNG, JPEG or WebP reference for Hi3D.')
    if not destination.is_relative_to(job) or destination == source or destination.suffix.lower() != '.glb':
        raise ValueError('The Hi3D result must be a separate GLB inside its generation folder.')
    if destination.exists():
        raise ValueError('The Hi3D result already exists; create a new generation.')
    progress = progress or (lambda label, percent: None)
    cancelled = cancelled or (lambda: False)
    if cancelled():
        raise InterruptedError('Hi3D generation cancelled.')
    initial = {'geometry': 3, 'uv': 58, 'prompts': 64, 'materials': 69}[phase]
    if phase == 'geometry':
        progress('Checking the pinned Hi3D and UltraTex models', 2)
    verify_models(runtime, cancelled)
    job.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='hi3d-comfy-', dir=job, ignore_cleanup_errors=True) as temporary:
        work = Path(temporary)
        for name in ('input', 'output', 'temp', 'scratch', 'user', 'custom_nodes'):
            (work / name).mkdir()
        cache = _preflight_cache(work, job)
        reference = work / 'input' / ('reference' + source.suffix.lower())
        shutil.copyfile(source, reference)
        from hi3d_phases import build_phase
        from hi3d_lowpoly import build_low_phase
        full_prompt = prepare_prompt(profile_id, reference.name, workflow_options)
        # Log the logical graph without machine-private Blender paths.
        phase_prompt = (build_low_phase(full_prompt, phase, job, runtime['blender']) if profile_id == LOW_POLY
                        else build_phase(full_prompt, phase, job, PROFILES[profile_id]))
        task = {'runtime': runtime, 'profile_id': profile_id, 'phase': phase, 'job_dir': str(job),
                'prompt': phase_prompt,
                'validate_only': validate_only}
        if phase == 'materials':
            # This schema field is a locked resource binding, not a user knob.
            if task['prompt']['387']['inputs']['spill_directory'] != '':
                raise ValueError('The Hi3D cache resource binding was changed.')
            task['prompt']['387']['inputs']['spill_directory'] = str(cache)
        task_path = work / 'task.json'
        task_path.write_text(json.dumps(task), encoding='utf-8')
        # Retain exact executable parameters and source hash beside this job.
        (job / 'hi3d-comfy-prompt.json').write_text(json.dumps(full_prompt, indent=2), encoding='utf-8')
        (job / f'hi3d-{phase}-prompt.json').write_text(json.dumps(task['prompt'], indent=2), encoding='utf-8')
        progress({'geometry': 'Starting the Hi3D geometry runtime', 'uv': 'Starting the surface UV runtime',
                  'prompts': 'Starting the UltraTex prompt runtime',
                  'materials': 'Starting the UltraTex runtime'}[phase], initial)
        command = [runtime['python'], '-I', '-B', '-u', '-X', 'utf8', str(Path(__file__).resolve()),
                   '--child', str(task_path)]
        offset, percent = 0, initial
        min_available, peak_rss = None, 0
        with (job / f'hi3d-{phase}.log').open('wb') as log:
            options = dict(cwd=runtime['comfy'], env=_environment(work), stdout=log, stderr=subprocess.STDOUT)
            if os.name == 'nt':
                options.update(memory_limit_bytes=min(24 * 1024**3, int(psutil.virtual_memory().total * .75)),
                               cores=4, below_normal=True)
            with owned_process(command, **options) as owned:
                process = owned.process
                try:
                    while process.poll() is None:
                        _checkpoint_geometry(profile_id, work, job)
                        if cancelled():
                            raise InterruptedError('Hi3D generation cancelled.')
                        elapsed = monotonic() - started
                        if elapsed > 7200 or elapsed > 180 and not (work / 'ready').is_file():
                            raise TimeoutError('The Hi3D runtime timed out. See the generation log.')
                        memory = psutil.virtual_memory()
                        min_available = memory.available if min_available is None else min(min_available, memory.available)
                        try:
                            root_process = psutil.Process(process.pid)
                            processes = [root_process, *root_process.children(recursive=True)]
                        except psutil.NoSuchProcess:
                            processes = []
                        tree_rss = 0
                        for child in processes:
                            try:
                                tree_rss += child.memory_info().rss
                            except (psutil.NoSuchProcess, psutil.AccessDenied):
                                pass
                        peak_rss = max(peak_rss, tree_rss)
                        floor = MIN_FREE_RAM_GIB * 1024**3
                        if memory.available < floor:
                            record = dict(phase=phase, available_bytes=memory.available, threshold_bytes=floor,
                                          total_bytes=memory.total, elapsed_seconds=round(elapsed, 3))
                            (job / 'hi3d-memory-stop.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
                            raise RuntimeError(f'Hi3D stopped with {memory.available / 1024**3:.2f} GiB RAM available '
                                               f'(reserved minimum: {floor / 1024**3:.2f} GiB). See the memory diagnostic.')
                        offset, percent = _read_progress(work / 'progress.jsonl', offset, progress, percent)
                        sleep(.5)
                    process.wait(timeout=10)
                    _checkpoint_geometry(profile_id, work, job)
                    if not owned.wait_empty(2):
                        raise RuntimeError('The Hi3D worker left a child process running.')
                finally:
                    resources = dict(phase=phase, min_available_ram_bytes=min_available,
                        peak_process_tree_rss_bytes=peak_rss, process_returncode=process.poll())
                    if owned.job is not None:
                        limits = owned.job.extended_limits_type()
                        native = owned.job.ctypes
                        if owned.job.query(owned.job.handle, 9, native.byref(limits), native.sizeof(limits), None):
                            resources.update(peak_job_commit_bytes=limits.PeakJobMemoryUsed,
                                             job_commit_limit_bytes=limits.JobMemoryLimit)
                    (job / f'hi3d-{phase}-resources.json').write_text(
                        json.dumps(resources, indent=2), encoding='utf-8')
        result = _read(work / 'result.json') if (work / 'result.json').is_file() else {}
        if process.returncode or not result.get('success'):
            raise RuntimeError(result.get('error', 'The Hi3D graph failed. See the generation log.'))
        receipt = {key: value for key, value in result.items() if key != 'glb'}
        receipt.update(resources, process_tree_drained=True)
        receipt.update(profile=profile_id, recipe_sha256=_sha(recipe_path(profile_id)),
                       source_sha256=_sha(source), total_seconds=round(monotonic() - started, 3),
                       engine='Hi3D', resolution=PROFILES[profile_id],
                       texture_size=full_prompt['377']['inputs']['texture_size'],
                       executed_prompt_sha256=_sha(job / 'hi3d-comfy-prompt.json'),
                       phase_prompt_sha256=_sha(job / f'hi3d-{phase}-prompt.json'),
                       reserved_ram_gib=MIN_FREE_RAM_GIB)
        if not validate_only and phase == 'materials':
            output = (work / 'output' / result['glb']).resolve()
            if not output.is_relative_to(work / 'output') or not output.is_file():
                raise RuntimeError('The Hi3D graph did not produce its final textured GLB.')
            _validate_glb(output)
            if profile_id == LOW_POLY:
                from hi3d_lowpoly import inspect_low_result
                receipt.update(inspect_low_result(output, full_prompt['335']['inputs']['target_tris'],
                                                  full_prompt['341']['inputs']['bake_normal_detail']))
            # Keep the actual untextured Hi3D output for matched comparisons.
            geometry = work / 'output' / 'hi3d' / f'refined_{PROFILES[profile_id]}_00001_.glb'
            if geometry.is_file():
                _checkpoint_geometry(profile_id, work, job)
                receipt['geometry_sha256'] = _read(job / 'hi3d-geometry-receipt.json')['sha256']
            staging = work / 'publish.glb'
            shutil.copyfile(output, staging)
            if cancelled():
                raise InterruptedError('Hi3D generation cancelled.')
            os.replace(staging, destination)
            receipt['glb_sha256'] = _sha(destination)
        (job / f'hi3d-{phase}-phase-receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
        return receipt


def run_profile(profile_id, image_path, output_path, job_dir, progress=None, *,
                config_path=None, cancelled=None, validate_only=False, workflow_options=None):
    """Execute geometry, UV, prompt encoding and materials in drained processes."""
    started = monotonic()
    phases = []
    for phase in ('geometry', 'uv', 'prompts', 'materials'):
        phases.append(_run_phase(profile_id, image_path, output_path, job_dir, progress, phase=phase,
            config_path=config_path, cancelled=cancelled, validate_only=validate_only,
            workflow_options=workflow_options))
    receipt = {key: value for key, value in phases[-1].items()
               if key not in {'phase', 'phase_prompt_sha256', 'process_id', 'process_returncode'}}
    receipt.update(phases=phases, process_ids=[row['process_id'] for row in phases],
                   total_seconds=round(monotonic() - started, 3),
                   min_available_ram_bytes=min((row['min_available_ram_bytes'] for row in phases
                                                if row['min_available_ram_bytes'] is not None), default=None),
                   peak_process_tree_rss_bytes=max(row['peak_process_tree_rss_bytes'] for row in phases))
    if all('graph_seconds' in row for row in phases):
        receipt['graph_seconds'] = round(sum(row['graph_seconds'] for row in phases), 3)
    if all('peak_job_commit_bytes' in row for row in phases):
        receipt['peak_job_commit_bytes'] = max(row['peak_job_commit_bytes'] for row in phases)
    raw = Path(job_dir) / 'hi3d-geometry-receipt.json'
    if raw.is_file():
        receipt['geometry_sha256'] = _read(raw)['sha256']
    handoff = Path(job_dir).resolve() / 'hi3d-handoff'
    if not validate_only and handoff.is_dir():
        try:
            if (handoff.resolve().parent != Path(job_dir).resolve() or handoff.is_symlink()
                    or getattr(handoff, 'is_junction', lambda: False)()):
                raise ValueError('The completed Hi3D handoff escaped its generation folder.')
            shutil.rmtree(handoff)
            receipt['handoff_cleanup'] = 'complete'
        except (OSError, ValueError) as error:
            # The final GLB is already validated and published. A delayed Windows
            # file release must not turn it into a failed model subject to trim.
            receipt['handoff_cleanup'] = 'retained'
            print(f'Completed Hi3D checkpoint retained ({type(error).__name__}).', flush=True)
    (Path(job_dir) / 'hi3d-comfy-receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    return receipt


def _child(task_path):
    task, work = _read(task_path), task_path.parent
    comfy_directory = Path(task['runtime']['comfy'])
    sys.path.insert(0, str(comfy_directory))
    sys.argv = [str(comfy_directory / 'main.py'), '--base-directory', str(work),
        '--input-directory', str(work / 'input'), '--output-directory', str(work / 'output'),
        '--temp-directory', str(work / 'temp'), '--user-directory', str(work / 'user'),
        '--extra-model-paths-config', task['runtime']['model_paths'],
        '--reserve-vram', '3.0', '--fast-disk', '--cache-ram', '8', '8',
        '--disable-auto-launch', '--offline', '--disable-all-custom-nodes',
        '--whitelist-custom-nodes', *task['runtime'].get('nodes', [key for key in PINS if key != 'comfy'])]
    import comfyui_version
    if comfyui_version.__version__ != COMFY_VERSION:
        raise RuntimeError('The Hi3D profile requires its pinned runtime version.')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    import comfy.options
    comfy.options.enable_args_parsing()
    import cuda_malloc
    main = runpy.run_path(str(comfy_directory / 'main.py'), run_name='studio_comfy_hi3d',
                         init_globals={'cuda_malloc': cuda_malloc})
    loop, server, _unused_listener = main['start_comfyui']()
    sys.path.insert(1, str(ROOT))
    import nodes
    from hi3d_phases import register_nodes
    register_nodes(nodes, Path(task['job_dir']))
    if task['profile_id'] == LOW_POLY:
        from hi3d_lowpoly import register_low_nodes
        register_low_nodes(nodes, Path(task['job_dir']))
    # Do not open an HTTP listener: Studio owns the queue and cancellation.
    try:
        def announce(event, data, sid=None):
            if event == 'executing' and (stage := STAGES.get(data.get('node'))):
                with (work / 'progress.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(stage) + '\n')
        server.send_sync = announce
        identifier, graph = str(uuid4()), task['prompt']
        valid, error, outputs, node_errors = loop.run_until_complete(
            main['execution'].validate_prompt(identifier, graph, None))
        if not valid or node_errors:
            print(json.dumps({'error': error, 'nodes': node_errors}, default=str), flush=True)
            raise RuntimeError('The Hi3D graph needs its matching nodes and weights. See the generation log.')
        (work / 'ready').touch()
        if task.get('validate_only'):
            import nodes
            definitions = {}
            for name in {node['class_type'] for node in graph.values()}:
                cls = nodes.NODE_CLASS_MAPPINGS[name]
                definitions[name] = (cls.GET_NODE_INFO_V1() if hasattr(cls, 'GET_NODE_INFO_V1')
                                     else {'input': cls.INPUT_TYPES(), 'output': cls.RETURN_TYPES})
            (task_path.parent.parent / 'hi3d-node-schema.json').write_text(
                json.dumps(definitions, default=str), encoding='utf-8')
            return {'success': True, 'validated_only': True, 'comfy_version': COMFY_VERSION,
                    'process_id': os.getpid(),
                    'node_count': len(graph), 'outputs': outputs}
        start = monotonic()
        server.prompt_queue.put((0, identifier, graph, {'client_id': 'trellis-studio-hi3d'},
                                 sorted(outputs, key=int), {}))
        while not (history := server.prompt_queue.get_history(prompt_id=identifier).get(identifier)):
            sleep(.25)
        (task_path.parent.parent / f'hi3d-{task["phase"]}-history.json').write_text(json.dumps(history, default=str), encoding='utf-8')
        if history['status']['status_str'] != 'success':
            print(json.dumps(history['status'], default=str), flush=True)
            raise RuntimeError(_execution_failure(history))
        result = {'success': True, 'comfy_version': COMFY_VERSION, 'process_id': os.getpid(),
                  'graph_seconds': round(monotonic() - start, 3)}
        if task['phase'] == 'materials':
            prefix = ('Studio_Hi3D04_1024_LowPoly' if task['profile_id'] == LOW_POLY else
                      f'Studio_Hi3D01_{PROFILES[task["profile_id"]]}_UltraTex_HD')
            files = list((work / 'output').rglob(prefix + '*.glb'))
            if len(files) != 1:
                raise RuntimeError('The Hi3D graph did not produce exactly one textured model.')
            result['glb'] = files[0].relative_to(work / 'output').as_posix()
        return result
    finally:
        server.asset_manager.shutdown()
        loop.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--child', type=Path, required=True)
    path = parser.parse_args().child
    try:
        outcome = _child(path)
    except Exception as error:
        (path.parent / 'result.json').write_text(json.dumps({'success': False,
            'error': str(error).strip()[:1000] or 'The pinned Hi3D runtime failed. See the generation log.'}), encoding='utf-8')
        raise
    (path.parent / 'result.json').write_text(json.dumps(outcome), encoding='utf-8')
