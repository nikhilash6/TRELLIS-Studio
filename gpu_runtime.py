"""GPU profile selection and a smoke test shared by setup and generation workers."""
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def configure_interactive_process():
    """Let the Windows desktop preempt this opt-in local computation."""
    if os.name != 'nt':
        return
    configured = os.environ.get('TRELLIS_INTERACTIVE_COMPUTE')
    if configured is None:
        config = ROOT / 'config' / 'runtime.json'
        settings = json.loads(config.read_text(encoding='utf-8-sig')) if config.is_file() else {}
        if settings.get('interactive_compute') is True:
            configured = os.environ['TRELLIS_INTERACTIVE_COMPUTE'] = '1'
    if configured != '1':
        return
    import ctypes
    from ctypes import wintypes

    # Apply before CUDA contexts and numerical thread pools are created.
    os.environ.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    process = kernel.GetCurrentProcess()
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.SetPriorityClass.restype = wintypes.BOOL
    if not kernel.SetPriorityClass(process, 0x4000):  # BELOW_NORMAL_PRIORITY_CLASS
        raise ctypes.WinError(ctypes.get_last_error())
    graphics = ctypes.WinDLL('gdi32')
    graphics.D3DKMTSetProcessSchedulingPriorityClass.argtypes = [wintypes.HANDLE, ctypes.c_int]
    graphics.D3DKMTSetProcessSchedulingPriorityClass.restype = ctypes.c_long
    status = graphics.D3DKMTSetProcessSchedulingPriorityClass(process, 0)  # IDLE
    if status != 0:
        raise RuntimeError(f'Windows rejected background GPU scheduling (0x{status & 0xffffffff:08x}).')
    graphics.D3DKMTGetProcessSchedulingPriorityClass.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_int)]
    graphics.D3DKMTGetProcessSchedulingPriorityClass.restype = ctypes.c_long
    priority = ctypes.c_int()
    if graphics.D3DKMTGetProcessSchedulingPriorityClass(process, ctypes.byref(priority)) != 0 or priority.value != 0:
        raise RuntimeError('Windows did not retain background GPU scheduling.')
    print('Interactive compute: CPU below normal, GPU idle priority, four CPU threads.', flush=True)


def load_profiles(root=ROOT):
    manifest = json.loads((root / 'installer' / 'gpu-runtime-profiles.json').read_text(encoding='utf-8-sig'))
    if manifest.get('schema') != 1:
        raise RuntimeError('Unsupported GPU package manifest. Reinstall TRELLIS Studio Setup.')
    return manifest


def guided_install(root=ROOT):
    return any((root / marker).is_file() for marker in ('.trellis-guided-setup', '.trellis-setup-test'))


def rig_supported(profile, root=ROOT):
    """True when the GPU profile has a UniRig package plan (Ampere and newer)."""
    return any(gpu.get('id') == profile and gpu.get('unirig') for gpu in load_profiles(root)['gpus'].values())


def saved_gpu(root=ROOT):
    config = root / 'config' / 'runtime.json'
    if not guided_install(root) or not config.is_file():
        return {}
    settings = json.loads(config.read_text(encoding='utf-8-sig'))
    uuid = settings.get('gpu_uuid')
    if uuid and not re.fullmatch(r'GPU-[a-fA-F0-9-]{36}', uuid):
        raise RuntimeError('Invalid saved GPU identifier. Run Repair or resume components.')
    return settings


def saved_torch_plan(root=ROOT):
    """An opt-in package plan saved by the installer; applies to guided and source installs."""
    config = root / 'config' / 'runtime.json'
    plan = json.loads(config.read_text(encoding='utf-8-sig')).get('torch_plan') if config.is_file() else None
    return plan if isinstance(plan, str) else None


def select_gpu(root=ROOT):
    """Use the installer's GPU on every CUDA subprocess before importing Torch."""
    if uuid := saved_gpu(root).get('gpu_uuid'):
        os.environ['CUDA_VISIBLE_DEVICES'] = uuid


def forward_gpu_to_wsl():
    """WSL children only see Windows variables named in WSLENV; forward a GPU UUID pin."""
    # Only a UUID names the same card on both sides; Windows and WSL may number devices differently.
    if os.name != 'nt' or not re.fullmatch(r'GPU-[a-fA-F0-9-]{36}', os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()):
        return
    names = ['CUDA_VISIBLE_DEVICES'] + (['CUDA_DEVICE_ORDER'] if os.environ.get('CUDA_DEVICE_ORDER', '').strip() else [])
    entries = [entry for entry in os.environ.get('WSLENV', '').split(':') if entry]
    present = {entry.split('/')[0] for entry in entries}
    os.environ['WSLENV'] = ':'.join(entries + [name for name in names if name not in present])


def windows_package_plan(capability, driver, root=ROOT):
    """Resolve the pinned Windows plan before downloading the engine or packages."""
    manifest = load_profiles(root)
    system = 'windows' if os.name == 'nt' else 'linux'
    gpu = manifest['gpus'].get(capability, {})
    plan_id = os.environ.get('TRELLIS_TORCH_PLAN') or saved_torch_plan(root) or gpu.get(system)
    if plan_id == 'default':
        plan_id = gpu.get(system)
    # A GPU with no standard plan on this OS (Pascal) gets Workshop, whatever plan is named or saved.
    if not gpu or not gpu.get(system) or not plan_id:
        raise RuntimeError(f'No {system.capitalize()} GPU package plan for CUDA capability {capability}. Workshop is available.')
    plan = manifest[system].get(plan_id)
    if plan is None:
        other = 'linux' if system == 'windows' else 'windows'
        if plan_id in manifest.get(other, {}):
            raise RuntimeError(f'{plan_id} is a {other.capitalize()} package plan; it is not available on {system.capitalize()}. Set TRELLIS_TORCH_PLAN=default or remove torch_plan from config/runtime.json.')
        raise RuntimeError(f'Unknown {system.capitalize()} package plan {plan_id}. Check TRELLIS_TORCH_PLAN or torch_plan in config/runtime.json.')
    if 'compute_capabilities' in plan and capability not in plan['compute_capabilities']:
        raise RuntimeError(f'{plan_id} does not support CUDA capability {capability}.')
    if not re.fullmatch(r'\d+\.\d+(\.\d+)?', driver) or tuple(map(int, driver.split('.')[:2])) < tuple(map(int, plan['driver_min'].split('.'))):
        raise RuntimeError(f"Update the {system.capitalize()} NVIDIA driver to {plan['driver_min']} or newer for {plan_id}.")
    return gpu['id'], plan_id, plan


def detect_windows_package_plan(root=ROOT):
    settings = saved_gpu(root)
    uuid = settings.get('gpu_uuid')
    if os.name == 'nt':
        native_smi = Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'System32' / 'nvidia-smi.exe'
        smi = str(native_smi) if native_smi.is_file() else shutil.which('nvidia-smi.exe')
    else:
        smi = shutil.which('nvidia-smi')
    if not smi:
        raise RuntimeError('The NVIDIA driver utility (nvidia-smi) was not found.')
    command = [smi, '--query-gpu=uuid,driver_version,compute_cap', '--format=csv,noheader,nounits']
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')[0].strip()
    if uuid:
        command.append(f'--id={uuid}')
    elif os.name != 'nt' and visible:
        # Multi-GPU Linux hosts pin the card by UUID; CUDA and nvidia-smi index orders differ.
        if not (visible.startswith('GPU-') or (visible.isdigit() and os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID')):
            raise RuntimeError('Select the GPU by UUID: CUDA_VISIBLE_DEVICES=GPU-... (see nvidia-smi -L).')
        command.append(f'--id={visible}')
    elif os.name == 'nt' and re.fullmatch(r'GPU-[a-fA-F0-9-]{36}', visible):
        command.append(f'--id={visible}')
    try:
        output = subprocess.check_output(command, text=True, timeout=8, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except subprocess.SubprocessError as error:
        raise RuntimeError(f"The {'Windows' if os.name == 'nt' else 'Linux'} NVIDIA driver could not query the selected GPU.") from error
    rows = [tuple(field.strip() for field in row) for row in csv.reader(output.splitlines()) if len(row) == 3]
    if not rows:
        raise RuntimeError('The selected NVIDIA GPU is unavailable. Run Setup again.')
    detected_uuid, driver, cc = rows[0]
    profile, plan_id, plan = windows_package_plan(cc, driver, root)
    if uuid and (detected_uuid.lower() != uuid.lower() or settings.get('gpu_profile') != profile):
        raise RuntimeError('The detected GPU no longer matches the saved profile. Run Repair or resume components.')
    return profile, plan_id, plan


def configure_attention(torch):
    if torch.cuda.is_available():
        capability = '.'.join(map(str, torch.cuda.get_device_capability()))
        profile = load_profiles()['gpus'].get(capability, {})
        try:
            version = importlib.metadata.version('xformers')
        except importlib.metadata.PackageNotFoundError:
            return
        if profile.get('disable_xformers_fa3') and version == '0.0.32.post2':
            from xformers.ops.fmha.dispatch import _set_use_fa3
            _set_use_fa3(False)
        elif profile.get('xformers_torch_cutlass') and version == '0.0.35':
            # xformers 0.0.35 ships no sm120 kernels; Torch's own memory-efficient kernel runs there, but xformers caps it at sm90.
            from xformers.ops.fmha import cutlass
            cutlass.FwOp.CUDA_MAXIMUM_COMPUTE_CAPABILITY = max(cutlass.FwOp.CUDA_MAXIMUM_COMPUTE_CAPABILITY, torch.cuda.get_device_capability())


def verify_installed_packages(torch):
    if not guided_install():
        return
    profile, plan_id, plan = detect_windows_package_plan()
    cc = '.'.join(map(str, torch.cuda.get_device_capability()))
    if load_profiles()['gpus'].get(cc, {}).get('id') != profile:
        raise RuntimeError(f'Torch initialized a GPU outside the selected {profile} profile.')
    for pin in plan['packages']:
        name, expected = pin.split('==', 1)
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise RuntimeError(f'{plan_id} requires {pin}, but {name} {actual} is installed.')


def probe():
    select_gpu()
    engine = ROOT / 'engine'
    sys.path[:0] = [str(engine / 'o-voxel'), str(engine)]
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable on the selected GPU.')
    verify_installed_packages(torch)
    configure_attention(torch)
    import cumesh
    from flex_gemm.ops.spconv import Algorithm, set_algorithm, sparse_submanifold_conv3d
    from o_voxel.serialize import decode_seq, encode_seq
    from xformers.ops import memory_efficient_attention
    from xformers.ops.fmha.attn_bias import BlockDiagonalMask

    with torch.inference_mode():
        device = 'cuda'
        values = torch.ones((32, 32), device=device)
        torch.testing.assert_close(values @ values, torch.full_like(values, 32))
        query = torch.ones((1, 16, 2, 64), dtype=torch.float16, device=device)
        mask = BlockDiagonalMask.from_seqlens([8, 8])
        torch.testing.assert_close(memory_efficient_attention(query, query, query, attn_bias=mask), query)

        points = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0]], device=device)
        torch.testing.assert_close(decode_seq(encode_seq(points)), points.int())
        mesh = cumesh.CuMesh()
        faces = torch.tensor([[0, 1, 2]], dtype=torch.int32, device=device)
        mesh.init(points.float(), faces)
        mesh.compute_face_normals()
        torch.testing.assert_close(mesh.read_face_normals(), torch.tensor([[0., 0., 1.]], device=device))

        set_algorithm(Algorithm.EXPLICIT_GEMM)
        sparse_coords = torch.column_stack((torch.zeros_like(points[:, 0]), points)).int()
        features = torch.ones((3, 32), device=device, dtype=torch.float16)
        weights = torch.ones((32, 1, 1, 1, 32), device=device, dtype=torch.float16)
        result, _ = sparse_submanifold_conv3d(features, sparse_coords, torch.Size([1, 32, 2, 2, 2]), weights)
        torch.testing.assert_close(result, torch.full_like(features, 32))

    print(f'CUDA, xFormers, CuMesh, FlexGEMM and O-Voxel passed on {torch.cuda.get_device_name()}.')


if __name__ == '__main__':
    probe()
