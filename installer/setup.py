"""Resumable Windows and Linux installation. Uses only the standard library until venvs exist."""
from pathlib import Path,PurePosixPath
import argparse,hashlib,json,os,platform,shutil,subprocess,sys,tempfile,time,urllib.request,zipfile
import re
import ssl
from contextlib import nullcontext
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
MANIFEST=ROOT/'installer/manifest.json'
WINDOWS=os.name=='nt'
NPM='npm.cmd' if WINDOWS else 'npm'
REQUIREMENTS='requirements-windows.txt' if WINDOWS else 'requirements-linux.txt'
def venv_python(name='.venv'):
    return ROOT/name/('Scripts/python.exe' if WINDOWS else 'bin/python')
from gpu_runtime import detect_windows_package_plan, forward_gpu_to_wsl, guided_install, load_profiles, rig_supported, select_gpu
from installer.download_progress import DownloadProgress, active_download

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()

def run(*args,**kwargs):
    label=kwargs.pop('label',None)
    if label:print(label,flush=True)
    else:print('>',*map(str,args),flush=True)
    return subprocess.run(list(map(str,args)),cwd=ROOT,check=True,**kwargs)


class DownloadCertificateError(RuntimeError):
    """An HTTPS peer's certificate could not be verified."""


class DownloadSourceError(RuntimeError):
    """The source returned a service page instead of the requested asset."""


def validate_download_headers(status, headers, offset, expected_size):
    """Return the expected response length before allowing any partial-file writes."""
    length = headers.get('Content-Length')
    if length is not None:
        if not re.fullmatch(r'[0-9]+', length):
            raise RuntimeError('Invalid download Content-Length.')
        length = int(length)
    if status == 200:
        if expected_size is not None and length is not None and expected_size != length:
            raise RuntimeError(f'Incomplete download response: expected {expected_size} bytes, received a Content-Length of {length}.')
        return expected_size if expected_size is not None else length
    if status != 206:
        raise RuntimeError(f'Unexpected download response (HTTP {status}).')
    match = re.fullmatch(r'bytes ([0-9]+)-([0-9]+)/([0-9]+|\*)', headers.get('Content-Range', ''), re.I)
    if match is None:
        raise RuntimeError('Missing or invalid download Content-Range.')
    first, last = int(match[1]), int(match[2])
    total = None if match[3] == '*' else int(match[3])
    if first != offset or last < first or (total is not None and last >= total) or (expected_size is not None and total != expected_size):
        raise RuntimeError('The download source returned a different byte range than requested.')
    range_size = last - first + 1
    if length is not None and length != range_size:
        raise RuntimeError('The download response length does not match its byte range.')
    return range_size


def html_prefix(data):
    return data.removeprefix(b'\xef\xbb\xbf').lstrip().lower().startswith((b'<!doctype html', b'<html'))


def download_offset(part, entry):
    if not part.is_file():
        return 0
    size = part.stat().st_size
    if entry.get('bytes') is not None and size >= entry['bytes']:
        return 0  # A complete verified partial is promoted before any request.
    if part.with_suffix('').suffix.lower() not in ('.htm', '.html', '.xhtml'):
        with part.open('rb') as saved:
            if html_prefix(saved.read(512)):
                return 0  # Older installers could save a service page as the start of a model.
    return size


def validate_download_response(status, headers, prefix, part, offset, entry):
    name = part.with_suffix('').name
    content_type = headers.get('Content-Type', '').split(';', 1)[0].strip().lower()
    if part.with_suffix('').suffix.lower() not in ('.htm', '.html', '.xhtml'):
        if content_type in ('text/html', 'application/xhtml+xml') or ((status == 200 or not offset) and html_prefix(prefix)):
            host = urlsplit(entry['url']).hostname
            if host in ('drive.usercontent.google.com', 'drive.google.com') and b'quota exceeded' in prefix.lower():
                raise DownloadSourceError(f'Google Drive download quota exceeded for {name}.')
            raise DownloadSourceError(f'The download service returned an HTML page instead of {name}.')
    return validate_download_headers(status, headers, offset, entry.get('bytes'))


def store_download_response(status, headers, stream, part, offset, entry, *, range_requested):
    """Validate and store an HTTP response without replacing a useful prefix on failure."""
    name = part.with_suffix('').name
    prefix = stream.read(8192)
    start = offset if range_requested else 0
    expected = validate_download_response(status, headers, prefix, part, start, entry)
    append = status == 206 and start > 0
    print('Downloading:', name, '(resuming)' if append else '', flush=True)
    progress = active_download.get()
    base = start if append else 0
    if progress:
        progress.start(base, entry.get('bytes') or (base + expected if expected is not None else None), resumed=append)
    # A server can ignore Range or decline it with 416. Verify any restart before replacing the prefix.
    restart = offset > 0 and not append
    with tempfile.TemporaryDirectory(dir=part.parent) if restart else nullcontext() as staging:
        output = Path(staging) / 'restart' if restart else part
        received = 0
        with output.open('ab' if append else 'wb') as out:
            block = prefix
            while block:
                received += len(block)
                if expected is not None and received > expected:
                    raise RuntimeError(f'The response for {name} exceeded the expected size.')
                out.write(block)
                if progress:
                    progress.update(base + received)
                block = stream.read(8 * 1024**2)
        if expected is not None and received != expected:
            raise RuntimeError(f'Incomplete download: {name} (received {received} of {expected} response bytes).')
        if restart:
            if digest(output) != entry['sha256']:
                raise RuntimeError(f'Checksum mismatch for the restarted download of {name}.')
            output.replace(part)


def open_download(request):
    try:
        return urllib.request.urlopen(request, timeout=120)
    except HTTPError as error:
        if error.code != 416 or not request.has_header('Range'):
            raise
        error.close()
    request.remove_header('Range')
    return urllib.request.urlopen(request, timeout=120)


def windows_tls_curl():
    if sys.platform != 'win32' or not os.environ.get('SystemRoot'):
        return None
    system_root = Path(os.environ['SystemRoot'])
    sysnative = system_root / 'Sysnative'  # Native system binaries when Setup uses a 32-bit process.
    curl = (sysnative if sysnative.is_dir() else system_root / 'System32') / 'curl.exe'
    if not curl.is_file():
        return None
    try:
        version = subprocess.run([str(curl), '--disable', '--version'], capture_output=True,
                                 timeout=5, creationflags=subprocess.CREATE_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if version.returncode == 0 and b'Schannel' in version.stdout.split(b'\n', 1)[0].split():
        return curl
    return None


def _curl_response(stream):
    from http.client import parse_headers

    # Redirects and informational responses precede the final headers. Ignore
    # trailers after the final header block; curl keeps them out of the body file.
    while line := stream.readline(8192):
        fields = line.split(None, 2)
        if (not line.endswith(b'\n') or len(fields) < 2 or not fields[0].startswith(b'HTTP/')
                or len(fields[1]) != 3 or not fields[1].isdigit()):
            raise RuntimeError('Windows curl returned invalid HTTPS response headers.')
        status = int(fields[1])
        headers = parse_headers(stream)
        if 100 <= status < 200 or (300 <= status < 400 and headers.get('Location')):
            continue
        return status, headers
    return 0, None  # Connection or certificate failure before a final response.


def download_with_schannel(curl, request, part, offset, entry):
    from io import BytesIO

    origin = urlsplit(request.full_url)
    if origin.scheme != 'https' or not origin.hostname:
        raise DownloadCertificateError('Windows certificate verification requires an HTTPS download.')
    # Keep the configured HTTPS proxy in the child environment, without exposing it in the command or log.
    environment = os.environ.copy()
    proxy = urllib.request.getproxies().get('https')
    if proxy and not urllib.request.proxy_bypass(origin.netloc):
        environment['https_proxy'] = proxy
    command = [str(curl), '--disable', '--silent', '--fail', '--location', '--max-redirs', '10',
               '--proto', '=https', '--proto-redir', '=https', '--globoff', '--connect-timeout', '120',
               '--speed-time', '120', '--speed-limit', '1', '--user-agent', request.get_header('User-agent', 'TRELLIS-Studio/3.1'),
               '--suppress-connect-headers', '--dump-header', '-', '--url', request.full_url]
    with tempfile.TemporaryDirectory(dir=part.parent) as work:
        body = Path(work) / 'response'
        for start in ((offset, 0) if offset else (0,)):
            range_args = ['--range', f'{start}-'] if start else []
            progress = active_download.get()
            with progress.watch_file(body) if progress else nullcontext():
                result = subprocess.run(command + ['--output', str(body)] + range_args, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, env=environment, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            code = result.returncode
            if code == 60:
                raise DownloadCertificateError(f'Windows could not verify the HTTPS certificate for {origin.hostname}.')
            status, headers = _curl_response(BytesIO(result.stdout))
            if start and status == 416:
                continue  # Retry once without Range when the server declines it.
            if status in (403, 404, 429) or 500 <= status <= 599:
                host = f'[{origin.hostname}]' if ':' in origin.hostname else origin.hostname
                raise HTTPError(f'https://{host}', status, f'Download source {host} unavailable', {}, BytesIO())
            # curl 18, 28, 56 and 92 can leave useful data after a remote interruption.
            if status not in (200, 206) or code not in (0, 18, 28, 56, 92) or not body.is_file():
                raise RuntimeError(f'HTTPS download failed for {origin.hostname} (HTTP {status}, Windows curl exit {code}).')
            received = body.stat().st_size
            with body.open('rb') as stream:
                expected = validate_download_response(status, headers, stream.read(8192), part, start, entry)
                if expected is not None and received > expected:
                    raise RuntimeError('The download response exceeded the expected size.')
                append = status == 206 and start > 0
                if append:
                    stream.seek(0)
                    with part.open('ab') as out:
                        shutil.copyfileobj(stream, out, 8 * 1024**2)
            complete = not code and (expected is None or received == expected)
            if not append and (not offset or complete):
                if offset and digest(body) != entry['sha256']:
                    raise RuntimeError('Checksum mismatch for the restarted HTTPS download.')
                body.replace(part)
            if not complete:
                raise RuntimeError(f'Incomplete HTTPS download of {part.with_suffix("").name} (received {received} response bytes).')
            if progress:
                progress.start((start if append else 0) + received, entry.get('bytes'), resumed=append)
            return


def fetch(entry,target,*,root=ROOT):
    progress = DownloadProgress(root, target, entry.get('bytes'))
    token = active_download.set(progress)
    try:
        with progress.monitor():
            _fetch(entry, target, root=root, progress=progress)
        progress.emit('ready', force=True)
    except BaseException:
        progress.emit('failed', force=True)
        raise
    finally:
        active_download.reset(token)


def _fetch(entry,target,*,root,progress):
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    if target.is_file() and (not entry.get('bytes') or target.stat().st_size==entry['bytes']) and digest(target)==entry['sha256']:
        progress.received = target.stat().st_size
        print('Verified:',target.relative_to(root),flush=True);return
    if target.exists():raise RuntimeError('Existing file differs from the pinned download; preserved: '+str(target))
    part=target.with_name(target.name+'.part')
    if part.is_file() and (not entry.get('bytes') or part.stat().st_size==entry['bytes']) and digest(part)==entry['sha256']:
        part.replace(target)
        progress.received = target.stat().st_size
        print('Verified completed download:',target.relative_to(root),flush=True)
        return
    curl = None
    for attempt in range(4):
        try:
            progress.attempt = attempt + 1
            offset=download_offset(part, entry)
            request=urllib.request.Request(entry['url'],headers={'User-Agent':'TRELLIS-Studio/3.1','Range':f'bytes={offset}-'})
            if curl is None:
                try:
                    with open_download(request) as response:
                        store_download_response(response.status, response.headers, response, part, offset, entry,
                                                range_requested=request.has_header('Range'))
                except (URLError, ssl.SSLCertVerificationError) as error:
                    if not isinstance(getattr(error, 'reason', error), ssl.SSLCertVerificationError):
                        raise
                    host = urlsplit(request.full_url).hostname or 'unknown host'
                    curl = windows_tls_curl() if request.type == 'https' else None
                    if curl is None:
                        raise DownloadCertificateError(f'Could not verify the HTTPS certificate for {target.name} ({host}). '
                                                       'Check Windows certificate trust and see the Windows Setup guide.') from None
                    print(f'Trying Windows certificate verification for {target.name} ({host}).', flush=True)
            if curl is not None:
                offset = download_offset(part, entry)
                download_with_schannel(curl, request, part, offset, entry)
            progress.received = part.stat().st_size
            progress.emit('verifying', force=True)
            if entry.get('bytes') and part.stat().st_size!=entry['bytes']:raise RuntimeError('Incomplete download: '+target.name)
            if digest(part)!=entry['sha256']:raise RuntimeError('Checksum mismatch. Remove this .part file before retrying: '+str(part))
            part.replace(target);return
        except DownloadSourceError:
            raise
        except DownloadCertificateError:
            print(f'Download certificate check failed: {target.name}.', flush=True)
            raise
        except Exception:
            if attempt==3:raise
            progress.emit('retrying', force=True)
            time.sleep(2)

def extract(archive,target,strip_root=False):
    target=Path(target);base=target.resolve();target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as package:
        infos=package.infolist()
        if len(infos)>50000 or sum(i.file_size for i in infos)>8*1024**3:raise RuntimeError('Archive limits exceeded.')
        prefixes={PurePosixPath(i.filename).parts[0] for i in infos if i.filename}
        if strip_root and len(prefixes)!=1:raise RuntimeError('Expected one source archive root.')
        for info in infos:
            parts=PurePosixPath(info.filename).parts
            if '\\' in info.filename or '..' in parts or any(':' in p for p in parts) or PurePosixPath(info.filename).is_absolute() or (info.external_attr>>16)&0o170000==0o120000:raise RuntimeError('Unsafe archive entry.')
            if strip_root:parts=parts[1:]
            if not parts:continue
            path=target.joinpath(*parts)
            if not path.resolve().is_relative_to(base):raise RuntimeError('Archive path escaped its target.')
            if info.is_dir():path.mkdir(parents=True,exist_ok=True);continue
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():
                if not path.is_file():raise RuntimeError('Existing extraction path is not a regular file: '+str(path))
                h=hashlib.sha256()
                with package.open(info) as source:
                    for block in iter(lambda:source.read(8*1024**2),b''):h.update(block)
                if digest(path)==h.hexdigest():continue
                raise RuntimeError('Existing extracted file differs and was preserved: '+str(path))
            pending=path.with_name(path.name+'.extracting')
            if pending.is_symlink() or not pending.resolve().is_relative_to(base):
                raise RuntimeError('Unsafe archive staging path.')
            with package.open(info) as source,pending.open('wb') as out:
                shutil.copyfileobj(source,out)
            pending.replace(path)

def source(name,entry):
    target=ROOT/entry['destination'];marker=target/'.studio-source.json'
    if target.exists():
        if marker.is_file() and json.loads(marker.read_text()).get('sha256')==entry['sha256']:return
        # Adopt this workstation's already validated upstream installation only.
        if name=='engine' and (target/'.git').is_dir():
            head=subprocess.check_output(['git','-C',str(target),'rev-parse','HEAD'],text=True).strip()
            patches=ROOT/'runtime/engine-overrides/o_voxel'
            if head==entry['commit'] and all((target/'o-voxel/o_voxel'/p.name).is_file() and digest(target/'o-voxel/o_voxel'/p.name)==digest(p) for p in patches.glob('*.py')):
                marker.write_text(json.dumps(entry,indent=2));return
        if name=='unirig':
            provenance=ROOT/'UniRig/source-provenance.json'
            if provenance.is_file() and json.loads(provenance.read_text()).get('commit')==entry['commit']:
                marker.write_text(json.dumps(entry,indent=2));return
        raise RuntimeError('Existing unrecognised source directory was preserved: '+str(target))
    archive=ROOT/'.downloads'/(name+'-'+entry['commit']+'.zip');fetch(entry,archive)
    with tempfile.TemporaryDirectory(prefix='source-',dir=ROOT/'.downloads') as staging:
        stage=Path(staging)/'source'
        extract(archive,stage,strip_root=True)
        if name=='engine':
            for path in (ROOT/'runtime/engine-overrides/o_voxel').glob('*.py'):
                shutil.copy2(path,stage/'o-voxel/o_voxel'/path.name)
        (stage/marker.name).write_text(json.dumps(entry,indent=2))
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(stage),str(target))

def download_assets(manifest,groups):
    assets=[entry for entry in manifest['assets'] if entry['group'] in groups]
    archives={entry['path'] for entry in assets}
    extracted=[item for item in manifest.get('extracted_files',[]) if item['archive'] in archives]
    def ready(item):
        path=ROOT/item['path']
        return path.is_file() and path.stat().st_size==item['bytes'] and digest(path)==item['sha256']
    complete={name:all(ready(i) for i in extracted if i['archive']==name) for name in {i['archive'] for i in extracted}}
    for entry in assets:
        if complete.get(entry['path']):
            print('Verified extracted assets:',entry['path'],flush=True);continue
        fetch(entry,ROOT/entry['path'])
    for archive in complete:
        if not complete[archive]:
            destination=next(i['destination'] for i in extracted if i['archive']==archive)
            extract(ROOT/archive,ROOT/destination)
    for item in extracted:
        if not ready(item):raise RuntimeError('Extracted asset verification failed: '+item['path'])
    pipeline=ROOT/'models/trellis2/pipeline.json'
    if 'generation' in groups and not pipeline.exists():shutil.copy2(ROOT/'installer/pipeline.json',pipeline)

def verify_animation_sources(manifest):
    archive_paths={entry['path'] for entry in manifest['assets'] if entry['group']=='animations'}
    for entry in manifest['extracted_files']:
        if entry['archive'] in archive_paths:
            asset=ROOT/entry['path']
            if not asset.is_file() or asset.stat().st_size!=entry['bytes'] or digest(asset)!=entry['sha256']:
                raise RuntimeError(f"Missing or changed standard animation file: {entry['path']}. Run component repair.")
    print('Standard animation sources verified.',flush=True)


def bundled_web():
    if not (ROOT/'bundled-web.json').is_file():return False
    pinned=json.loads((ROOT/'package.json').read_text())['dependencies']
    for name,version in pinned.items():
        package=ROOT/'node_modules'/name/'package.json'
        if not package.is_file() or json.loads(package.read_text())['version']!=version:
            raise RuntimeError('Bundled viewer is incomplete. Run the Windows Setup again.')
    if not (ROOT/'node_modules/three/build/three.module.js').is_file() or not (ROOT/'node_modules/swagger-ui-dist/swagger-ui-bundle.js').is_file():
        raise RuntimeError('Bundled viewer assets are missing. Run the Windows Setup again.')
    return True


def ensure_web():
    if not bundled_web():run(NPM,'ci','--omit=dev','--ignore-scripts')


def ensure_venvs(uv):
    for environment in ('.venv','.mcp-venv'):
        target=ROOT/environment
        if not venv_python(environment).exists():run(uv,'venv','--python','3.11',target)
    return venv_python()


def reset_venv_for_plan(plan_id,standard_plan):
    """.venv records the package plan that built it; a different plan gets a fresh .venv because CUDA 12 and CUDA 13 wheels share files."""
    venv=ROOT/'.venv';marker=venv/'trellis-package-plan'
    if not venv.exists():return
    built=marker.read_text(encoding='utf-8').strip() if marker.is_file() else standard_plan
    if built!=plan_id:
        print(f'Rebuilding the Python environment: it was built for {built}, this install uses {plan_id}.',flush=True)
        # Move it aside before deleting: a delete that fails partway must never leave a .venv that has lost its marker.
        # A fresh folder for each switch, so nothing already in the install folder is ever deleted.
        stale=Path(tempfile.mkdtemp(prefix='.venv-replaced-',dir=ROOT))
        try:venv.rename(stale/'.venv')
        except OSError:stale.rmdir();raise
        shutil.rmtree(stale,ignore_errors=True)


def record_venv_plan(plan_id):
    marker=ROOT/'.venv'/'trellis-package-plan';marker.parent.mkdir(parents=True,exist_ok=True)
    marker.write_text(plan_id+'\n',encoding='utf-8')


def record_workshop():
    paths=('installer/setup.py',REQUIREMENTS,'requirements-mcp-lock.txt')
    record={path:digest(ROOT/path) for path in paths}
    target=ROOT/'.studio-workshop-ready'
    stage=target.with_suffix('.pending')
    stage.write_text(json.dumps(record,sort_keys=True),encoding='utf-8')
    stage.replace(target)


def install_workshop(uv):
    # CPU projection/reduction work without the generation models or CUDA.
    # PyMeshLab is fetched from its published wheel, not bundled in Setup.
    names=set('annotated-doc annotated-types anyio click colorama fastapi h11 idna numpy opencv-python-headless opentelemetry-api pillow psutil pydantic pydantic_core pymeshlab python-multipart scipy starlette trimesh typing-inspection typing_extensions uvicorn'.split())
    requirements=[line.strip() for line in (ROOT/REQUIREMENTS).read_text().splitlines()
                  if line.partition('==')[0].strip() in names]
    if len(requirements)!=len(names):raise RuntimeError(f"Workshop dependency list does not match the {'Windows' if WINDOWS else 'Linux'} lock.")
    python=ensure_venvs(uv)
    run(uv,'pip','install','--python',python,*requirements)
    run(uv,'pip','install','--python',venv_python('.mcp-venv'),'-r',ROOT/'requirements-mcp-lock.txt')
    ensure_web()
    verify(rig=False,workshop_only=True)
    record_workshop()


GAME_COPY_CHECK = """
import importlib.metadata
import numpy as np
import pymeshlab
from studio_import import find_blender
assert importlib.metadata.version('pymeshlab') == '2025.7.post1', 'Expected PyMeshLab 2025.7.post1; rerun Workshop setup.'
vertices=np.array([(x,y,0.) for y in range(9) for x in range(9)],dtype=np.float64)
faces=[]
for y in range(8):
    for x in range(8):
        a=y*9+x
        faces.extend(((a,a+1,a+10),(a,a+10,a+9)))
mesh=pymeshlab.MeshSet()
mesh.add_mesh(pymeshlab.Mesh(vertex_matrix=vertices,face_matrix=np.asarray(faces,dtype=np.int32),v_scalar_array=np.ones(len(vertices))))
mesh.apply_filter('meshing_decimation_quadric_edge_collapse',targetfacenum=64,targetperc=0,qualitythr=.3,preservenormal=True,preservetopology=False,optimalplacement=True,planarquadric=False,autoclean=False,selected=False,qualityweight=True,preserveboundary=True,boundaryweight=5.)
result=mesh.current_mesh()
assert 0 < result.face_number() <= 64 and np.isfinite(result.vertex_matrix()).all(), 'The CPU reduction check did not produce a valid mesh.'
print('PyMeshLab 2025.7.post1: CPU reduction check passed; no generation models or CUDA needed.')
if find_blender():
    print('Blender detected for game-copy UV and PBR baking. Validate a small model before production.')
else:
    print('Workshop ready without Blender. Baked game copies require Blender 5.2 LTS: install it separately, or set TRELLIS_BLENDER to blender.exe, then reopen Studio.')
"""


def verify_rig(distribution):
    python=venv_python()
    check=(
        "from studio_import import find_blender; from retarget_catalogue import ANIMATIONS, ROOT; "
        "assert find_blender(),'Configure Blender before installing UniRig'; "
        "assert all((ROOT / a['source_model']).is_file() for a in ANIMATIONS),'Animation source missing'; "
        "print(f'Blender and {len(ANIMATIONS)} animations ready')"
    )
    run(python,'-c',check)
    run_wsl_script(distribution, 'UniRig/check-runtime.sh', timeout=120)


def run_wsl_script(distribution, relative_path, *arguments, timeout=None):
    if not WINDOWS:
        return run('bash',ROOT/relative_path,*arguments,timeout=timeout)
    command=['wsl.exe','-d',distribution,'--exec']
    linux=subprocess.check_output(
        [*command,'wslpath','-a','-u',str(ROOT/relative_path)], text=True, timeout=25,
    ).strip()
    if not linux.startswith('/'):
        raise RuntimeError('WSL could not resolve the Studio installation path.')
    run(*command,'bash',linux,*arguments,timeout=timeout)


def runtime_distribution(default):
    config=ROOT/'config/runtime.json'
    if config.is_file():
        return json.loads(config.read_text(encoding='utf-8-sig')).get('wsl_distribution') or default
    return default


def install_rig(manifest, distribution):
    from studio_import import find_blender
    if not find_blender():
        raise RuntimeError('Configure Blender before installing UniRig.')
    if guided_install(ROOT):
        run_wsl_script(distribution,'installer/install_unirig.sh','--check-profile',timeout=35)
    else:
        if WINDOWS:run('wsl.exe','-d',distribution,'--exec','true',timeout=25)
    if guided_install(ROOT):
        run_wsl_script(distribution,'installer/install_unirig.sh','--packages-only',timeout=3600)
    source('unirig',manifest['sources']['unirig'])
    download_assets(manifest,{'rig','animations'})
    if not guided_install(ROOT):
        run_wsl_script(distribution,'installer/install_unirig.sh',timeout=3600)
    verify_rig(distribution)


def verify(rig=True,workshop_only=False):
    python=venv_python()
    run(python,'-c',"import cv2,fastapi,uvicorn,numpy,psutil,scipy,trimesh; from PIL import Image; from studio_rest import install; from retarget_catalogue import ANIMATIONS, BY_ID; assert callable(cv2.QRCodeEncoder_create); assert len(ANIMATIONS)==len(BY_ID)==84; print('Workshop libraries, QR encoder and animation catalogue ready')")
    run(python,'-c',GAME_COPY_CHECK,label='Checking CPU game-copy reduction...')
    run(venv_python('.mcp-venv'),'-c','from mcp.server import MCPServer;import httpx;print("MCP ready")')
    if not bundled_web():run('node','--check','web/studio.js')
    if workshop_only:return
    if guided_install(ROOT):
        run(python, '-B', '-c',
            "from pathlib import Path; from retexture_runtime import pipeline_config; pipeline_config(Path.cwd())",
            label='Checking local TRELLIS.2 material refinement assets...')
    run(python,'-B',ROOT/'gpu_runtime.py',label='Executing native CUDA operations...',timeout=180)
    if rig:verify_rig(runtime_distribution('Ubuntu-22.04'))


def pinned_checkout(git, commit, dest):
    """Clone once, then force the tree to the pinned commit; any other HEAD stops the install."""
    if not (dest/'.git').is_dir():
        partial=dest.with_name(dest.name+'.partial');shutil.rmtree(partial,ignore_errors=True)
        run('git','clone','--filter=blob:none',git,partial);partial.rename(dest)
    run('git','-C',dest,'checkout','--quiet','--force',commit)
    run('git','-C',dest,'clean','-ffdxq')
    run('git','-C',dest,'submodule','update','--init','--recursive','--force')
    head=subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()
    if head!=commit:raise RuntimeError(f'{dest.name} source is at {head}, expected {commit}. Delete .build and run again.')


def build_linux_extensions(uv, python, plan, plan_id):
    """Linux has no prebuilt Studio wheels: compile the CUDA extensions for the selected GPU."""
    cuda_home=Path(os.environ.get('CUDA_HOME','/usr/local/cuda'))
    if not (cuda_home/'bin/nvcc').is_file():
        cuda=plan['index_url'].rstrip('/').rsplit('/cu',1)[-1]
        raise RuntimeError(f'nvcc was not found under {cuda_home}. Install the CUDA toolkit {cuda[:-1]}.{cuda[-1]} for {plan_id} (see INSTALLATION.md), or set CUDA_HOME.')
    select_gpu(ROOT)
    capability=subprocess.check_output([str(python),'-c','import torch;print("%d.%d"%torch.cuda.get_device_capability())'],text=True,cwd=ROOT).strip()
    env=dict(os.environ,CUDA_HOME=str(cuda_home),TORCH_CUDA_ARCH_LIST=os.environ.get('TORCH_CUDA_ARCH_LIST',capability),MAX_JOBS=os.environ.get('MAX_JOBS','8'))
    env['PATH']=str(cuda_home/'bin')+os.pathsep+env.get('PATH','')
    patched=bool(plan.get('cxx_standard') or plan.get('drop_pascal'))
    build=ROOT/'.build'/plan_id if patched else ROOT/'.build'
    build.mkdir(parents=True,exist_ok=True)
    for extension in plan['build_extensions']:
        if 'path' in extension:
            source_dir=ROOT/extension['path']
            if patched:
                # Patched plans build from their own copy of the engine source, never the tree the default plan uses.
                source_dir=build/extension['name'];shutil.rmtree(source_dir,ignore_errors=True)
                shutil.copytree(ROOT/extension['path'],source_dir,ignore=shutil.ignore_patterns('build','*.egg-info','__pycache__'))
            # The engine archive has no git submodules: restore them from their pinned commits.
            for vendored in extension.get('vendor',[]):
                cache=build/vendored['name'];pinned_checkout(vendored['git'],vendored['commit'],cache)
                target=source_dir/vendored['path'];shutil.rmtree(target,ignore_errors=True)
                shutil.copytree(cache,target,ignore=shutil.ignore_patterns('.git'))
        else:
            source_dir=build/extension['name'];pinned_checkout(extension['git'],extension['commit'],source_dir)
        if patched:
            # Switching back to the default plan must find the engine source unchanged, so these edits touch only the per-plan copy or checkout.
            setup_py=source_dir/'setup.py';text=setup_py.read_text(encoding='utf-8')
            # Torch 2.13 headers need C++20; the pinned sources ask for C++17.
            if plan.get('cxx_standard'):text=text.replace('c++17','c++'+plan['cxx_standard'])
            # CUDA 13 dropped Pascal; O-Voxel hard-codes sm_61 in its arch list.
            if plan.get('drop_pascal'):text='\n'.join(line for line in text.splitlines() if 'compute_61' not in line).replace("'6.1;","'")+'\n'
            setup_py.write_text(text,encoding='utf-8')
        print(f"Building {extension['name']} for CUDA {env['TORCH_CUDA_ARCH_LIST']}...",flush=True)
        run(uv,'pip','install','--python',python,'--no-build-isolation','--no-deps','--reinstall-package',extension['name'],source_dir,env=env)


def install_native_packages(uv, python, plan, plan_id):
    run(uv,'pip','install','--python',python,'--only-binary',':all:',
        *plan['packages'],'--index-url',plan['index_url'])
    overrides=[]
    if plan.get('requirement_overrides'):
        override_file=ROOT/'.downloads'/'requirement-overrides.txt';override_file.parent.mkdir(exist_ok=True)
        override_file.write_text('\n'.join(plan['requirement_overrides'])+'\n');overrides=['--overrides',override_file]
    run(uv,'pip','install','--python',python,'-r',ROOT/plan.get('requirements',REQUIREMENTS),*overrides)
    if not WINDOWS:
        run(uv,'pip','install','--python',python,'setuptools==78.1.0','wheel==0.48.0','ninja==1.13.2')
        build_linux_extensions(uv,python,plan,plan_id)
        return
    wheel_paths=[ROOT/'engine/whl'/filename for filename in plan['native_wheels']]
    run(uv,'pip','install','--python',python,'--no-deps',*wheel_paths)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uv',type=Path);parser.add_argument('--skip-rig',action='store_true')
    parser.add_argument('--rig-only',action='store_true',help='Install UniRig separately from Windows generation.')
    parser.add_argument('--animations-only',action='store_true',help='Prepare standard animation source files without CUDA or UniRig.')
    parser.add_argument('--workshop-only',action='store_true',help='Install the local studio without GPU libraries, engine sources or model downloads.')
    parser.add_argument('--plan',action='store_true');parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--accept-dinov3-license',action='store_true');parser.add_argument('--wsl-distribution',default='Ubuntu-22.04')
    args=parser.parse_args();manifest=json.loads(MANIFEST.read_text())
    if args.rig_only and (args.skip_rig or args.workshop_only):
        parser.error('--rig-only cannot be combined with --skip-rig or --workshop-only')
    if args.animations_only and (args.skip_rig or args.workshop_only or args.rig_only):
        parser.error('--animations-only cannot be combined with --skip-rig, --workshop-only or --rig-only')
    if args.animations_only and not args.plan:
        if not args.verify_only:
            download_assets(manifest,{'animations'})
        verify_animation_sources(manifest)
        return
    distribution=runtime_distribution(args.wsl_distribution)
    try:select_gpu(ROOT)
    except (RuntimeError,ValueError,TypeError):pass  # Repair must still run; detect_windows_package_plan reports a bad saved card.
    forward_gpu_to_wsl()
    if args.plan:
        groups = {'rig','animations'} if args.rig_only else {'generation','animations'}
        if args.animations_only:groups={'animations'}
        elif not (args.skip_rig or args.workshop_only or args.rig_only):groups.add('rig')
        assets=[entry for entry in manifest['assets'] if entry['group'] in groups] if not args.workshop_only else []
        print(json.dumps(dict(sources=manifest['sources'],downloads=len(assets),download_bytes=sum(a['bytes'] for a in assets),rig='rig' in groups and not args.workshop_only,personal_data_included=False),indent=2));return
    if not (WINDOWS or sys.platform.startswith('linux')) or platform.machine().lower() not in ('amd64','x86_64'):raise RuntimeError('This installer targets 64-bit Windows or Linux. See INSTALLATION.md.')
    if args.rig_only:
        if args.verify_only:verify_rig(distribution)
        else:install_rig(manifest,distribution)
        return
    if args.verify_only:
        rig=not args.skip_rig and not args.workshop_only
        # A default install skips UniRig on GPUs without a rig plan; verify the same installation.
        if rig and not rig_supported(detect_windows_package_plan(ROOT)[0],ROOT):rig=False
        verify(rig,args.workshop_only);return
    if not args.uv or not args.uv.is_file():raise RuntimeError('Run Install TRELLIS Studio.cmd to provision uv/Python first.')
    os.environ['UV_LINK_MODE'] = 'copy'
    if not bundled_web():
        for tool in ('node',NPM):
            if not shutil.which(tool):raise RuntimeError('Missing prerequisite: '+tool+'. See INSTALLATION.md.')
    if args.workshop_only:
        install_workshop(args.uv)
        print('WORKSHOP READY. Generation, rigging and Blender-dependent operations require their optional components.',flush=True)
        return
    if not args.accept_dinov3_license:raise RuntimeError('Read licenses/DINOv3-LICENSE.md and explicitly accept it in Install TRELLIS Studio.cmd.')
    gpu_profile, plan_id, plan=detect_windows_package_plan(ROOT)
    print(f"{'Windows' if WINDOWS else 'Linux'} GPU packages: {gpu_profile} / {plan_id}",flush=True)
    config=ROOT/'config/runtime.json';config.parent.mkdir(exist_ok=True)
    if not config.exists():config.write_text(json.dumps(dict(wsl_distribution=distribution) if WINDOWS else {},indent=2))
    if os.environ.get('TRELLIS_TORCH_PLAN'):
        # TRELLIS_TORCH_PLAN=default returns to the GPU's standard plan and forgets the saved choice.
        settings=json.loads(config.read_text(encoding='utf-8-sig'))
        if os.environ['TRELLIS_TORCH_PLAN']=='default':settings.pop('torch_plan',None)
        else:settings['torch_plan']=plan_id
        config.write_text(json.dumps(settings,indent=2))
    skip_rig=args.skip_rig
    if not skip_rig and not rig_supported(gpu_profile,ROOT):
        skip_rig=True
        print(f'UniRig rigging is not available for the {gpu_profile} GPU profile (it needs an RTX 30-series or newer GPU). Skipping the rig step; generation will be ready when Setup finishes.',flush=True)
    minimum=40 if skip_rig else 60
    if shutil.disk_usage(ROOT).free<minimum*1024**3:raise RuntimeError(f'Keep at least {minimum} GiB free before installing. 80 GiB is recommended for a full setup.')
    if not skip_rig or not guided_install(ROOT):
        from studio_import import find_blender
        if not find_blender():raise RuntimeError('Install Blender 5.2 LTS before continuing. See INSTALLATION.md.')
    if WINDOWS and not skip_rig:run('wsl.exe','-d',distribution,'--exec','true',timeout=25)
    source('engine',manifest['sources']['engine'])
    profiles=load_profiles(ROOT)
    standard_plan=next((gpu.get('windows' if WINDOWS else 'linux') for gpu in profiles['gpus'].values() if gpu.get('id')==gpu_profile),None)
    reset_venv_for_plan(plan_id,standard_plan)
    python=ensure_venvs(args.uv)
    record_venv_plan(plan_id)
    install_native_packages(args.uv,python,plan,plan_id)
    run(args.uv,'pip','install','--python',venv_python('.mcp-venv'),'-r',ROOT/'requirements-mcp-lock.txt')
    ensure_web()
    run(python,'-B',ROOT/'gpu_runtime.py',label='Checking the installed CUDA extensions before model downloads...',timeout=180)
    download_assets(manifest,{'generation','animations'})
    if not skip_rig:install_rig(manifest,distribution)
    verify(rig=False)
    record_workshop()
    print('INSTALLATION COMPLETE. Open TRELLIS.cmd launches Studio and MCP.' if not skip_rig or args.skip_rig else 'INSTALLATION COMPLETE. Generation is ready; rigging was skipped because this GPU does not support UniRig. Open TRELLIS.cmd launches Studio and MCP.',flush=True)

if __name__=='__main__':
    try:main()
    except (RuntimeError,OSError,subprocess.SubprocessError,ValueError) as error:
        print('INSTALLATION STOPPED:',error,file=sys.stderr);sys.exit(1)
