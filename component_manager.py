"""Global component inventory and explicit, host-local installation handoff.

No endpoint accepts a command, path, license acceptance or download URL. Native
installation remains owned by the guided Windows launcher and its idle/lock checks.
"""
import ipaddress
import json
import os
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import urlsplit
import component_install_state
from installer import download_progress
import native_experimental

COMPONENTS = {
    'workshop': ('Studio workshop', 'Model library, editing and export tools'),
    'animations': ('Animation library', 'Reusable motion clips'),
    'trellis': ('TRELLIS.2', 'Image-to-3D generation'),
    'topos': ('TOPOS', 'Optional geometry generation'),
    'native-workflows': ('High Detail and Game Asset', 'Native generation workflows'),
    'pixal3d': ('Pixal3D', 'Single-image and multi-view geometry'),
    'hi3d': ('Hi3D', 'Geometry refinement'),
    'multiview-texture': ('Multi-view textures', 'Texture reconstruction'),
    'ultratex': ('UltraTex', 'PBR material generation'),
    'unirig': ('UniRig', 'Character rigging'),
    'kimodo': ('Kimodo', 'Motion generation'),
    'unimate': ('UniMate', 'Short animation clips'),
}
STATES = {'ready', 'missing', 'installing', 'failed', 'deferred', 'interrupted', 'checking', 'unknown', 'not_selected', 'unavailable'}
PUBLIC_REASONS = {
    'ready': 'The current runtime check passed.',
    'missing': 'This optional component is not installed.',
    'not_selected': 'This component was not selected during Setup.',
    'installing': 'The host installer is preparing this component.',
    'checking': 'Checking prerequisites and existing files.',
    'failed': 'The runtime check did not pass. Review the component setup log on the host.',
    'interrupted': 'Installation was interrupted. Open the host setup to resume verified downloads.',
    'deferred': 'A prerequisite or model agreement needs attention. Review the host setup.',
    'unavailable': 'This runtime is unavailable for the current configuration. Review the host setup log.',
    'unknown': 'A current runtime check is not available. Check again from Studio or review the host setup.',
}
HOST_HELP = ('Component installation runs on the computer hosting Studio. Open Repair or resume components '
             'from its Windows Start menu. Close Studio using its tray before changing installed components. '
             'Model terms are reviewed in the Windows launcher; this panel does not accept them for you.')


class ComponentError(ValueError):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def local_request(request):
    """A reverse proxy's loopback peer never establishes an interactive local user."""
    if any(request.headers.get(name) for name in ('forwarded', 'x-forwarded-for', 'x-forwarded-host')):
        return False
    try:
        peer = ipaddress.ip_address(request.client.host)
        host = urlsplit(str(request.url)).hostname
        return peer.is_loopback and (host == 'localhost' or ipaddress.ip_address(host).is_loopback)
    except (ValueError, AttributeError, TypeError):
        return False


def same_origin(request):
    if request.headers.get('sec-fetch-site') in ('cross-site', 'same-site'):
        return False
    origin = request.headers.get('origin')
    if origin:
        actual = urlsplit(str(request.url))
        expected = f'{actual.scheme}://{actual.netloc}'
        return origin.rstrip('/') == expected
    return True


def inventory(root, observations=None):
    return component_install_state.get_component_state(root, observations=observations)


def launch_windows(root, component):
    script = Path(root) / 'installer/windows/Launch-Installed.ps1'
    if os.name != 'nt' or not script.is_file():
        raise ComponentError('Use the guided Windows Setup on the computer hosting Studio.', 409)
    powershell = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
    if not powershell.is_file():
        raise ComponentError('Windows PowerShell was not found. Open Repair or resume components from the Start menu.', 409)
    # Visible by design: the user explicitly opened the native review flow.
    # No shell string and no inferred Accept* flag is ever passed to the child.
    process = subprocess.Popen([str(powershell), '-NoProfile', '-NoExit', '-File', str(script),
                                '-Mode', 'Retry', '-Guided', '-Components', component, '-ReviewLicenses'],
                               cwd=root, creationflags=subprocess.CREATE_NEW_CONSOLE)
    return process


class ComponentManager:
    def __init__(self, root, *, busy=lambda: False, reader=inventory, launcher=launch_windows, observations=None):
        self.root = Path(root).resolve()
        self.busy = busy
        self.reader = reader
        self.launcher = launcher
        self.observations = observations
        self.lock = threading.Lock()
        self.process = None
        self.handoff = None

    def snapshot(self, *, can_manage=False, local_actions=False):
        document = self.reader(self.root, observations=self.observations()) if self.observations else self.reader(self.root)
        if isinstance(document, list):
            document = {'components': document}
        if not isinstance(document, dict):
            raise ComponentError('The component inventory could not be read. Existing files were preserved.', 503)
        # Installer exception strings can contain host paths, signed URLs or
        # proxy credentials. Neither an ordinary account nor an admin browser
        # needs those raw log lines. Keep detailed diagnostics on the host.
        rows = []
        for source in document.get('components', []):
            if not isinstance(source, dict) or source.get('id') not in COMPONENTS:
                continue
            identifier=source['id'];state=source.get('status')
            if state not in STATES:state='unknown'
            row={key:source[key] for key in ('runtime_ready','recorded_status','reconciled','checked_at','license','actions') if key in source}
            row.update(id=identifier,name=COMPONENTS[identifier][0],purpose=COMPONENTS[identifier][1],status=state,reason=PUBLIC_REASONS[state])
            rows.append(row)
        document = {'schema':1,'components':rows}
        document['download'] = download_progress.read_progress(self.root)
        document['experiments'] = [dict(name=name, **native_experimental.opt_in_status(self.root, backend=backend, view_mode=mode))
            for name, backend, mode in [('Game Asset · TRELLIS.2', 'trellis2', 'single'),
                                       ('Game Asset · Pixal3D', 'pixal3d', 'single'),
                                       ('Game Asset · Multi-view', 'pixal3d', 'multi')]]
        running = bool(self.process is not None and self.process.poll() is None)
        if self.handoff:
            document['handoff'] = {**self.handoff, 'state': 'opened' if running else 'closed'}
        document.update(version=1, can_manage=can_manage, local_actions=local_actions and os.name == 'nt',
                        busy=bool(self.busy()), host_help=HOST_HELP, checked_at=time.time())
        return document

    def rescan(self, *, can_manage, local_actions=False):
        if not can_manage:
            raise ComponentError('Administrator access is required to refresh the installation inventory.', 403)
        # A fresh receipt/inventory read. It never imports GPU models or starts repair.
        return self.snapshot(can_manage=can_manage, local_actions=local_actions)

    def launch(self, payload, *, can_manage, local_actions):
        if not can_manage:
            raise ComponentError('Administrator access is required to manage installed components.', 403)
        if not isinstance(payload, dict) or set(payload) != {'component_id', 'action'}:
            raise ComponentError('Choose a component and an install, repair or resume action.')
        component, action = payload['component_id'], payload['action']
        if not isinstance(component, str) or component not in COMPONENTS or action not in ('install', 'repair', 'resume'):
            raise ComponentError('Unknown component or installation action.')
        if not local_actions:
            raise ComponentError(HOST_HELP, 409)
        with self.lock:
            if self.busy():
                raise ComponentError('Wait for queued generations, exports and other Studio operations to finish before preparing an installation.', 409)
            if self.process is not None and self.process.poll() is None:
                raise ComponentError('The native component review is already open. Continue in its Windows window.', 409)
            self.process = self.launcher(self.root, component)
            self.handoff = dict(component_id=component, action=action, opened_at=time.time(),
                                message='Native review opened. Follow its instructions and review any model terms there. No license was accepted by this panel.')
        return self.snapshot(can_manage=can_manage, local_actions=local_actions)

    def experimental(self, payload, *, can_manage):
        if not can_manage:
            raise ComponentError('Administrator access is required to change experimental availability.', 403)
        expected = {'profile_id', 'backend', 'view_mode', 'enabled'}
        if not isinstance(payload, dict) or set(payload) != expected or type(payload['enabled']) is not bool:
            raise ComponentError('Choose an experimental profile, geometry engine, view mode and enabled boolean.')
        if (payload['profile_id'] != 'game_asset_native' or payload['backend'] not in ('trellis2', 'pixal3d')
                or payload['view_mode'] not in ('single', 'multi')
                or payload['view_mode'] == 'multi' and payload['backend'] != 'pixal3d'):
            raise ComponentError('Only the supported Game Asset combinations can be enabled experimentally.')
        if self.busy():
            raise ComponentError('Wait for current Studio operations to finish before changing experimental availability.', 409)
        try:
            result = native_experimental.set_opt_in(self.root, payload['profile_id'], payload['enabled'],
                                backend=payload['backend'], view_mode=payload['view_mode'])
        except ValueError as error:
            raise ComponentError('The experimental preferences are invalid and were preserved. Review the host configuration before trying again.',409) from error
        except OSError as error:
            raise ComponentError('The experimental preferences could not be saved. Existing settings were preserved; review host permissions.',503) from error
        return {'updated': True, 'experimental': result}


def install_routes(app, root, *, busy=lambda: False, authorize=None, manager=None, observations=None):
    """Install before the Server workspace proxy. authorize(request,manage) is sync."""
    from fastapi import HTTPException, Request
    from fastapi.responses import JSONResponse
    manager = manager or ComponentManager(root, busy=busy, observations=observations)
    app.state.component_manager = manager

    def access(request, manage=False):
        if authorize:
            can_manage = authorize(request, manage)
        else:
            if not local_request(request):
                raise HTTPException(403, 'Use Studio on this computer to view its installation.')
            can_manage = True
        if manage and not same_origin(request):
            raise HTTPException(403, 'Request origin rejected.')
        return bool(can_manage)

    def response(work):
        try:
            return JSONResponse(work(), headers={'Cache-Control': 'private, no-store'})
        except ComponentError as error:
            raise HTTPException(error.status, str(error)) from error

    async def body(request):
        raw = bytearray()
        async for part in request.stream():
            raw.extend(part)
            if len(raw) > 2048:
                raise HTTPException(413, 'Request is too large.')
        try:
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError()
            return value
        except (ValueError, UnicodeError) as error:
            raise HTTPException(400, 'Expected a JSON object.') from error

    @app.get('/api/installation')
    def installation(request: Request):
        can_manage = access(request)
        return response(lambda: manager.snapshot(can_manage=can_manage, local_actions=local_request(request)))

    @app.post('/api/installation/rescan')
    def rescan(request: Request):
        can_manage = access(request, True)
        return response(lambda: manager.rescan(can_manage=can_manage, local_actions=local_request(request)))

    @app.post('/api/installation/actions')
    async def component_action(request: Request):
        can_manage = access(request, True)
        payload = await body(request)
        return response(lambda: manager.launch(payload, can_manage=can_manage, local_actions=local_request(request)))

    @app.post('/api/installation/experimental')
    async def experimental(request: Request):
        can_manage = access(request, True)
        payload = await body(request)
        return response(lambda: manager.experimental(payload, can_manage=can_manage))

    return manager
