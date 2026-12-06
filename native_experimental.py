"""Explicit host choices, distinct from component and GPU qualification receipts."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from threading import Lock

from native_workflow_options import settings

_LOCK = Lock()
_WARNING_VERSION = 1
WARNING = ('This workflow has not completed its local GPU qualification. It can fail or exceed available '
           'memory. Enabling it does not install components, accept model licences or mark a GPU test as passed. '
           'Review geometry and materials before keeping the result.')


def _key(profile_id, backend, view_mode):
    if (profile_id != 'game_asset_native' or backend not in ('trellis2', 'pixal3d')
            or view_mode not in ('single', 'multi') or view_mode == 'multi' and backend != 'pixal3d'):
        raise ValueError('Choose a supported experimental workflow and geometry backend.')
    return f'{profile_id}:{backend}:{view_mode}'


def _recipe(backend, view_mode):
    recipe = settings('game_asset_native', {'316': {'value': backend == 'trellis2'}}, view_mode=view_mode)
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _read(root, *, strict=False):
    path = Path(root) / 'config/native-workflow-opt-ins.json'
    try:
        if path.stat().st_size > 1024 * 1024:
            raise ValueError('Experimental choices exceed the metadata size limit.')
        value = json.loads(path.read_text(encoding='utf-8'))
        if isinstance(value, dict) and type(value.get('schema')) is int and value['schema'] == 1 and isinstance(value.get('choices'), dict):
            return value
    except FileNotFoundError:
        return {'schema': 1, 'choices': {}}
    except (OSError, ValueError):
        if strict:
            raise ValueError('Existing experimental choices are invalid and were preserved.') from None
    if strict:
        raise ValueError('Existing experimental choices are invalid and were preserved.')
    return {'schema': 1, 'choices': {}}


def opt_in_status(root, profile_id='game_asset_native', *, backend='pixal3d', view_mode='single'):
    key = _key(profile_id, backend, view_mode)
    record = _read(root)['choices'].get(key)
    enabled = (isinstance(record, dict) and record.get('enabled') is True
               and record.get('warning_version') == _WARNING_VERSION
               and record.get('recipe_sha256') == _recipe(backend, view_mode))
    # A recorded test is distinct from current component readiness. Reading it
    # here does not load a model or execute a GPU qualification.
    try:
        path = Path(root) / 'config/native-game-asset-verified.json'
        value = json.loads(path.read_text(encoding='utf-8')) if path.stat().st_size <= 1024 * 1024 else {}
        if not isinstance(value, dict):
            value = {}
        qualified = value.get(backend) is True
        if view_mode == 'multi':
            from native_game_profile import valid_multiview_qualification
            qualified = (value.get('pixal3d_multiview') is True
                         and valid_multiview_qualification(value.get('pixal3d_multiview_qualification')))
    except (OSError, ValueError):
        qualified = False
    return {'experimental_enabled': enabled, 'experimental_warning': WARNING, 'qualification_recorded': qualified,
            'experimental_scope': dict(profile_id=profile_id, backend=backend, view_mode=view_mode)}


def set_opt_in(root, profile_id, enabled, *, backend='pixal3d', view_mode='single'):
    key = _key(profile_id, backend, view_mode)
    if type(enabled) is not bool:
        raise ValueError('enabled must be a boolean.')
    root = Path(root).resolve()
    # This operation must never modify an installation through an alias.
    from installer.native_workflow_install_common import safe_path
    path = safe_path(root, 'config/native-workflow-opt-ins.json')
    with _LOCK:
        document = _read(root, strict=True)
        document['choices'][key] = dict(enabled=enabled, warning_version=_WARNING_VERSION,
                                       recipe_sha256=_recipe(backend, view_mode),
                                       updated_at=datetime.now(timezone.utc).isoformat())
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = safe_path(root, 'config/native-workflow-opt-ins.json.tmp')
        pending.write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
        pending.replace(path)
    return opt_in_status(root, profile_id, backend=backend, view_mode=view_mode)
