"""Read component health without inferring model consent or probing the GPU.

Runtime observations, historical install attempts and explicit licence receipts
are separate facts. This module uses only the standard library and small local
metadata; it never loads a model, installs a package or accepts terms on discovery.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


COMPONENTS = (
    ('workshop', 'Workshop', ()), ('animations', 'Standard animations', ()),
    ('trellis', 'TRELLIS.2 generation', ('dinov3',)),
    ('topos', 'TOPOS face refinement', ('dinov3',)),
    ('native-workflows', 'High Detail and Game Asset', ('dinov3', 'flux', 'meshlib')),
    ('pixal3d', 'PiXal3D', ('dinov3',)),
    ('hi3d', 'Hi3D refinement', ('hi3d',)),
    ('multiview-texture', 'Multiview texture refinement', ('multiview_texture',)),
    ('ultratex', 'UltraTex six-view preview', ('flux',)),
    ('unirig', 'UniRig', ()), ('kimodo', 'Kimodo', ('kimodo',)),
    ('unimate', 'UniMate', ('unimate',)),
)
COMPONENT_IDS = tuple(item[0] for item in COMPONENTS)
_LIMIT = 1024 * 1024


def _json(path):
    try:
        path = Path(path)
        if path.is_symlink() or path.stat().st_size > _LIMIT:
            return {}
        value = json.loads(path.read_text(encoding='utf-8-sig'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def read_install_receipt(root):
    value = _json(Path(root) / 'config/component-install.json')
    return value if value.get('schema') == 1 else {}


def _hash(path):
    path = Path(path)
    if path.is_symlink() or not 0 < path.stat().st_size <= _LIMIT:
        raise ValueError('The packaged terms are missing or exceed the metadata size limit.')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normal(value):
    return value.lower() if isinstance(value, str) else None


def _mapping(value):
    return value if isinstance(value, dict) else {}


def _terms(root):
    root = Path(root)
    policy = _json(root / 'installer/gpu-runtime-profiles.json')
    foundation = _json(root / 'installer/manifest.json')
    extracted = foundation.get('extracted_files', [])
    extracted = extracted if isinstance(extracted, list) else []
    dino = next((entry for entry in extracted if isinstance(entry, dict)
                 and entry.get('path') == 'engine/MODELS/dinov3/LICENSE.md'), {})
    native = _mapping(policy.get('native_workflows'))
    result = {
        'dinov3': dict(name='DINOv3 model agreement', path='licenses/DINOv3-LICENSE.md',
                       expected=dino.get('sha256'), keys=('dinov3',),
                       url='https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md'),
        'flux': dict(name='FLUX.2 Klein 9B non-commercial model terms',
                     path='licenses/FLUX.2-klein-base-9B-LICENSE.md',
                     expected=_mapping(policy.get('ultratex')).get('license_sha256'),
                     keys=('ultratex', 'native_workflows'),
                     url='https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/blob/8e4154e4c94c6eb08644d0761d404e1c28d325c2/LICENSE.md'),
        'meshlib': dict(name='MeshLib terms', expected=native.get('meshlib_license_revision'),
                        keys=('meshlib',), kind='revision',
                        url='https://github.com/MeshInspector/MeshLib/blob/' +
                            str(native.get('meshlib_license_revision', '')) + '/LICENSE'),
        'hi3d': dict(name='Hi3D, DINOv2 and CLIP model terms', path='licenses/Hi3D-1.0-LICENSE.md',
                     expected=_mapping(policy.get('hi3d')).get('license_sha256'), keys=('hi3d',),
                     url='https://github.com/visualbruno/ComfyUI-Hi3D/blob/03dea7e366ba951d7475f3f1c8a71596a87f913c/LICENSE'),
        'multiview_texture': dict(name='Stable Diffusion 2.1 and MV-Adapter model terms',
                                  path='licenses/Stable-Diffusion-2.1-OpenRAIL++-M.txt',
                                  expected=_mapping(policy.get('multiview_texture')).get('license_sha256'),
                                  keys=('multiview_texture',),
                                  url='https://huggingface.co/stabilityai/stable-diffusion-2-1/blob/main/LICENSE-MODEL'),
    }
    for identifier in ('kimodo', 'unimate'):
        manifest = root / ('installer/' + identifier + '-manifest.json')
        try:
            data = _json(manifest)
            urls = data.get('license_urls')
            url = urls[0] if isinstance(urls, list) and urls and isinstance(urls[0], str) else ''
            result[identifier] = dict(name=identifier.title() + ' model terms',
                                     path=manifest.relative_to(root).as_posix(), expected=_hash(manifest),
                                     keys=(identifier,), url=url)
        except (OSError, ValueError):
            result[identifier] = dict(name=identifier.title() + ' model terms', expected=None,
                                     keys=(identifier,), url='')
    return result


def license_state(root, identifiers, receipt=None):
    receipt = read_install_receipt(root) if receipt is None else receipt
    stored = receipt.get('licenses', {})
    stored = stored if isinstance(stored, dict) else {}
    terms, definitions = [], _terms(root)
    for identifier in identifiers:
        item = definitions[identifier]
        expected = _normal(item.get('expected'))
        pattern = r'[0-9a-f]{40}' if item.get('kind') == 'revision' else r'[0-9a-f]{64}'
        valid = isinstance(expected, str) and re.fullmatch(pattern, expected) is not None
        if valid and item.get('path'):
            try: valid = _hash(Path(root) / item['path']) == expected
            except (OSError, ValueError): valid = False
        values = [stored.get(key) for key in item['keys']]
        accepted = valid and any(_normal(value) == expected for value in values)
        known = any(value is not None for value in values)
        state = 'accepted' if accepted else 'invalid_terms' if not valid else 'changed' if known else 'unknown'
        terms.append(dict(id=identifier, name=item['name'], url=item['url'], expected=expected,
                          accepted=bool(accepted), status=state))
    accepted = all(item['accepted'] for item in terms) if terms else True
    status = ('not_required' if not terms else 'accepted' if accepted else
              'invalid_terms' if any(item['status'] == 'invalid_terms' for item in terms) else
              'changed' if any(item['status'] == 'changed' for item in terms) else 'unknown')
    return dict(required=bool(terms), accepted=accepted if status != 'unknown' else None,
                status=status, terms=terms, url=terms[0]['url'] if terms else '')


def read_component_health(root, component_id, observed_ready=None, observed_reason=''):
    entry = next((item for item in COMPONENTS if item[0] == component_id), None)
    if entry is None:
        raise ValueError('Unknown installation component.')
    if observed_ready is not None and type(observed_ready) is not bool:
        raise ValueError('Runtime readiness must be true, false or unknown.')
    receipt = read_install_receipt(root)
    attempts = receipt.get('components', {})
    record = attempts.get(component_id, {}) if isinstance(attempts, dict) else {}
    record = record if isinstance(record, dict) else {}
    recorded = record.get('status') if record.get('status') in ('ready', 'installing', 'failed', 'deferred') else 'unknown'
    reason = str(record.get('message') or '')[:1000]
    if observed_ready is True:
        status, reason = 'ready', ''
    elif observed_ready is False:
        status, reason = 'unavailable', observed_reason or 'The current component check did not pass.'
    else:
        status = 'unknown'
        reason = ('Last verification passed; check the current installation again.' if recorded == 'ready' else
                  reason or 'No current runtime check is available.')
    action = ('repair' if observed_ready is True or recorded == 'ready' else
              'resume' if recorded in ('failed', 'deferred', 'installing') else
              'install' if observed_ready is False else 'repair')
    return dict(id=component_id, name=entry[1], status=status, reason=reason,
                runtime_ready=observed_ready, recorded_status=recorded,
                reconciled=observed_ready is True and recorded != 'ready',
                checked_at=record.get('checked_at'), license=license_state(root, entry[2], receipt),
                actions=[action, 'review_licenses'] if entry[2] else [action])


def get_component_state(root, observations=None):
    observations = observations or {}
    result = []
    for identifier in COMPONENT_IDS:
        observation = _mapping(observations.get(identifier))
        result.append(read_component_health(root, identifier, observation.get('ready'), observation.get('reason', '')))
    return dict(schema=1, components=result)


def record_acceptance(root, identifier, *, accepted=False):
    """Record only an explicit caller acceptance of the verified current terms."""
    if accepted is not True:
        raise ValueError('An explicit acceptance is required; installed files are not consent.')
    root = Path(root).resolve(strict=True)
    definitions = _terms(root)
    if identifier not in definitions:
        raise ValueError('Unknown model agreement.')
    check = license_state(root, (identifier,))['terms'][0]
    if check['status'] == 'invalid_terms':
        raise ValueError('The packaged agreement does not match its pinned identity.')
    path = root / 'config/component-install.json'
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError('The consent receipt cannot be an alias.')
    existing = _json(path)
    if path.exists() and existing.get('schema') != 1:
        raise ValueError('The existing receipt is invalid and has been preserved.')
    receipt = existing or {'schema': 1}
    values = receipt.get('licenses', {})
    if not isinstance(values, dict):
        raise ValueError('The existing licence receipts are invalid and have been preserved.')
    values = dict(values)
    for key in definitions[identifier]['keys']:
        # A shared FLUX agreement need not fabricate another component install.
        values[key] = check['expected'].upper() if len(check['expected']) == 64 else check['expected']
    receipt['licenses'] = values
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix='.pending', mode='w', encoding='utf-8', delete=False) as stream:
            pending = Path(stream.name)
            json.dump(receipt, stream, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pending, path)
    finally:
        if pending is not None: pending.unlink(missing_ok=True)
    return check['expected']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--accept-license', choices=tuple(_terms(Path(__file__).resolve().parent)))
    args = parser.parse_args()
    if args.accept_license:
        record_acceptance(args.root, args.accept_license, accepted=True)
    else:
        print(json.dumps(get_component_state(args.root), ensure_ascii=True))
