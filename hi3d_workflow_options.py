"""Validated editable parameters and topology for the actual Hi3D recipes."""
from functools import lru_cache
import copy
import json
from pathlib import Path
import re

from native_workflow_options import _value
from native_ultratex.options import validate_texture_options

ROOT = Path(__file__).resolve().parent
LOW_POLY = 'hi3d_comfy_lowpoly_1024'
PROFILES = {'hi3d_comfy_1024': 1024, 'hi3d_comfy_1536': 1536, LOW_POLY: 1024}


@lru_cache(maxsize=3)
def schema(profile_id):
    if profile_id not in PROFILES:
        raise ValueError('Choose an available Hi3D profile.')
    return json.loads((ROOT / 'native_workflows' / (profile_id + '.json')).read_text(encoding='utf-8'))


def settings(profile_id, overrides=None, *, saved=None):
    """Merge defaults, a saved recipe, and explicit edits without altering links."""
    stages = schema(profile_id)['stages']
    known = {stage['id'] for stage in stages}
    for candidate in (overrides, saved):
        if candidate is not None and (not isinstance(candidate, dict) or candidate.keys() - known):
            raise ValueError('Unknown Hi3D workflow stage.')
    result = {}
    for stage in stages:
        fields = stage['fields']
        names = {field['name'] for field in fields}
        given, previous = (overrides or {}).get(stage['id'], {}), (saved or {}).get(stage['id'], {})
        if any(not isinstance(value, dict) or value.keys() - names for value in (given, previous)):
            raise ValueError('Unknown option in ' + stage['title'] + '.')
        result[stage['id']] = {field['name']: _value(field,
            given.get(field['name'], previous.get(field['name'], field['default']))) for field in fields}
    for identifier in ('5', '39'):
        crop = result[identifier]
        if not re.fullmatch(r'#[a-fA-F0-9]{6}', crop['background']):
            raise ValueError('Reference background must be a six-digit RGB hex colour.')
        if crop['width'] % 8 or crop['height'] % 8:
            raise ValueError('Reference crop dimensions must be multiples of eight.')
    for identifier in ('20', '26'):
        interval = result[identifier]
        if interval['start_percent'] > interval['end_percent']:
            raise ValueError('The guidance interval start must not follow its end.')
    for identifier in ('24', '29', '31'):
        if result[identifier]['denoise'] <= 0:
            raise ValueError('Use positive denoising strength for geometry sampling.')
    validate_texture_options(result)
    if len({result['375']['normal_view_resolution'], result['358']['view_resolution'],
            result['364']['view_resolution']}) != 1:
        raise ValueError('Use the same view resolution for texture preparation, color and material views.')
    if result['374']['atlas_size'] != result['377']['texture_size']:
        raise ValueError('Use the same atlas size for UV preparation and texture baking.')
    if profile_id == LOW_POLY and result['341']['normal_map_resolution'] != result['377']['texture_size']:
        raise ValueError('Use the same size for the low-poly normal map and texture atlas.')
    return result


def summary(profile_id, options=None):
    effective = settings(profile_id, options)
    return dict(resolution=PROFILES[profile_id], geometry_resolution=PROFILES[profile_id],
                triangles=effective.get('335', {}).get('target_tris', 0), texture_size=effective['377']['texture_size'], texture_method='ultratex',
                seed=int(effective['24']['seed']),
                geometry_backend='trellis2_int8_hi3d' if effective['7']['value'] else 'pixal3d_int8_hi3d',
                remove_bg=True)


def apply(profile_id, prompt, options=None):
    """Change only validated scalar values on a copy of the upstream graph."""
    effective = settings(profile_id, options)
    graph = copy.deepcopy(prompt)
    fields = {stage['id']: {field['name']: field for field in stage['fields']}
              for stage in schema(profile_id)['stages']}
    for identifier, values in effective.items():
        for name, value in values.items():
            if fields[identifier][name]['kind'] == 'large_integer':
                value = int(value)
            graph[identifier]['inputs'][name] = value
    return graph
