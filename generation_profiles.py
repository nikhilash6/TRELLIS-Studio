"""Persistent user recipes. Built-in recipes never come from the writable store."""
from pathlib import Path
import json
import time
import uuid
from generation_options import (DENSE_MASTER, DENSE_MASTER_NAME, FIGURE_MASTER, GENERATION_PRESETS, HUMANOID_EXPERIMENTAL,
                                PROFILE_ADVANCED, TRIANGLE_MIN, TRIANGLE_MAX, normalize_options,
                                resolve_texture_method, validate_create_master_finishing,
                                validate_post_refinement_texturing, validate_texture_method)
from native_workflow_options import schema as workflow_schema, settings as workflow_settings

DENSE_MASTER_DESCRIPTION = ('Keeps the complete decoded geometry and materials before finishing. '
                            'Adapts the working copy to the surface, with a default ceiling of 1.2 million triangles.')
DETAIL_STUDY = 'detail_study'
PROPS_PROFILE = 'high_detail'
STARTUP_PROFILE = 'high_detail_native'
CHARACTERS_PROFILE = 'high_detail_characters'
PIXAL_MULTIVIEW_PROFILE = 'high_detail_pixal3d_multiview'
GAME_MULTIVIEW_PROFILE = 'game_asset_pixal3d_multiview'
NATIVE_MULTIVIEW_PROFILES = {PIXAL_MULTIVIEW_PROFILE: 'high_detail_native', GAME_MULTIVIEW_PROFILE: 'game_asset_native'}
PIXAL_MULTIVIEW_SAMPLING_FIELDS = {
    'structure_steps', 'shape_steps', 'texture_steps',
    'structure_guidance', 'shape_guidance', 'texture_guidance',
}
MAX_CUSTOM_PROFILES = 100
COMFY_INPUT_FILES = tuple('workflow-input' + extension for extension in ('.png', '.jpg', '.webp'))
HI3D_COMFY_PROFILES = {
    f'hi3d_comfy_{resolution}': dict(
        name=f'High Detail · Hi3D {resolution}', label=f'Hi3D {resolution} · UltraTex 2K',
        description=('Hi3D workflow with editable graph settings. Defaults: TRELLIS.2 INT8 12/20/12, two surface remeshes, '
                     f'Hi3D INT8 {"512 → 1024" if resolution == 1024 else "512 → 1024 → 1536"}, '
                     'UVs and UltraTex 2K. Keeps the high-detail surface without triangle reduction. '
                     'Edit seeds, sampling and materials in the graph; save a personal recipe.'
                     + (' Experimental: higher memory use; review the result.' if resolution == 1536 else '')),
        resolution=resolution, target_faces=0, texture_size=2048, seed=None, texture_method='ultratex',
        fixed_recipe=False, experimental=resolution == 1536,
    ) for resolution in (1024, 1536)
}
HI3D_COMFY_PROFILES['hi3d_comfy_lowpoly_1024'] = dict(
    name='Hi3D 1024 - Low Poly', label='PixelArtistry 04 - Low Poly',
    description='Experimental Hi3D 1024, adjustable triangle target, normal bake and UltraTex on the reduced mesh.',
    resolution=1024, target_faces=12000, texture_size=2048, seed=None,
    texture_method='ultratex', fixed_recipe=False, experimental=True)
COMFY_PROFILES = {
    'game_asset_comfy': dict(name='Game Asset · ComfyUI', label='PixelArtistry Character 05',
        description='Pixal3D 1536, a 12,000 triangle target, and UltraTex 2K with baked normals.',
        resolution=1536, target_faces=12_000, texture_size=2048, seed=56, texture_method='ultratex'),
    'high_detail_comfy': dict(name='High Detail · ComfyUI', label='High Quality GGUF',
        description='TRELLIS.2 1024 cascade with two geometry passes, QuadDC and MeshLib, and TRELLIS.2 textures at 4K.',
        resolution=1024, target_faces=2_000_000, texture_size=4096, seed=12345, texture_method='trellis'),
    **HI3D_COMFY_PROFILES,
}
STANDALONE_PROFILES = {
    'game_asset_native': dict(name='Game Asset', label='Character workflow',
        description='A 12,000 triangle target with baked normals and multiview UltraTex materials.',
        resolution=1536, target_faces=12_000, texture_size=2048, seed=56, texture_method='ultratex'),
    'high_detail_native': dict(name='High Detail', label='High Quality GGUF',
        description='Two geometry passes with QuadDC and MeshLib. Uses UltraTex materials when available.',
        resolution=1024, target_faces=2_000_000, texture_size=4096, seed=12345, texture_method='trellis'),
}
WORKFLOW_PROFILES = {**COMFY_PROFILES, **STANDALONE_PROFILES}


def hi3d_workflow_settings(profile_id, overrides=None, *, saved=None):
    from hi3d_workflow_options import settings
    return settings(profile_id, overrides, saved=saved)


def hi3d_workflow_summary(profile_id, options=None):
    from hi3d_workflow_options import summary
    return {**summary(profile_id, hi3d_workflow_settings(profile_id, saved=options)), 'fixed_recipe': False}


def hi3d_workflow_descriptor(profile_id):
    from copy import deepcopy
    from hi3d_workflow_options import schema

    recipe = HI3D_COMFY_PROFILES[profile_id]
    graph = deepcopy(schema(profile_id))
    return dict(label=recipe['label'], resolution=recipe['resolution'], texture_size=2048,
                target_faces=recipe['target_faces'], advanced=graph['stages'], topology=graph['topology'],
                custom_profiles=True, fixed_recipe=False,
                preserve_full_geometry=not recipe['target_faces'], experimental=recipe['experimental'],
                recipe_note=('Adjust the LODTailor target before UVs and texturing.' if recipe['target_faces']
                             else 'Edit the graph settings and save a personal recipe. No triangle reduction.'))


# Internal compatibility for callers introduced with the first fixed presets.
fixed_workflow_options = hi3d_workflow_settings
fixed_workflow_summary = hi3d_workflow_summary
fixed_workflow_descriptor = hi3d_workflow_descriptor


def profile_options(overrides, steps):
    options = normalize_options(overrides, steps)
    options.pop('texture_seed')  # Every seed belongs to the object, not its recipe.
    return options


def workflow_descriptor(preset, *, view_mode='single'):
    recipe = STANDALONE_PROFILES[preset]
    return {**{field: recipe[field] for field in ('label', 'resolution', 'texture_size', 'target_faces')},
            'advanced': workflow_schema(preset, view_mode=view_mode)['stages'],
            **({'resolution': 1024} if view_mode == 'multi' else {})}


def builtin_profiles():
    # Retired recipes remain available to saved jobs and API callers.
    recipes = [
        ('game_d', 'Game - Default', dict(retired=True)),
        (PROPS_PROFILE, 'High Detail (Props)', dict(keep_finishing_source=True)),
        (FIGURE_MASTER, 'Figure Master', dict(keep_finishing_source=True,
            description='1024 cascade with 30 structure and 35 shape steps, one 1024 surface reconstruction and an 800,000 triangle ceiling.')),
        (HUMANOID_EXPERIMENTAL, 'Humanoid · Experimental', dict(retired=True,
            experimental=True, asset_type='humanoid', keep_finishing_source=True,
            description='Dense comparison master. Keeps the finishing source; review anatomy before reducing. No automatic local reconstruction or rig.')),
        (DENSE_MASTER, DENSE_MASTER_NAME, dict(retired=True, keep_finishing_source=True, description=DENSE_MASTER_DESCRIPTION)),
    ]
    profiles = []
    for key, name, flags in recipes:
        steps, triangles, texture_size = GENERATION_PRESETS[key]
        settings = dict(preset=key, resolution=1024, triangles=triangles, texture_size=texture_size,
                        remove_bg=True, multiview_texture_refinement=key == PROPS_PROFILE,
                        advanced=profile_options(PROFILE_ADVANCED[key], steps))
        if key == PROPS_PROFILE:
            settings['triangles'] = 300_000
            settings['advanced'].update(structure_steps=12, shape_steps=25, texture_steps=12,
                                        mesh_mode='remesh', remesh_resolution=1024)
        if key == FIGURE_MASTER:
            settings['texture_method'] = 'multiview'
            settings['multiview_texture_refinement'] = True
        profiles.append(dict(id=key, name=name, builtin=True, settings=settings, **flags))
    profiles.append(dict(id=DETAIL_STUDY, name='Detail Study', builtin=True, experimental=True, retired=True,
                         keep_finishing_source=True,
                         description='TRELLIS.2 12 / 24 / 12, Hi3D 1024 and a 4K texture pass after refinement.',
                         settings=dict(preset=DENSE_MASTER, resolution=1024, triangles=1_000_000, texture_size=4096,
                                       remove_bg=True, master_finishing='hi3d_1024', retexture_after_refinement=True,
                                       multiview_texture_refinement=False,
                                       advanced=profile_options({**PROFILE_ADVANCED[DENSE_MASTER],
                                           'structure_steps': 12, 'shape_steps': 24, 'texture_steps': 12,
                                           'texture_guidance': 1}, 12))))
    for key, recipe in STANDALONE_PROFILES.items():
        settings = dict(preset=key, resolution=recipe['resolution'], triangles=recipe['target_faces'],
                        texture_size=recipe['texture_size'], remove_bg=True, advanced={},
                        texture_method=recipe['texture_method'], multiview_texture_refinement=False)
        profiles.append(dict(id=key, name=recipe['name'], builtin=True, settings=settings,
                             description=recipe['description'], workflow=workflow_descriptor(key)))
    for key, recipe in HI3D_COMFY_PROFILES.items():
        options = hi3d_workflow_settings(key)
        profiles.append(dict(id=key, name=recipe['name'], builtin=True,
                             experimental=recipe['experimental'], description=recipe['description'],
                             settings=dict(preset=key, advanced={},
                                           multiview_texture_refinement=False, workflow_options=options,
                                           **hi3d_workflow_summary(key, options)),
                             workflow=hi3d_workflow_descriptor(key)))
    # A character recipe shares the existing High Detail worker. Object seeds
    # remain per generation, and the original High Detail/startup recipes stay intact.
    options = workflow_settings('high_detail_native', {
        '12': {'background_model': 'birefnet'},
        '25': {'texture_method': 'ultratex', 'ultratex_size': 4096, 'face_reference': True},
    })
    for stage in options.values():
        stage.pop('seed', None)
    profiles.append(dict(id=CHARACTERS_PROFILE, name='High Detail · Characters', builtin=True, retired=True,
                         settings=dict(preset='high_detail_native', resolution=1024, triangles=2_000_000,
                                       texture_size=4096, remove_bg=True, advanced={}, texture_method='ultratex',
                                       multiview_texture_refinement=False, workflow_options=options),
                         description='Character recipe with BiRefNet CPU background removal, UltraTex 4K materials '
                                     'and guarded reference facial colors. Source lighting may be retained; '
                                     'unclear or nonfrontal faces keep their generated materials. Review fine geometry and materials.',
                         workflow=workflow_descriptor('high_detail_native')))
    # This preset shares High Detail's finishing recipe and worker; only its
    # initial geometry and reference mode differ from the original profile.
    options = workflow_settings('high_detail_native', {
        '44': {'geometry_backend': 'pixal3d'},
        '25': {'texture_method': 'ultratex', 'ultratex_size': 2048},
    })
    for stage in options.values():
        stage.pop('seed', None)
    profiles.append(dict(id=PIXAL_MULTIVIEW_PROFILE, name='High Detail · Pixal3D Multi-view', builtin=True,
                         settings=dict(preset='high_detail_native', resolution=1024, triangles=2_000_000,
                                       texture_size=2048, remove_bg=True, advanced={}, texture_method='ultratex',
                                       multiview_texture_refinement=False, workflow_options=options, multiview_only=True),
                         description='Pixal3D geometry from matching views, High Detail refinement and UltraTex 2K materials.',
                         workflow=workflow_descriptor('high_detail_native')))
    options = workflow_settings('game_asset_native', {'316': {'value': False}}, view_mode='multi')
    for stage in options.values():
        stage.pop('seed', None)
    profiles.append(dict(id=GAME_MULTIVIEW_PROFILE, name='Game Asset · Pixal3D Multi-view', builtin=True,
                         settings=dict(preset='game_asset_native', resolution=1024, triangles=12_000,
                                       texture_size=2048, remove_bg=True, advanced={}, texture_method='ultratex',
                                       multiview_texture_refinement=False, workflow_options=options, multiview_only=True),
                         description='Experimental: Pixal3D geometry at 1024 from 2–4 views, QuadDC at 1024, WTiVo at 768 with 4 million proxy points, relative dense-donor voxels of 0.0015 and 768 px UltraTex views baked to 2K. Smaller grids and views, fewer proxy samples and coarser donor voxels may soften detail. Materials use the front image. Review the exported result.',
                         workflow=workflow_descriptor('game_asset_native', view_mode='multi')))
    return profiles


def validate_recipe(data):
    if not isinstance(data, dict) or set(data) != {'name', 'settings'}:
        raise ValueError('Profile name and settings are required.')
    name = data['name']
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 60 or any(ord(c) < 32 for c in name):
        raise ValueError('Choose a single-line name of 1–60 characters.')
    s = data['settings']
    if not isinstance(s, dict):
        raise ValueError('Incomplete or unknown profile settings.')
    preset = s.get('preset')
    if isinstance(preset, str) and preset in HI3D_COMFY_PROFILES:
        if set(s) != {'preset', 'workflow_options'} or not isinstance(s['workflow_options'], dict):
            raise ValueError('Choose only the settings from the Hi3D workflow graph.')
        return dict(name=name.strip(), settings=dict(preset=preset,
                    workflow_options=hi3d_workflow_settings(preset, s['workflow_options'])))
    if isinstance(preset, str) and preset in STANDALONE_PROFILES:
        if not {'preset', 'workflow_options'} <= set(s) <= {'preset', 'workflow_options', 'multiview_only'} or not isinstance(s['workflow_options'], dict):
            raise ValueError('Choose only the settings from the workflow graph.')
        multiview_only = s.get('multiview_only', False)
        if type(multiview_only) is not bool:
            raise ValueError('Multi-view mode must be true or false.')
        options = workflow_settings(preset, s['workflow_options'], view_mode='multi' if multiview_only else 'single')
        if multiview_only:
            from native_workflow_options import validate_multiview_options
            validate_multiview_options(preset, options)
        # Like standard profiles, native presets leave seeds to each generation.
        for stage in options.values():
            stage.pop('seed', None)
        recipe = dict(preset=preset, workflow_options=options)
        if multiview_only:
            recipe['multiview_only'] = True
        return dict(name=name.strip(), settings=recipe)
    keys = {'preset', 'resolution', 'triangles', 'texture_size', 'remove_bg', 'advanced'}
    optional = {'master_finishing', 'retexture_after_refinement', 'multiview_texture_refinement', 'texture_method',
                'pixal3d_multiview_sampling'}
    if not keys <= set(s) <= keys | optional:
        raise ValueError('Incomplete or unknown profile settings.')
    if not isinstance(s['preset'], str) or s['preset'] not in GENERATION_PRESETS:
        raise ValueError('Unknown base preset.')
    for key, choices in [('resolution', (512, 1024, 1536)), ('texture_size', (1024, 2048, 4096))]:
        if type(s[key]) is not int or s[key] not in choices:
            raise ValueError('Invalid resolution or texture size.')
    if type(s['triangles']) is not int or not TRIANGLE_MIN <= s['triangles'] <= TRIANGLE_MAX:
        raise ValueError(f'Target must be between {TRIANGLE_MIN:,} and {TRIANGLE_MAX:,} triangles.')
    if type(s['remove_bg']) is not bool:
        raise ValueError('Background removal must be true or false.')
    multiview_texture_refinement = s.get('multiview_texture_refinement', False)
    if type(multiview_texture_refinement) is not bool:
        raise ValueError('Multiview texture refinement must be true or false.')
    texture_method = resolve_texture_method(s.get('texture_method'),
        s.get('multiview_texture_refinement'))
    validate_texture_method(texture_method, texture_size=s['texture_size'])
    finishing = s.get('master_finishing')
    if finishing is not None and not isinstance(finishing, str):
        raise ValueError('Choose a supported master finishing method.')
    validate_create_master_finishing(finishing, preset=s['preset'], resolution=s['resolution'], triangles=s['triangles'])
    validate_post_refinement_texturing(s.get('retexture_after_refinement', False), preset=s['preset'],
                                       resolution=s['resolution'], master_finishing=finishing)
    s = dict(s, multiview_texture_refinement=multiview_texture_refinement,
             advanced=profile_options(s['advanced'], GENERATION_PRESETS[s['preset']][0]))
    if 'pixal3d_multiview_sampling' in s:
        sampling = s['pixal3d_multiview_sampling']
        if s['preset'] != PROPS_PROFILE or s['resolution'] != 1024:
            raise ValueError('Pixal3D Multi-view sampling requires a 1024 High Detail (Props) copy.')
        if not isinstance(sampling, dict) or set(sampling) - PIXAL_MULTIVIEW_SAMPLING_FIELDS:
            raise ValueError('Choose supported Pixal3D Multi-view sampling settings.')
        normalized = normalize_options(sampling)
        if any(key.endswith('_steps') and value == 0 for key, value in sampling.items()):
            raise ValueError('Choose at least one step for each customized Pixal3D sampling pass.')
        s['pixal3d_multiview_sampling'] = {key: normalized[key] for key in sampling}
    if 'texture_method' in s:
        s.update(texture_method=texture_method, multiview_texture_refinement=texture_method == 'multiview')
    return dict(name=name.strip(), settings=s)


class ProfileStore:
    def __init__(self, path):
        self.path = Path(path)

    def _read(self):
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding='utf-8'))
            if not isinstance(data, dict) or data.get('version') != 1 or not isinstance(data.get('profiles'), list):
                raise ValueError()
            seen = set()
            for p in data['profiles']:
                if not isinstance(p, dict) or not isinstance(p.get('id'), str) or not p['id'].startswith('user_') or p['id'] in seen:
                    raise ValueError()
                seen.add(p['id'])
                validate_recipe({k: p[k] for k in ('name', 'settings')})
            return data['profiles']
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            raise ValueError('The profile file is unreadable and has been preserved. Restore its backup before trying again.')

    def list(self):
        return builtin_profiles() + self._read()

    def save(self, data, identifier=None):
        recipe = validate_recipe(data)
        profiles = self._read()
        if identifier and not any(p['id'] == identifier for p in profiles):
            raise KeyError(identifier)
        if any(p['name'].casefold() == recipe['name'].casefold() and p['id'] != identifier
               for p in builtin_profiles() + profiles):
            raise ValueError('This profile name already exists.')
        if not identifier and len(profiles) >= MAX_CUSTOM_PROFILES:
            raise ValueError(f'The limit of {MAX_CUSTOM_PROFILES} custom profiles has been reached.')
        record = dict(recipe, id=identifier or 'user_' + uuid.uuid4().hex,
                      builtin=False, updated=time.time())
        profiles = [record if p['id'] == identifier else p for p in profiles] if identifier else profiles + [record]
        self._write(profiles)
        return record

    def delete(self, identifier):
        profiles = self._read()
        remaining = [profile for profile in profiles if profile['id'] != identifier]
        if len(remaining) == len(profiles):
            raise KeyError(identifier)
        self._write(remaining)

    def _write(self, profiles):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Keep one last-good store, and replace atomically. Never touch generations.
        if self.path.exists():
            self.path.with_suffix('.previous.json').write_bytes(self.path.read_bytes())
        temp = self.path.with_name(self.path.name + '.' + uuid.uuid4().hex + '.tmp')
        temp.write_text(json.dumps(dict(version=1, profiles=profiles), indent=2, ensure_ascii=False), encoding='utf-8')
        temp.replace(self.path)
