"""Server validation and process transport for native Game Asset geometry controls."""

from contextlib import contextmanager
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import native_game_finish
import native_game_geometry
import native_pixal3d
from installer import install_native_game_geometry as provision
from installer import install_native_ultratex as texture_provision
from native_ultratex import dependencies as texture_dependencies
from native_workflow_options import GAME_ASSET_FINISHING, settings, summary


PROFILE = 'game_asset_native'


class NativeGeometryOptionsTests(unittest.TestCase):
    def test_changing_geometry_keeps_unedited_recipe_defaults(self):
        baseline = settings(PROFILE)
        self.assertEqual([baseline[stage]['steps'] for stage in ('3', '18', '23')], [12, 20, 12])
        self.assertEqual(baseline['312']['background'], '#000000')
        self.assertEqual(baseline['341']['normal_map_resolution'], 2048)
        defaults = dict(resolution=1536, triangles=12000, texture_size=2048, seed=56, remove_bg=True,
                        geometry_backend='pixal3d')
        initial = summary(PROFILE, baseline)
        self.assertEqual({key: initial[key] for key in defaults}, defaults)
        overrides = {'312': {'width': 768, 'height': 512, 'background': '#203040'},
                     '3': {'sampler_name': 'heun', 'scheduler': 'karras', 'denoise': .6},
                     '119': {'resolution': '64'}, '94': {'target_resolution': 1280},
                     '327': {'input_res': 768, 'final_res': 1024, 'proxy_points': 800_000},
                     '335': {'target_tris': 8_000}, '337': {'segmenter': 'adaptive', 'resolution': 0},
                     '338': {'crease_angle': 75},
                     '341': {'bake_normal_detail': False, 'material_base_color': '.8; .8; .8; 1'}}
        updated = settings(PROFILE, overrides)
        self.assertEqual(updated, {stage: {**values, **overrides.get(stage, {})} for stage, values in baseline.items()})
        self.assertEqual(summary(PROFILE, updated)['triangles'], 8000)

    def test_incompatible_geometry_controls_are_rejected_before_launch(self):
        cases = [
            ({'312': {'background': '#abc'}}, 'hex colour'),
            ({'3': {'sampler_name': 'sa_solver'}}, 'listed values'),
            ({'3': {'denoise': 0}}, 'outside the supported range'),
            ({'108': {'shift': 0}}, 'outside the supported range'),
            ({'94': {'target_resolution': 1300}}, 'multiple of 128'),
            ({'327': {'input_res': 8192, 'proxy_eps_scale': .25}}, 'proxy epsilon'),
            ({'327': {'proxy_points': 3}}, 'outside the supported range'),
            ({'341': {'material_base_color': '.1,1.1,0'}}, 'comma-separated values'),
            ({'341': {'load_output_images': False}}, 'fixed by this profile'),
        ]
        for overrides, message in cases:
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, message):
                settings(PROFILE, overrides)

    def test_worker_receives_the_validated_finishing_stages(self):
        options = settings(PROFILE, {'335': {'target_tris': 7500}, '338': {'crease_angle': 55},
                                     '341': {'bake_normal_detail': False}, '358': {'steps': 7}})
        with TemporaryDirectory(prefix='native-finishing-contract-') as folder:
            root = Path(folder).resolve()
            work = root / 'finishing'
            raw = root / 'decoded.npz'
            raw.touch()
            progress, quad_progress, wtivo_progress = [], [], []

            @contextmanager
            def process(command, *, cwd, **_):
                self.assertEqual(cwd, root)
                self.assertEqual(command[4:6], ['-X', 'utf8'])
                config = Path(command[command.index('--options') + 1])
                received = json.loads(config.read_text(encoding='utf-8'))
                self.assertEqual(received, {stage: options[stage] for stage in GAME_ASSET_FINISHING})
                work.mkdir()
                (work / 'summary.json').write_text('{"triangles": 7512}', encoding='utf-8')
                yield SimpleNamespace(stdout=[
                    'FINISH_PROGRESS Reconstructing the mesh with QuadDC\n',
                    'FINISH_QUAD_PROGRESS Filtering inner faces with QuadDC (1/3 batches complete)\n',
                    'FINISH_PROGRESS Closing the mesh with WTiVo\n',
                    'FINISH_WTIVO_PROGRESS WTiVo · Building tetrahedra · 0m 32s elapsed · 40m limit\n',
                    'FINISH_PROGRESS Preparing high- and low-poly meshes with LODTailor\n',
                ], wait=lambda: 0, poll=lambda: 0)

            with (patch.object(native_game_geometry, '_runtime', return_value={'python': Path(sys.executable)}),
                  patch.object(native_game_geometry.subprocess, 'Popen', side_effect=process)):
                surface, receipt = native_game_geometry.finish_geometry(
                    raw, work, progress.append, options=options, quad_progress=quad_progress.append,
                    wtivo_progress=wtivo_progress.append)
            self.assertEqual(surface, work / 'uv-bake/normal-ready.glb')
            self.assertEqual(receipt, {'triangles': 7512})
            self.assertEqual(progress, ['Reconstructing the mesh with QuadDC', 'Closing the mesh with WTiVo',
                                        'Preparing high- and low-poly meshes with LODTailor'])
            self.assertEqual(quad_progress, ['Filtering inner faces with QuadDC (1/3 batches complete)'])
            self.assertEqual(wtivo_progress, ['WTiVo · Building tetrahedra · 0m 32s elapsed · 40m limit'])
            self.assertEqual(sorted(path.name for path in root.iterdir()), ['decoded.npz', 'finishing'])

    def test_vertex_merge_preserves_the_baked_surface_for_ultratex(self):
        options = settings(PROFILE)
        cases = (
            (12_000, 12_000, 2, 2, False),
            (12_000, 12_000, 12_000, 11_998, False),
            (12_000, 11_998, 11_998, 11_998, True),
            (12_000, 12_000, 12_000, 12_000, True),
        )
        for baked_total, baked_usable, welded_total, welded_usable, keep_weld in cases:
            with self.subTest(welded_total=welded_total, welded_usable=welded_usable, keep_weld=keep_weld):
                with TemporaryDirectory(prefix='native-merge-') as folder:
                    work = Path(folder) / 'uv-bake'
                    low = {'vertices': [], 'faces': range(baked_total)}
                    baked = work / 'baked.glb'

                    def bake(*_args, **_kwargs):
                        baked.write_bytes(b'baked mesh, UVs and normal map')
                        return baked, {'warnings': ['Bake warning']}

                    def weld(_toolkit, source, output, **_kwargs):
                        self.assertEqual(source, baked)
                        output.write_bytes(b'welded mesh')

                    reports = [dict(triangles=baked_total, surface_triangles=baked_usable, normal_size=2048),
                               dict(triangles=welded_total, surface_triangles=welded_usable, normal_size=2048)]
                    with (patch.object(native_game_finish, '_step', side_effect=lambda node, *_: options[node]),
                          patch.object(native_game_finish, 'write_character_glb'),
                          patch.object(native_game_finish, 'unwrap_character_uv', return_value=low),
                          patch.object(native_game_finish, 'bake_normal_atlas', side_effect=bake),
                          patch.object(native_game_finish, 'texture_safe_merge', side_effect=weld),
                          patch.object(native_game_finish, '_normal_ready_model', side_effect=reports),
                          patch('builtins.print')):
                        model, receipt = native_game_finish.finish_reduced_character(
                            None, None, None, work, donor=low, low=low, device='cpu')

                    self.assertEqual(model, work / 'normal-ready.glb')
                    self.assertEqual(model.read_bytes(), b'welded mesh' if keep_weld else b'baked mesh, UVs and normal map')
                    self.assertEqual(receipt['triangles'], welded_total if keep_weld else baked_total)
                    self.assertEqual(receipt['welded_triangles'], welded_total)
                    self.assertEqual(receipt['warnings'][0], 'Bake warning')
                    self.assertEqual(len(receipt['warnings']), 1 if keep_weld else 2)

    def test_quad_filter_reports_completed_batches_and_remaining_time(self):
        with TemporaryDirectory(prefix='native-quad-progress-') as folder:
            source = Path(folder) / 'remeshing.py'
            source.write_text(QuadSparseLifetimeTests.FIXTURE, encoding='utf-8')
            events = []
            remeshing, points, state = QuadSparseLifetimeTests.environment(self, progress_events=events)
            reconstruct = native_game_finish._quad_reconstruction_with_progress(remeshing, source, events.append)
            with patch.object(native_game_finish.time, 'perf_counter', side_effect=[10, 14, 18]):
                self.assertEqual(reconstruct(points), [1, 2, 3, 4, 5])
            self.assertEqual(events, [
                'Filtering inner faces with QuadDC (0/3 batches complete)',
                'synchronized', (1, 2), 'synchronized',
                'Filtering inner faces with QuadDC (1/3 batches complete, about 6 s remaining)',
                (3, 4), 'synchronized',
                'Filtering inner faces with QuadDC (2/3 batches complete, about 2 s remaining)',
                (5,), 'synchronized',
                'Filtering inner faces with QuadDC (3/3 batches complete)',
            ])
            self.assertEqual(state['flushes'], 2)

    def test_mask_worker_needs_only_birefnet_and_runs_offline_on_cpu(self):
        with TemporaryDirectory(prefix='native-mask-contract-') as folder:
            root = Path(folder).resolve()
            python, image = root / 'python.exe', root / 'reference.png'
            python.touch()
            image.touch()
            weights = root / 'weights'
            checkpoint = weights / native_pixal3d.BIREFNET
            checkpoint.parent.mkdir(parents=True)
            checkpoint.touch()
            source = root / 'birefnet'
            source.mkdir()
            (source / 'birefnet.py').touch()
            config = root / 'config.json'
            config.write_text(json.dumps(dict(python=python.name, weights=weights.name, birefnet=source.name,
                                              dependencies=[])), encoding='utf-8')

            popen = subprocess.Popen
            def run(command, *, cwd, env, **options):
                self.assertEqual(command[0], str(python))
                self.assertEqual(command[-3], str(image))
                self.assertEqual(command[-1], '--mask-only')
                self.assertEqual(env['HF_HUB_OFFLINE'], '1')
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '-1')
                scratch = Path(command[-2])
                self.assertEqual(scratch.parent, Path(cwd).resolve())
                script = "import pathlib, sys; pathlib.Path(sys.argv[1]).write_bytes(b'mask fixture')"
                return popen([sys.executable, '-c', script, str(scratch)], cwd=cwd, env=env, **options)

            with (patch.object(native_pixal3d, 'CONFIG', config),
                  patch.object(native_pixal3d.subprocess, 'Popen', side_effect=run)):
                self.assertTrue(native_pixal3d.texture_mask_status()['available'])
                self.assertFalse(native_pixal3d.runtime_status()['available'])
                path = native_pixal3d.prepare_texture_mask(image, root / 'work/foreground.npy')
            self.assertEqual(path.read_bytes(), b'mask fixture')
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_background_mask_is_stopped_if_geometry_fails_and_preserves_existing_output(self):
        popen = subprocess.Popen
        with TemporaryDirectory() as directory:
            root = Path(directory)
            image, mask = root / 'ref.png', root / 'existing.npy'
            image.touch()
            mask.write_bytes(b'previous mask')
            children = []
            def launch(_command, **options):
                process = popen([sys.executable, '-c', 'import time; time.sleep(60)'], **options)
                children.append(process)
                return process
            with (patch.object(native_pixal3d, '_config', return_value={'python': sys.executable}),
                  patch.object(native_pixal3d.subprocess, 'Popen', side_effect=launch)):
                with self.assertRaisesRegex(ValueError, 'geometry failed'):
                    with native_pixal3d.pending_texture_mask(image, mask) as pending:
                        self.assertIsNone(children[0].poll())
                        self.assertFalse(pending.done())
                        raise ValueError('geometry failed')
                self.assertIsNotNone(children[0].poll())
                with self.assertRaisesRegex(RuntimeError, 'foreground preparation failed'):
                    pending.result()
            self.assertEqual(mask.read_bytes(), b'previous mask')
            self.assertEqual(set(root.iterdir()), {image, mask})


class QuadSparseLifetimeTests(unittest.TestCase):
    FIXTURE = '''def reconstruct_mesh_dc_quad(points):
    device, chunk_size = "cuda:0", 2
    coords, bvh = points, None
    pbar = progress_bar
    base_res, resolution, scale, center, eps, cell = 1, 2, 1., 0., 0., 1.
    def chunked_udf(bvh, pts):
        return udf(pts)
    def chunked_sdf_raystab(pts):
        N = len(pts)
        result = []
        for i in range(0, N, chunk_size):
            result.extend(query(pts[i:i + chunk_size]))
        return result
    while True:
        pts = ((coords.float() + 0.5) / base_res - 0.5) * scale + center
        dist = chunked_udf(bvh, pts)
        coords = coords[torch.abs(dist - eps) < 0.87 * cell + eps * 0.5]
        if base_res >= resolution:
            break
        base_res *= 2
        coords = expand(coords)
    pbar.close()
    print('Dual Contouring ...')
    Nvox = coords.shape[0]
    hashmap_vox = _init_hashmap(resolution, 2 * Nvox, device)
    grid_verts = vertex_grid(coords)
    pts_vert = (grid_verts.float() / resolution - 0.5) * scale + center
    dist_vert = chunked_udf(bvh, pts_vert)
    hashmap_vert = _init_hashmap(resolution + 1, 2 * Nvox, device)
    before_dc(coords)
    quad_list, dir_list = [], []
    nz = torch.nonzero(intersected)
    for i in range(0, nz.shape[0], chunk_size):
        c = nz[i:i + chunk_size]
        v_idx, a_idx = c[:, 0], c[:, 1]
        lookup, mask = topology_values(c)
        if mask.any():
            quad_list.append(lookup[mask])
            dir_list.append(intersected[v_idx[mask], a_idx[mask]])
    if not quad_list:
        return (torch.zeros((0, 3), device=device), torch.zeros((0, 3), device=device, dtype=torch.int32))
    quad_indices = torch.cat(quad_list, dim=0)
    intersected_dir = torch.cat(dir_list, dim=0).int()
    before_reindex(quad_indices, intersected_dir)
    return chunked_sdf_raystab(points)
'''

    @staticmethod
    def environment(case, rows=5, progress_events=None, expect_cleanup=True):
        state=dict(flushes=0, events=[], udf_shapes=[], cat_values=[], reindexed=False,
                   grid=[], vertex=[], distances=[], topology=[], chunks=[])

        class Buffer:
            def __init__(self,value,shape,group):
                self.value,self.shape,self.group=value,shape,group
                state[group].append(weakref.ref(self))
            def __add__(self,value):return Buffer(self.value+value,self.shape,self.group)
            def __sub__(self,value):return Buffer(self.value-value,self.shape,self.group)
            def __mul__(self,value):return Buffer(self.value*value,self.shape,self.group)
            def __truediv__(self,value):return Buffer(self.value/value,self.shape,self.group)

        class Coordinates:
            def __init__(self,values,group='grid'):self.values,self.group=values,group
            def __len__(self):return len(self.values)
            @property
            def shape(self):return (len(self),3)
            def __getitem__(self,key):
                if isinstance(key,bool):
                    case.assertTrue(key);return Coordinates(self.values[:],self.group)
                return self.values[key]
            def float(self):return Buffer(1.,self.shape,self.group)

        class Rows:
            def __init__(self,values,parent=None):
                self.values,self.parent=values,parent;state['topology'].append(weakref.ref(self))
            @property
            def shape(self):return (len(self.values),2)
            def __getitem__(self,key):
                if isinstance(key,slice):return Rows(self.values[key],self)
                return Column(self,key[1])

        class Column:
            def __init__(self,parent,index):
                self.parent,self.index=parent,index;state['topology'].append(weakref.ref(self))
            def __getitem__(self,mask):return [row[self.index] for row in self.parent.values]

        class Chunk:
            def __init__(self,values):self.values=values;state['chunks'].append(weakref.ref(self))

        class Joined:
            def __init__(self,values):self.values=values
            def int(self):return self

        class Mask:
            def any(self):return True

        class Lookup:
            def __init__(self,count):self.count=count
            def __getitem__(self,mask):return Chunk([[0,1,2,3] for _ in range(self.count)])

        class Intersected:
            def __getitem__(self,key):return Chunk([1 for _ in key[0]])

        def dead(group):return all(ref() is None for ref in state[group])
        def udf(points):
            state['udf_shapes'].append(points.shape)
            return Buffer(.1,(points.shape[0],),'distances' if points.group=='vertex' else 'grid')
        def expand(coords):
            if expect_cleanup:case.assertTrue(dead('grid'));case.assertEqual(state['flushes'],0)
            state['events'].append('expand');return Coordinates(coords.values[:])
        def hashmap(*_):
            if expect_cleanup:case.assertEqual(state['flushes'],1);case.assertTrue(dead('grid'))
            state['events'].append('hashmap')
        def before_dc(coords):
            if expect_cleanup:
                case.assertTrue(dead('vertex'))
                case.assertTrue(any(ref() is not None for ref in state['distances']))
            state['events'].append('dc')
        def flush():
            case.assertLess(state['flushes'],2);case.assertTrue(dead('grid'))
            if state['flushes']:
                case.assertTrue(dead('vertex'));case.assertTrue(dead('topology'))
                case.assertTrue(any(ref() is not None for ref in state['distances']))
            state['flushes']+=1;state['events'].append('flush')
        def cat(chunks,dim):
            if expect_cleanup:
                case.assertEqual(state['flushes'],2);case.assertTrue(dead('vertex'));case.assertTrue(dead('topology'))
            case.assertEqual(dim,0)
            values=[copy.deepcopy(value) for chunk in chunks for value in chunk.values]
            state['cat_values'].append(values);state['events'].append('cat');return Joined(values)
        def before_reindex(*_):
            if expect_cleanup:case.assertTrue(dead('chunks'));case.assertTrue(dead('topology'))
            state['events'].append('reindex');state['reindexed']=True
        def query(points):
            if progress_events is not None:progress_events.append(tuple(points))
            return points
        def synchronize(device):
            case.assertEqual(device,'cuda:0')
            if progress_events is None:case.fail('Unexpected synchronization without progress.')
            progress_events.append('synchronized')
        remeshing=SimpleNamespace(udf=udf,expand=expand,_init_hashmap=hashmap,before_dc=before_dc,
            vertex_grid=lambda coords:Coordinates(coords.values[:],'vertex'),
            topology_values=lambda c:(Lookup(len(c.values)),Mask()),
            intersected=Intersected(),before_reindex=before_reindex,query=query,
            progress_bar=SimpleNamespace(close=lambda:state['events'].append('close')),print=lambda *_:None,
            torch=SimpleNamespace(abs=lambda value:abs(value.value),int32='int32',
                nonzero=lambda _:Rows([[i,0] for i in range(rows)]),cat=cat,zeros=lambda *_args,**_kwargs:[],
                cuda=SimpleNamespace(synchronize=synchronize,empty_cache=flush)))
        return remeshing,Coordinates([1,2,3,4,5]),state

    def test_temporary_storage_retires_at_both_boundaries_and_before_reindex(self):
        with TemporaryDirectory(prefix='quad-sparse-lifetime-') as directory:
            source=Path(directory)/'remeshing.py';source.write_text(self.FIXTURE,encoding='utf-8')
            original=source.read_bytes()
            remeshing,points,state=self.environment(self)
            reconstruct=native_game_finish._quad_reconstruction_with_progress(remeshing,source,None)
            self.assertEqual(reconstruct(points),[1,2,3,4,5])
            self.assertEqual(state['flushes'],2)
            self.assertEqual(state['events'],['expand','close','flush','hashmap','hashmap','dc','flush','cat','cat','reindex'])
            self.assertTrue(state['reindexed'])
            self.assertTrue(all(ref() is None for group in ('grid','vertex','distances','topology','chunks') for ref in state[group]))
            self.assertEqual(source.read_bytes(),original)

    def test_empty_topology_has_no_unbound_alias_and_preserves_original_results(self):
        for rows in (0,5):
            with self.subTest(rows=rows),TemporaryDirectory(prefix='quad-topology-result-') as directory:
                source=Path(directory)/'remeshing.py';source.write_text(self.FIXTURE,encoding='utf-8')
                baseline,old_points,old_state=self.environment(self,rows=rows,expect_cleanup=False)
                namespace=vars(baseline).copy();exec(compile(self.FIXTURE,str(source),'exec'),namespace)
                expected=namespace['reconstruct_mesh_dc_quad'](old_points)
                runtime,points,state=self.environment(self,rows=rows)
                actual=native_game_finish._quad_reconstruction_with_progress(runtime,source,None)(points)
                self.assertEqual(actual,expected)
                self.assertEqual(state['udf_shapes'],old_state['udf_shapes'])
                self.assertEqual(state['cat_values'],old_state['cat_values'])
                self.assertEqual(state['flushes'],2)
                self.assertEqual(state['reindexed'],rows>0)

    def test_cleanup_ast_preserves_all_math_calls_shapes_and_loop_settings(self):
        captured=[];pins=copy.deepcopy(native_game_finish.QUAD_WHEEL);compile_original=compile
        def capture(tree,*args,**kwargs):
            if isinstance(tree,ast.Module):captured.append(copy.deepcopy(tree))
            return compile_original(tree,*args,**kwargs)
        with TemporaryDirectory(prefix='quad-sparse-ast-') as directory:
            source=Path(directory)/'remeshing.py';source.write_text(self.FIXTURE,encoding='utf-8')
            with patch.object(native_game_finish,'compile',side_effect=capture,create=True):
                native_game_finish._quad_reconstruction_with_progress(SimpleNamespace(),source,None)
        self.assertEqual(len(captured),1)
        deleted=[];flushes=[];flush=ast.parse('torch.cuda.empty_cache()').body[0]
        class Strip(ast.NodeTransformer):
            def visit_Delete(self,node):deleted.append(tuple(item.id for item in node.targets));return None
            def visit_Expr(self,node):
                if ast.dump(node)==ast.dump(flush):flushes.append(node);return None
                return self.generic_visit(node)
        rewritten=Strip().visit(copy.deepcopy(captured[0])).body[0]
        self.assertCountEqual(deleted,[('pts','dist'),('pts_vert',),('c','v_idx','a_idx'),('nz',),('quad_list','dir_list')])
        self.assertEqual(len(flushes),2)
        for loop in ast.walk(captured[0]):
            if isinstance(loop,(ast.For,ast.While)):
                self.assertFalse(any(ast.dump(node)==ast.dump(flush) for node in ast.walk(loop)))
        self.assertEqual(ast.dump(rewritten),ast.dump(ast.parse(self.FIXTURE).body[0]))
        self.assertEqual(native_game_finish.QUAD_WHEEL,pins)

    def test_missing_changed_or_ambiguous_lifetime_anchors_are_rejected(self):
        anchor='        coords = coords[torch.abs(dist - eps) < 0.87 * cell + eps * 0.5]\n'
        triple=('        pts = ((coords.float() + 0.5) / base_res - 0.5) * scale + center\n'
                '        dist = chunked_udf(bvh, pts)\n'+anchor)
        close='    pbar.close()\n'
        pair=('    pts_vert = (grid_verts.float() / resolution - 0.5) * scale + center\n'
              '    dist_vert = chunked_udf(bvh, pts_vert)\n')
        cases={
            'missing_points':self.FIXTURE.replace('        pts = ','        unused = ',1),
            'missing_distance':self.FIXTURE.replace('        dist = ','        other = ',1),
            'changed_formula':self.FIXTURE.replace('0.87 * cell','0.86 * cell'),
            'duplicate_sparse':self.FIXTURE.replace(triple,triple+triple),
            'duplicate_filter':self.FIXTURE.replace(anchor,anchor+anchor),
            'missing_close':self.FIXTURE.replace(close,''),
            'duplicate_close':self.FIXTURE.replace(close,close+close),
            'preexisting_flush':self.FIXTURE.replace('    before_dc(coords)','    torch.cuda.empty_cache()\n    before_dc(coords)'),
            'missing_vertex_query':self.FIXTURE.replace(pair,''),
            'duplicate_vertex_query':self.FIXTURE.replace(pair,pair+pair),
            'changed_vertex_query':self.FIXTURE.replace('dist_vert = chunked_udf(bvh, pts_vert)','dist_vert = udf(pts_vert)'),
            'changed_nonzero_owner':self.FIXTURE.replace('nz = torch.nonzero(intersected)','nz = intersected'),
            'changed_topology_range':self.FIXTURE.replace('range(0, nz.shape[0], chunk_size)','range(1, nz.shape[0], chunk_size)'),
            'changed_topology_alias':self.FIXTURE.replace('c = nz[i:i + chunk_size]','c = nz[i:]'),
            'changed_topology_tail':self.FIXTURE.replace('quad_list.append(lookup[mask])','quad_list.append(lookup)'),
            'duplicate_concat':self.FIXTURE.replace('    quad_indices = torch.cat(quad_list, dim=0)\n','    quad_indices = torch.cat(quad_list, dim=0)\n'*2),
            'missing_empty_guard':self.FIXTURE.replace('    if not quad_list:\n        return (torch.zeros((0, 3), device=device), torch.zeros((0, 3), device=device, dtype=torch.int32))\n',''),
        }
        with TemporaryDirectory(prefix='quad-lifetime-anchors-') as directory:
            source=Path(directory)/'remeshing.py'
            for label,content in cases.items():
                with self.subTest(label=label):
                    source.write_text(content,encoding='utf-8')
                    with self.assertRaisesRegex(ValueError,'verified QuadDC'):
                        native_game_finish._quad_reconstruction_with_progress(SimpleNamespace(),source,None)

    def test_wrapper_enables_cleanup_even_without_progress_or_inner_filtering(self):
        tree=ast.parse(Path(native_game_finish.__file__).read_text(encoding='utf-8'))
        wrapper=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='reconstruct_quad')
        assignments=[node for node in wrapper.body if isinstance(node,ast.Assign)
            and isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name)
            and node.value.func.id=='_quad_reconstruction_with_progress']
        self.assertEqual(len(assignments),1)
        self.assertEqual(ast.dump(assignments[0].value.args[-1]),
                         ast.dump(ast.parse("quad_progress if recipe['remove_inner_faces'] else None",mode='eval').body))


class NativeGameSetupTests(unittest.TestCase):
    @staticmethod
    def package(target, name, version):
        info = target / f'{name}-{version}.dist-info'
        info.mkdir(parents=True)
        (info / 'METADATA').write_text(f'Name: {name}\nVersion: {version}\n', encoding='utf-8')

    def test_ultratex_reuses_the_qualified_split_overlay(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            packages = root / texture_dependencies.GEOMETRY
            base, support = packages / 'deps', packages / 'support-deps'
            self.package(base, 'scipy', '1.18.1')
            self.package(support, 'scipy', '1.15.3')
            self.package(base, 'pillow', '13.0.0')
            provision.write_json(root, provision.SHAPE_CONFIG, {'dependencies': [str(base), str(support)]})
            lock = root / texture_dependencies.LOCK
            lock.parent.mkdir()
            lock.write_text('scipy==1.15.3\npillow==13.0.0\n', encoding='utf-8')
            with patch.object(texture_provision, 'install_packages') as install:
                texture_provision._install_dependencies(root)
            install.assert_not_called()
            self.assertEqual(texture_dependencies.dependency_paths(root), (support, base))

    def test_ultratex_setup_installs_only_missing_pins_with_merged_geometry(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            merged = root / texture_dependencies.GEOMETRY / 'studio-deps'
            self.package(merged, 'scipy', '1.15.3')
            self.package(root / texture_dependencies.PYTHON_SITE, 'sympy', '1.14.0')
            provision.write_json(root, provision.SHAPE_CONFIG, {'dependencies': [str(merged)]})
            lock = root / texture_dependencies.LOCK
            lock.parent.mkdir()
            missing = 'gguf==0.19.0 --hash=sha256:' + 'a' * 64
            lock.write_text(f'scipy==1.15.3\nsympy==1.14.0\n{missing}\n', encoding='utf-8')

            def install(location, python, target, requirements):
                self.assertEqual(location, root)
                self.assertEqual(target, texture_dependencies.EXTRA)
                self.assertEqual(requirements.read_text(encoding='utf-8'), missing + '\n')
                self.package(root / target, 'gguf', '0.19.0')

            with patch.object(texture_provision, 'install_packages', side_effect=install) as helper:
                texture_provision._install_dependencies(root)
            helper.assert_called_once()
            self.assertEqual(texture_dependencies.dependency_paths(root), (root / texture_dependencies.EXTRA, merged))

    def test_ultratex_finds_the_compiler_in_the_imported_triton_package(self):
        with TemporaryDirectory() as folder:
            package = Path(folder).resolve() / 'shared-deps/triton'
            compiler = package / 'runtime/tcc/tcc.exe'
            compiler.parent.mkdir(parents=True)
            compiler.touch()
            with patch.dict(sys.modules, {'triton': SimpleNamespace(__file__=str(package / '__init__.py'))}):
                self.assertEqual(texture_dependencies.triton_compiler(), compiler)

    def test_public_recipe_matches_the_qualified_windows_recipe(self):
        source = provision.HERE.parent / 'comfy_workflows/game-asset-character-05.json'
        windows = source.read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        self.assertEqual(hashlib.sha256(windows).hexdigest(), provision.RECIPE_SHA256)
        spec = provision._manifest()
        self.assertEqual({item['path'] for item in spec['weights']}, {
            *native_pixal3d.CHECKPOINTS.values(), native_pixal3d.SHAPE_VAE,
            native_pixal3d.VISION, native_pixal3d.BIREFNET, native_pixal3d.MOGE,
        })
        self.assertIn('comfy/ldm/trellis2/model.py', {entry['path'] for entry in spec['operators']})
        self.assertTrue(all(entry['url'].startswith('https://raw.githubusercontent.com/')
                            for entry in spec['operators']))

    def test_managed_repair_reinstalls_missing_components_before_receipt(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            python = root / provision.RUNTIME_PATH
            python.parent.mkdir(parents=True)
            python.touch()
            for path, settings in provision._configurations().items():
                provision.write_json(root, path, settings)
            backends = dict.fromkeys(provision.ENGINES, True)
            with (patch.object(provision, 'verify', side_effect=[FileNotFoundError(), backends]),
                  patch.object(provision, '_install_operators') as operators,
                  patch.object(provision, '_install_vision') as vision,
                  patch.object(provision, '_install_wheels') as wheels,
                  patch.object(provision, '_install_blender'),
                  patch.object(provision, '_install_wtivo')):
                self.assertEqual(provision.install(root), backends)
            operators.assert_called_once()
            vision.assert_called_once()
            wheels.assert_called_once()
            self.assertEqual(json.loads((root / provision.SHAPE_RECEIPT).read_text()), backends)

    def test_game_blender_preserves_supported_configuration_and_falls_back(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            custom = root / 'custom/blender.exe'
            bundled = root / provision.BLENDER / 'blender.exe'
            for path in (custom, bundled):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            with (patch.object(native_game_geometry, 'ROOT', root),
                  patch('studio_import.find_blender', return_value=custom),
                  patch.object(native_game_geometry, '_supports_blender', return_value=True) as check):
                self.assertEqual(native_game_geometry.find_game_blender(), custom)
                check.side_effect = lambda candidate, _: candidate == bundled
                self.assertEqual(native_game_geometry.find_game_blender(), bundled)


if __name__ == '__main__':
    unittest.main()
