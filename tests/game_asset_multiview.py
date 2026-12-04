"""Game Asset multi-view defaults, finishing orchestration, API persistence and retries on CPU."""

from contextlib import contextmanager
from functools import partial
from importlib.util import find_spec
import io
import copy
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import native_game_profile as native
from generation_profiles import GAME_MULTIVIEW_PROFILE, PIXAL_MULTIVIEW_PROFILE, ProfileStore, builtin_profiles
from native_workflow_options import schema, settings, summary, validate_multiview_options

MULTIVIEW_DEFAULTS = {'325': {'resolution':1024}, '327': {'input_res':768,'final_res':768,'proxy_points':4_000_000},
                      '328': {'relative_voxel_size':0.0015},
                      '358': {'view_resolution':768}, '364': {'view_resolution':768}}


def assert_multiview_defaults(case, options):
    for stage, values in MULTIVIEW_DEFAULTS.items():
        for field, value in values.items():case.assertEqual(options[stage][field], value, (stage,field))


def recipe_hash(options):
    return hashlib.sha256(json.dumps(options,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def complete_qualification():
    return dict(schema=1, recipe_sha256=native.multiview_recipe_sha256(),
        references=[dict(role=role,sha256='b'*64,prepared_sha256='c'*64) for role in ('front','left')],
        output=dict(sha256='a'*64,bytes=128,triangles=12000),elapsed_seconds=12.5,
        visual_acceptance=False,experimental=True,
        result=dict(geometry_backend='pixal3d',texture_method='ultratex',geometry_resolution=1024,
                    materials_reference='front',experimental=True,decoded_triangles=1000,
                    finishing=dict(triangles=12000),texture=dict(output_sha256='a'*64,atlas_size=2048),
                    pixal3d_multiview=dict(raw_triangles=1000,seed=42,views=[
                        dict(role='front',file='input.png',azimuth=0),dict(role='left',file='input-left.png',azimuth=90)])))


class RecipeTests(unittest.TestCase):
    def test_multi_defaults_change_only_seven_fields_and_leave_monoview_and_hd_intact(self):
        mono=settings('game_asset_native')
        self.assertEqual(mono,settings('game_asset_native',view_mode='single'))
        self.assertEqual([mono['325']['resolution'],mono['327']['input_res'],mono['327']['final_res']], [1536]*3)
        self.assertEqual([mono['358']['view_resolution'],mono['364']['view_resolution']], [1024]*2)
        self.assertEqual(mono['327']['proxy_points'],12_000_000)
        self.assertEqual(mono['328']['relative_voxel_size'],0.001)
        multi=settings('game_asset_native',view_mode='multi')
        expected=copy.deepcopy(mono)
        for stage,values in MULTIVIEW_DEFAULTS.items():expected[stage].update(values)
        self.assertEqual(multi,expected)
        self.assertEqual(sum(mono[stage][name] != value for stage,fields in multi.items() for name,value in fields.items()),7)
        self.assertIs(multi['328']['voxel_rebuild'],True)
        self.assertIs(multi['328']['triangulate'],True)
        self.assertIs(multi['316']['value'],False)
        self.assertEqual(settings('game_asset_native',{'316':{'value':False}},view_mode='multi'),multi)
        self.assertEqual((multi['335']['target_tris'],multi['377']['texture_size'],multi['387']['token_chunk']),
                         (12000,2048,4096))
        self.assertEqual(summary('game_asset_native',multi,view_mode='multi')['resolution'],1024)
        self.assertEqual(summary('game_asset_native',mono,view_mode='single')['resolution'],1536)
        self.assertEqual(settings('high_detail_native',view_mode='single'),settings('high_detail_native',view_mode='multi'))
        self.assertEqual(schema('high_detail_native',view_mode='single'),schema('high_detail_native',view_mode='multi'))
        profiles={profile['id']:profile for profile in builtin_profiles()}
        self.assertEqual(settings('game_asset_native',profiles[GAME_MULTIVIEW_PROFILE]['settings']['workflow_options'],
                                  view_mode='multi'),multi)
        self.assertEqual((profiles['game_d']['settings']['resolution'],profiles['game_d']['settings']['triangles'],
                          profiles['game_d']['settings']['texture_size']), (1024,28000,2048))

    def test_schema_cache_separates_single_and_multi_regardless_of_load_order(self):
        def defaults(document):
            return {stage['id']:{field['name']:field['default'] for field in stage['fields']} for stage in document['stages']}
        for order in (('single','multi'),('multi','single')):
            with self.subTest(order=order):
                schema.cache_clear()
                documents={mode:schema('game_asset_native',view_mode=mode) for mode in order}
                self.assertIsNot(documents['single'],documents['multi'])
                assert_multiview_defaults(self,defaults(documents['multi']))
                self.assertEqual(defaults(documents['single'])['325']['resolution'],1536)
                for mode in order[::-1]:
                    self.assertEqual(schema('game_asset_native',view_mode=mode),documents[mode])
        schema.cache_clear()

    def test_partial_copies_use_new_defaults_but_explicit_saved_resolutions_win(self):
        mono=settings('game_asset_native',view_mode='single')
        partial=settings('game_asset_native',{'335':{'target_tris':14000}},view_mode='multi')
        assert_multiview_defaults(self,partial)
        self.assertEqual(partial['335']['target_tris'],14000)
        self.assertEqual(settings('game_asset_native',saved=mono,view_mode='multi'),mono)
        self.assertEqual(settings('game_asset_native',saved={'327':{'proxy_points':12_000_000}},
                                  view_mode='multi')['327']['proxy_points'],12_000_000)
        explicit={'relative_voxel_size':0.001,'voxel_rebuild':False,'triangulate':False}
        restored=settings('game_asset_native',saved={'328':explicit},view_mode='multi')
        self.assertEqual({name:restored['328'][name] for name in explicit},explicit)
        with TemporaryDirectory() as directory:
            path=Path(directory)/'profiles.json';store=ProfileStore(path)
            new=store.save(dict(name='New multi defaults',settings={'preset':'game_asset_native','multiview_only':True,
                'workflow_options':{'335':{'target_tris':14000}}}))
            old=store.save(dict(name='Explicit old multi',settings={'preset':'game_asset_native','multiview_only':True,
                'workflow_options':mono}))
            restored={profile['id']:profile for profile in ProfileStore(path).list()}
            assert_multiview_defaults(self,restored[new['id']]['settings']['workflow_options'])
            self.assertEqual(settings('game_asset_native',restored[old['id']]['settings']['workflow_options'],
                                      view_mode='multi'),mono)
            for stage,fields in MULTIVIEW_DEFAULTS.items():
                for field in fields:self.assertEqual(restored[old['id']]['settings']['workflow_options'][stage][field],mono[stage][field])

    def test_qualification_hash_uses_effective_multi_recipe_and_refuses_previous_default_receipt(self):
        multi=settings('game_asset_native',view_mode='multi')
        self.assertEqual(native.multiview_recipe_sha256(),recipe_hash(multi))
        self.assertEqual(native.multiview_recipe_sha256(),'5b93cdb2cb6c9a65f9eb726093ec29964c279f53c304aae9f2d43a3683cb6f50')
        old_hash=recipe_hash(settings('game_asset_native',view_mode='single'))
        self.assertNotEqual(native.multiview_recipe_sha256(),old_hash)
        previous=complete_qualification();previous['recipe_sha256']=old_hash
        self.assertFalse(native.valid_multiview_qualification(previous))
        historical=(
            ('76570229b401aa31f3b3938e9d43d55a2978b572c18e1e5db4560ddfddaa6229',1024,12_000_000),
            ('70e9ad19d4f154a3ded6c0d9ae28739c8422ef0da183c43dbe0570dfca2323ef',1024,4_000_000),
            ('7f270c6cf90f19dd483cd3040bff2bb0be24bdc09acd9cd9ef33185729c33414',768,4_000_000),
        )
        for expected_hash,grid,proxy in historical:
            with self.subTest(historical_recipe=expected_hash):
                old_multi=settings('game_asset_native',{'327':{'input_res':grid,'final_res':grid,'proxy_points':proxy},
                                                       '328':{'relative_voxel_size':0.001}},
                                   view_mode='multi')
                self.assertEqual(recipe_hash(old_multi),expected_hash)
                self.assertEqual(settings('game_asset_native',saved=old_multi,view_mode='multi'),old_multi)
                self.assertEqual(settings('game_asset_native',{'327':{'input_res':768,'final_res':768,'proxy_points':4_000_000},
                                                              '328':{'relative_voxel_size':0.0015}},
                                          saved=old_multi,view_mode='multi'),multi)
                previous['recipe_sha256']=expected_hash
                self.assertFalse(native.valid_multiview_qualification(previous))
                with TemporaryDirectory() as directory:
                    store=ProfileStore(Path(directory)/'profiles.json')
                    saved=store.save(dict(name='Historical '+expected_hash[:8],settings={'preset':'game_asset_native',
                        'multiview_only':True,'workflow_options':old_multi}))
                    restored=next(p for p in ProfileStore(store.path).list() if p['id']==saved['id'])
                    self.assertEqual(settings('game_asset_native',restored['settings']['workflow_options'],
                                              view_mode='multi'),old_multi)

    def test_incomplete_or_inconsistent_qualification_never_activates_multiview(self):
        from types import SimpleNamespace
        ready={'available':True,'reason':''}
        complete=complete_qualification()
        minimal={'schema':1,'recipe_sha256':native.multiview_recipe_sha256()}
        cases=[('minimal',minimal),('missing',{})]
        for path,value in [
            (('recipe_sha256',),'0'*64),(('output','sha256'),'invalid'),(('output','sha256'),'d'*64),
            (('output','bytes'),0),(('output','bytes'),-1),(('output','bytes'),True),(('output','bytes'),'128'),
            (('output','triangles'),0),(('output','triangles'),-1),(('output','triangles'),True),
            (('output','triangles'),12001),(('references',),[]),(('references',),complete['references'][:1]),
            (('references',),complete['references']+[complete['references'][0]]),
            (('references',0,'sha256'),'invalid'),(('references',1,'prepared_sha256'),'invalid'),
            (('references',1,'role'),'front'),(('result',),{}),(('result','texture'),{}),
            (('elapsed_seconds',),float('nan')),
        ]:
            record=json.loads(json.dumps(complete))
            entry=record
            for key in path[:-1]:entry=entry[key]
            entry[path[-1]]=value
            cases.append((str(path)+repr(value),record))
        for label,record in [('complete',complete),*cases]:
            stored={'pixal3d':True,'trellis2':True,'pixal3d_multiview':True,'pixal3d_multiview_qualification':record}
            before=json.dumps(stored,sort_keys=True)
            receipt=SimpleNamespace(read_text=lambda **kwargs:json.dumps(stored))
            with (self.subTest(label=label),patch.object(native,'VERIFIED',receipt),
                  patch.object(native,'texture_runtime_status',return_value=ready),
                  patch.object(native,'multiview_components_status',return_value=ready),
                  patch.object(native,'geometry_status',return_value=ready),
                  patch.object(native,'finishing_status',return_value=ready)):
                self.assertEqual(native.runtime_status('pixal3d',view_mode='multi')['available'],label=='complete')
                self.assertTrue(native.runtime_status('pixal3d')['available'])
                self.assertTrue(native.runtime_status('trellis2')['available'])
                self.assertEqual(json.dumps(stored,sort_keys=True),before)

    def test_qualification_subprocess_cancellation_stops_only_its_own_tree_and_preserves_receipt(self):
        import psutil
        from installer import install_native_workflows as setup
        from studio_workspace import read,write
        with TemporaryDirectory() as directory:
            root=Path(directory).resolve()
            installer=root/'installer'
            installer.mkdir()
            script=installer/'install_native_workflows.py'
            script.write_text("import json,subprocess,sys,time\nfrom pathlib import Path\n"
                "target=Path(sys.argv[-1])\n"
                "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])\n"
                "(target/'child.pid').write_text(str(child.pid))\n"
                "print('QUALIFICATION_FIXTURE_READY',flush=True)\ntime.sleep(60)\n",encoding='utf-8')
            for name in ('front.png','left.png'):(root/name).write_bytes(reference()[1])
            previous={'pixal3d':True,'existing':'preserved'}
            write(root/setup.GAME_RECEIPT,previous)
            def cancel_on_ready(*args,**kwargs):
                if args and str(args[0]).startswith('QUALIFICATION_FIXTURE_READY'):raise KeyboardInterrupt()
            with (patch.object(setup,'SOURCE',root),patch.object(setup,'select_gpu'),
                  patch.object(native,'multiview_components_status',return_value={'available':True,'reason':''}),
                  patch('builtins.print',side_effect=cancel_on_ready)):
                with self.assertRaises(KeyboardInterrupt):
                    setup.qualify_game_multiview(root,root/'front.png',root/'left.png',output='temp/cancelled')
            child=int((root/'temp/cancelled/child.pid').read_text())
            try:
                process=psutil.Process(child)
                self.assertTrue(not process.is_running() or process.status()==psutil.STATUS_ZOMBIE)
            except psutil.NoSuchProcess:pass
            self.assertEqual(read(root/setup.GAME_RECEIPT),previous)

    @unittest.skipUnless(find_spec('trimesh'),'requires the Studio mesh runtime')
    def test_qualification_checks_actual_embedded_pbr_and_baked_normals(self):
        import trimesh
        from installer.install_native_workflows import _qualified_output
        mesh=trimesh.creation.icosphere(subdivisions=0)
        base=Image.new('RGB',(2,2),(120,80,40))
        mr=Image.new('RGB',(2,2),(255,180,0))
        normal=Image.new('RGB',(2,2),(128,128,255))
        with TemporaryDirectory() as directory:
            path=Path(directory)/'model.glb'
            for normals in (True,False):
                material=trimesh.visual.material.PBRMaterial(baseColorTexture=base,metallicRoughnessTexture=mr,
                                                            normalTexture=normal if normals else None)
                mesh.visual=trimesh.visual.TextureVisuals(uv=np.zeros((len(mesh.vertices),2)),material=material)
                mesh.export(path,include_normals=True)
                if normals:self.assertEqual(_qualified_output(path)['triangles'],len(mesh.faces))
                else:
                    with self.assertRaisesRegex(ValueError,'baked normal'):_qualified_output(path)

    def test_explicit_qualification_records_only_success_and_preserves_previous_receipt_on_failure(self):
        from installer import install_native_workflows as setup
        from studio_workspace import read,write
        with TemporaryDirectory() as directory:
            root=Path(directory).resolve()
            front,left=root/'front.png',root/'left.png'
            for path in (front,left):
                path.write_bytes(reference()[1])
            original={'pixal3d':True,'trellis2':True,'existing':'preserved'}
            write(root/setup.GAME_RECEIPT,original)
            def execute(work):
                request=read(work/'qualification-request.json')
                self.assertEqual(request['recipe'],settings('game_asset_native',view_mode='multi'))
                self.assertIs(request['recipe']['316']['value'],False)
                assert_multiview_defaults(self,request['recipe'])
                self.assertEqual(request['request']['seed'],73)
                self.assertEqual([view['azimuth'] for view in request['request']['views']],[0,90])
                (work/'model.glb').write_bytes(b'complete output fixture')
                result=complete_qualification()['result']
                result['pixal3d_multiview']['seed']=request['request']['seed']
                return result
            with (patch.object(setup,'SOURCE',root),patch.object(setup,'select_gpu'),
                  patch.object(native,'multiview_components_status',return_value={'available':True,'reason':''}),
                  patch.object(setup,'_run_qualification_worker',side_effect=RuntimeError('GPU fixture failure'))):
                with self.assertRaisesRegex(RuntimeError,'GPU fixture failure'):
                    setup.qualify_game_multiview(root,front,left,seed=73,output='temp/failed-qualification')
            self.assertEqual(read(root/setup.GAME_RECEIPT),original)
            with (patch.object(setup,'SOURCE',root),patch.object(setup,'select_gpu'),
                  patch.object(native,'multiview_components_status',return_value={'available':True,'reason':''}),
                  patch.object(setup,'_run_qualification_worker',return_value={}),
                  patch.object(setup,'_qualified_output',return_value=complete_qualification()['output'])):
                with self.assertRaisesRegex(ValueError,'incomplete or inconsistent'):
                    setup.qualify_game_multiview(root,front,left,seed=73,output='temp/incomplete-qualification')
            self.assertEqual(read(root/setup.GAME_RECEIPT),original)
            with (patch.object(setup,'SOURCE',root),patch.object(setup,'select_gpu'),
                  patch.object(native,'multiview_components_status',return_value={'available':True,'reason':''}),
                  patch.object(setup,'_run_qualification_worker',side_effect=execute),
                  patch.object(setup,'_qualified_output',return_value=complete_qualification()['output'])):
                result=setup.qualify_game_multiview(root,front,left,seed=73,output='temp/successful-qualification')
                with self.assertRaises(FileExistsError):
                    setup.qualify_game_multiview(root,front,left,seed=73,output='temp/successful-qualification')
            stored=read(root/setup.GAME_RECEIPT)
            self.assertTrue(stored['pixal3d_multiview'])
            for key,value in original.items():self.assertEqual(stored[key],value)
            self.assertFalse(result['visual_acceptance'])
            self.assertEqual(result['recipe_sha256'],native.multiview_recipe_sha256())
            self.assertTrue((root/'temp/successful-qualification/qualification-result.json').is_file())

    def test_explicit_builtin_and_saved_copy_preserve_recipe_and_defaults(self):
        profiles = {profile['id']: profile for profile in builtin_profiles()}
        game = profiles[GAME_MULTIVIEW_PROFILE]
        self.assertEqual(game['settings']['preset'], 'game_asset_native')
        self.assertTrue(game['settings']['multiview_only'])
        self.assertIn('Experimental', game['description'])
        self.assertEqual(game['settings']['resolution'], 1024)
        self.assertEqual(game['settings']['triangles'], 12000)
        assert_multiview_defaults(self,game['settings']['workflow_options'])
        self.assertIn(PIXAL_MULTIVIEW_PROFILE, profiles)
        from generation_profiles import STARTUP_PROFILE
        from generation_options import DEFAULT_PROFILE
        self.assertEqual((STARTUP_PROFILE, DEFAULT_PROFILE), ('high_detail_native', 'game_d'))
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'profiles.json'
            store = ProfileStore(path)
            copy = store.save(dict(name='My multi-view game recipe', settings={
                'preset': 'game_asset_native', 'workflow_options': {'335': {'target_tris': 14000}}, 'multiview_only': True}))
            restored = next(profile for profile in ProfileStore(path).list() if profile['id'] == copy['id'])
            self.assertTrue(restored['settings']['multiview_only'])
            self.assertEqual(restored['settings']['workflow_options']['335']['target_tris'], 14000)
            with self.assertRaisesRegex(ValueError, 'Pixal3D'):
                store.save(dict(name='Invalid backend', settings={'preset':'game_asset_native',
                    'workflow_options': {'316': {'value': True}}, 'multiview_only': True}))

    def test_unused_monoview_controls_are_rejected_instead_of_silently_ignored(self):
        with self.assertRaisesRegex(ValueError, 'Single-image geometry'):
            validate_multiview_options('game_asset_native', settings('game_asset_native', {'3': {'steps': 30}}))

    def test_multiview_worker_preserves_exact_shape_buffers_and_existing_finishing_and_texture_recipe(self):
        vertices = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]], dtype=np.float32)
        faces = np.array([[0,1,2]], dtype=np.int32)
        receipt = {'views': [{'role':'front'}, {'role':'left'}], 'raw_triangles':1}
        recipe = settings('game_asset_native',view_mode='multi')
        with TemporaryDirectory() as directory:
            work = Path(directory)
            image, output = work / 'front.png', work / 'model.glb'
            image.write_bytes(b'front reference')
            def finish(raw, target, progress, **kwargs):
                with np.load(raw, allow_pickle=False) as arrays:
                    np.testing.assert_array_equal(arrays['vertices'], vertices)
                    np.testing.assert_array_equal(arrays['faces'], faces)
                self.assertEqual(kwargs['options'], recipe)
                target.mkdir()
                normal = target / 'normal-ready.glb'
                normal.write_bytes(b'same finisher')
                return normal, {'triangles': 1}
            def mask(reference, target):
                self.assertEqual(reference, image)
                target.write_bytes(b'front mask')
            def texture(normal, reference, mask, target, scratch, progress, **kwargs):
                self.assertEqual(reference, image)
                self.assertEqual(normal.read_bytes(), b'same finisher')
                self.assertEqual(mask.read_bytes(), b'front mask')
                self.assertEqual(kwargs['options'], recipe)
                target.write_bytes(b'finished')
                return {'texture_size': 2048}
            with (patch('native_high_detail._generate_pixal_multiview', return_value=((vertices, faces), receipt)) as geometry,
                  patch('native_pixal3d.prepare_texture_mask', side_effect=mask),
                  patch.object(native, 'generate_pixal3d_geometry', side_effect=AssertionError('No monoview geometry')),
                  patch.object(native, 'finish_geometry', side_effect=finish),
                  patch.object(native, 'texture_mesh', side_effect=texture)):
                request = {'seed':42,'views':receipt['views']}
                result = native.run_profile(image, output, work, recipe, pixal_multiview=request)
            self.assertEqual(geometry.call_args.args[:2], (work, request))
            self.assertEqual(geometry.call_args.kwargs, {'start':0,'span':51})
            self.assertEqual(result['pixal3d_multiview'], receipt)
            self.assertEqual(result['materials_reference'], 'front')
            self.assertTrue(result['experimental'])

    def test_multiview_readiness_checks_multiview_and_mask_without_demanding_single_image_weights(self):
        ready = {'available':True,'reason':''}
        with TemporaryDirectory() as directory:
            verification = Path(directory) / 'verified.json'
            verification.write_text(json.dumps({'pixal3d':True}))
            with (patch.object(native,'VERIFIED',verification), patch.object(native,'texture_runtime_status',return_value=ready),
                  patch.object(native,'finishing_status',return_value=ready),
                  patch.object(native,'geometry_status',side_effect=AssertionError('No single-image requirement')),
                  patch('native_pixal3d.texture_mask_status',return_value=ready),
                  patch('pixal3d_runtime.runtime_status',return_value={'ready':True,'message':''})):
                self.assertFalse(native.runtime_status('pixal3d',view_mode='multi')['available'])
                verification.write_text(json.dumps({'pixal3d':True,'pixal3d_multiview':True,
                    'pixal3d_multiview_qualification':complete_qualification()}))
                result = native.runtime_status('pixal3d',view_mode='multi')
                self.assertTrue(result['available'] and result['experimental'])
                self.assertFalse(native.runtime_status('trellis2',view_mode='multi')['available'])


@contextmanager
def client_for(app):
    import requests
    import uvicorn
    with socket.socket() as probe:
        probe.bind(('127.0.0.1',0))
        port=probe.getsockname()[1]
    base=f'http://127.0.0.1:{port}'
    server=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=port,log_level='error'))
    thread=threading.Thread(target=server.run,daemon=True)
    thread.start()
    try:
        for _ in range(150):
            if server.started:break
            time.sleep(.04)
        assert server.started
        def call(method,path,code=200,**kwargs):
            response=requests.request(method,base+path,timeout=10,**kwargs)
            assert response.status_code==code,(response.status_code,response.text)
            return response.json()
        yield call
    finally:
        server.should_exit=True
        thread.join(8)
        assert not thread.is_alive()


def reference():
    image=Image.new('RGBA',(64,64),(0,0,0,0))
    ImageDraw.Draw(image).rectangle((12,8,52,58),fill=(160,90,35,255))
    stream=io.BytesIO()
    image.save(stream,format='PNG')
    return ('reference.png',stream.getvalue(),'image/png')


@unittest.skipIf(os.environ.get('TRELLIS_MULTIVIEW_UNIT_ONLY')=='1','API tests require the Studio web runtime')
class ApiTests(unittest.TestCase):
    def test_server_multiview_admission_preserves_account_isolation_credits_and_cancellation_refund(self):
        from _support import isolated_workspace
        from server_lan import account,call,eventually,login,serve
        from fastapi.staticfiles import StaticFiles
        with (TemporaryDirectory() as directory, isolated_workspace('game-multiview-server'),
              patch('server_app.StaticFiles',partial(StaticFiles,check_dir=False))):
            data=Path(directory).resolve()
            token='game-multiview-setup'
            with serve(data,token) as (base,_):
                admin=call(base,'POST','/server/api/setup',201,json={**account('admin'),'token':token}).json()['user']['id']
            with serve(data) as (base,state):
                state.runtime.paused=True
                for name in ('alice','bob'):
                    call(base,'POST','/server/api/register',201,json=account(name))
                users={user['first_name']:user for user in state.store.all_users()}
                for name in ('alice','bob'):
                    state.store.update_user(admin,users[name]['id'],{'status':'active','disk_limit_bytes':1024**3})
                alice,_=login(base,'alice')
                bob,_=login(base,'bob')
                call(base,'GET','/api/jobs',client=alice)
                workspace=state.runtime.workspaces[users['alice']['id']]
                with patch.object(workspace.studio,'workflow_capability',return_value={'available':True,'reason':''}):
                    uploads={name:call(base,'POST','/api/v1/uploads',201,client=alice,files={'file':reference()}).json()['id']
                             for name in ('upload_id','left_upload_id')}
                    body=dict(profile_id=GAME_MULTIVIEW_PROFILE,seed=88,side_angle=40,**uploads)
                    call(base,'POST','/api/v1/generations/multiview',400,client=bob,json=body)
                    before={path.name for path in workspace.outputs.iterdir()}
                    call(base,'POST','/api/v1/generations/multiview',402,client=alice,json=body)
                    self.assertEqual({path.name for path in workspace.outputs.iterdir()},before)
                    state.store.update_user(admin,users['alice']['id'],{'credit_delta':1,'reason':'Fixture'})
                    queued=call(base,'POST','/api/v1/generations/multiview',202,client=alice,json=body).json()
                    record=call(base,'GET',queued['status_url'],client=alice).json()
                    self.assertEqual(record['settings']['seed'],88)
                    self.assertTrue(record['settings']['experimental'])
                    call(base,'GET',queued['status_url'],404,client=bob)
                    self.assertEqual(state.store.get_user(users['alice']['id'])['credits_reserved'],1)
                    call(base,'POST',queued['status_url']+'/cancel',client=alice)
                    eventually(lambda:state.store.get_user(users['alice']['id'])['credits_reserved']==0)
                    self.assertEqual(state.store.get_user(users['alice']['id'])['credits'],1)

    def test_typed_rest_multipart_copies_and_retry_preserve_views_angles_and_settings(self):
        from _support import isolated_workspace
        with isolated_workspace('game-multiview'):
            import app
            app.STUDIO.workspace.queue['paused']=True
            with patch.object(app,'workflow_capability',return_value={'available':True,'reason':''}),client_for(app.app) as call:
                catalogue=call('GET','/api/profiles')
                profile=next(p for p in catalogue['profiles'] if p['id']==GAME_MULTIVIEW_PROFILE)
                self.assertTrue(profile['workflow']['multiview_only'] and profile['workflow']['experimental'])
                self.assertNotIn('qualification is pending',profile['description'])
                self.assertEqual(profile['settings']['geometry_resolution'],1024)
                self.assertEqual(profile['workflow']['resolution'],1024)
                fields={stage['id'] for stage in profile['workflow']['advanced']}
                self.assertIn('335',fields)
                self.assertNotIn('3',fields)
                self.assertNotIn('94',fields)
                call('PUT','/api/profiles/'+GAME_MULTIVIEW_PROFILE,403,json={})
                call('DELETE','/api/profiles/'+GAME_MULTIVIEW_PROFILE,403)
                call('POST','/api/generate',400,files={'image':reference()},data={'profile_id':GAME_MULTIVIEW_PROFILE,'queue_only':'true'})
                uploads={name:call('POST','/api/v1/uploads',201,files={'file':reference()})['id']
                         for name in ('upload_id','left_upload_id','back_upload_id','right_upload_id')}
                edits={role:{'crop':[.05,.05,.95,.95],'strokes':[]} for role in ('front','left','back','right')}
                body=dict(profile_id=GAME_MULTIVIEW_PROFILE,name='Multi-view game fixture',asset_type='object',
                          side_angle=90,seed=77,reference_edits=edits,**uploads)
                response=call('POST','/api/v1/generations/multiview',202,json={**body,'workflow_options':{'335':{'target_tris':14000}}})
                identifier=response['id']
                record=call('GET','/api/jobs/'+identifier)
                saved=record['settings']
                self.assertEqual(saved['workflow_id'],'game_asset_native')
                self.assertEqual(saved['view_mode'],'multi')
                self.assertEqual((saved['seed'],saved['resolution'],saved['geometry_resolution']),(77,1024,1024))
                self.assertEqual([v['azimuth'] for v in saved['views']],[0,90,180,-90])
                self.assertEqual(saved['workflow_options']['335']['target_tris'],14000)
                assert_multiview_defaults(self,saved['workflow_options'])
                self.assertEqual(saved['reference_edits'],edits)
                self.assertTrue(saved['experimental'])
                call('POST','/api/v1/generations/multiview',422,json={**body,'workflow_options':{'3':{'steps':30}}})
                call('POST','/api/v1/generations/multiview',400,json={**body,'workflow_options':{'316':{'value':True}}})
                copied=call('POST','/api/profiles',201,json={'name':'Game multi copy','settings':{
                    'preset':'game_asset_native','workflow_options':saved['workflow_options'],'multiview_only':True}})
                self.assertTrue(copied['settings']['multiview_only'])
                self.assertIn('Experimental',copied['description'])
                copied_body={key:value for key,value in body.items() if key not in ('back_upload_id','right_upload_id','reference_edits')}
                second=call('POST','/api/v1/generations/multiview',202,json={**copied_body,'profile_id':copied['id']})
                self.assertEqual(len(call('GET','/api/jobs/'+second['id'])['settings']['views']),2)
                call('POST','/api/jobs/'+identifier+'/cancel')
                retried=call('POST',f'/api/v1/queue/{identifier}/retry',202,json={})
                target=call('GET','/api/jobs/'+retried['id'])['settings']
                for key in ('workflow_id','workflow_options','views','view_mode','seed','resolution','geometry_resolution','reference_edits'):
                    self.assertEqual(target[key],saved[key],key)
                for view in saved['views']:
                    self.assertEqual((app.OUTPUT/identifier/view['file']).read_bytes(),(app.OUTPUT/retried['id']/view['file']).read_bytes())
                multipart=call('POST','/api/generate-multiview',202,
                    files={'image':reference(),'left_image':reference()},data={'profile_id':GAME_MULTIVIEW_PROFILE,'seed':'43'})
                multipart_settings=call('GET','/api/jobs/'+multipart['id'])['settings']
                self.assertEqual(multipart_settings['seed'],43)
                assert_multiview_defaults(self,multipart_settings['workflow_options'])
                partial=call('POST','/api/profiles',201,json={'name':'Partial multiview defaults','settings':{
                    'preset':'game_asset_native','multiview_only':True,'workflow_options':{'335':{'target_tris':11000}}}})
                assert_multiview_defaults(self,partial['settings']['workflow_options'])
                partial_job=call('POST','/api/v1/generations/multiview',202,json={**copied_body,'profile_id':partial['id']})
                partial_saved=call('GET','/api/jobs/'+partial_job['id'])['settings']
                assert_multiview_defaults(self,partial_saved['workflow_options'])
                legacy_options=settings('game_asset_native',view_mode='single')
                legacy=call('POST','/api/profiles',201,json={'name':'Explicit legacy multiview','settings':{
                    'preset':'game_asset_native','multiview_only':True,'workflow_options':legacy_options}})
                legacy_job=call('POST','/api/v1/generations/multiview',202,json={**copied_body,'profile_id':legacy['id']})
                legacy_saved=call('GET','/api/jobs/'+legacy_job['id'])['settings']
                for stage,fields in MULTIVIEW_DEFAULTS.items():
                    for field in fields:self.assertEqual(legacy_saved['workflow_options'][stage][field],legacy_options[stage][field])


if __name__=='__main__':
    unittest.main()
