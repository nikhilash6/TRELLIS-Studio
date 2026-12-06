"""CPU-only optional High Detail mask selection and legacy recovery contracts."""
import ast
import asyncio
import copy
from contextlib import contextmanager, nullcontext
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import native_high_detail as native
import native_recovery as recovery
from native_workflow_options import settings as workflow_settings, summary
from studio_workspace import read, write
from studio_api import StudioServices as StudioAPI


def recipe(**reference):
    return workflow_settings('high_detail_native', {'12':reference,'25':{'texture_method':'ultratex'}})


class CharacterProfileTests(unittest.TestCase):
    def test_builtin_is_the_complete_seedless_character_recipe_without_changing_defaults(self):
        from generation_profiles import (CHARACTERS_PROFILE, NATIVE_MULTIVIEW_PROFILES, STARTUP_PROFILE,
                                         STANDALONE_PROFILES, ProfileStore, builtin_profiles)
        from generation_options import DEFAULT_PROFILE
        profiles={profile['id']:profile for profile in builtin_profiles()}
        profile=profiles[CHARACTERS_PROFILE]
        self.assertEqual(profile['name'],'High Detail · Characters')
        self.assertTrue(profile['builtin'])
        self.assertEqual(profile['settings']['preset'],'high_detail_native')
        self.assertNotIn(CHARACTERS_PROFILE,STANDALONE_PROFILES)
        self.assertNotIn(CHARACTERS_PROFILE,NATIVE_MULTIVIEW_PROFILES)
        self.assertNotIn('multiview_only',profile['settings'])
        expected=workflow_settings('high_detail_native',{'12':{'background_model':'birefnet'},
                                                        '25':{'texture_method':'ultratex','ultratex_size':4096}})
        for stage in expected.values():stage.pop('seed',None)
        self.assertEqual(profile['settings']['workflow_options'],expected)
        baseline=workflow_settings('high_detail_native')
        hydrated=workflow_settings('high_detail_native',expected)
        differences={(stage,key) for stage,values in hydrated.items() for key,value in values.items()
                     if value!=baseline[stage][key]}
        self.assertEqual(differences,{('12','background_model'),('25','texture_method'),('25','ultratex_size')})
        self.assertEqual((STARTUP_PROFILE,DEFAULT_PROFILE),('high_detail_native','game_d'))
        self.assertNotIn('workflow_options',profiles[STARTUP_PROFILE]['settings'])
        self.assertEqual(baseline['12']['background_model'],'u2net')
        with TemporaryDirectory() as directory:
            store=ProfileStore(Path(directory)/'profiles.json')
            private=store.save(dict(name='Preserved private recipe',settings={'preset':'high_detail_native','workflow_options':{}}))
            before=store.path.read_bytes()
            self.assertIn(profile,store.list())
            self.assertEqual(store.path.read_bytes(),before)
            saved=store.save(dict(name='Editable character copy',settings={'preset':'high_detail_native',
                                                                          'workflow_options':expected}))
            self.assertFalse(saved['builtin'])
            self.assertEqual(saved['settings']['workflow_options'],expected)
            self.assertEqual(next(p for p in ProfileStore(store.path).list() if p['id']==private['id']),private)

    def test_character_job_uses_the_existing_high_detail_worker_and_exact_options(self):
        from generation_profiles import CHARACTERS_PROFILE,builtin_profiles
        profile=next(p for p in builtin_profiles() if p['id']==CHARACTERS_PROFILE)
        source=ast.parse((ROOT/'worker.py').read_text(encoding='utf-8'))
        function=next(node for node in source.body if isinstance(node,ast.FunctionDef)
                      and node.name=='generate_standalone_workflow')
        class EngineBoundaryReached(Exception):pass
        with TemporaryDirectory() as directory:
            folder=Path(directory);image=folder/'workflow-input.png';image.write_bytes(b'original fixture')
            options=workflow_settings('high_detail_native',profile['settings']['workflow_options'])
            settings=dict(workflow_id=profile['settings']['preset'],workflow_options=options,view_mode='single',
                          workflow_input=image.name,profile={'id':profile['id'],'name':profile['name']})
            scope=dict(settings=settings,JOB=folder,Path=Path,TemporaryDirectory=TemporaryDirectory,status=Mock())
            exec(compile(ast.Module(body=[function],type_ignores=[]),'worker.py','exec'),scope)
            with patch.object(native,'run_profile',side_effect=EngineBoundaryReached) as engine, \
                 self.assertRaises(EngineBoundaryReached):
                scope['generate_standalone_workflow']()
            self.assertEqual(engine.call_args.args[0],image)
            self.assertEqual(engine.call_args.args[2],folder)
            self.assertEqual(engine.call_args.args[3],options)
            self.assertEqual(image.read_bytes(),b'original fixture')

    def test_desktop_server_catalogue_gates_copy_and_json_submission_preserve_history(self):
        from _support import isolated_workspace
        from builtin_multiview_profile import request
        from generation_profiles import CHARACTERS_PROFILE
        from server_runtime import PrivateStudio

        async def verify(module,server):
            module.STUDIO.workspace.queue['paused']=True
            old=module.PROFILES.save(dict(name='Preserved private character recipe',
                                         settings={'preset':'high_detail_native','workflow_options':{}}))
            store_before=module.PROFILES.path.read_bytes()
            historical=module.OUTPUT/('8'*32);historical.mkdir()
            old_recipe=recipe();old_recipe['12'].pop('background_model')
            write(historical/'settings.json',dict(name='Historical fixture',workflow_id='high_detail_native',
                workflow_options=old_recipe,profile={'id':old['id'],'name':old['name']}))
            history_before=(historical/'settings.json').read_bytes()
            upload_id='7'*32;upload=module.STUDIO.workspace.root/'uploads'/upload_id;upload.mkdir(parents=True)
            Image.new('RGB',(32,48),'gray').save(upload/'input.png')
            write(upload/'upload.json',dict(kind='image',file='input.png',name='fixture.png'))
            payload=dict(upload_id=upload_id,profile_id=CHARACTERS_PROFILE,name='Character fixture',height_m=1.75)
            with patch.object(native,'runtime_status',return_value={'available':True,'reason':''}), \
                 patch.object(module,'launch_worker',side_effect=AssertionError('No inference')):
                for mask_ready,texture_ready,reason in [(False,True,'Install the BiRefNet CPU component.'),
                                                        (True,False,'Install the UltraTex component.'),(True,True,'')]:
                    with patch('native_pixal3d.texture_mask_status',return_value={
                            'available':mask_ready,'reason':'' if mask_ready else reason}), \
                         patch.object(native,'ultratex_status',return_value={
                            'available':texture_ready,'reason':'' if texture_ready else reason}):
                        code,catalogue=await request(module,'GET','/api/v1/profiles',server=server)
                        self.assertEqual(code,200)
                        profiles={p['id']:p for p in catalogue['profiles']};profile=profiles[CHARACTERS_PROFILE]
                        self.assertEqual((catalogue['default_profile'],catalogue['startup_profile']),('game_d','high_detail_native'))
                        self.assertEqual(profile['workflow']['available'],mask_ready and texture_ready)
                        self.assertEqual(profile['settings']['texture_size'],4096)
                        for stage_id,field_name,value in [('12','background_model','birefnet'),('25','texture_method','ultratex'),
                                                           ('25','ultratex_size',4096)]:
                            stage=next(s for s in profile['workflow']['advanced'] if s['id']==stage_id)
                            self.assertEqual(next(f for f in stage['fields'] if f['name']==field_name)['default'],value)
                        # The cached descriptor for the original preset must not
                        # inherit this alias's mask or 4K defaults.
                        stage=next(s for s in profiles['high_detail_native']['workflow']['advanced'] if s['id']=='12')
                        self.assertEqual(next(f for f in stage['fields'] if f['name']=='background_model')['default'],'u2net')
                        if not mask_ready or not texture_ready:
                            self.assertIn(reason,profile['workflow']['reason'])
                            before=set(module.OUTPUT.iterdir())
                            self.assertEqual((await request(module,'POST','/api/v1/generations',payload,server=server))[0],503)
                            self.assertEqual(set(module.OUTPUT.iterdir()),before)
                        else:
                            code,result=await request(module,'POST','/api/v1/generations',payload,server=server)
                            self.assertEqual(code,202,result)
                            saved=read(module.OUTPUT/result['id']/'settings.json')
                            self.assertEqual(saved['profile'],{'id':CHARACTERS_PROFILE,'name':'High Detail · Characters'})
                            self.assertEqual((saved['workflow_id'],saved['preset'],saved['engine'],saved['view_mode']),
                                             ('high_detail_native','high_detail_native','studio_workflow','single'))
                            self.assertEqual(saved['workflow_options'],workflow_settings('high_detail_native',profile['settings']['workflow_options']))
                            self.assertEqual(saved['texture_size'],4096)
                            copy_payload=dict(name='Editable character fixture',settings={'preset':'high_detail_native',
                                'workflow_options':profile['settings']['workflow_options']})
                            self.assertEqual((await request(module,'PUT','/api/profiles/'+CHARACTERS_PROFILE,copy_payload,server=server))[0],403)
                            self.assertEqual((await request(module,'DELETE','/api/profiles/'+CHARACTERS_PROFILE,server=server))[0],403)
                            self.assertEqual(module.PROFILES.path.read_bytes(),store_before)
                            code,copied=await request(module,'POST','/api/profiles',copy_payload,server=server)
                            self.assertEqual(code,201,copied)
                            self.assertFalse(copied['builtin'])
                            self.assertEqual(copied['settings']['workflow_options'],profile['settings']['workflow_options'])
                self.assertEqual(next(p for p in module.PROFILES.list() if p['id']==old['id']),old)
                self.assertEqual((historical/'settings.json').read_bytes(),history_before)

        with isolated_workspace('builtin-characters') as root, patch('gpu_runtime.select_gpu'), \
             patch('gpu_runtime.forward_gpu_to_wsl'), patch('collection_preview.CollectionPreviews.start'):
            import app
            asyncio.run(verify(app,False))
            private=PrivateStudio(root/'private-server','a'*32)
            try:asyncio.run(verify(private.studio,True))
            finally:sys.modules.pop(private.module_name,None)


class ReferenceMaskTests(unittest.TestCase):
    def test_support_export_retains_only_typed_background_model_values(self):
        from generation_support import settings_context
        for value in ['u2net','birefnet']:
            data=settings_context({'workflow_options':{'12':{'background_model':value}}})
            self.assertEqual(data['workflow_options']['12']['background_model'],value)
        for value in ['unexpected-model','private/path',{},None,False]:
            data=settings_context({'workflow_options':{'12':{'background_model':value}}})
            self.assertNotIn('background_model',data.get('workflow_options',{}).get('12',{}))

    def test_default_and_old_saved_recipes_keep_u2net_and_other_values(self):
        current=recipe();old=copy.deepcopy(current);old['12'].pop('background_model')
        self.assertEqual(current['12']['background_model'],'u2net')
        self.assertEqual(workflow_settings('high_detail_native',saved=old),current)
        self.assertTrue(native.same_recovery_recipe(old,current))
        self.assertNotIn('background_model',old['12'])
        self.assertFalse(native.requires_birefnet_reference(current))
        for mutate in [lambda d:d['17'].update(seed=999),lambda d:d['20'].update(shape_steps=2),
                       lambda d:d['12'].pop('padding'),lambda d:d.pop('12'),
                       lambda d:d['12'].update(background_model=None),lambda d:d['12'].update(extra=True)]:
            altered=copy.deepcopy(old);mutate(altered)
            self.assertFalse(native.same_recovery_recipe(altered,current))
        self.assertFalse(native.same_recovery_recipe(old,recipe(background_model='birefnet')))
        for value in ['unexpected-model','private/path',None,False]:
            with self.assertRaises((ValueError,TypeError)):
                workflow_settings('high_detail_native',{'12':{'background_model':value}})

    def test_fake_mask_pixels_match_full_rgba_candidate_before_legacy_resize(self):
        with TemporaryDirectory() as directory:
            folder=Path(directory);rgb=np.arange(21*17*3,dtype=np.uint8).reshape(21,17,3)
            mask=np.linspace(0,1,21*17,dtype=np.float32).reshape(21,17)
            source=folder/'source.png';Image.fromarray(rgb).save(source)
            np.save(folder/'mask.npy',mask,allow_pickle=False)
            rgba=Image.fromarray(rgb).convert('RGBA');rgba.putalpha(Image.fromarray(np.clip(mask*255,0,255).astype(np.uint8)))
            rgba.save(folder/'candidate.png')
            with patch.dict(sys.modules,{'rembg':SimpleNamespace(remove=Mock(side_effect=AssertionError('No U2Net for BiRefNet')))}):
                selected=native._prepare_image(source,padding=25,remove_background=True,max_size=16,
                            background_model='birefnet',foreground_mask=folder/'mask.npy')
                expected=native._prepare_image(folder/'candidate.png',padding=25,remove_background=False,max_size=16)
            np.testing.assert_array_equal(selected,expected)
            with Image.open(source) as image:np.testing.assert_array_equal(image,rgb)
            np.testing.assert_array_equal(np.load(folder/'mask.npy',allow_pickle=False),mask)
            for bad in [mask[:-1],mask.astype(np.float64),mask*float('nan'),mask+2]:
                np.save(folder/'bad.npy',bad)
                with self.assertRaises(ValueError):
                    native._prepare_image(source,padding=25,remove_background=True,max_size=16,
                        background_model='birefnet',foreground_mask=folder/'bad.npy')

    def test_u2net_calls_unchanged_and_disabled_background_does_not_load_a_mask(self):
        with TemporaryDirectory() as directory:
            source=Path(directory)/'source.png';Image.new('RGBA',(8,10),(10,20,30,255)).save(source)
            remover=Mock(side_effect=lambda image:image.copy())
            with patch.dict(sys.modules,{'rembg':SimpleNamespace(remove=remover)}):
                default=native._prepare_image(source,padding=25,remove_background=True,max_size=2048)
                explicit=native._prepare_image(source,padding=25,remove_background=True,max_size=2048,background_model='u2net')
            self.assertEqual(remover.call_count,2);np.testing.assert_array_equal(default,explicit)
            with patch('numpy.load',side_effect=AssertionError('Inactive mask load')):
                inactive=native._prepare_image(source,padding=25,remove_background=False,max_size=2048,background_model='birefnet')
            np.testing.assert_array_equal(default,inactive)

    def test_component_and_first_lot_gates_are_explicit_without_loading_models(self):
        selected=recipe(background_model='birefnet')
        self.assertTrue(native.requires_birefnet_reference(selected))
        disabled=copy.deepcopy(selected);disabled['12']['remove_background']=False;disabled['25']['texture_method']='trellis'
        self.assertFalse(native.requires_birefnet_reference(disabled))
        for node,name,value in [('25','texture_method','trellis'),('44','geometry_backend','pixal3d')]:
            options=copy.deepcopy(selected);options[node][name]=value
            with self.assertRaisesRegex(ValueError,'currently requires'):
                native.requires_birefnet_reference(options)
        with TemporaryDirectory() as directory, \
             patch('native_pixal3d.texture_mask_status',return_value={'available':False,'reason':'Install the BiRefNet CPU component.'}), \
             patch.object(native,'_runtime',side_effect=AssertionError('No runtime/model load')):
            folder=Path(directory)
            with self.assertRaisesRegex(ValueError,'Install the BiRefNet CPU component'):
                native.run_profile(folder/'source.png',folder/'result.glb',folder,selected)

    def test_one_cpu_mask_future_is_shared_by_geometry_and_materials(self):
        with TemporaryDirectory() as directory:
            folder=Path(directory);source=folder/'input.png';source.write_bytes(b'original')
            seen=[];future=Mock(done=lambda:True,result=Mock(return_value=(0.,1.)))
            @contextmanager
            def mask(reference,path):
                self.assertEqual(reference,source);path.write_bytes(b'exact-mask');seen.append(path);yield future
            def donor(ref,output,work,stages,config,pixal,progress,**kwargs):
                self.assertGreaterEqual(future.result.call_count,1)
                self.assertEqual(kwargs,{'foreground_mask':seen[0]})
                output.write_bytes(b'donor');return {'engine':'CPU fixture'}
            def texture(staging,ref,destination,scratch,mask_future,size,progress,**kwargs):
                self.assertIs(mask_future,future);self.assertEqual((scratch/'foreground.npy').read_bytes(),b'exact-mask')
                destination.write_bytes(b'textured');return {'engine':'CPU fixture'}
            with patch('native_pixal3d.pending_texture_mask',side_effect=mask) as pending, \
                 patch('native_pixal3d.prepare_texture_mask',side_effect=AssertionError('No second inference')), \
                 patch('native_pixal3d.texture_mask_status',return_value={'available':True}), \
                 patch.object(native,'ultratex_status',return_value={'available':True}), \
                 patch.object(native,'_runtime',return_value={}),patch.object(native,'_configure'), \
                 patch.object(native,'_check_geometry_backend'),patch.object(native,'_isolated_ultratex_donor',side_effect=donor), \
                 patch.object(native,'_retexture_ultratex',side_effect=texture),patch('workflow_previews.save_preview'):
                native.run_profile(source,folder/'result.glb',folder,recipe(background_model='birefnet'))
            pending.assert_called_once();self.assertEqual((folder/'result.glb').read_bytes(),b'textured')

    def test_real_private_mask_equivalence_when_explicitly_configured(self):
        fixture=os.environ.get('TRELLIS_HD_MASK_FIXTURE')
        if not fixture:self.skipTest('Optional private mask equivalence fixture is not configured.')
        data=json.loads(Path(fixture).read_text(encoding='utf-8'))
        for key in ['source','mask','conditioning']:
            with Path(data[key]).open('rb') as stream:
                self.assertEqual(hashlib.file_digest(stream,'sha256').hexdigest(),data[key+'_sha256'])
        actual=native._prepare_image(Path(data['source']),padding=25,remove_background=True,max_size=2048,
                   background_model='birefnet',foreground_mask=Path(data['mask']))
        with Image.open(data['conditioning']) as expected:
            np.testing.assert_array_equal(actual,expected)


class LegacyRecoveryMaskTests(unittest.TestCase):
    def fixture(self,folder,stage):
        folder.mkdir(parents=True);old=recipe();old['12'].pop('background_model')
        settings=dict(name='Legacy recovery fixture',workflow_id='high_detail_native',preset='high_detail_native',
            workflow_input='workflow-input.png',workflow_options=copy.deepcopy(old),height_m=1.8,
            **summary('high_detail_native',old))
        write(folder/'settings.json',settings);write(folder/'status.json',dict(state='error',stage='Interrupted',progress=90))
        (folder/'input.png').write_bytes(b'original');(folder/'workflow-input.png').write_bytes(b'workflow-original')
        v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]);f=np.array([[0,1,2]]);n=np.tile([0.,0.,1.],(3,1))
        recovery.save_mesh(folder,v,f,n,old,native._provenance(old))
        if stage=='uv_ready':
            donor=folder/'donor.glb';donor.write_bytes(b'UV donor');recovery.save_donor(folder,donor,old,{'triangles':1})
        return settings,old,(v,f,n)

    def test_really_legacy_pre_uv_and_uv_ready_clone_keep_raw_binding_and_sources(self):
        for stage in ['pre_uv','uv_ready']:
            with self.subTest(stage=stage),TemporaryDirectory() as directory:
                root=Path(directory);source=root/('a'*32);saved,old,arrays=self.fixture(source,stage)
                before=copy.deepcopy(saved);binding=recovery.binding(saved);manifest,payload=recovery.inspect(source,saved)
                self.assertNotIn('background_model',manifest['recipe']['12'])
                api=object.__new__(StudioAPI);api.g={'require_workflow_options':lambda *a,**k:None}
                revised,priority,files=api.retry_recipe(source,saved,0,{'resume_from_checkpoint':True})
                self.assertEqual(revised['workflow_options'],saved['workflow_options'])
                self.assertEqual(recovery.binding(revised),binding);self.assertEqual(saved,before)
                self.assertEqual(manifest['signature'],native.recovery_signature())
                target=root/('b'*32);target.mkdir()
                for path in files:(target/path.name).write_bytes(path.read_bytes())
                write(target/'settings.json',revised);recovery.clone(source,target,revised)
                cloned,copy_payload=recovery.inspect(target,revised)
                self.assertEqual(cloned,manifest);self.assertEqual(copy_payload.read_bytes(),payload.read_bytes())
                if stage=='pre_uv':
                    loaded=recovery.load_mesh(copy_payload)
                    for key,expected in zip(['vertices','faces','normals'],arrays):np.testing.assert_array_equal(loaded[key],expected)
                for filename in ['input.png','workflow-input.png']:
                    self.assertEqual((source/filename).read_bytes(),(target/filename).read_bytes())
                for change in [{'height_m':2.0},{'workflow_options':recipe(background_model='birefnet')}]:
                    with self.assertRaises(ValueError):
                        api.retry_recipe(source,saved,0,{'resume_from_checkpoint':True,**change})

    def test_resume_preserves_absence_of_options_and_checks_other_bound_fields(self):
        # A protocol test of raw serialization; absent-options eligibility is mocked,
        # not presented as a valid native checkpoint fixture.
        class FakeAPI:
            retry_recipe=StudioAPI.retry_recipe
        for with_options in [False,True]:
            saved=dict(workflow_id='high_detail_native',height_m=1.8)
            if with_options:saved['workflow_options']={'12':{'remove_background':True}}
            api=FakeAPI()
            def hydrated(folder,state,priority,changes):
                result=copy.deepcopy(state);result['workflow_options']=recipe();return result,priority,[]
            api.retry_recipe=hydrated
            with patch.object(recovery,'inspect'):
                revised,_,_=StudioAPI.retry_recipe(api,Path('.'),saved,0,{'resume_from_checkpoint':True})
            self.assertEqual('workflow_options' in revised,with_options)
            self.assertEqual(recovery.binding(revised),recovery.binding(saved))
            def changed_height(folder,state,priority,changes):return dict(state,height_m=2.0),priority,[]
            api.retry_recipe=changed_height
            with patch.object(recovery,'inspect'),self.assertRaisesRegex(ValueError,'preserve'):
                StudioAPI.retry_recipe(api,Path('.'),saved,0,{'resume_from_checkpoint':True})


if __name__=='__main__':unittest.main()
