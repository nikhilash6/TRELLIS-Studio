"""CPU/stdlib support-export privacy, bounded reads and immutable input checks."""
import io
import json
from pathlib import Path
import stat
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generation_support as support


class SupportExport(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.folder = Path(self.temporary.name) / 'job'
        self.folder.mkdir()
    def tearDown(self):self.temporary.cleanup()
    def write(self, name, value):
        path=self.folder/name
        path.write_text(json.dumps(value) if not isinstance(value, str) else value, encoding='utf-8')
        return path
    def unpack(self):
        data=support.build_support(self.folder, studio_version='3.19.0')
        self.assertLessEqual(len(data), support.MAX_ZIP_BYTES)
        with ZipFile(io.BytesIO(data)) as archive:return {name:archive.read(name) for name in archive.namelist()}
    def stage(self):
        return dict(stage='first_repair',frame='stage_local',vertices=8,triangles=12,
            min_to_max_extent=.002,bounds_min=[-.5,-.5,-.001],bounds_max=[.5,.5,.001],
            dimensions=[1.,1.,.002],near_planar=True,private_path='must not escape')
    def test_log_redacts_paths_credentials_emails_and_private_names(self):
        self.write('settings.json',dict(workflow_id='high_detail_native',seed=42,name='Private asset name'))
        self.write('generation.log',r'''Sampling shape: 50 steps, guidance 6.5; CPU/GPU offload.
File "C:\fixture\My Project\model.glb", line 42
Checkpoint D:\private\weights\model.gguf
Input /srv/fixture/private/model.glb
File "../private folder/source.png"
relative/private/model.glb
UNC \\server\private\source.png
Authorization: Bearer abcsecret
Cookie: session=privatecookie
HF_TOKEN=customsecret
STUDIO_API_KEY="words with spaces"
--password "not for sharing"
email alice@example.test
https://private.example.test/path?token=querysecret
ghp_SYNTHETIC_ONLY_NOT_A_VALID_GITHUB_TOKEN
eyJabcdefghijkl.abcdefghijklmnop.abcdefghijklmnop
-----BEGIN CERTIFICATE-----
syntheticcertificatebody
-----END CERTIFICATE-----
Private asset name
Warning: first repair produced a thin mesh.
''')
        members=self.unpack();text=members['generation.log'].decode()
        for value in ('My Project','/srv/fixture','private','abcsecret','privatecookie','customsecret','words with spaces',
                      'not for sharing','querysecret','ghp_','eyJ','syntheticcertificatebody','Private asset name'):
            # Placeholders contain the word private; concrete source strings must not survive.
            if value=='private':continue
            self.assertNotIn(value,text)
        self.assertIn('Sampling shape: 50 steps, guidance 6.5; CPU/GPU offload.',text)
        self.assertIn('Warning: first repair produced a thin mesh.',text)
        self.assertTrue(json.loads(members['support.json'])['log']['redactions'])
    def test_context_is_typed_and_drops_arbitrary_fields(self):
        settings=dict(workflow_id='high_detail_native',engine='studio_workflow',seed=12345,height_m=1.,
            geometry_backend='trellis2_gguf',name='private title',prompt='secret prompt',token='secret token',
            workflow_options={'17':dict(shape_steps=50,shape_guidance_strength=6.5,source_path='/private',
                                       low_vram=True,modelname='/private'),
                              '44':dict(model_format='GGUF Q4_K_M',low_vram=True,api_key='secret'),
                              'arbitrary':dict(secret='private')})
        safe=support.settings_context(settings)
        self.assertEqual(safe['seed'],12345)
        self.assertEqual(safe['workflow_options']['17']['shape_steps'],50)
        self.assertEqual(safe['workflow_options']['44'],dict(model_format='GGUF Q4_K_M',low_vram=True))
        self.assertNotIn('private',json.dumps(safe));self.assertNotIn('secret',json.dumps(safe))
        malformed=dict(settings,geometry_backend=[],height_m=float('nan'),seed=10**1000,
                       workflow_options={'17':{'shape_steps':float('inf'),'max_num_tokens':10**1000}})
        self.assertNotIn('workflow_options',support.settings_context(malformed))
        for value in (True, False):
            safe=support.settings_context({'workflow_options':{'25':{'face_reference':value}}})
            self.assertIs(safe['workflow_options']['25']['face_reference'],value)
        for value in (1, 'true', [], None):
            self.assertNotIn('workflow_options',support.settings_context({'workflow_options':{'25':{'face_reference':value}}}))
    def test_preparation_metadata_whitelist_and_bounds(self):
        data=dict(version=1,source_size=[250,400],prepared_size=[512,512],conditioning_size=[1024,1024],
            foreground_bounds=[4,5,220,390],foreground_fraction=.6,padding=25,max_size=2048,
            background_removed=True,source_had_alpha=False,touches_border=True,
            conditioning_sha256='a'*64,cutout_sha256='b'*64,
            warnings=['foreground_touches_border','opaque_background_retained','secret path'],
            source_path='/private',source_image='base64 secret',account_token='secret')
        safe=support.preparation_context(data)
        self.assertEqual(safe['source_size'],[250,400]);self.assertEqual(len(safe['warnings']),2)
        self.assertNotIn('secret',json.dumps(safe));self.assertNotIn('private',json.dumps(safe))
        for key,value in [('max_size',9000),('foreground_fraction',float('nan')),('padding',True),
                          ('conditioning_sha256','private'),('foreground_bounds',[4,5,1,2])]:
            self.assertNotIn(key,support.preparation_context(dict(data,**{key:value})))
        self.assertEqual(support.preparation_context(dict(data,version=True)),{})
    def test_zip_has_only_six_safe_members_and_sources_are_unchanged(self):
        self.write('generation.log','Final geometry: 12 triangles.\n')
        self.write('settings.json',dict(workflow_id='high_detail_native',seed=42,name='do not share'))
        self.write('geometry-stages.json',dict(version=1,stages=[self.stage()]))
        self.write(support.PREPARATION_FILE,dict(version=1,foreground_fraction=.5,token='private'))
        (self.folder/'input.png').write_bytes(b'PRIVATE IMAGE')
        (self.folder/'model.glb').write_bytes(b'PRIVATE MESH')
        (self.folder/'server.json').write_bytes(b'PRIVATE CREDENTIALS')
        before={p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in self.folder.iterdir()}
        members=self.unpack()
        self.assertEqual(set(members),{'README.txt','support.json','generation.log','settings.json',
                                       'geometry-stages.json',support.PREPARATION_FILE})
        self.assertNotIn(b'PRIVATE',b''.join(members.values()))
        stages=json.loads(members['geometry-stages.json'])['stages']
        self.assertEqual(stages[0]['dimensions'],[1.,1.,.002]);self.assertNotIn('private_path',stages[0])
        self.assertEqual(before,{p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in self.folder.iterdir()})
    def test_failed_or_older_job_needs_no_model_and_reports_absences(self):
        self.assertFalse(support.support_available(self.folder))
        with self.assertRaises(FileNotFoundError):support.build_support(self.folder)
        self.write('generation.log','Error: repair failed.\n')
        self.assertTrue(support.support_available(self.folder))
        manifest=json.loads(self.unpack()['support.json'])
        self.assertFalse(manifest['preparation']['measured_metadata']);self.assertEqual(manifest['geometry']['measured_stages'],0)
        self.assertFalse(manifest['source_images_included'])
    def test_invalid_or_oversized_json_is_not_echoed(self):
        self.write('generation.log','Sampling done.\n')
        self.write('settings.json','SECRET'*(support.MAX_JSON_BYTES//6+1))
        self.write('geometry-stages.json',dict(version=1,stages=[dict(stage=[],frame={},private='secret')]))
        self.write(support.PREPARATION_FILE,'{private malformed')
        members=self.unpack()
        self.assertEqual(json.loads(members['settings.json']),{})
        self.assertEqual(json.loads(members['geometry-stages.json'])['stages'],[])
        self.assertEqual(json.loads(members[support.PREPARATION_FILE]),{})
    def test_long_log_uses_bounded_tail_and_skips_partial_or_opaque_lines(self):
        path=self.write('generation.log','secretprefix'+'x'*support.MAX_LOG_BYTES+'\nLast stage: failed.\n')
        before=path.read_bytes();members=self.unpack();text=members['generation.log'].decode()
        self.assertNotIn('secretprefix',text);self.assertIn('Last stage: failed.',text)
        self.assertTrue(json.loads(members['support.json'])['log']['truncated'])
        self.assertEqual(before,path.read_bytes())
        text,_=support.sanitize_log('a'*100+'\n'+'x '*5000+'\nnext stage\n')
        self.assertIn('[long or opaque log line omitted]',text);self.assertIn('next stage',text)
    def test_control_characters_cannot_hide_email_or_token_labels(self):
        text,_=support.sanitize_log('a\u200blice@example.test\nGH_\x00TOKEN=private-value\n')
        self.assertNotIn('example.test',text);self.assertNotIn('private-value',text)
    def test_links_are_rejected_without_reading_another_job(self):
        outside=Path(self.temporary.name)/'outside.log';outside.write_text('OUTSIDE SECRET',encoding='utf-8')
        try:(self.folder/'generation.log').symlink_to(outside)
        except OSError:self.skipTest('This host cannot create an unprivileged symlink.')
        self.assertFalse(support.support_available(self.folder))
        self.write('geometry-stages.json',dict(version=1,stages=[self.stage()]))
        self.assertNotIn(b'OUTSIDE SECRET',b''.join(self.unpack().values()))
        linked=Path(self.temporary.name)/'linked-job';linked.symlink_to(self.folder,target_is_directory=True)
        self.assertFalse(support.support_available(linked))
    def test_reparse_and_hardlink_metadata_are_rejected_without_creating_links(self):
        self.assertFalse(support._plain(SimpleNamespace(st_mode=stat.S_IFREG,st_nlink=2,st_file_attributes=0)))
        self.assertFalse(support._plain(SimpleNamespace(st_mode=stat.S_IFREG,st_nlink=1,st_file_attributes=0x400)))
    def test_open_identity_swap_cannot_read_other_job_data(self):
        self.write('generation.log','Own log.\n')
        outside=Path(self.temporary.name)/'other.log';outside.write_text('OTHER ACCOUNT SECRET',encoding='utf-8')
        real_open=support.os.open
        def swapped(path,flags):return real_open(outside,flags)
        with patch.object(support.os,'open',side_effect=swapped):members=self.unpack()
        self.assertNotIn(b'OTHER ACCOUNT SECRET',b''.join(members.values()))
        self.assertFalse(json.loads(members['support.json'])['log']['available'])

if __name__=='__main__':unittest.main()
