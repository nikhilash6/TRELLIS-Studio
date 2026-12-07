"""Exact Hi3D phase recipes and lossless reference handoffs without inference."""
import copy
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import hi3d_phases as phases

try:
    import torch
except ImportError:
    torch = None


class GraphPhases(unittest.TestCase):
    def test_all_capture_filenames_belong_to_the_public_preview_catalogue(self):
        from workflow_previews import FILES
        self.assertTrue(phases.IMAGE_NAMES <= set(FILES))
        self.assertTrue(phases.MESH_NAMES <= set(FILES))

    def test_all_original_nodes_values_and_edges_are_used_exactly_once(self):
        for resolution in (1024, 1536):
            full = json.loads((ROOT / 'comfy_workflows' / f'hi3d-ultratex-{resolution}.json').read_text(encoding='utf-8'))['prompt']
            full['24']['inputs'].update(seed=123456, steps=17)
            full['42']['inputs']['steps'] = 27
            full['377']['inputs']['texture_size'] = 4096
            full['374']['inputs']['atlas_size'] = 4096
            full['7']['inputs']['value'] = False
            before = copy.deepcopy(full)
            outputs = {phase: phases.build_phase(full, phase, ROOT / 'temp' / 'phase-fixture', resolution)
                       for phase in ('geometry', 'uv', 'prompts', 'materials')}
            occurrences = {}
            for phase, graph in outputs.items():
                for key in full.keys() & graph.keys():
                    occurrences[key] = occurrences.get(key, 0) + 1
                    original = copy.deepcopy(full[key])
                    for field, value in original['inputs'].items():
                        if phase == 'uv' and key == '337' and field == 'mesh': value = ['900', 0]
                        if phase == 'prompts' and key == '383' and field == 'input_1': value = ['900', 0]
                        if phase == 'materials' and isinstance(value, list):
                            value = {'338': ['900', 0], '383': ['900', 0], '1': ['901', 0], '3': ['901', 1],
                                     '357': ['902', 0], '376': ['902', 1]}.get(value[0], value)
                        self.assertEqual(graph[key]['inputs'][field], value, (resolution, phase, key, field))
                    self.assertEqual(graph[key]['class_type'], original['class_type'])
            self.assertEqual(occurrences, dict.fromkeys(full, 1))
            self.assertEqual(full, before)
            self.assertTrue(all(int(key) >= 354 for key in outputs['materials']))
            self.assertEqual(outputs['materials']['375']['inputs']['reference'], ['901', 0])
            self.assertEqual(outputs['materials']['375']['inputs']['mask'], ['901', 1])
            self.assertEqual(outputs['prompts']['383']['inputs']['input_1'], ['900', 0])
            self.assertEqual(outputs['prompts']['383']['inputs']['input_2'], ['356', 0])
            self.assertEqual(outputs['prompts']['902']['inputs']['positive'], ['357', 0])
            self.assertEqual(outputs['prompts']['902']['inputs']['negative'], ['376', 0])
            self.assertEqual(outputs['prompts']['902']['class_type'], 'StudioHi3DSaveConditioning')
            self.assertEqual(outputs['materials']['902']['class_type'], 'StudioHi3DLoadConditioning')
            self.assertEqual(outputs['materials']['902']['inputs']['folder'], outputs['prompts']['902']['inputs']['folder'])
            self.assertEqual(set(outputs['prompts']) & set(full), {'356', '357', '376', '383'})
            self.assertFalse({'356', '357', '376', '383'} & set(outputs['materials']))
            for stage in ('358', '364'):
                self.assertEqual(outputs['materials'][stage]['inputs']['positive'], ['902', 0])
                self.assertEqual(outputs['materials'][stage]['inputs']['negative'], ['902', 1])
            self.assertEqual(outputs['materials']['374']['inputs']['mesh'], ['900', 0])
            self.assertEqual(outputs['geometry']['900']['inputs']['mesh'], ['47' if resolution == 1024 else '51', 0])
            self.assertEqual(outputs['uv']['902']['inputs']['mesh'], ['338', 0])
            self.assertEqual(outputs['materials']['1101']['inputs']['image'], ['375', 3])
            self.assertEqual(outputs['materials']['1105']['inputs']['source'], ['358', 3])

    def test_invalid_phase_resolution_or_unresolved_dependency_is_rejected(self):
        full = json.loads((ROOT / 'comfy_workflows' / 'hi3d-ultratex-1024.json').read_text(encoding='utf-8'))['prompt']
        for phase, resolution in [('unknown', 1024), ('geometry', True), ('uv', 512)]:
            with self.assertRaises(ValueError): phases.build_phase(full, phase, ROOT, resolution)
        full['375']['inputs']['reference'] = ['not-present', 0]
        with self.assertRaises(ValueError): phases.build_phase(full, 'materials', ROOT, 1024)

    def test_prompt_coupling_and_cross_process_socket_drift_is_rejected(self):
        full = json.loads((ROOT / 'comfy_workflows' / 'hi3d-ultratex-1024.json').read_text(encoding='utf-8'))['prompt']
        for node, field, value in [('383', 'input_1', ['338', 1]), ('383', 'input_2', ['355', 0]),
                                   ('357', 'clip', ['356', 0]), ('376', 'clip', ['383', 0])]:
            changed = copy.deepcopy(full)
            changed[node]['inputs'][field] = value
            with self.subTest(node=node, field=field), self.assertRaises(ValueError):
                phases.build_phase(changed, 'prompts', ROOT, 1024)
        for node, field, value in [('374', 'mesh', ['383', 1]), ('358', 'positive', ['357', 1]),
                                   ('364', 'negative', ['376', 1])]:
            changed = copy.deepcopy(full)
            changed[node]['inputs'][field] = value
            with self.subTest(node=node, field=field), self.assertRaises(ValueError):
                phases.build_phase(changed, 'materials', ROOT, 1024)

    def test_registered_nodes_are_job_bound_and_use_actual_socket_types(self):
        latest = ModuleType('comfy_api.latest')
        latest.Types = SimpleNamespace(MESH=SimpleNamespace)
        nodes = SimpleNamespace(NODE_CLASS_MAPPINGS={})
        with TemporaryDirectory() as directory, patch.dict(sys.modules, {'comfy_api.latest': latest}):
            job = Path(directory).resolve()
            registered = phases.register_nodes(nodes, job)
            self.assertEqual(registered['StudioHi3DSaveMesh'].RETURN_TYPES, ('MESH',))
            self.assertTrue(registered['StudioHi3DSaveMesh'].OUTPUT_NODE)
            self.assertEqual(registered['StudioHi3DLoadReferences'].RETURN_TYPES, ('IMAGE', 'MASK'))
            self.assertEqual(registered['StudioHi3DLoadConditioning'].RETURN_TYPES, ('CONDITIONING', 'CONDITIONING'))
            self.assertTrue(registered['StudioHi3DSaveConditioning'].OUTPUT_NODE)
            self.assertEqual(registered['StudioHi3DSaveConditioning'].INPUT_TYPES()['required'], {
                'positive': ('CONDITIONING',), 'negative': ('CONDITIONING',), 'folder': ('STRING',)})
            self.assertEqual(registered['StudioHi3DCapturePrepared'].INPUT_TYPES()['required']['source'], ('UTX_TEXTURE_SETUP',))
            self.assertEqual(registered['StudioHi3DCaptureViews'].INPUT_TYPES()['required']['views'], ('UTX_VIEW_COLLECTION',))
            with patch.object(phases, 'load_mesh') as load:
                with self.assertRaises(ValueError): registered['StudioHi3DLoadMesh']().execute(str(job / 'other'))
                load.assert_not_called()
                load.return_value = object()
                self.assertEqual(registered['StudioHi3DLoadMesh']().execute(str(job / 'hi3d-handoff' / 'uv')), (load.return_value,))
            with self.assertRaises(ValueError): phases.register_nodes(nodes, job)

    def test_conditioning_nodes_delegate_exact_objects_and_only_the_job_bound_directory(self):
        latest = ModuleType('comfy_api.latest')
        latest.Types = SimpleNamespace(MESH=SimpleNamespace)
        nodes = SimpleNamespace(NODE_CLASS_MAPPINGS={})
        positive, negative = object(), object()
        save, load = Mock(), Mock(return_value=(positive, negative))
        transport = SimpleNamespace(save_conditioning=save, load_conditioning=load)
        with TemporaryDirectory() as directory, patch.dict(sys.modules, {
                'comfy_api.latest': latest, 'hi3d_conditioning': transport}):
            job = Path(directory).resolve()
            registered = phases.register_nodes(nodes, job)
            target = job / 'hi3d-handoff' / 'conditioning'
            for key, args in [('StudioHi3DSaveConditioning', (positive, negative)),
                              ('StudioHi3DLoadConditioning', ())]:
                for invalid in (job / 'conditioning', job / 'hi3d-handoff' / 'uv', job.parent / 'conditioning'):
                    with self.assertRaises(ValueError): registered[key]().execute(*args, str(invalid))
            save.assert_not_called(); load.assert_not_called()
            self.assertEqual(registered['StudioHi3DSaveConditioning']().execute(positive, negative, str(target)), ())
            save.assert_called_once_with(positive, negative, target)
            self.assertEqual(registered['StudioHi3DLoadConditioning']().execute(str(target)), (positive, negative))
            load.assert_called_once_with(target)


@unittest.skipIf(torch is None, 'Requires the existing CPU-capable Torch runtime')
class References(unittest.TestCase):
    def test_registered_prompt_material_handoff_keeps_real_conditioning_exact(self):
        latest = ModuleType('comfy_api.latest')
        latest.Types = SimpleNamespace(MESH=SimpleNamespace)
        nodes = SimpleNamespace(NODE_CLASS_MAPPINGS={})
        positive = [[torch.arange(6, dtype=torch.bfloat16).reshape(1, 2, 3),
                     {'pooled_output': torch.tensor([[.125, .75]]), 'attention_mask': torch.tensor([[1, 0]])}]]
        negative = [[torch.zeros((1, 2, 3), dtype=torch.bfloat16), {'pooled_output': None}]]
        original = positive[0][0].clone()
        with TemporaryDirectory() as directory, patch.dict(sys.modules, {'comfy_api.latest': latest}):
            job = Path(directory).resolve()
            registered = phases.register_nodes(nodes, job)
            folder = job / 'hi3d-handoff' / 'conditioning'
            self.assertEqual(registered['StudioHi3DSaveConditioning']().execute(positive, negative, str(folder)), ())
            before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
            restored, restored_negative = registered['StudioHi3DLoadConditioning']().execute(str(folder))
            self.assertEqual(restored[0][0].dtype, torch.bfloat16)
            self.assertTrue(torch.equal(restored[0][0], positive[0][0]))
            self.assertTrue(torch.equal(restored[0][1]['pooled_output'], positive[0][1]['pooled_output']))
            self.assertTrue(torch.equal(restored[0][1]['attention_mask'], positive[0][1]['attention_mask']))
            self.assertTrue(torch.equal(restored_negative[0][0], negative[0][0]))
            self.assertIsNone(restored_negative[0][1]['pooled_output'])
            restored[0][0].zero_()
            self.assertTrue(torch.equal(positive[0][0], original))
            self.assertEqual({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}, before)
            del restored, restored_negative

    def test_reference_and_soft_mask_are_exact_private_cow_tensors(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            image = torch.tensor([[[[.123456, .234567, .345678], [.456789, .567891, .678912]]]])
            mask = torch.tensor([[[.1234567, .9876543]]])
            phases.save_references(image, mask, folder)
            before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
            restored, restored_mask = phases.load_references(folder)
            self.assertEqual(restored.numpy().tobytes(), image.numpy().tobytes())
            self.assertEqual(restored_mask.numpy().tobytes(), mask.numpy().tobytes())
            restored.mul_(0); restored_mask.mul_(0)
            self.assertEqual({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}, before)
            del restored, restored_mask
            with self.assertRaises(ValueError): phases.save_references(image, mask, folder)

    def test_hash_paths_and_dimensions_are_validated(self):
        for kind in ('hash', 'path', 'shape', 'extra'):
            with self.subTest(kind=kind), TemporaryDirectory() as directory:
                folder = Path(directory)
                phases.save_references(torch.zeros((1, 2, 2, 3)), torch.ones((1, 2, 2)), folder)
                path = folder / 'manifest.json'
                manifest = json.loads(path.read_text(encoding='utf-8'))
                if kind == 'hash': manifest['tensors']['mask']['sha256'] = '0'*64
                elif kind == 'path': manifest['tensors']['image']['file'] = '../image.npy'
                elif kind == 'shape': manifest['tensors']['image']['shape'] = [1, 9999999999999, 2, 3]
                elif kind == 'extra': (folder / 'extra').write_text('extra', encoding='utf-8')
                path.write_text(json.dumps(manifest), encoding='utf-8')
                with self.assertRaises(ValueError): phases.load_references(folder)

    def test_bad_mask_dimensions_do_not_publish_any_files(self):
        with TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                phases.save_references(torch.zeros((1, 2, 2, 3)), torch.zeros((1, 1, 2)), directory)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
