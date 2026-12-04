"""CPU checks for geometry tracing, thin intentional assets and support privacy."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generation_geometry as geometry
from model_diagnostics import diagnose, VERSION


class GeometryMeasurements(unittest.TestCase):
    def test_records_existing_cpu_arrays_without_mutation_and_preserves_prior_stages(self):
        mesh = trimesh.creation.box(extents=[1, 1, .002225])
        before = hashlib.sha256(mesh.vertices.tobytes() + mesh.faces.tobytes()).hexdigest()
        with TemporaryDirectory() as directory:
            geometry.record(directory, 'decoded', mesh.vertices, mesh.faces, frame='gltf_y_up')
            rotated = mesh.vertices[:, [2, 0, 1]]
            geometry.record(directory, 'first_repair', rotated, mesh.faces, frame='stage_local')
            stages = geometry.read_stages(directory)
            self.assertEqual(len(stages), 2)
            self.assertEqual(stages[0]['triangles'], 12)
            self.assertTrue(all(stage['near_planar'] for stage in stages))
            self.assertAlmostEqual(stages[0]['min_to_max_extent'], stages[1]['min_to_max_extent'])
            geometry.record(directory, 'first_repair', rotated, mesh.faces, frame='stage_local')
            self.assertEqual(len(geometry.read_stages(directory)), 2)
        self.assertEqual(before, hashlib.sha256(mesh.vertices.tobytes() + mesh.faces.tobytes()).hexdigest())

    def test_long_arrays_are_chunked_and_rods_are_not_classed_as_planar(self):
        points = np.tile([[0., 0., 0.], [1., .001, .001]], (40000, 1))
        result = geometry.measure(points, 100)
        self.assertEqual(result['vertices'], 80000)
        self.assertFalse(result['near_planar'])
        for points in ([], [[0, 1]], [[0, 0, float('nan')]]):
            with self.assertRaises((ValueError, TypeError)):
                geometry.measure(points, 0)

    def test_failed_write_preserves_previous_measurement_and_removes_temporary(self):
        mesh = trimesh.creation.box()
        with TemporaryDirectory() as directory:
            geometry.record(directory, 'decoded', mesh.vertices, mesh.faces, frame='gltf_y_up')
            target = Path(directory) / geometry.FILE
            previous = target.read_bytes()
            with patch.object(geometry.os, 'replace', side_effect=OSError('fixture')):
                geometry.record(directory, 'textured', mesh.vertices, mesh.faces, frame='gltf_y_up')
            self.assertEqual(target.read_bytes(), previous)
            self.assertEqual(list(Path(directory).iterdir()), [target])

    def test_support_data_excludes_paths_prompts_names_and_unmeasured_fields(self):
        settings = dict(workflow_id='high_detail_native', engine='comfyui', seed=42,
                        name='private name', prompt='private prompt', root='private/path', token='secret',
                        workflow_options={'25': {'prompt': 'private prompt'}}, resolution=1024)
        self.assertEqual(geometry.generation_context(settings), dict(workflow_id='high_detail_native',
                         engine='comfyui', seed=42, resolution=1024))
        mesh = trimesh.creation.box()
        with TemporaryDirectory() as directory:
            geometry.record(directory, 'decoded', mesh.vertices, mesh.faces, frame='gltf_y_up')
            path = Path(directory) / geometry.FILE
            data = json.loads(path.read_text())
            data['stages'][0]['private_path'] = 'secret'
            path.write_text(json.dumps(data))
            self.assertNotIn('secret', json.dumps(geometry.read_stages(directory)))
            path.write_text('{')
            self.assertEqual(geometry.read_stages(directory), [])

    def test_diagnostics_thin_surface_is_informational_and_original_is_unchanged(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            mesh = trimesh.creation.box(extents=[1, 1, .002225])
            source = folder / 'model.glb'
            source.write_bytes(trimesh.Scene(mesh).export(file_type='glb'))
            before = source.read_bytes()
            (folder / 'settings.json').write_text(json.dumps(dict(workflow_id='high_detail_native',
                       seed=12, name='do not share', private_path='do not share')))
            geometry.record(folder, 'first_repair', mesh.vertices, mesh.faces, frame='stage_local')
            report = diagnose(folder)
            self.assertEqual(report['version'], VERSION)
            thin = next(item for item in report['issues'] if item['code'] == 'thin_extent')
            self.assertEqual(thin['severity'], 'info')
            self.assertEqual(report['generation'], dict(workflow_id='high_detail_native', seed=12))
            self.assertEqual(len(report['geometry_stages']), 1)
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(diagnose(folder)['created'], report['created'])


if __name__ == '__main__':
    unittest.main()
