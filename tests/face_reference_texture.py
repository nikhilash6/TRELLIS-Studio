"""Synthetic CPU proof of generic face projection, skips and preservation; no weights or GPU."""
from contextlib import ExitStack
import io
from pathlib import Path
from runpy import run_path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import face_reference_texture as face
from glb_data import accessor, image, read
from texture_projection import TextureProjectionCancelled

FIXTURES = run_path(str(ROOT / 'tests/texture_projection.py'))


class ReferenceFaceTextureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(prefix='trellis-face-texture-unit-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.source, self.reference = self.root / 'source.glb', self.root / 'reference.png'
        self.work = self.root / 'work'; self.work.mkdir()
        self.output = self.work / 'face.glb'
        FIXTURES['fixture'](self.source, occluder=False)
        doc, blob = read(self.source)
        position = doc['meshes'][0]['primitives'][0]['attributes']['POSITION']
        values = accessor(doc, blob, position); values[:, 0] *= .2
        entry = doc['accessors'][position]; entry.update(min=values.min(0).tolist(), max=values.max(0).tolist())
        view = doc['bufferViews'][entry['bufferView']]; start = view.get('byteOffset', 0)
        payload = bytearray(blob); payload[start:start + values.nbytes] = values.tobytes()
        FIXTURES['write_glb'](self.source, doc, bytes(payload))
        pixels = np.zeros((100, 80, 3), np.uint8)
        pixels[..., 0] = np.arange(80, dtype=np.uint8)[None, :] + 80
        pixels[..., 1] = np.arange(100, dtype=np.uint8)[:, None] + 30
        pixels[..., 2] = 100
        Image.fromarray(pixels).save(self.reference)
        self.detector = self.root / 'synthetic-detector.onnx'
        self.detector.write_bytes(b'SYNTHETIC DETECTOR: never executed')
        self.originals = self.source.read_bytes(), self.reference.read_bytes()
        self.source_points = np.array([[28, 40], [50, 40], [40, 50], [31, 65], [48, 65]], float)
        self.source_detection = np.array([10, 12, 60, 72], float), self.source_points, .95
        self.target_detection = np.array([240, 240, 240, 288], float), self.source_points * 4 + 200, .96

    def preview(self, source, output, *, camera, size):
        self.assertEqual(source, self.source); self.assertEqual(size, 768)
        picture = Image.new('RGBA', (size, size), (255, 0, 0, 0))
        ImageDraw.Draw(picture).rectangle((240, 240, 480, 528), fill=(120, 110, 100, 255))
        picture.save(output)
        return dict(camera=camera, image_size=[size, size])

    def detect(self, detector, pixels, label, size):
        if label == 'original image':
            self.assertEqual(pixels.shape, (100, 80, 3), 'Detect on the complete original, not its later crop.')
            self.assertEqual(size, 1024)
            return self.source_detection
        self.assertEqual(label, 'generated model'); self.assertEqual(size, 736)
        self.assertEqual(pixels.shape, (768, 768, 3))
        np.testing.assert_array_equal(pixels[0, 0], [74, 74, 74])
        return self.target_detection

    def mocks(self, *, real_detection=False):
        stack = ExitStack()
        stack.enter_context(patch.object(face, 'verified_face_detector', return_value=self.detector))
        stack.enter_context(patch.object(face.cv2.FaceDetectorYN, 'create', return_value=Mock()))
        stack.enter_context(patch.object(face, 'render_projection_preview', side_effect=self.preview))
        if not real_detection:
            stack.enter_context(patch.object(face, '_find_face', side_effect=self.detect))
        return stack

    def run_pass(self, **kwargs):
        return face.refine_face_reference(self.source, self.reference, self.output, self.work, **kwargs)

    def assert_originals(self):
        self.assertEqual((self.source.read_bytes(), self.reference.read_bytes()), self.originals)

    def test_generic_pipeline_uses_real_projector_and_only_changes_base_color(self):
        threads = cv2.getNumThreads()
        with self.mocks():
            report = self.run_pass()
        self.assertEqual(report['state'], 'applied', report)
        self.assertEqual(cv2.getNumThreads(), threads)
        self.assertTrue(report['source_preserved'] and report['reference_preserved'])
        self.assertGreater(report['preservation']['modified_texels'], 0)
        self.assertTrue(report['preservation']['geometry_uv_scene_equal'])
        self.assertTrue(report['preservation']['other_materials_equal'])
        self.assertTrue(report['preservation']['alpha_equal'])
        self.assertEqual(self.output.stat().st_nlink, 1)
        self.assert_originals()
        self.assertEqual(set(self.work.iterdir()), {self.output})
        self.assertEqual(report['options']['opacity'], .65)
        self.assertEqual(report['options']['feather'], .14)
        self.assertTrue(report['options']['linked_selection'])
        self.assertEqual(report['options']['mask_shape'], 'ellipse')
        self.assertNotEqual(report['source_sha256'], report['output_sha256'])
        self.assertEqual(face.verify_color_copy(self.source, self.output), report['preservation'])

    def test_source_crop_is_pixel_exact_and_preserves_full_image_landmarks(self):
        with Image.open(self.reference) as opened:
            original = opened.convert('RGBA')
        crop, rect, points, score, bounds = face._source_crop(original, self.source_detection)
        np.testing.assert_array_equal(crop, original.crop(bounds))
        four = np.vstack((self.source_points[:3], self.source_points[3:].mean(0)))
        np.testing.assert_allclose(points * crop.size - .5 + bounds[:2], four, atol=1e-12)
        self.assertTrue(np.all(points >= rect[:2]) and np.all(points <= rect[2:]))
        self.assertEqual(score, .95)
        self.assertLess(crop.width * crop.height, original.width * original.height)

    def test_head_frame_is_computed_from_geometry_and_uniform_scene_placement(self):
        vertices = np.array([[0, 0, 0], [-.1, 1, -.2], [.1, 1, .3]])
        frame = np.array(face.head_camera(vertices)['frame'])
        np.testing.assert_allclose(frame, [-.27, .58, .27, 1.12])
        transformed = face.head_camera(vertices * 2 + [5, -3, 10])
        np.testing.assert_allclose(transformed['frame'], frame * 2 + [5, -3, 5, -3])
        for invalid in [np.zeros((3, 3)), np.array([[-1, 0, 0], [1, 1, 0]]), np.array([[0, np.nan, 0]])]:
            with self.assertRaises(face.ProjectionSkipped): face.head_camera(invalid)

    def test_roi_guards_reject_features_outside_roi_and_invalid_detection(self):
        with Image.open(self.reference) as picture:
            bad = self.source_points.copy(); bad[0] = [0, 0]
            with self.assertRaises(face.ProjectionSkipped):
                face._source_crop(picture, (self.source_detection[0], bad, .95))
            with self.assertRaises(face.ProjectionSkipped):
                face._source_crop(picture, (self.source_detection[0], self.source_points, .79))

    def test_missing_component_skips_before_rendering_without_download_or_output(self):
        with patch.object(face, 'verified_face_detector', side_effect=RuntimeError('Fixture missing component')), \
             patch.object(face, 'render_projection_preview', side_effect=AssertionError('No rendering')):
            report = self.run_pass()
        self.assertEqual((report['state'], report['reason_code']), ('skipped', 'component'))
        self.assertFalse(self.output.exists()); self.assert_originals()

    def test_actual_face_detector_guards_reject_missing_ambiguous_and_low_confidence_faces(self):
        high = np.zeros((1, 15), np.float32); high[:, 14] = .95
        low = high.copy(); low[:, 14] = .79
        for detected in (None, np.vstack((high, high)), low):
            with self.subTest(detected='none' if detected is None else detected.shape), self.mocks(real_detection=True), \
                 patch.object(face.cv2.FaceDetectorYN, 'create', return_value=Mock(detect=lambda pixels: (None, detected))):
                report = self.run_pass()
            self.assertEqual((report['state'], report['reason_code']), ('skipped', 'source_detection'))
            self.assertFalse(self.output.exists()); self.assert_originals()

    def test_occupied_or_outside_destination_is_not_overwritten(self):
        self.output.write_bytes(b'preserved existing candidate')
        report = self.run_pass()
        self.assertEqual(report['state'], 'skipped')
        self.assertEqual(self.output.read_bytes(), b'preserved existing candidate')
        report = face.refine_face_reference(self.source, self.reference, self.root / 'outside.glb', self.work)
        self.assertEqual(report['state'], 'skipped')
        self.assertFalse((self.root / 'outside.glb').exists()); self.assert_originals()

    def test_modified_candidate_scene_is_rejected_before_publication(self):
        projector = face.project_texture
        def altered(source, reference, output, **kwargs):
            result = projector(source, reference, output, **kwargs)
            doc, binary = read(output); doc['nodes'][0]['name'] = 'Changed scene'
            FIXTURES['write_glb'](output, doc, binary)
            return result
        with self.mocks(), patch.object(face, 'project_texture', side_effect=altered):
            report = self.run_pass()
        self.assertEqual((report['state'], report['reason_code']), ('skipped', 'verification'))
        self.assertEqual(set(self.work.iterdir()), set()); self.assert_originals()

    def test_source_reference_mutation_is_detected_before_publication(self):
        projector = face.project_texture
        def mutate(source, reference, output, **kwargs):
            result = projector(source, reference, output, **kwargs)
            self.reference.write_bytes(self.originals[1] + b'SYNTHETIC external mutation')
            return result
        with self.mocks(), patch.object(face, 'project_texture', side_effect=mutate):
            report = self.run_pass()
        self.assertEqual((report['state'], report['reason_code']), ('skipped', 'input_changed'))
        self.assertFalse(report['reference_preserved'])
        self.assertFalse(self.output.exists())

    def test_render_projection_or_publication_failure_preserves_inputs_and_cleans_scratch(self):
        for method in ('render_projection_preview', 'project_texture'):
            with self.subTest(method=method), self.mocks(), patch.object(face, method, side_effect=OSError('Synthetic failure')):
                report = self.run_pass()
            self.assertEqual(report['state'], 'skipped'); self.assert_originals()
            self.assertEqual(set(self.work.iterdir()), set())
        with self.mocks(), patch.object(Path, 'rename', side_effect=OSError('Synthetic publication failure')):
            report = self.run_pass()
        self.assertEqual((report['state'], report['reason_code']), ('skipped', 'publication'))
        self.assertEqual(set(self.work.iterdir()), set()); self.assert_originals()

    def test_cancellation_and_interrupted_error_propagate_without_output(self):
        with self.assertRaises(TextureProjectionCancelled): self.run_pass(cancelled=lambda: True)
        with self.mocks(), patch.object(face, 'project_texture', side_effect=InterruptedError('Cancelled')):
            with self.assertRaises(InterruptedError): self.run_pass()
        self.assertEqual(set(self.work.iterdir()), set()); self.assert_originals()


if __name__ == '__main__': unittest.main()
