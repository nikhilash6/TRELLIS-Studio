"""CPU evidence checks: exact conditioning pixels, immutable raw geometry and optional failures."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import native_high_detail as native
import native_generation_capture as capture
from generation_geometry import read_stages


def previous_prepare(path, padding, max_size):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert('RGBA')
    scale = min(1, max_size / max(image.size))
    if scale < 1:
        image = image.resize((int(image.width * scale), int(image.height * scale)), Image.Resampling.LANCZOS)
    rows, columns = np.where(np.asarray(image)[:, :, 3] > .8 * 255)
    x, y = (int(columns.min()) + int(columns.max())) / 2, (int(rows.min()) + int(rows.max())) / 2
    half = max(int(columns.max()) - int(columns.min()), int(rows.max()) - int(rows.min())) // 2
    cropped = np.asarray(image.crop((x-half, y-half, x+half, y+half))).astype(np.float32) / 255
    rgb = Image.fromarray((cropped[:, :, :3] * cropped[:, :, 3:4] * 255).astype(np.uint8))
    return ImageOps.expand(rgb, border=padding, fill=(0, 0, 0))


class Tensor:
    def __init__(self, value): self.value = value
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.value


class CaptureTests(unittest.TestCase):
    def test_exact_preparation_capture_preserves_existing_sampling_input(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            rgba = np.zeros((91, 77, 4), dtype=np.uint8)
            rgba[5:80, 18:70] = [177, 82, 43, 255]
            rgba[8:78, 16:18] = [190, 130, 110, 150]
            source = folder/'source.png'
            Image.fromarray(rgba).save(source)
            for size, padding in [(2048,25), (64,7), (40,0)]:
                result = native._prepare_image(source, padding=padding, remove_background=False,
                                               max_size=size, capture_folder=folder)
                previous = previous_prepare(source, padding, size)
                self.assertEqual((result.size, result.tobytes()), (previous.size, previous.tobytes()))
                with Image.open(folder/capture.CONDITIONING_FILE) as saved:
                    self.assertEqual(saved.tobytes(), result.tobytes())
                report = json.loads((folder/capture.REFERENCE_FILE).read_text())
                self.assertEqual(report['source_size'], [77,91])
                self.assertTrue(report['source_had_alpha'])
                self.assertEqual(report['conditioning_sha256'], hashlib.sha256((folder/capture.CONDITIONING_FILE).read_bytes()).hexdigest())
                self.assertNotIn(str(source), json.dumps(report))
                self.assertFalse(any(path.suffix == '.tmp' for path in folder.iterdir()))

    def test_background_removal_is_the_same_single_call_and_captures_effective_mask(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory); source = folder/'source.png'
            Image.new('RGB',(90,110),(220,190,170)).save(source)
            mask = Image.new('RGBA',(90,110),(70,120,190,0))
            mask.paste((70,120,190,255),(11,4,80,100))
            with patch.dict(sys.modules, {'rembg':SimpleNamespace(remove=lambda image: mask)}):
                result = native._prepare_image(source, padding=25, remove_background=True,
                                               max_size=2048, capture_folder=folder)
            report = json.loads((folder/capture.REFERENCE_FILE).read_text())
            self.assertEqual(report['foreground_bounds'], [11,4,80,100])
            self.assertTrue(report['background_removed'])
            with Image.open(folder/capture.CUTOUT_FILE) as saved:
                self.assertEqual(saved.tobytes(), mask.tobytes())
            self.assertEqual(result.mode, 'RGB')

    def test_evidence_failure_keeps_the_conditioning_image_and_no_temporary(self):
        with TemporaryDirectory() as directory:
            folder=Path(directory); source=folder/'source.png'
            Image.new('RGB',(80,100),'white').save(source)
            expected=previous_prepare(source,25,2048)
            with patch.object(capture.os,'replace',side_effect=OSError('fixture')):
                actual=native._prepare_image(source,padding=25,remove_background=False,max_size=2048,capture_folder=folder)
            self.assertEqual(actual.tobytes(),expected.tobytes())
            self.assertEqual(list(folder.iterdir()),[source])

    def test_raw_capture_measures_before_repair_and_rotates_only_the_preview(self):
        vertices=np.array([[0,0,0],[1,0,0],[0,2,0],[0,0,.002]],dtype=np.float32)
        faces=np.array([[0,1,2],[0,1,3]],dtype=np.int32)
        before=vertices.tobytes()+faces.tobytes()
        mesh=SimpleNamespace(vertices=Tensor(vertices),faces=Tensor(faces))
        with TemporaryDirectory() as directory, patch('workflow_previews.save_preview') as preview:
            capture.capture_decoded(Path(directory),mesh,{'reorient_vertices':'90 degrees'})
            stage=read_stages(directory)[0]
            self.assertEqual(stage['stage'],'decoded');self.assertTrue(stage['near_planar'])
            display=preview.call_args.args[3]
            self.assertTrue(np.array_equal(display[:,1],vertices[:,2]))
            self.assertTrue(np.array_equal(display[:,2],-vertices[:,1]))
            self.assertEqual(preview.call_args.args[1],capture.DECODED_FILE)
        self.assertEqual(before,vertices.tobytes()+faces.tobytes())

    def test_invalid_raw_evidence_does_not_raise(self):
        with TemporaryDirectory() as directory:
            capture.capture_decoded(Path(directory),object(),{'reorient_vertices':'90 degrees'})
            self.assertEqual(list(Path(directory).iterdir()),[])

    def test_optional_mesh_capacity_failure_still_keeps_measurement_and_preview(self):
        mesh=SimpleNamespace(vertices=Tensor(np.array([[0,0,0],[1,0,0],[0,1,.1]],dtype=np.float32)),
                             faces=Tensor(np.array([[0,1,2]],dtype=np.int32)))
        checkpoint=SimpleNamespace(save_geometry_checkpoint=lambda *args: (_ for _ in ()).throw(ValueError('capacity')))
        with TemporaryDirectory() as directory, patch.dict(sys.modules,{'pixal3d_worker':checkpoint}), patch('workflow_previews.save_preview') as preview:
            folder=Path(directory);(folder/'.capture-native-geometry').touch()
            capture.capture_decoded(folder,mesh,{'reorient_vertices':'90 degrees'})
            self.assertEqual(read_stages(folder)[0]['stage'],'decoded')
            self.assertEqual(preview.call_count,1)


if __name__ == '__main__': unittest.main()
