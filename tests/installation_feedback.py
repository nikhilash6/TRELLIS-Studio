"""Exercise transfer telemetry and explicit experimental choices without network or GPU."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from installer.download_progress import DownloadProgress, read_progress
import native_experimental as experimental
import native_game_profile as native


class Feedback(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(io.StringIO()))

    def test_partial_transfer_speed_eta_stall_and_recovery(self):
        clock = [0.]
        progress = DownloadProgress(self.root, 'weights.bin', 1000, clock=lambda: clock[0])
        progress.start(100, 1000, resumed=True)
        clock[0] = 2
        progress.update(300)
        state = read_progress(self.root)
        self.assertEqual((state['received_bytes'], state['bytes_per_second'], state['eta_seconds']), (300, 100, 7))
        self.assertTrue(state['resumed'])
        clock[0] = 13
        progress.heartbeat()
        state = read_progress(self.root)
        self.assertEqual(state['phase'], 'waiting')
        self.assertIsNone(state['eta_seconds'])
        self.assertIsNone(state['bytes_per_second'])
        clock[0] = 14
        progress.update(400)
        self.assertEqual(read_progress(self.root)['phase'], 'downloading')
        progress.update(1000)
        progress.emit('verifying', force=True)
        self.assertEqual(read_progress(self.root)['phase'], 'verifying')
        self.assertIsNone(read_progress(self.root)['eta_seconds'])

    def test_unknown_total_and_unvalidated_curl_have_no_fake_eta(self):
        progress = DownloadProgress(self.root, 'weights.bin')
        progress.start()
        self.assertIsNone(read_progress(self.root)['total_bytes'])
        body = self.root / 'transport-response'
        with progress.watch_file(body):
            body.write_bytes(b'partial')
            progress.heartbeat()
            progress.emit(force=True)
            state = read_progress(self.root)
            self.assertEqual(state['received_bytes'], 7)
            self.assertTrue(state['transfer_only'])
            self.assertIsNone(state['total_bytes'])
            self.assertIsNone(state['eta_seconds'])

    def test_progress_read_is_bounded_and_does_not_expose_extra_fields(self):
        progress = DownloadProgress(self.root, 'weights.bin')
        progress.emit()
        path = self.root / 'logs/download-progress.json'
        value = json.loads(path.read_text())
        value['url'] = 'https://example.invalid/?token=private'
        path.write_text(json.dumps(value))
        self.assertNotIn('url', read_progress(self.root))
        path.write_text('x' * 8193)
        self.assertIsNone(read_progress(self.root))

    def test_explicit_opt_in_is_revocable_scoped_and_never_a_qualification(self):
        ready = {'available': True, 'reason': ''}
        receipt = self.root / 'config/native-game-asset-verified.json'
        receipt.parent.mkdir()
        receipt.write_text('{"pixal3d_multiview":true,"pixal3d_multiview_qualification":{}}')
        before = receipt.read_bytes()
        with (patch.object(native, 'ROOT', self.root), patch.object(native, 'VERIFIED', receipt),
              patch.object(native, 'texture_runtime_status', return_value=ready),
              patch.object(native, 'multiview_components_status', return_value=ready),
              patch.object(native, 'geometry_status', return_value=ready),
              patch.object(native, 'finishing_status', return_value=ready)):
            status = native.runtime_status(view_mode='multi')
            self.assertFalse(status['available'])
            self.assertTrue(status['opt_in_required'])
            experimental.set_opt_in(self.root, 'game_asset_native', True, view_mode='multi')
            status = native.runtime_status(view_mode='multi')
            self.assertTrue(status['available'])
            self.assertFalse(status['qualified'])
            self.assertTrue(status['experimental'])
            self.assertFalse(native.runtime_status()['available'])
            with patch.object(native, 'texture_runtime_status', return_value={'available': False, 'reason': 'Missing checkpoint'}):
                self.assertFalse(native.runtime_status(view_mode='multi')['available'])
            experimental.set_opt_in(self.root, 'game_asset_native', False, view_mode='multi')
            self.assertFalse(native.runtime_status(view_mode='multi')['available'])
        self.assertEqual(before, receipt.read_bytes())
        self.assertFalse((self.root / 'config/license-acceptance.json').exists())

    def test_changed_recipe_and_invalid_choices_fail_closed(self):
        experimental.set_opt_in(self.root, 'game_asset_native', True)
        with patch.object(experimental, '_recipe', return_value='different-recipe'):
            self.assertFalse(experimental.opt_in_status(self.root)['experimental_enabled'])
        for kwargs in ({'profile_id': 'high_detail_native'}, {'backend': 'unknown'},
                       {'backend': 'trellis2', 'view_mode': 'multi'}, {'enabled': 'true'}):
            request = dict(profile_id='game_asset_native', enabled=True, **{})
            request.update(kwargs)
            with self.assertRaises(ValueError):
                experimental.set_opt_in(self.root, **request)

    def test_invalid_existing_choices_are_preserved(self):
        path = self.root / 'config/native-workflow-opt-ins.json'
        path.parent.mkdir()
        for value in ('invalid JSON', '{"schema":true,"choices":{}}', 'x' * (1024 * 1024 + 1)):
            path.write_text(value)
            self.assertFalse(experimental.opt_in_status(self.root)['experimental_enabled'])
            with self.assertRaisesRegex(ValueError, 'preserved'):
                experimental.set_opt_in(self.root, 'game_asset_native', True)
            self.assertEqual(value, path.read_text())


if __name__ == '__main__':
    unittest.main()
