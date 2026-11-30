"""Exercise TOPOS repair with pinned files and HTTP responses, without requiring a GPU."""
import gzip
import hashlib
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from installer import install_topos as topos
from installer import setup


PAYLOAD = b'PK' + bytes(range(256)) * 200
QUOTA = b'<!DOCTYPE html><html><title>Google Drive - Quota exceeded</title></html>'
DRIVE = next(entry[1] for entry in topos.WEIGHTS if entry[0] == topos.DIT_NAME)


class Response(io.BytesIO):
    def __init__(self, body, status=200, **headers):
        super().__init__(body)
        self.status = status
        self.headers = {'Content-Length': str(len(body)), **headers}


def manifest(url, data):
    return {'url': url, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


class ToposDownloads(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.target = self.root / 'models/topos' / topos.DIT_NAME
        self.target.parent.mkdir(parents=True)
        self.part = self.target.with_suffix('.pth.part')
        self.entry = manifest(DRIVE, PAYLOAD)
        self.archive = gzip.compress(PAYLOAD, mtime=0)
        self.mirror = manifest('https://example.invalid/models/DiT.gz', self.archive)
        self.enterContext(patch.object(topos, 'DIT_MIRROR', self.mirror))
        self.enterContext(patch.object(setup.time, 'sleep'))
        self.open = self.enterContext(patch.object(setup.urllib.request, 'urlopen'))

    def fetch(self):
        return topos.fetch_dit(self.root, self.entry, self.target)

    def test_quota_then_mirror_and_offline_repair(self):
        self.part.write_bytes(PAYLOAD[:100])

        def serve(request, **_):
            if request.full_url == DRIVE:
                self.assertEqual(request.get_header('Range'), 'bytes=100-')
                return Response(QUOTA, **{'Content-Type': 'text/html; charset=utf-8'})
            self.assertEqual(request.full_url, self.mirror['url'])
            self.assertEqual(self.part.read_bytes(), PAYLOAD[:100])
            return Response(self.archive)

        self.open.side_effect = serve
        self.fetch()
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(self.part.exists())
        self.assertEqual(self.open.call_count, 2)
        self.open.reset_mock()
        self.fetch()
        self.open.assert_not_called()

    def test_repair_resumes_partial_mirror_at_its_own_offset(self):
        self.part.write_bytes(PAYLOAD[:40])
        packed = self.root / '.downloads/topos' / (topos.DIT_NAME + '.gz.part')
        packed.parent.mkdir(parents=True)
        packed.write_bytes(self.archive[:25])

        def serve(request, **_):
            self.assertEqual(request.full_url, self.mirror['url'])
            self.assertEqual(request.get_header('Range'), 'bytes=25-')
            return Response(self.archive[25:], 206, **{'Content-Range': f'bytes 25-{len(self.archive)-1}/{len(self.archive)}'})

        self.open.side_effect = serve
        self.fetch()
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(packed.exists())
        self.assertFalse(self.part.exists())

    def test_legacy_quota_page_repaired_from_primary(self):
        self.part.write_bytes(QUOTA)
        self.open.return_value = Response(PAYLOAD)
        self.fetch()
        self.assertEqual(self.open.call_args.args[0].get_header('Range'), 'bytes=0-')
        self.assertEqual(self.open.call_count, 1)
        self.assertEqual(self.target.read_bytes(), PAYLOAD)

    def test_mirror_supplies_checkpoint_when_primary_returns_forbidden(self):
        def serve(request, **_):
            if request.full_url == DRIVE:
                raise HTTPError(DRIVE, 403, 'Forbidden', {}, None)
            self.assertEqual(request.full_url, self.mirror['url'])
            return Response(self.archive)

        self.open.side_effect = serve
        self.fetch()
        self.assertEqual(self.target.read_bytes(), PAYLOAD)

    def test_corrupted_archive_is_rejected_before_decompression(self):
        damaged = bytes([self.archive[0] ^ 1]) + self.archive[1:]
        self.open.side_effect = lambda request, **_: Response(QUOTA if request.full_url == DRIVE else damaged)
        with patch.object(topos.gzip, 'open', side_effect=AssertionError('archive was not verified')):
            with self.assertRaisesRegex(RuntimeError, 'Checksum mismatch'):
                self.fetch()
        self.assertFalse(self.target.exists())

    def test_invalid_range_and_short_restart_preserve_good_prefix(self):
        self.part.write_bytes(PAYLOAD[:100])
        invalid = [
            lambda: Response(PAYLOAD[100:], 206, **{'Content-Range': f'bytes 0-{len(PAYLOAD)-101}/{len(PAYLOAD)}'}),
            lambda: Response(PAYLOAD[:150]),
            lambda: Response(PAYLOAD[:150], **{'Content-Length': str(len(PAYLOAD))}),
        ]
        for response in invalid:
            with self.subTest(response=response):
                self.open.side_effect = lambda *_, **__: response()
                with self.assertRaises(RuntimeError):
                    self.fetch()
                self.assertEqual(self.part.read_bytes(), PAYLOAD[:100])
                self.assertFalse(self.target.exists())

    def test_verified_archive_cannot_install_a_different_model(self):
        other = gzip.compress(b'Z' * len(PAYLOAD), mtime=0)
        self.mirror.update(manifest(self.mirror['url'], other))
        self.part.write_bytes(PAYLOAD[:120])
        self.open.side_effect = [Response(QUOTA), Response(other)]
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.fetch()
        self.assertEqual(self.part.read_bytes(), PAYLOAD[:120])
        self.assertFalse(self.target.exists())

    def test_existing_different_model_is_preserved(self):
        self.target.write_bytes(b'user file')
        with self.assertRaises(ValueError):
            self.fetch()
        self.assertEqual(self.target.read_bytes(), b'user file')
        self.open.assert_not_called()

    def test_repair_after_interrupted_extraction_uses_cached_archive_offline(self):
        packed = self.root / '.downloads/topos' / (topos.DIT_NAME + '.gz')
        packed.parent.mkdir(parents=True)
        packed.write_bytes(self.archive)
        interrupted = self.target.with_suffix('.pth.unpacking')
        interrupted.write_bytes(PAYLOAD[:120])
        self.fetch()
        self.assertEqual(self.target.read_bytes(), PAYLOAD)
        self.assertFalse(interrupted.exists())
        self.assertFalse(packed.exists())
        self.open.assert_not_called()


if __name__ == '__main__':
    unittest.main()
