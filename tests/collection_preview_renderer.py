"""Browser launch regression checks; no real browser, HTTP service or GPU."""
from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import collection_preview_renderer as renderer


class BrowserLaunchTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory(prefix='trellis-preview-launch-test-'))
        self.root = Path(folder).resolve()
        self.glb = self.root / 'model.glb'
        self.glb.write_bytes(b'glTF\x02\x00\x00\x00' + b'synthetic fixture')
        self.three = self.root / 'three'
        (self.three / 'build').mkdir(parents=True)
        (self.three / 'build' / 'three.module.js').write_text('// synthetic Three fixture')

    @contextmanager
    def launch_fixture(self, env, *, platform='nt', completed=True, cancel=None, spawn_error=None):
        process = Mock()
        process.poll.return_value = None
        server = Mock(server_port=12345)
        server.__enter__ = Mock(return_value=server)
        server.__exit__ = Mock(return_value=False)
        thread = Mock()

        def thumbnail_server(_glb, _token, results, finished):
            if completed:
                results.update(textured=b'synthetic textured image', clay=b'synthetic clay image', front_yaw=90)
                finished.set()
            return server

        def popen(*_args, **_kwargs):
            if spawn_error:
                raise spawn_error
            if cancel is not None:
                cancel.set()
            return process

        with patch.object(renderer, 'os', SimpleNamespace(name=platform, environ=env)), \
                patch.object(renderer, 'THREE', self.three), \
                patch.object(renderer, '_find_browser', return_value=Path('synthetic-browser.exe')), \
                patch.object(renderer, '_thumbnail_server', side_effect=thumbnail_server) as factory, \
                patch.object(renderer.threading, 'Thread', return_value=thread), \
                patch.object(renderer.subprocess, 'CREATE_NO_WINDOW', 0x08000000, create=True), \
                patch.object(renderer.subprocess, 'Popen', side_effect=popen) as spawn, \
                patch.object(renderer, '_stop_browser') as stop:
            yield SimpleNamespace(process=process, server=server, thread=thread,
                                  factory=factory, spawn=spawn, stop=stop)

    def test_windows_browser_gets_independent_env_without_inherited_compat_layers(self):
        env = {'__COMPAT_LAYER': 'DetectorsAppHealth', '__compat_layer': 'synthetic layer',
               'TRELLIS_PREVIEW_BROWSER': 'synthetic-browser.exe', 'PATH': 'synthetic-path', 'CUSTOM': 'preserved'}
        original = dict(env)
        with self.launch_fixture(env) as fixture:
            result = renderer.render_collection_card(self.glb)
        self.assertEqual(result, ((b'synthetic textured image', b'synthetic clay image'), 90))
        child = fixture.spawn.call_args.kwargs
        self.assertIsNot(child['env'], env)
        self.assertEqual(child['env'], {name: value for name, value in original.items()
                                       if name.upper() != '__COMPAT_LAYER'})
        self.assertEqual(env, original)
        self.assertEqual(child['creationflags'], 0x08000000)
        fixture.stop.assert_called_once_with(fixture.process)
        fixture.server.shutdown.assert_called_once()
        fixture.thread.join.assert_called_once()

    def test_non_windows_launch_keeps_existing_environment_and_session_behavior(self):
        env = {'__COMPAT_LAYER': 'preserved outside Windows', 'CUSTOM': 'preserved'}
        with self.launch_fixture(env, platform='posix') as fixture:
            renderer.render_collection_card(self.glb)
        self.assertNotIn('env', fixture.spawn.call_args.kwargs)
        self.assertTrue(fixture.spawn.call_args.kwargs['start_new_session'])
        self.assertEqual(env['__COMPAT_LAYER'], 'preserved outside Windows')

    def test_unavailable_explicit_override_does_not_fall_back_or_launch(self):
        env = {'TRELLIS_PREVIEW_BROWSER': str(self.root / 'no-preview-browser.exe')}
        with patch.object(renderer, 'os', SimpleNamespace(name='nt', environ=env)), \
                patch.object(renderer.shutil, 'which', return_value='another-browser.exe') as fallback, \
                patch.object(renderer.subprocess, 'Popen') as spawn:
            self.assertIsNone(renderer._find_browser())
            with self.assertRaisesRegex(RuntimeError, 'required for Collection previews'):
                renderer.render_collection_card(self.glb)
        fallback.assert_not_called()
        spawn.assert_not_called()
        self.assertEqual(env, {'TRELLIS_PREVIEW_BROWSER': str(self.root / 'no-preview-browser.exe')})

    def test_already_cancelled_render_does_not_launch(self):
        cancel = Event()
        cancel.set()
        with self.launch_fixture({'__COMPAT_LAYER': 'unchanged'}) as fixture:
            with self.assertRaisesRegex(RuntimeError, 'cancelled'):
                renderer.render_collection_card(self.glb, cancel=cancel)
        fixture.spawn.assert_not_called()
        fixture.factory.assert_not_called()
        fixture.stop.assert_not_called()

    def test_cancel_after_launch_preserves_parent_env_and_cleans_owned_resources(self):
        cancel = Event()
        env = {'__COMPAT_LAYER': 'DetectorsAppHealth', 'CUSTOM': 'preserved'}
        with self.launch_fixture(env, completed=False, cancel=cancel) as fixture:
            with self.assertRaisesRegex(RuntimeError, 'cancelled'):
                renderer.render_collection_card(self.glb, cancel=cancel)
        self.assertEqual(env, {'__COMPAT_LAYER': 'DetectorsAppHealth', 'CUSTOM': 'preserved'})
        self.assertEqual(fixture.spawn.call_args.kwargs['env'], {'CUSTOM': 'preserved'})
        fixture.stop.assert_called_once_with(fixture.process)
        fixture.server.shutdown.assert_called_once()
        fixture.thread.join.assert_called_once()

    def test_spawn_failure_still_closes_server_and_worker(self):
        with self.launch_fixture({}, spawn_error=OSError('synthetic launch failure')) as fixture:
            with self.assertRaisesRegex(OSError, 'synthetic launch failure'):
                renderer.render_collection_card(self.glb)
        fixture.stop.assert_not_called()
        fixture.server.shutdown.assert_called_once()
        fixture.thread.join.assert_called_once()


if __name__ == '__main__':
    unittest.main()
