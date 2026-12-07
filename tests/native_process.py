"""Hermetic native process ownership, including orphaned synthetic children."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import native_process as native


PARENT = '''import json,os,subprocess,sys,time
from pathlib import Path
child=subprocess.Popen([sys.executable,'-I','-c','import time; time.sleep(30)'],
    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
Path(sys.argv[1]).write_text(json.dumps([os.getpid(),child.pid]))
print('synthetic family ready',flush=True)
if sys.argv[2]=='exit':sys.exit(0)
time.sleep(30)
'''


class OwnedProcessTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory(); self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name); self.pids = self.folder/'synthetic-pids.json'

    def assert_family_stopped(self):
        self.assertTrue(self.pids.is_file())
        for pid in json.loads(self.pids.read_text()):
            try:
                process = psutil.Process(pid)
                stopped = not process.is_running() or process.status() == psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess: continue
            self.assertTrue(stopped, 'A synthetic owned process is still alive: ' + str(pid))

    def command(self, mode):
        return [sys.executable,'-I','-c',PARENT,str(self.pids),mode]

    def test_normal_utf8_output_and_success(self):
        lines = []
        native.run_logged([sys.executable,'-I','-c','print("synthetic success")'], cwd=self.folder,
                          environment=dict(os.environ), on_line=lines.append, timeout=5)
        self.assertEqual(lines,['synthetic success\n'])

    def test_nonzero_and_timeout_are_errors(self):
        for code, error, timeout in [('raise SystemExit(3)', RuntimeError, 3),
                                    ('import time; time.sleep(30)', TimeoutError, .15)]:
            with self.subTest(error=error.__name__), self.assertRaises(error):
                native.run_logged([sys.executable,'-I','-c',code], cwd=self.folder,
                                  environment=dict(os.environ), timeout=timeout)

    def test_cancellation_drains_real_child_and_grandchild_without_other_job(self):
        sentinel = [sys.executable,'-I','-c','import time; time.sleep(30)']
        with native.owned_process(sentinel, cwd=self.folder, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as other:
            with redirect_stdout(io.StringIO()), self.assertRaises(InterruptedError):
                native.run_logged(self.command('wait'), cwd=self.folder, environment=dict(os.environ),
                                  cancelled=lambda: self.pids.is_file(), timeout=5)
            self.assertIsNone(other.process.poll())
            self.assert_family_stopped()

    def test_parent_exit_with_grandchild_holding_pipe_is_refused_and_drained(self):
        started = monotonic()
        with redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
            native.run_logged(self.command('exit'), cwd=self.folder, environment=dict(os.environ), timeout=5)
        self.assertLess(monotonic()-started,4)
        self.assert_family_stopped()

    def test_context_stop_is_idempotent_after_parent_already_exited(self):
        with native.owned_process(self.command('exit'), cwd=self.folder, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT) as owned:
            self.assertEqual(owned.process.wait(timeout=5),0)
            owned.stop(); owned.stop()
            self.assertTrue(owned.wait_empty(1))
            self.assert_family_stopped()

    @unittest.skipIf(os.name == 'nt', 'POSIX process-group accounting')
    def test_wait_empty_refuses_a_live_orphan_after_its_group_leader_exits(self):
        with native.owned_process(self.command('exit'), cwd=self.folder, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT) as owned:
            self.assertEqual(owned.process.wait(timeout=5), 0)
            self.assertFalse(owned.wait_empty(.05), 'Leader exit does not prove that its group drained.')
            owned.stop()
            self.assertTrue(owned.wait_empty(0))
            self.assert_family_stopped()

    def test_pre_cancelled_call_does_not_launch(self):
        with patch.object(subprocess,'Popen') as launch, self.assertRaises(InterruptedError):
            native.run_logged(['synthetic-unused'], cwd=self.folder, environment={}, cancelled=lambda:True)
        launch.assert_not_called()

    def test_invalid_resource_options_never_launch(self):
        invalid = [dict(memory_limit_bytes=value) for value in (0, -1, True, 1.5)]
        invalid += [dict(cores=value) for value in (0, -1, True, 1.5)]
        invalid += [dict(below_normal=value) for value in (1, 'yes', None)]
        for options in invalid:
            with self.subTest(options=options), patch.object(subprocess, 'Popen') as launch:
                with self.assertRaises(ValueError):
                    with native.owned_process(['synthetic-unused'], **options):
                        self.fail('Invalid limits must never launch a worker.')
                launch.assert_not_called()

    @unittest.skipUnless(os.name == 'nt', 'Windows Job resource limits')
    def test_memory_affinity_priority_apply_to_actual_child_and_grandchild(self):
        cores = min(4, len(psutil.Process().cpu_affinity()))
        selected = psutil.Process().cpu_affinity()[:cores]
        limit = 24 * 1024**3  # Verify a64-bit cap without allocating that memory.
        with native.owned_process(self.command('wait'), cwd=self.folder,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                memory_limit_bytes=limit, cores=cores, below_normal=True) as owned:
            deadline = monotonic() + 5
            while not self.pids.is_file() and monotonic() < deadline:
                sleep(.01)
            self.assertTrue(self.pids.is_file())
            record = owned.job.extended_limits_type(); c = owned.job.ctypes
            self.assertTrue(owned.job.query(owned.job.handle, 9, c.byref(record), c.sizeof(record), None))
            self.assertEqual(record.JobMemoryLimit, limit)
            self.assertEqual(record.BasicLimitInformation.LimitFlags & 0x2230, 0x2230)
            self.assertEqual(record.BasicLimitInformation.Affinity, sum(1 << cpu for cpu in selected))
            self.assertEqual(record.BasicLimitInformation.PriorityClass, subprocess.BELOW_NORMAL_PRIORITY_CLASS)
            for pid in json.loads(self.pids.read_text()):
                process = psutil.Process(pid)
                self.assertEqual(process.cpu_affinity(), selected)
                self.assertEqual(process.nice(), psutil.BELOW_NORMAL_PRIORITY_CLASS)
        self.assert_family_stopped()

    @unittest.skipUnless(os.name == 'nt', 'Windows Job defaults')
    def test_default_options_keep_only_the_existing_kill_on_close_limit(self):
        with native.owned_process([sys.executable, '-I', '-c', 'import time; time.sleep(30)'],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as owned:
            record = owned.job.extended_limits_type(); c = owned.job.ctypes
            self.assertTrue(owned.job.query(owned.job.handle, 9, c.byref(record), c.sizeof(record), None))
            self.assertEqual(record.BasicLimitInformation.LimitFlags, 0x2000)
            self.assertEqual(record.JobMemoryLimit, 0)

    @unittest.skipUnless(os.name == 'nt', 'Windows Job configure failure')
    def test_configuration_failure_happens_before_process_creation(self):
        with patch.object(native._WindowsJob, 'configure', side_effect=RuntimeError('synthetic configuration failure')), \
                patch.object(subprocess, 'Popen') as launch:
            with self.assertRaisesRegex(RuntimeError, 'configuration failure'):
                with native.owned_process(['synthetic-unused'], memory_limit_bytes=1024**3):
                    self.fail('Unconfigured Job must not launch a worker.')
            launch.assert_not_called()

    @unittest.skipUnless(os.name == 'nt', 'Windows available affinity contract')
    def test_excess_core_count_or_address_size_never_launch(self):
        for options in (dict(cores=len(psutil.Process().cpu_affinity()) + 1), dict(memory_limit_bytes=1 << 100)):
            with self.subTest(options=options), patch.object(subprocess, 'Popen') as launch:
                with self.assertRaises(ValueError):
                    with native.owned_process(['synthetic-unused'], **options):
                        self.fail('Unsupported limit must be refused before worker creation.')
                launch.assert_not_called()

    @unittest.skipIf(os.name == 'nt', 'Explicit POSIX resource options are unsupported')
    def test_posix_explicit_limits_do_not_silently_run_unbounded(self):
        with patch.object(subprocess, 'Popen') as launch:
            with self.assertRaises(NotImplementedError):
                with native.owned_process(['synthetic-unused'], memory_limit_bytes=1024**3):
                    self.fail('An unenforced explicit limit must not be accepted.')
            launch.assert_not_called()

    @unittest.skipUnless(os.name == 'nt','Windows Job attach failure contract')
    def test_attach_failure_never_runs_suspended_worker(self):
        marker = self.folder/'must-not-run.txt'; started = []
        original = subprocess.Popen
        def capture(*args, **kwargs):
            process = original(*args, **kwargs); started.append(process); return process
        with patch.object(subprocess,'Popen',side_effect=capture), \
                patch.object(native._WindowsJob,'attach_and_resume',side_effect=RuntimeError('synthetic attach failure')):
            with self.assertRaisesRegex(RuntimeError,'synthetic attach'):
                with native.owned_process([sys.executable,'-I','-c',
                    'from pathlib import Path; Path(__import__("sys").argv[1]).write_text("unexpected")',str(marker)]):
                    self.fail('An unattached suspended worker must not be yielded.')
        self.assertEqual(len(started),1); self.assertIsNotNone(started[0].poll()); self.assertFalse(marker.exists())

    @unittest.skipUnless(os.name == 'nt','Windows nested Jobs')
    def test_nested_job_does_not_break_outer_ownership(self):
        code = ('import os,sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); '
                'from native_process import run_logged; '
                'run_logged([sys.executable,"-I","-c","print(123)"],cwd=Path.cwd(),environment=dict(os.environ),timeout=5)')
        lines = []
        native.run_logged([sys.executable,'-I','-c',code,str(ROOT)],cwd=self.folder,
                          environment=dict(os.environ),on_line=lines.append,timeout=10)
        self.assertEqual(lines,['123\n'])


class PosixGroupDrainTests(unittest.TestCase):
    def test_stop_waits_for_delayed_group_exit_then_remains_idempotent(self):
        process = Mock(pid=401)
        process.poll.return_value = 0
        process.wait.return_value = 0
        owner = native._Owner(process, None)
        with patch.object(native.os, 'killpg', create=True) as kill, \
             patch.object(native.signal, 'SIGKILL', 9, create=True), \
             patch.object(native, '_posix_group_active', side_effect=[True, True, False]) as active, \
             patch.object(native, 'sleep') as wait:
            owner.stop(); owner.stop()
            kill.assert_called_once_with(401, 9)
            self.assertEqual(active.call_args_list, [((401,),)] * 3)
            self.assertEqual(wait.call_count, 2)
            self.assertTrue(owner.stopped)

    def test_only_live_owned_group_members_block_drain_not_zombies_or_other_groups(self):
        parent = SimpleNamespace(pid=401, info={'status': psutil.STATUS_ZOMBIE})
        child = SimpleNamespace(pid=402, info={'status': psutil.STATUS_RUNNING})
        other = SimpleNamespace(pid=999, info={'status': psutil.STATUS_RUNNING})
        with patch.object(native.os, 'killpg', create=True), \
             patch.object(native.os, 'getpgid', side_effect=lambda pid: 401 if pid in (401, 402) else 999, create=True), \
             patch.object(psutil, 'process_iter', side_effect=lambda *args: iter((parent, child, other))):
            self.assertTrue(native._posix_group_active(401))
            child.info['status'] = psutil.STATUS_ZOMBIE
            self.assertFalse(native._posix_group_active(401))
            child.info['status'] = None
            self.assertTrue(native._posix_group_active(401), 'An unknown status is not proof of termination.')
        def denied(pid):
            if pid == 401: return 401
            raise PermissionError('Synthetic unobservable process')
        with patch.object(native.os, 'killpg', create=True), \
             patch.object(native.os, 'getpgid', side_effect=denied, create=True), \
             patch.object(psutil, 'process_iter', side_effect=lambda *args: iter((parent, child))):
            self.assertTrue(native._posix_group_active(401), 'Unobservable group membership is not proof of termination.')

    def test_unobservable_existing_group_is_not_reported_empty_and_deadline_is_bounded(self):
        with patch.object(native.os, 'killpg', create=True), patch.object(psutil, 'process_iter', return_value=iter(())):
            self.assertTrue(native._posix_group_active(401))
        with patch.object(native.os, 'killpg', side_effect=ProcessLookupError, create=True):
            self.assertFalse(native._posix_group_active(401))
        owner = native._Owner(Mock(pid=401), None)
        with patch.object(native, '_posix_group_active', return_value=True), \
             patch.object(native, 'monotonic', side_effect=[0, .1, .3]), patch.object(native, 'sleep') as wait:
            self.assertFalse(owner.wait_empty(.25))
            wait.assert_called_once_with(.02)


if __name__ == '__main__':
    unittest.main()
