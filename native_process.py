"""Owned native subprocesses, including descendants after their parent exits.

Windows children start suspended and enter an unnamed, non-inheritable Job
before any worker code runs. Kill-on-close is the final failure boundary.
POSIX children enter a new session and cleanup signals only that process group.
"""

from contextlib import contextmanager
import os
import queue
import signal
import subprocess
from threading import Thread
from time import monotonic, sleep


class _WindowsJob:
    def __init__(self):
        import ctypes as C
        from ctypes import wintypes as W
        self.ctypes = C; self.handle = None
        kernel = C.WinDLL('kernel32', use_last_error=True)

        class BasicLimits(C.Structure):
            _fields_ = [('PerProcessUserTimeLimit', C.c_longlong), ('PerJobUserTimeLimit', C.c_longlong),
                ('LimitFlags', W.DWORD), ('MinimumWorkingSetSize', C.c_size_t),
                ('MaximumWorkingSetSize', C.c_size_t), ('ActiveProcessLimit', W.DWORD),
                ('Affinity', C.c_size_t), ('PriorityClass', W.DWORD), ('SchedulingClass', W.DWORD)]

        class IoCounters(C.Structure):
            _fields_ = [(name, C.c_ulonglong) for name in ('ReadOperationCount', 'WriteOperationCount',
                'OtherOperationCount', 'ReadTransferCount', 'WriteTransferCount', 'OtherTransferCount')]

        class ExtendedLimits(C.Structure):
            _fields_ = [('BasicLimitInformation', BasicLimits), ('IoInfo', IoCounters),
                ('ProcessMemoryLimit', C.c_size_t), ('JobMemoryLimit', C.c_size_t),
                ('PeakProcessMemoryUsed', C.c_size_t), ('PeakJobMemoryUsed', C.c_size_t)]

        class Accounting(C.Structure):
            _fields_ = [(name, C.c_longlong) for name in ('TotalUserTime', 'TotalKernelTime',
                'ThisPeriodTotalUserTime', 'ThisPeriodTotalKernelTime')] + [
                (name, W.DWORD) for name in ('TotalPageFaultCount', 'TotalProcesses',
                                            'ActiveProcesses', 'TotalTerminatedProcesses')]
        self.accounting_type = Accounting
        self.extended_limits_type = ExtendedLimits

        def bind(name, result, *arguments):
            function = getattr(kernel, name); function.restype = result; function.argtypes = arguments
            return function
        create = bind('CreateJobObjectW', W.HANDLE, W.LPVOID, W.LPCWSTR)
        self.set_information = bind('SetInformationJobObject', W.BOOL, W.HANDLE, C.c_int, W.LPVOID, W.DWORD)
        self.assign = bind('AssignProcessToJobObject', W.BOOL, W.HANDLE, W.HANDLE)
        self.query = bind('QueryInformationJobObject', W.BOOL, W.HANDLE, C.c_int, W.LPVOID, W.DWORD, W.LPVOID)
        self.terminate = bind('TerminateJobObject', W.BOOL, W.HANDLE, W.UINT)
        self.close_handle = bind('CloseHandle', W.BOOL, W.HANDLE)
        self.process_id = bind('GetProcessId', W.DWORD, W.HANDLE)
        self.open_thread = bind('OpenThread', W.HANDLE, W.DWORD, W.BOOL, W.DWORD)
        self.thread_process_id = bind('GetProcessIdOfThread', W.DWORD, W.HANDLE)
        self.resume_thread = bind('ResumeThread', W.DWORD, W.HANDLE)
        self.handle = create(None, None)
        if not self.handle: raise C.WinError(C.get_last_error())
        limits = ExtendedLimits(); limits.BasicLimitInformation.LimitFlags = 0x2000
        try:
            if not self.set_information(self.handle, 9, C.byref(limits), C.sizeof(limits)):
                raise C.WinError(C.get_last_error())
        except BaseException:
            self.close(); raise

    def configure(self, *, memory_limit_bytes=None, cores=None, below_normal=False):
        """Set optional tree-wide limits before any suspended child is launched."""
        _validate_limits(memory_limit_bytes, cores, below_normal)
        if memory_limit_bytes is None and cores is None and not below_normal:
            return
        C = self.ctypes
        limits = self.extended_limits_type()
        if not self.query(self.handle, 9, C.byref(limits), C.sizeof(limits), None):
            raise C.WinError(C.get_last_error())
        if memory_limit_bytes is not None:
            if memory_limit_bytes > C.c_size_t(-1).value:
                raise ValueError('The native memory limit exceeds this process address size.')
            limits.BasicLimitInformation.LimitFlags |= 0x200  # JOB_OBJECT_LIMIT_JOB_MEMORY
            limits.JobMemoryLimit = memory_limit_bytes
        if cores is not None:
            import psutil
            available = psutil.Process().cpu_affinity()
            if len(available) < cores:
                raise ValueError('The requested native core count exceeds the available CPU affinity.')
            selected = available[:cores]
            if any(cpu >= C.sizeof(C.c_size_t) * 8 for cpu in selected):
                raise ValueError('The requested native cores span an unsupported processor group.')
            limits.BasicLimitInformation.LimitFlags |= 0x10  # JOB_OBJECT_LIMIT_AFFINITY
            limits.BasicLimitInformation.Affinity = sum(1 << cpu for cpu in selected)
        if below_normal:
            limits.BasicLimitInformation.LimitFlags |= 0x20  # JOB_OBJECT_LIMIT_PRIORITY_CLASS
            limits.BasicLimitInformation.PriorityClass = subprocess.BELOW_NORMAL_PRIORITY_CLASS
        if not self.set_information(self.handle, 9, C.byref(limits), C.sizeof(limits)):
            raise C.WinError(C.get_last_error())

    def attach_and_resume(self, process):
        import psutil
        C = self.ctypes
        if process.poll() is not None or self.process_id(int(process._handle)) != process.pid:
            raise RuntimeError('The suspended native worker is no longer available.')
        if not self.assign(self.handle, int(process._handle)):
            raise C.WinError(C.get_last_error())
        threads = psutil.Process(process.pid).threads()
        if len(threads) != 1:
            raise RuntimeError('Expected one primary thread in the suspended native worker.')
        thread = self.open_thread(0x0002 | 0x0800, False, threads[0].id)
        if not thread: raise C.WinError(C.get_last_error())
        try:
            if self.thread_process_id(thread) != process.pid:
                raise RuntimeError('The primary thread does not belong to this native worker.')
            previous = self.resume_thread(thread)
            if previous == 0xFFFFFFFF: raise C.WinError(C.get_last_error())
            if previous != 1: raise RuntimeError('Unexpected native worker suspension count.')
        finally:
            self.close_handle(thread)

    def active(self):
        record = self.accounting_type(); C = self.ctypes
        if not self.query(self.handle, 1, C.byref(record), C.sizeof(record), None):
            raise C.WinError(C.get_last_error())
        return record.ActiveProcesses

    def wait_empty(self, timeout):
        deadline = monotonic() + timeout
        while self.active():
            if monotonic() >= deadline: return False
            sleep(.02)
        return True

    def stop(self):
        if self.active() and not self.terminate(self.handle, 1):
            raise self.ctypes.WinError(self.ctypes.get_last_error())
        if not self.wait_empty(10):
            raise RuntimeError('An owned native Job did not drain after termination.')

    def close(self):
        if self.handle is not None:
            handle, self.handle = self.handle, None
            if not self.close_handle(handle):
                raise self.ctypes.WinError(self.ctypes.get_last_error())


def _posix_group_active(group):
    """Report live members of our session group, including an exited leader.

    SIGKILL delivery is asynchronous. Zombies have stopped executing already;
    an orphan's eventual reaping belongs to its new parent, not this caller.
    """
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    import psutil
    found = False; unobserved = False
    for process in psutil.process_iter(['pid', 'status']):
        try:
            if os.getpgid(process.pid) != group:
                continue
            found = True
            if process.info['status'] not in (psutil.STATUS_ZOMBIE, psutil.STATUS_DEAD):
                return True
        except (ProcessLookupError, psutil.NoSuchProcess):
            continue
        except PermissionError:
            unobserved = True
    if found and not unobserved:
        return False
    # The group may disappear while its processes are being enumerated. An
    # existing group with no observable members remains unproven, not drained.
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


class _Owner:
    def __init__(self, process, job):
        self.process = process; self.job = job; self.stopped = False

    def wait_empty(self, timeout):
        if self.job is not None: return self.job.wait_empty(timeout)
        deadline = monotonic() + timeout
        while True:
            self.process.poll()  # Reap our direct child when it has exited.
            if not _posix_group_active(self.process.pid): return True
            remaining = deadline - monotonic()
            if remaining <= 0: return False
            sleep(min(.02, remaining))

    def stop(self):
        if self.stopped: return
        if self.job is not None:
            self.job.stop()
        else:
            deadline = monotonic() + 10
            # The group was created by this Popen; never enumerate or signal an
            # unrelated process, including when its leader has already exited.
            try: os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError: pass
        self.process.wait(timeout=10)
        if self.job is None and not self.wait_empty(max(0, deadline - monotonic())):
            raise RuntimeError('An owned native process group did not drain after termination.')
        self.stopped = True


@contextmanager
def owned_process(command, *, memory_limit_bytes=None, cores=None, below_normal=False, **kwargs):
    """Yield an owned process tree, with optional Windows Job resource limits.

    Defaults preserve existing callers. Explicit limits apply to the entire Job
    before worker execution, including descendants; unsupported platforms refuse
    explicit resource options rather than silently pretending to enforce them.
    """
    _validate_limits(memory_limit_bytes, cores, below_normal)
    if kwargs.get('shell') or kwargs.get('start_new_session') is False:
        raise ValueError('Native workers require a direct command and an owned process boundary.')
    if os.name != 'nt' and (memory_limit_bytes is not None or cores is not None or below_normal):
        raise NotImplementedError('Explicit native resource limits require the Windows Job boundary.')
    job = _WindowsJob() if os.name == 'nt' else None
    process = None; owner = None
    try:
        if job is not None:
            job.configure(memory_limit_bytes=memory_limit_bytes, cores=cores, below_normal=below_normal)
            flags = kwargs.get('creationflags', 0)
            if flags & 0x01000000:
                raise ValueError('Native workers cannot break away from their owned Job.')
            kwargs['creationflags'] = flags | subprocess.CREATE_NO_WINDOW | 0x00000004
        else:
            kwargs['start_new_session'] = True
        process = subprocess.Popen(command, **kwargs)
        owner = _Owner(process, job)
        if job is not None: job.attach_and_resume(process)
        yield owner
    finally:
        try:
            if owner is not None:
                # If Job assignment failed the worker is still suspended. Its
                # exact Popen handle is safe to kill even before Job membership.
                if job is not None and process.poll() is None and not job.active():
                    process.kill(); process.wait(timeout=10)
                owner.stop()
        finally:
            try:
                if job is not None: job.close()
            finally:
                if process is not None:
                    for stream in (process.stdin, process.stdout, process.stderr):
                        if stream is not None: stream.close()


def _validate_limits(memory_limit_bytes, cores, below_normal):
    for label, value in (('memory_limit_bytes', memory_limit_bytes), ('cores', cores)):
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f'{label} must be a positive integer or None.')
    if type(below_normal) is not bool:
        raise ValueError('below_normal must be a Boolean.')


def run_logged(command, *, cwd, environment, on_line=None, cancelled=None, timeout=1800):
    """Run and drain one native phase, checking cancellation between log lines."""
    if cancelled is not None and cancelled():
        raise InterruptedError('Native generation was cancelled.')
    lines = queue.SimpleQueue()
    with owned_process(command, cwd=cwd, env=environment, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace') as owned:
        process = owned.process
        def read_output():
            try:
                for line in process.stdout: lines.put(line)
            finally: lines.put(None)
        reader = Thread(target=read_output, name='native-worker-output', daemon=True); reader.start()
        started = monotonic(); eof = False; leader_exited = None
        try:
            while not eof or process.poll() is None:
                if cancelled is not None and cancelled():
                    raise InterruptedError('Native generation was cancelled.')
                if monotonic()-started > timeout:
                    raise TimeoutError('The native phase timed out.')
                if process.poll() is not None and not eof:
                    leader_exited = monotonic() if leader_exited is None else leader_exited
                    if not owned.wait_empty(.2):
                        raise RuntimeError('The native phase left an owned child after its parent exited.')
                    if os.name != 'nt' and reader.is_alive() and lines.empty() and monotonic()-leader_exited > .5:
                        # POSIX has no Job accounting. A pipe held beyond leader
                        # exit is still confined to the new process group.
                        raise RuntimeError('The native phase left an open owned output pipe.')
                try: line = lines.get(timeout=.1)
                except queue.Empty: continue
                if line is None: eof = True
                elif on_line is not None: on_line(line)
                else: print(line.rstrip(), flush=True)
            if process.wait(): raise RuntimeError('The native phase failed. See the generation log.')
            if not owned.wait_empty(.5):
                raise RuntimeError('The native phase left an owned child running.')
        finally:
            owned.stop()
            reader.join(2)
            if reader.is_alive(): raise RuntimeError('The owned native output pipe did not drain.')
            process.stdout.close()
