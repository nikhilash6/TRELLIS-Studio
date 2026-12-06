"""Bounded, credential-free download feedback for the console and Components panel."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time

active_download = ContextVar('studio_active_download', default=None)
PHASES = {'checking', 'downloading', 'waiting', 'retrying', 'verifying', 'ready', 'failed'}


def _bytes(value):
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if value < 1024 or unit == 'TiB':
            return f'{value:.1f} {unit}'
        value /= 1024


def console_message(value):
    phase = value['phase']
    labels = {'checking': 'Checking', 'downloading': 'Downloading', 'waiting': 'Waiting for data',
              'retrying': 'Retrying', 'verifying': 'Verifying SHA-256', 'ready': 'Verified', 'failed': 'Download failed'}
    parts = [labels[phase] + ': ' + value['asset']]
    if phase in ('downloading', 'waiting', 'retrying'):
        count = _bytes(value['received_bytes'])
        if value['total_bytes'] is not None:
            count += ' / ' + _bytes(value['total_bytes'])
        parts.append(count)
        if value['bytes_per_second']:
            parts.append(_bytes(value['bytes_per_second']) + '/s')
        if value['eta_seconds'] is not None:
            parts.append(f"about {value['eta_seconds']} s remaining")
        if value['resumed']:
            parts.append('resumed')
        if value['transfer_only']:
            parts.append('transport bytes; validating response next')
        if phase == 'retrying':
            parts.append(f"next attempt {value['attempt'] + 1} of {value['max_attempts']}; partial data kept")
    return ' | '.join(parts)


def read_progress(root):
    try:
        path = Path(root) / 'logs/download-progress.json'
        if path.stat().st_size > 8192:
            return None
        value = json.loads(path.read_text(encoding='utf-8'))
        if (isinstance(value, dict) and value.get('schema') == 1 and value.get('phase') in PHASES
                and isinstance(value.get('asset'), str) and len(value['asset']) <= 160):
            keys = ('schema', 'phase', 'asset', 'received_bytes', 'total_bytes', 'bytes_per_second',
                    'eta_seconds', 'resumed', 'attempt', 'max_attempts', 'updated_at', 'transfer_only')
            return {key: value.get(key) for key in keys}
    except (OSError, ValueError):
        pass
    return None


class DownloadProgress:
    def __init__(self, root, asset, total=None, *, clock=time.monotonic, max_attempts=4):
        self.path = Path(root) / 'logs/download-progress.json'
        self.asset = Path(asset).name[:160]
        self.total = total
        self.clock = clock
        self.received = 0
        self.sample_received = 0
        self.rate = None
        self.attempt = 1
        self.max_attempts = max_attempts
        self.resumed = False
        self.phase = 'checking'
        self.transfer_only = False
        self.last_sample = self.last_change = self.clock()
        self.last_emit = -float('inf')
        self._file = None
        self._lock = threading.RLock()

    def emit(self, phase=None, *, force=False):
        with self._lock:
            now = self.clock()
            if phase:
                self.phase = phase
            if not force and now - self.last_emit < 1:
                return
            self.last_emit = now
            eta = ((self.total - self.received) / self.rate
                   if self.phase == 'downloading' and self.total is not None and self.rate
                   and self.total >= self.received and not self.transfer_only else None)
            value = dict(schema=1, phase=self.phase, asset=self.asset, received_bytes=self.received,
                         total_bytes=None if self.transfer_only else self.total,
                         bytes_per_second=round(self.rate) if self.rate and self.phase == 'downloading' else None,
                         eta_seconds=round(eta) if eta is not None else None, attempt=self.attempt, max_attempts=self.max_attempts,
                         resumed=self.resumed, transfer_only=self.transfer_only,
                         updated_at=datetime.now(timezone.utc).isoformat())
            # Console output has no source URL, environment, username or proxy information.
            try:
                print(console_message(value), flush=True)
            except OSError:
                pass
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                pending = self.path.with_suffix('.json.tmp')
                pending.write_text(json.dumps(value) + '\n', encoding='utf-8')
                pending.replace(self.path)
            except OSError:
                pass  # Feedback must never corrupt or prevent a pinned transfer.

    def start(self, received=0, total=None, *, resumed=False, transfer_only=False):
        with self._lock:
            self.received = received
            self.sample_received = received
            self.total = total
            self.resumed = resumed
            self.transfer_only = transfer_only
            self.rate = None
            self.last_sample = self.last_change = self.clock()
            self.emit('downloading', force=True)

    def update(self, received):
        with self._lock:
            now = self.clock()
            elapsed = now - self.last_sample
            delta = received - self.received
            if delta > 0:
                # The buffered first chunk is not a useful network-speed sample.
                if elapsed >= .5:
                    sample = (received - self.sample_received) / elapsed
                    self.rate = sample if self.rate is None else .25 * sample + .75 * self.rate
                    self.last_sample = now
                    self.sample_received = received
                self.last_change = now
                self.received = received
                self.emit('downloading')

    @contextmanager
    def watch_file(self, path):
        # Schannel writes into an isolated response file until its headers/range are validated.
        # Report transport bytes only, rather than inventing a resumed total before that check.
        with self._lock:
            self._file = Path(path)
            self.start(transfer_only=True)
        try:
            yield
        finally:
            with self._lock:
                try:
                    self.update(self._file.stat().st_size)
                except OSError:
                    pass
                self._file = None

    def heartbeat(self):
        with self._lock:
            if self.phase not in ('downloading', 'waiting', 'checking'):
                return
            if self._file is not None:
                try:
                    self.update(self._file.stat().st_size)
                except OSError:
                    pass
            if self.clock() - self.last_change >= 10:
                self.rate = None
                self.emit('waiting')

    @contextmanager
    def monitor(self):
        stop = threading.Event()
        def watch():
            while not stop.wait(1):
                self.heartbeat()
        thread = threading.Thread(target=watch, name='studio-download-feedback', daemon=True)
        self.emit(force=True)
        thread.start()
        try:
            yield self
        finally:
            stop.set()
            thread.join(timeout=2)
