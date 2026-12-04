"""Deterministic export-publication regression, with optional real Server/MCP HTTP."""
import argparse
import ast
import asyncio
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def status_method():
    # Keep the dependency-free CI cases on the actual runtime implementation.
    source = ast.parse((ROOT / 'server_runtime.py').read_text(encoding='utf-8'))
    runtime = next(node for node in source.body if isinstance(node, ast.ClassDef) and node.name == 'ServerRuntime')
    method = next(node for node in runtime.body if isinstance(node, ast.AsyncFunctionDef) and node.name == 'export_status')
    namespace = {'TERMINAL': {'done', 'error', 'cancelled'}}
    exec(compile(ast.Module(body=[method], type_ignores=[]), 'server_runtime.py', 'exec'), namespace)
    return namespace['export_status']


class PublicationStatus(unittest.IsolatedAsyncioTestCase):
    async def project(self, worker, ledger, settle=None):
        account = 'a' * 32
        original = deepcopy(worker)
        calls = []
        async def reconcile(workspace):
            calls.append('settle')
            if settle:
                settle(worker, ledger)
        def read_status(identifier):
            self.assertEqual(calls, ['settle'])
            self.assertEqual(identifier, 'b' * 32)
            return deepcopy(worker)
        def jobs(user_id):
            self.assertEqual(user_id, account)
            return ledger
        owner = SimpleNamespace(settle=reconcile, store=SimpleNamespace(jobs=jobs))
        workspace = SimpleNamespace(user_id=account, studio=SimpleNamespace(export_status=read_status))
        result = await status_method()(owner, workspace, 'b' * 32)
        if settle is None:
            self.assertEqual(worker, original, 'The public projection must not rewrite the worker report.')
        return result

    async def test_worker_done_stays_running_until_account_publication(self):
        for state in ('reserved', 'running'):
            result = await self.project({'state': 'done', 'stage': 'Export ready', 'progress': 100},
                                        [{'id': 'b' * 32, 'state': state}])
            self.assertEqual(result, {'state': 'running', 'stage': 'Finalizing export', 'progress': 99})

    async def test_quota_reconciliation_error_and_cancelled_are_not_done(self):
        def quota_failure(worker, ledger):
            worker.update(state='error', stage='Operation interrupted', error='Disk quota reached.')
            ledger[0]['state'] = 'error'
        result = await self.project({'state': 'done', 'stage': 'Export ready'},
                                    [{'id': 'b' * 32, 'state': 'reserved'}], quota_failure)
        self.assertEqual(result['state'], 'error')
        self.assertEqual(result['error'], 'Disk quota reached.')
        for state in ('error', 'cancelled'):
            result = await self.project({'state': 'done'}, [{'id': 'b' * 32, 'state': state}])
            self.assertEqual(result['state'], state)

    async def test_failed_worker_details_are_preserved(self):
        for state in ('error', 'cancelled'):
            worker = {'state': state, 'stage': 'Original worker stage', 'error': 'Original detail'}
            self.assertEqual(await self.project(worker, [{'id': 'b' * 32, 'state': 'reserved'}]), worker)

    async def test_completed_and_legacy_untracked_exports_remain_complete(self):
        worker = {'state': 'done', 'stage': 'Export ready', 'progress': 100, 'bytes': 12}
        for rows in ([{'id': 'b' * 32, 'state': 'done'}], [], [{'id': 'c' * 32, 'state': 'reserved'}]):
            self.assertEqual(await self.project(worker, rows), worker)


async def mcp_probe(identifier, expected):
    from mcp import Client, StdioServerParameters
    parameters = StdioServerParameters(command=sys.executable, args=[str(ROOT / 'trellis_mcp.py')],
                                       cwd=ROOT, env=dict(os.environ))
    async with Client(parameters) as client:
        result = await client.call_tool('get_export', {'export_id': identifier})
        assert not result.is_error, result
        status = result.structured_content
        assert status['state'] == expected, status
        assert ('download_url' in status) == (expected == 'done'), status
        if expected == 'done':
            assert status['download_url'] == os.environ['TRELLIS_API_URL'] + '/api/v1/exports/' + identifier + '/download'


def http_cases(mcp_python):
    from contextlib import ExitStack
    from functools import partial
    from fastapi.staticfiles import StaticFiles
    from server_lan import PASSWORD, MIB, account, call, login, serve
    from server_store import Store
    from studio_workspace import write

    class Process:
        completed = False
        def poll(self):
            return 0 if self.completed else None

    with TemporaryDirectory(prefix='trellis-export-publication-') as temporary, ExitStack() as stack:
        data = Path(temporary).resolve()
        store = Store(data / 'server.sqlite3')
        public = lambda name: {key: value for key, value in account(name).items() if key != 'password'}
        admin = store.bootstrap_admin(public('admin'), PASSWORD)
        users = {}
        for name in ('alice', 'bob'):
            user = store.register(public(name), PASSWORD)
            users[name] = store.update_user(admin['id'], user['id'],
                dict(status='active', credits=0, disk_limit_bytes=128 * MIB, reason='Fixture'))
        write(data / 'queue-control.json', {'paused': True})
        stack.enter_context(patch('fastapi.staticfiles.StaticFiles', partial(StaticFiles, check_dir=False)))
        stack.enter_context(patch('server_app.StaticFiles', partial(StaticFiles, check_dir=False)))
        stack.enter_context(patch('collection_preview.CollectionPreviews.start'))
        base, state = stack.enter_context(serve(data))
        alice, _ = login(base, 'alice')
        bob, _ = login(base, 'bob')
        for client in (alice, bob):
            call(base, 'GET', '/api/jobs', client=client)
        workspace = state.runtime.workspaces[users['alice']['id']]
        process = Process()
        stack.callback(setattr, process, 'completed', True)
        identifier = 'e' * 32

        def export(job_id, status, *, tracked=True):
            folder = workspace.exports / job_id
            folder.mkdir(parents=True)
            write(folder / 'request.json', {'ids': [], 'target': 'glb'})
            write(folder / 'status.json', {'state': status, 'stage': 'Fixture worker report', 'progress': 100, 'target': 'glb'})
            (folder / 'package.zip').write_bytes(b'Independent fixture archive ' + job_id.encode())
            if tracked:
                store.reserve_jobs(workspace.user_id, [dict(job_id=job_id, generation=False, reserve_bytes=32 * MIB)])
            workspace.studio.EXPORT_TASK = job_id
            workspace.studio.EXPORT_PROCESS = process
            return folder

        folder = export(identifier, 'done')
        original = (folder / 'status.json').read_bytes()
        archive = (folder / 'package.zip').read_bytes()
        assert workspace.active is None, 'Exports must not depend on the model queue active ID.'
        call(base, 'GET', '/api/v1/exports/' + identifier, 401)
        for prefix in ('/api/exports/', '/api/v1/exports/'):
            route = prefix + identifier
            response = call(base, 'GET', route, client=alice)
            status = response.json()
            assert status['state'] == 'running' and status['stage'] == 'Finalizing export' and status['progress'] == 99
            assert response.headers['Cache-Control'] == 'private, no-store'
            call(base, 'GET', route + '/download', 409, alice)
            call(base, 'GET', route, 404, bob)
            call(base, 'GET', route + '/download', 404, bob)
        assert (folder / 'status.json').read_bytes() == original

        token = call(base, 'POST', '/server/api/tokens', 201, alice, json={'label': 'Export fixture'}).json()['token']
        def check_mcp(expected):
            if mcp_python is None:
                return
            env = dict(os.environ, TRELLIS_API_URL=base, TRELLIS_API_TOKEN=token, PYTHONUTF8='1')
            env.pop('TRELLIS_API_CA_BUNDLE', None)
            subprocess.run([str(mcp_python), '-B', str(Path(__file__).resolve()), '--mcp-probe',
                            '--export-id', identifier, '--expected-state', expected],
                           env=env, check=True, timeout=30, capture_output=True, text=True)
        check_mcp('running')
        process.completed = True
        for prefix in ('/api/exports/', '/api/v1/exports/'):
            status = call(base, 'GET', prefix + identifier, client=alice).json()
            assert status['state'] == 'done'
            assert call(base, 'GET', prefix + identifier + '/download', client=alice).content == archive
        check_mcp('done')
        assert (folder / 'status.json').read_bytes() == original
        assert (folder / 'package.zip').read_bytes() == archive

        for index, terminal in enumerate(('error', 'cancelled'), 1):
            job_id = str(index) * 32
            failed = export(job_id, terminal)
            before = (failed / 'status.json').read_bytes()
            status = call(base, 'GET', '/api/v1/exports/' + job_id, client=alice).json()
            assert status['state'] == terminal and status['stage'] == 'Fixture worker report'
            call(base, 'GET', '/api/v1/exports/' + job_id + '/download', 409, alice)
            assert (failed / 'status.json').read_bytes() == before

        legacy = export('4' * 32, 'done', tracked=False)
        assert call(base, 'GET', '/api/v1/exports/' + legacy.name, client=alice).json()['state'] == 'done'
        assert call(base, 'GET', '/api/v1/exports/' + legacy.name + '/download', client=alice).content == (legacy / 'package.zip').read_bytes()

        quota = export('3' * 32, 'done')
        store.update_user(admin['id'], workspace.user_id, dict(disk_limit_bytes=1, reason='Fixture quota'))
        rejected = call(base, 'GET', '/api/v1/exports/' + quota.name, client=alice).json()
        assert rejected['state'] == 'error' and 'quota' in rejected['error'].lower()
        assert not (quota / 'package.zip').exists()
        call(base, 'GET', '/api/v1/exports/' + quota.name + '/download', 409, alice)
        assert next(row for row in store.jobs(workspace.user_id) if row['id'] == quota.name)['state'] == 'error'
        assert store.get_user(workspace.user_id)['credits'] == 0
        assert not store.user_ledger(workspace.user_id)

        # Desktop keeps its original direct worker-report contract.
        from _support import isolated_workspace
        with isolated_workspace('desktop-export-publication'):
            import app as desktop
            desktop_folder = desktop.EXPORT_ROOT / ('d' * 32)
            desktop_folder.mkdir(parents=True)
            write(desktop_folder / 'status.json', {'state': 'done', 'target': 'glb', 'progress': 100})
            (desktop_folder / 'package.zip').write_bytes(b'Desktop archive')
            assert desktop.export_status(desktop_folder.name)['state'] == 'done'
            assert desktop.export_download(desktop_folder.name).status_code == 200
    print('PASS: deterministic Server finalization/download, REST/UI routes, ownership, terminal states, quota and Desktop'
          + ('; real MCP STDIO running/done URL contract.' if mcp_python else '; MCP probe not requested.'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--unit-only', action='store_true')
    parser.add_argument('--mcp-python', type=Path)
    parser.add_argument('--mcp-probe', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--export-id', help=argparse.SUPPRESS)
    parser.add_argument('--expected-state', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.mcp_probe:
        asyncio.run(mcp_probe(args.export_id, args.expected_state))
        return
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(PublicationStatus))
    if not result.wasSuccessful():
        raise SystemExit(1)
    if not args.unit_only:
        http_cases(args.mcp_python)


if __name__ == '__main__':
    main()
