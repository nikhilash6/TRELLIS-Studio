"""Bounded CPU sculpt admission and immutable account-scoped linked copies."""
import asyncio
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
import time
import uuid

import numpy as np
from fastapi import HTTPException, Request

from sculpt_geometry import MAX_VERTICES, apply_positions, digest, inspect
from studio_workspace import ID, read, write

COPY_KIND = 'sculpt_copy'
MAX_PAYLOAD_BYTES = 24 * 1024**2
MAX_JSON_VERTICES = 250_000
MAX_BINARY_BYTES = MAX_VERTICES * 12
BINARY_SOURCE_HEADER = 'X-Trellis-Source-SHA256'


async def payload(request):
    content_type = request.headers.get('content-type', 'application/json').split(';', 1)[0].strip().lower()
    binary = content_type == 'application/octet-stream'
    if content_type not in ('application/json', 'application/octet-stream'):
        raise HTTPException(415, 'Use JSON or little-endian Float32 octet-stream positions.')
    limit = MAX_BINARY_BYTES if binary else MAX_PAYLOAD_BYTES
    source_sha = request.headers.get(BINARY_SOURCE_HEADER) if binary else None
    if binary and (not isinstance(source_sha, str) or not re.fullmatch('[a-f0-9]{64}', source_sha)):
        raise HTTPException(400, 'Binary sculpt uploads require X-Trellis-Source-SHA256.')
    raw = bytearray()
    try:
        declared = request.headers.get('content-length')
        if declared is not None and (not declared.isdecimal() or int(declared) > limit):
            raise HTTPException(413, 'The sculpt upload exceeds the size limit for its encoding.')
        async for block in request.stream():
            if len(raw) + len(block) > limit:
                raise HTTPException(413, 'The sculpt upload exceeds the size limit for its encoding.')
            raw.extend(block)
        if declared is not None and len(raw) != int(declared):
            raise HTTPException(400, 'The sculpt upload does not match Content-Length.')
        if binary:
            if not raw or len(raw) % 12:
                raise HTTPException(400, 'Send exactly three little-endian Float32 values per vertex.')
            positions = np.frombuffer(raw, dtype='<f4')
            if not np.isfinite(positions).all():
                raise HTTPException(400, 'Sculpt positions must be finite.')
            return dict(source_sha256=source_sha, positions=positions,
                        positions_sha256=hashlib.sha256(raw).hexdigest(), positions_encoding='float32-le')
        data = json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except (ValueError, UnicodeError):
        raise HTTPException(400, 'Provide a JSON sculpt source hash and vertex positions.') from None
    try:
        invalid = (not isinstance(data, dict) or set(data) != {'source_sha256', 'positions'}
            or not isinstance(data['source_sha256'], str) or not re.fullmatch('[a-f0-9]{64}', data['source_sha256'])
            or not isinstance(data['positions'], list) or not 0 < len(data['positions']) <= MAX_JSON_VERTICES * 3
            or any(type(value) not in (float, int) or not math.isfinite(value) for value in data['positions']))
    except (ValueError, OverflowError):
        invalid = True
    if invalid:
        raise HTTPException(400, 'Provide only the source SHA-256 and finite local vertex positions.')
    return data


def install(ns):
    app, studio = ns['app'], ns['STUDIO']
    output = Path(ns['OUTPUT']).resolve()

    def model(identifier):
        if not ID.fullmatch(identifier):
            raise HTTPException(404)
        folder, record = studio.available(identifier)
        source = folder / 'model.glb'
        if (folder.parent.resolve() != output or folder.resolve() != folder or not source.is_file()
                or source.resolve() != source or source.is_symlink()):
            raise HTTPException(409, 'Choose a completed static GLB in this workspace.')
        return folder, record, source

    @app.get('/api/v1/models/{identifier}/sculpt', tags=['Models'],
             summary='Inspect support and safe local-coordinate bounds for sculpting a static copy')
    async def options(identifier: str):
        _, _, source = model(identifier)
        support = await asyncio.to_thread(inspect, source)
        sha = support.get('source_sha256')
        return {**support, 'max_payload_bytes': MAX_PAYLOAD_BYTES, 'coordinate_space': 'mesh-local',
                'max_json_vertices': MAX_JSON_VERTICES, 'max_binary_bytes': MAX_BINARY_BYTES,
                'binary_content_type': 'application/octet-stream', 'binary_source_header': BINARY_SOURCE_HEADER,
                'binary_format': 'float32-le',
                'model_url': f'/api/v1/models/{identifier}/files/model.glb' + (f'?v={sha}' if sha else '')}

    @app.post('/api/v1/models/{identifier}/sculpt', tags=['Models'], status_code=201,
              summary='Save bounded local vertex edits as a separate completed static GLB copy')
    async def save(identifier: str, request: Request):
        data = await payload(request)
        async with ns['LOCK']:
            folder, record, source = model(identifier)
            source_sha = data['source_sha256']
            if await asyncio.to_thread(digest, source) != source_sha:
                raise HTTPException(409, 'The source model changed. Reopen Sculpt.')
            support = await asyncio.to_thread(inspect, source)
            if not support['supported']:
                raise HTTPException(400, support['reason'])
            if support['source_sha256'] != source_sha:
                raise HTTPException(409, 'The source model changed. Reopen Sculpt.')
            if len(data['positions']) != support['vertex_count'] * 3:
                raise HTTPException(400, 'Provide exactly three numbers per source vertex.')
            positions_sha = data.get('positions_sha256') or hashlib.sha256(
                json.dumps(data['positions'], separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            identifier_copy = uuid.uuid5(uuid.UUID(hex=identifier), f'sculpt:{source_sha}:{positions_sha}').hex
            target = output / identifier_copy
            if ns.get('TRASH') and (Path(ns['TRASH']) / identifier_copy).exists():
                raise HTTPException(409, 'This sculpt copy is in the trash. Restore it instead of replacing it.')
            if target.exists() or target.is_symlink():
                if target.resolve() != target or target.is_symlink():
                    raise HTTPException(409, 'The existing sculpt output is not an ordinary workspace copy.')
                saved = read(target / 'settings.json', {})
                sculpt = saved.get('sculpt', {})
                if (saved.get('parent_id') != identifier
                        or saved.get('source_kind') != COPY_KIND or sculpt.get('source_sha256') != source_sha
                        or sculpt.get('positions_sha256') != positions_sha
                        or not (target / 'model.glb').is_file()
                        or (target / 'model.glb').resolve() != target / 'model.glb'
                        or digest(target / 'model.glb') != sculpt.get('output_sha256')
                        or read(target / 'status.json', {}).get('state') != 'done'):
                    raise HTTPException(409, 'An existing sculpt output differs; it was not replaced.')
                if await asyncio.to_thread(digest, source) != source_sha:
                    raise HTTPException(409, 'The source model changed. Reopen Sculpt.')
                return dict(id=identifier_copy, parent_id=identifier, state='done',
                            status_url=f'/api/v1/jobs/{identifier_copy}',
                            model_url=f'/api/v1/models/{identifier_copy}/files/model.glb')
            published = False
            try:
                with TemporaryDirectory(prefix='.sculpt-', dir=output) as temporary:
                    stage = Path(temporary)
                    result = await asyncio.to_thread(apply_positions, source, stage / 'model.glb', data['positions'], source_sha)
                    suffix = ' · Sculpt copy'
                    name = record['metadata'].get('display_name') or record['settings'].get('name') or 'Model'
                    settings = dict(name=name, parent_id=identifier, source_kind=COPY_KIND, asset_type='imported',
                                    created=time.time(), sculpt=dict(source_sha256=source_sha,
                                        positions_sha256=positions_sha, output_sha256=result['output_sha256'],
                                        positions_encoding=data.get('positions_encoding', 'json'),
                                        max_displacement_ratio=support['max_displacement_ratio']))
                    metadata = dict(record['metadata'], display_name=name[:80-len(suffix)].rstrip()+suffix,
                                    review_state='review', favorite=False)
                    reference = folder / 'input.png'
                    if reference.is_file() and reference.resolve() == reference:
                        await asyncio.to_thread(shutil.copyfile, reference, stage / 'input.png')
                    write(stage / 'settings.json', settings)
                    write(stage / 'metadata.json', metadata)
                    result.update(revision=time.time_ns())
                    write(stage / 'status.json', dict(state='done', stage='Sculpt copy ready', progress=100,
                                                       operation=COPY_KIND, result=result))
                    if await asyncio.to_thread(digest, source) != source_sha:
                        raise HTTPException(409, 'The source model changed while the copy was prepared.')
                    if target.exists():
                        raise HTTPException(409, 'The output appeared during preparation; it was not replaced.')
                    stage.rename(target)
                    published = True
                    if await asyncio.to_thread(digest, source) != source_sha:
                        raise HTTPException(409, 'The source model changed before publication completed.')
            except Exception as error:
                if published and target.parent == output and target.resolve() == target:
                    await asyncio.to_thread(shutil.rmtree, target)
                if isinstance(error, HTTPException):
                    raise
                if isinstance(error, (ValueError, OverflowError)):
                    code = 409 if 'source model changed' in str(error).lower() else 400
                    raise HTTPException(code, str(error)) from None
                if isinstance(error, OSError):
                    raise HTTPException(500, 'Could not save the sculpt copy. Check available disk space.') from None
                raise
            return dict(id=identifier_copy, parent_id=identifier, state='done',
                        status_url=f'/api/v1/jobs/{identifier_copy}',
                        model_url=f'/api/v1/models/{identifier_copy}/files/model.glb')
