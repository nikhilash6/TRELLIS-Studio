"""Real MCP STDIO schema/transport check against a disposable HTTP fixture; no inference."""

import asyncio
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
from threading import Thread

from mcp import Client,StdioServerParameters

ROOT=Path(__file__).resolve().parents[1]
PROFILE='game_asset_pixal3d_multiview'
TOKEN='game-multiview-fixture-token'


class API(BaseHTTPRequestHandler):
    calls=[]
    def log_message(self,*_):pass
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.calls.append((self.path,body,self.headers.get('Authorization')))
        assert self.path=='/api/v1/generations/multiview'
        assert self.headers.get('Authorization')=='Bearer '+TOKEN
        content=json.dumps({'id':'e'*32,'state':'queued','status_url':'/api/v1/jobs/'+'e'*32}).encode()
        self.send_response(202)
        self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(content)))
        self.end_headers()
        self.wfile.write(content)


async def run():
    server=ThreadingHTTPServer(('127.0.0.1',0),API)
    thread=Thread(target=server.serve_forever,daemon=True)
    thread.start()
    env={**os.environ,'TRELLIS_API_URL':f'http://127.0.0.1:{server.server_port}',
         'TRELLIS_API_TOKEN':TOKEN,'PYTHONUTF8':'1'}
    env.pop('TRELLIS_API_CA_BUNDLE',None)
    params=StdioServerParameters(command=sys.executable,args=[str(ROOT/'trellis_mcp.py')],cwd=ROOT,env=env)
    try:
        async with Client(params) as client:
            tools={tool.name:tool for tool in (await client.list_tools()).tools}
            assert 'queue_multiview_generation' in tools
            recipe={'profile_id':PROFILE,'upload_id':'a'*32,'left_upload_id':'b'*32,'back_upload_id':'c'*32,
                    'right_upload_id':'d'*32,'side_angle':90,'seed':77,
                    'workflow_options':{'335':{'target_tris':14000}}}
            result=await client.call_tool('queue_multiview_generation',{'recipe':recipe})
            assert not result.is_error,result
            path,forwarded,authorization=API.calls[-1]
            for key,value in recipe.items():assert forwarded[key]==value,(key,forwarded)
            assert len(API.calls)==1
            rejected=await client.call_tool('queue_multiview_generation',{'recipe':recipe|{'profile_id':'game_asset_native'}})
            assert rejected.is_error and len(API.calls)==1
            rejected=await client.call_tool('queue_multiview_generation',{'recipe':recipe|{'side_angle':45}})
            assert rejected.is_error and len(API.calls)==1
        print('Game Asset multi-view MCP STDIO: schema, four-view payload and typed rejection passed; no inference.')
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


if __name__=='__main__':asyncio.run(run())
