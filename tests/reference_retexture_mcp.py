"""Real MCP STDIO schema and HTTP forwarding for new-reference retexturing; no Studio or GPU."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import asyncio,json,os,sys
from mcp import Client,StdioServerParameters
ROOT=Path(__file__).resolve().parents[1]
MODEL='a'*32;UPLOAD='b'*32;COPY='c'*32;TOKEN='retexture-fixture-key'

class MockAPI(BaseHTTPRequestHandler):
    calls=[]
    def log_message(self,*_):pass
    def handle_request(self):
        raw=self.rfile.read(int(self.headers.get('Content-Length','0')))
        body=json.loads(raw) if raw else None
        self.calls.append(dict(method=self.command,path=self.path,body=body,authorized=self.headers.get('Authorization')=='Bearer '+TOKEN))
        result=(dict(supported=True,ready=True,output_atlas=[2048,2048],local_preview=True) if self.command=='GET' else
                dict(id=COPY,state='queued',status_url='/api/v1/jobs/'+COPY))
        payload=json.dumps(result).encode();self.send_response(200 if self.command=='GET' else 202)
        self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
    do_GET=handle_request
    do_POST=handle_request

async def run():
    server=ThreadingHTTPServer(('127.0.0.1',0),MockAPI);thread=Thread(target=server.serve_forever,daemon=True);thread.start()
    env={**os.environ,'TRELLIS_API_URL':f'http://127.0.0.1:{server.server_port}','TRELLIS_API_TOKEN':TOKEN,'PYTHONUTF8':'1'}
    env.pop('TRELLIS_API_CA_BUNDLE',None)
    params=StdioServerParameters(command=sys.executable,args=[str(ROOT/'trellis_mcp.py')],cwd=ROOT,env=env)
    try:
        async with Client(params) as client:
            tools={tool.name:tool for tool in (await client.list_tools()).tools}
            assert {'get_retexture_options','queue_retexture','queue_texture_projection'}<=tools.keys()
            assert tools['get_retexture_options'].annotations.read_only_hint
            assert not tools['queue_retexture'].annotations.read_only_hint and not tools['queue_retexture'].annotations.destructive_hint
            assert all(value in tools['queue_retexture'].description for value in ('768','1024','2K'))
            result=await client.call_tool('get_retexture_options',{'model_id':MODEL})
            assert not result.is_error and result.structured_content['ready']
            assert MockAPI.calls[-1]['path']==f'/api/v1/models/{MODEL}/retexture'
            result=await client.call_tool('queue_retexture',{'model_id':MODEL,'recipe':{'upload_id':UPLOAD,'crop':[0,.2,1,.8],
                'memory_mode':'balanced','memory_diagnostics':True}})
            assert not result.is_error and result.structured_content['id']==COPY,result
            assert MockAPI.calls[-1]['body']=={'upload_id':UPLOAD,'crop':[0,.2,1,.8],
                                             'memory_mode':'balanced','memory_diagnostics':True}
            result=await client.call_tool('queue_retexture',{'model_id':MODEL,'recipe':{'upload_id':UPLOAD}})
            assert not result.is_error and MockAPI.calls[-1]['body']['crop']==[0,0,1,1]
            assert MockAPI.calls[-1]['body']['memory_mode']=='low_vram' and MockAPI.calls[-1]['body']['memory_diagnostics'] is False
            count=len(MockAPI.calls)
            for recipe in ({'upload_id':UPLOAD,'crop':[0,0,0,1]}, {'upload_id':'../../other'},
                           {'upload_id':UPLOAD,'old_reference':'input'}, {'upload_id':UPLOAD,'crop':[0,0,2,1]},
                           {'upload_id':UPLOAD,'memory_mode':'unknown'}, {'upload_id':UPLOAD,'memory_diagnostics':'yes'}):
                result=await client.call_tool('queue_retexture',{'model_id':MODEL,'recipe':recipe})
                assert result.is_error,recipe
            assert len(MockAPI.calls)==count and all(call['authorized'] for call in MockAPI.calls)
    finally:server.shutdown();server.server_close();thread.join(5)
    print('Reference retexture MCP discovery, typed crop, HTTP routing, account token and invalid-input checks passed.')

if __name__=='__main__':asyncio.run(run())
