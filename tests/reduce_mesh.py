"""Reduce a copy through the real Studio API with a disposable Blender fixture."""
import asyncio
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import uuid
from unittest.mock import patch

import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from _support import isolated_workspace
from builtin_multiview_profile import request
from studio_import import find_blender, reduction_mesh_info
from studio_workspace import write

async def main():
    with isolated_workspace("reduce-mesh") as root, patch("gpu_runtime.select_gpu"), patch("gpu_runtime.forward_gpu_to_wsl"):
        import app
        identifier=uuid.uuid4().hex
        job=root/"outputs"/identifier
        job.mkdir()
        source=job/"model.glb"
        source.write_bytes(trimesh.Scene(trimesh.creation.icosphere(subdivisions=3)).export(file_type="glb"))
        before=hashlib.sha256(source.read_bytes()).digest()
        write(job/"settings.json", dict(name="Fixture",asset_type="imported",created=1))
        write(job/"metadata.json", dict(display_name="Fixture"))
        write(job/"status.json", dict(state="done",stage="Ready",progress=100,result={}))
        route=f"/api/jobs/{identifier}/prepare/reduce"
        with patch.object(app,"find_blender",return_value=Path("test-blender")), patch.object(app,"launch_worker") as launch:
            code, data=await request(app,'GET',route)
            assert code==200 and data['source_triangles']==1280,data
            for value in (True,99,1280,2000000):
                code, data=await request(app,'POST',route,{'target_triangles':value})
                assert code==400,data
            launch.assert_not_called()
            code, data=await request(app,'POST',route,{'target_triangles':500})
            assert code==202,data
            dest=root/'outputs'/data['id']
            launch.assert_called_once_with(dest,"asset_work.py")
            assert json.loads((dest/"settings.json").read_text())["parent_id"]==identifier
            assert not (dest/"model.glb").exists()
        if find_blender():
            subprocess.run([sys.executable,"-B",str(ROOT/"asset_work.py"),str(dest)],cwd=ROOT,
                           check=True,timeout=140)
            output=reduction_mesh_info(dest/"model.glb")
            status=json.loads((dest/"status.json").read_text())
            assert status["state"]=="done" and status["result"]["triangles"]==output["triangles"]<=500
            assert status["result"]["source_triangles"]==1280 and not (dest/"source.glb").exists()
            print("Real Blender output qualified with the isolated copy.")
        assert hashlib.sha256(source.read_bytes()).digest()==before
        print("Reduce Mesh admission, budget, provenance, and original isolation passed.")

if __name__=="__main__":
    asyncio.run(main())
