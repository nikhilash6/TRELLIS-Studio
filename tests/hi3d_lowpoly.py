import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from hi3d_comfy import prepare_prompt, LOW_POLY, recipe_path, _sha
from hi3d_lowpoly import build_low_phase
from hi3d_workflow_options import settings, summary, schema

class LowPoly(unittest.TestCase):
    def test_graph_parity_and_budget(self):
        graph = prepare_prompt(LOW_POLY,'reference.png',{'335':{'target_tris':14000}})
        opts = summary(LOW_POLY, {'335':{'target_tris':14000}})
        self.assertEqual(opts['triangles'],14000)
        self.assertEqual(graph['335']['inputs']['target_tris'],14000)
        self.assertEqual(graph['337']['inputs']['mesh'],['335',0])
        self.assertEqual(graph['384']['inputs']['mesh'],['353',0])
        self.assertEqual(set(graph),{x['id'] for x in schema(LOW_POLY)['stages']})
        self.assertEqual(_sha(recipe_path(LOW_POLY)), (recipe_path(LOW_POLY).parents[1] / 'hi3d_lowpoly_recipe.sha256').read_text().strip())
        self.assertEqual(settings(LOW_POLY)['335']['target_tris'],12000)
        self.assertEqual(summary('hi3d_comfy_1024')['triangles'],0)
        self.assertEqual(summary('hi3d_comfy_1536')['triangles'],0)
        with self.assertRaises(ValueError): settings(LOW_POLY,{'335':{'target_tris':0}})
        with self.assertRaises(ValueError): settings(LOW_POLY,{'324':{'value':'not-an-executable'}})
        with self.assertRaises(ValueError): settings(LOW_POLY,{'374':{'atlas_size':4096},'377':{'texture_size':4096}})
        self.assertEqual(summary(LOW_POLY,{'374':{'atlas_size':4096},'377':{'texture_size':4096},'341':{'normal_map_resolution':4096}})['texture_size'],4096)

    def test_process_boundaries_and_routes(self):
        graph=prepare_prompt(LOW_POLY,'reference.png')
        g, b, p, m=(build_low_phase(graph,n,Path.cwd()/'job','blender') for n in ('geometry','uv','prompts','materials'))
        self.assertIn('47',g)
        self.assertIn('335',b); self.assertIn('341',b); self.assertNotIn('354',b)
        self.assertIn('356',p); self.assertNotIn('354',p); self.assertNotIn('341',p)
        self.assertIn('354',m); self.assertNotIn('356',m); self.assertNotIn('341',m)
        self.assertEqual(m['353']['inputs']['file'],['900',0])
        self.assertEqual(m['384']['inputs']['mesh'],['353',0])
        self.assertEqual(b['903']['inputs']['path'],m['900']['inputs']['path'])
        self.assertEqual(graph['383']['inputs']['input_1'],['342',0])

if __name__ == '__main__': unittest.main()
