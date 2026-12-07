"""Hi3D parameter transport, defaults, validation and source-graph identity."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hi3d_workflow_options as options
from hi3d_comfy import recipe_path


class WorkflowOptions(unittest.TestCase):
    def graph(self, profile):
        return json.loads(recipe_path(profile).read_text(encoding='utf-8'))['prompt']

    def test_reset_and_historical_empty_options_preserve_the_exact_upstream_graph(self):
        for profile in options.PROFILES:
            graph = self.graph(profile)
            self.assertEqual(options.apply(profile, graph, {}), graph)
            self.assertEqual(options.apply(profile, graph, options.settings(profile)), graph)

    def test_named_edits_reach_real_sampler_texture_and_prompt_inputs(self):
        for profile in options.PROFILES:
            graph = self.graph(profile)
            before = copy.deepcopy(graph)
            edits = {'24': {'steps': 27, 'seed': '18446744073709551615'}, '42': {'steps': 19},
                     '374': {'atlas_size': 4096}, '377': {'texture_size': 4096},
                     '357': {'text': 'Neutral studio material'}, '358': {'extra_denoise': .4}}
            if profile == options.LOW_POLY:
                edits['341'] = {'normal_map_resolution': 4096}
            result = options.apply(profile, graph, edits)
            self.assertEqual(result['24']['inputs']['steps'], 27)
            self.assertEqual(result['24']['inputs']['seed'], 2**64 - 1)
            self.assertEqual(result['42']['inputs']['steps'], 19)
            self.assertEqual(result['377']['inputs']['texture_size'], 4096)
            self.assertEqual(result['357']['inputs']['text'], edits['357']['text'])
            for node in graph:
                for name, value in graph[node]['inputs'].items():
                    if isinstance(value, list):
                        self.assertEqual(result[node]['inputs'][name], value)
            self.assertEqual(graph, before)
            saved = options.settings(profile, edits)
            self.assertEqual(options.apply(profile, graph, saved), result)
            self.assertEqual(options.summary(profile, saved)['texture_size'], 4096)

    def test_invalid_inputs_and_resource_path_changes_fail_before_launch(self):
        for edits in [{'missing': {}}, {'24': {'unknown': 1}}, {'24': {'steps': True}},
                      {'24': {'steps': 0}}, {'42': {'seed': str(2**64)}},
                      {'386': {'filename_prefix': '../escape'}}, {'8': {'unet_name': 'different'}},
                      {'20': {'start_percent': .9, 'end_percent': .1}},
                      {'377': {'texture_size': 4096}}, {'358': {'view_resolution': 768}}]:
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                options.settings('hi3d_comfy_1024', edits)

    def test_graph_covers_every_operator_and_the_actual_transfers(self):
        for profile in options.PROFILES:
            graph = self.graph(profile)
            schema = options.schema(profile)
            self.assertEqual({s['id'] for s in schema['stages']}, set(graph))
            self.assertEqual({n for col in schema['topology']['columns'] for n in col}, set(graph))
            actual = {(value[0], target) for target, node in graph.items()
                      for value in node['inputs'].values() if isinstance(value, list)}
            self.assertEqual({tuple(link[:2]) for link in schema['topology']['links']}, actual)


if __name__ == '__main__':
    unittest.main()
