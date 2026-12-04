"""Neutral benchmark summaries must not rank, expose private fields or alter inputs."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark_assets as benchmark


class BenchmarkTests(unittest.TestCase):
    def test_comparison_omits_private_context_and_keeps_unknowns_unknown(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / 'reference.png'
            reference.write_bytes(b'common reference')
            report = root / 'diagnostics.json'
            original = json.dumps(dict(source_sha256='a'*64,
                summary=dict(triangles=12000, vertices=7000, dimensions_m=[1, 2, .4]),
                generation=dict(prompt='private prompt'), private_path=str(root), issues=[dict(message='private')]))
            report.write_text(original)
            result = benchmark.compare([('Studio', report), ('Another tool', report)], reference)
            self.assertIsNone(result['ranking'])
            self.assertIsNone(result['candidates'][0]['elapsed_seconds'])
            self.assertIsNone(result['candidates'][0]['metrics']['nonmanifold_edges'])
            self.assertNotIn('private', json.dumps(result))
            self.assertNotIn(str(root), json.dumps(result))
            output = root / 'comparison.json'
            benchmark.write_report(output, result, [report, reference])
            self.assertEqual(report.read_text(), original)
            self.assertEqual(json.loads(output.read_text())['schema'], 1)
            with self.assertRaises(ValueError):
                benchmark.write_report(report, result, [report])
            with self.assertRaises(ValueError):
                benchmark.compare([('Studio', report), ('studio', report)], reference)

    def test_nonfinite_or_missing_measurements_are_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'report.json'
            for value in (dict(triangles=2, vertices=3, dimensions_m=[1, float('nan'), 1]),
                          dict(triangles=-1, vertices=3, dimensions_m=[1, 1, 1]),
                          dict(vertices=3, dimensions_m=[1, 1, 1])):
                path.write_text(json.dumps(dict(summary=value)))
                with self.assertRaises(ValueError):
                    benchmark.candidate('Candidate', path)


if __name__ == '__main__':
    unittest.main()
