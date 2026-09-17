import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


compare = module('compare_benchmarks')
library = module('library')
probe = module('probe_environment')


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.a = Path(self.tmp.name) / 'a.json'
        self.b = Path(self.tmp.name) / 'b.json'
        self.base = {'schema_version': 1, 'label': 'base',
                     'context': {k: 'same-' + k for k in compare.CONTEXT_FIELDS},
                     'cases': [{'id': 'case-1', 'contract': {'shape': [127, 4097], 'dtype': 'bf16'},
                                'correctness': {'status': 'pass', 'evidence': 'checks.json'},
                                'samples_ms': [2, 2, 2, 2, 2]}]}
        self.cand = copy.deepcopy(self.base)
        self.cand['label'] = 'candidate'
        self.cand['cases'][0]['samples_ms'] = [1, 1, 1, 1, 1]

    def execute(self):
        self.a.write_text(json.dumps(self.base), encoding='utf-8')
        self.b.write_text(json.dumps(self.cand), encoding='utf-8')
        return compare.compare(self.a, self.b)

    def test_correct_speedup_and_small_sample_warning(self):
        row = self.execute()['cases'][0]
        self.assertEqual(row['median_speedup'], 2)
        self.assertEqual(row['median_latency_change_percent'], -50)
        self.assertEqual(row['baseline']['iqr_ms'], 0)
        self.assertTrue(row['warnings'])

    def test_regression_is_reported(self):
        self.cand['cases'][0]['samples_ms'] = [4, 4]
        self.assertEqual(self.execute()['cases'][0]['median_speedup'], 0.5)

    def test_different_hardware_rejected(self):
        self.cand['context']['hardware'] = 'different-GPU'
        with self.assertRaisesRegex(ValueError, 'Incompatible context'):
            self.execute()

    def test_different_shape_rejected(self):
        self.cand['cases'][0]['contract']['shape'] = [128, 4096]
        with self.assertRaisesRegex(ValueError, 'contract'):
            self.execute()

    def test_missing_case_rejected(self):
        extra = copy.deepcopy(self.base['cases'][0]); extra['id'] = 'case-2'
        self.base['cases'].append(extra)
        with self.assertRaisesRegex(ValueError, 'Case sets differ'):
            self.execute()

    def test_failed_or_unknown_correctness_rejected(self):
        for state in ('fail', 'unknown', None):
            with self.subTest(state=state):
                self.cand['cases'][0]['correctness']['status'] = state
                with self.assertRaisesRegex(ValueError, 'correctness'):
                    self.execute()

    def test_evidence_required(self):
        self.cand['cases'][0]['correctness']['evidence'] = ''
        with self.assertRaisesRegex(ValueError, 'evidence'):
            self.execute()

    def test_invalid_samples_rejected(self):
        for sample in (0, -1, True, '1', float('nan'), float('inf')):
            with self.subTest(sample=sample):
                self.cand['cases'][0]['samples_ms'] = [sample, 1]
                with self.assertRaises(ValueError):
                    self.execute()

    def test_duplicate_cases_rejected(self):
        self.cand['cases'].append(copy.deepcopy(self.cand['cases'][0]))
        with self.assertRaisesRegex(ValueError, 'duplicate case'):
            self.execute()

    def test_duplicate_json_keys_rejected(self):
        self.b.write_text('{"x":1,"x":2}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Duplicate JSON'):
            compare.load(self.b)

    def test_cli_output(self):
        self.execute()
        output = Path(self.tmp.name) / 'comparison.json'
        result = subprocess.run([sys.executable, str(ROOT/'scripts/compare_benchmarks.py'),
                                 str(self.a), str(self.b), '--output', str(output)], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(output.read_text(encoding='utf-8'))['cases'][0]['median_speedup'], 2)


class LibraryTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, '-X', 'utf8', str(ROOT/'scripts/library.py'), *args],
                              capture_output=True, text=True, encoding='utf-8')

    def test_inventory_matches_actual_books(self):
        data = json.loads((ROOT/'references/library-inventory.json').read_text(encoding='utf-8'))
        self.assertEqual(len(data['books']), 10)
        self.assertTrue(all('error' not in b for b in data['books']))
        self.assertEqual(next(b for b in data['books'] if b['filename'].startswith('CUDA'))['pages'], 66)

    def test_bookmark_search_finds_actual_page(self):
        result = self.run_cli('search', '--query', 'Amdahl')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(any(h['pdf_page'] == 53 for h in json.loads(result.stdout)['hits']))

    def test_text_search_reads_real_content(self):
        result = self.run_cli('search', '--book', 'Hybrid MPI', '--query', 'affinity', '--text', '--pages', '80-90')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertGreater(json.loads(result.stdout)['total_hits'], 0)

    def test_scanned_page_returns_warning(self):
        result = self.run_cli('read', '--book', '大规模并行处理器编程实战.pdf', '--pages', '95')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['pages'][0]['quality'], 'little_or_no_text_render_to_verify')

    def test_out_of_bounds_rejected(self):
        result = self.run_cli('read', '--book', 'CUDA并行', '--pages', '500')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('66 pages', result.stderr)

    def test_ambiguous_book_rejected(self):
        result = self.run_cli('read', '--book', '计算机', '--pages', '1')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('exactly one', result.stderr)

    def test_text_search_requires_bounds(self):
        result = self.run_cli('search', '--query', 'NUMA', '--text')
        self.assertNotEqual(result.returncode, 0)

    def test_page_spec(self):
        self.assertEqual(library.pages_from_spec('3,1-3,5', 5), [1, 2, 3, 5])
        for spec in ('0', '3-2', '-1', '6', 'x'):
            with self.assertRaises(ValueError):
                library.pages_from_spec(spec, 5)

    def test_rendered_page_has_content(self):
        from PIL import Image, ImageStat
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_cli('render', '--book', '大规模并行处理器编程实战.pdf',
                                  '--pages', '95', '--out-dir', tmp, '--scale', '0.5')
            self.assertEqual(result.returncode, 0, result.stderr)
            png = Path(json.loads(result.stdout)['rendered'][0])
            with Image.open(png) as im:
                self.assertGreater(im.width, 100)
                self.assertGreater(ImageStat.Stat(im.convert('L')).var[0], 100)


class ProbeTests(unittest.TestCase):
    def test_capture_and_timeout(self):
        result = probe.run([sys.executable, '-c', 'print("probe-ok")'], 5)
        self.assertEqual(result['stdout'], 'probe-ok')
        timed = probe.run([sys.executable, '-c', 'import time; time.sleep(5)'], 0.1)
        self.assertIn('error', timed)

    def test_real_probe_never_claims_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'environment.json'
            result = subprocess.run([sys.executable, str(ROOT/'scripts/probe_environment.py'),
                                     '--torch', '--timeout', '2', '--output', str(output)],
                                    capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(output.read_text(encoding='utf-8'))
        self.assertIn('python', data)
        self.assertIn('tools', data)
        self.assertIn('torch_probe', data)
        self.assertNotIn('speedup', data)


if __name__ == '__main__':
    unittest.main(verbosity=2)
