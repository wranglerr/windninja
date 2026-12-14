import importlib.util
import array
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

from harness import compare_solution, compare_grids, summarize, ROOT, BUILD


class Gates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.spec = json.loads((ROOT / 'research/solver/cases.json').read_text())

    def vector(self, name, values):
        path = self.root / name
        path.write_bytes(array.array('d', values).tobytes())
        return path

    def test_solution_roundoff_allowed_but_changed_answer_rejected(self):
        a = self.vector('ref', [1., 2., 3.])
        compare_solution(a, self.vector('roundoff', [1., 2., 3. + 1e-10]), self.spec)
        with self.assertRaises(ValueError):
            compare_solution(a, self.vector('wrong', [1., 2., 4.]), self.spec)

    def test_nonfinite_and_size_rejected(self):
        a = self.vector('ref', [1., 2.])
        for values in ([1., math.nan], [1., math.inf], [1.]):
            with self.assertRaises(ValueError):
                compare_solution(a, self.vector('bad', values), self.spec)

    def grids(self, directory, values, x=0):
        directory.mkdir(exist_ok=True)
        for component in ['u', 'v']:
            (directory / f'wind_{component}.asc').write_text(
                f'ncols 2\nnrows 1\nxllcorner {x}\nyllcorner 0\ncellsize 1\nNODATA_value -9999\n'
                + ' '.join(str(v) for v in values) + '\n')
        return directory

    def test_geometry_nodata_and_wind_difference_rejected(self):
        ref = self.grids(self.root / 'ref', [1., -9999])
        for values, origin in [([2., -9999], 0), ([1., 0.], 0), ([1., -9999], 5)]:
            with self.assertRaises(ValueError):
                compare_grids(ref, self.grids(self.root / 'bad', values, origin), .011)
        compare_grids(ref, self.grids(self.root / 'ok', [1.01, -9999]), .011)

    def test_single_regression_blocks_aggregate_win(self):
        def row(speedup, mad=0.01):
            metric = {'median_seconds': 1., 'mad_seconds': mad}
            return {'speedup': speedup, 'candidate': metric, 'reference': metric}
        self.assertFalse(summarize([row(10), row(.8)], self.spec)['eligible_for_confirmation'])
        self.assertFalse(summarize([row(2, .2)], self.spec)['eligible_for_confirmation'])
        self.assertTrue(summarize([row(2), row(1.1)], self.spec)['eligible_for_confirmation'])
        self.assertFalse(summarize([row(1.01)], self.spec)['eligible_for_confirmation'])

    def test_fixture_replay_and_invalid_input(self):
        bench = BUILD / 'research/solver/solver_bench'
        if not bench.exists(): self.skipTest('Build research-cpu first')
        fixture = self.root / 'tiny.wns'
        # A = [[2,-1],[-1,2]], b=[1,2], x0=0. Exact solution = [4/3,5/3].
        payload = (b'WNSOLV01' + struct.pack('<iiiid', 2, 3, 100, 1, 1e-10)
                   + struct.pack('<3i', 0, 2, 3) + struct.pack('<3i', 0, 1, 1)
                   + struct.pack('<3d', 2., -1., 2.) + struct.pack('<4d', 1., 2., 0., 0.))
        fixture.write_bytes(payload)
        command = [str(bench), str(fixture), '1', '2', str(self.root / 'm.json'), str(self.root / 'x.bin')]
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        compare_solution(self.vector('exact', [4/3, 5/3]), self.root / 'x.bin', self.spec)
        # Truncation and out-of-range column indices must fail before the solver.
        for bad in [payload[:-1], payload[:44] + struct.pack('<3i', 0, 5, 1) + payload[56:]]:
            fixture.write_bytes(bad)
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)


if __name__ == '__main__':
    unittest.main()
