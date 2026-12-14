#!/usr/bin/env python3
"""Bounded, reproducible CPU solver experiments. Python standard library only."""
import argparse
import array
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'research/results'
BUILD = ROOT / 'build/research-cpu'
SPEC = ROOT / 'research/solver/cases.json'
TRUSTED = [SPEC, Path(__file__), ROOT / 'research/solver/benchmark.cpp',
           ROOT / 'research/solver/fixture.h']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(command, log, env=None, timeout=600):
    """Capture diagnostics and kill the entire child process group on timeout."""
    start = time.perf_counter()
    with Path(log).open('w') as stream:
        process = subprocess.Popen([str(x) for x in command], cwd=ROOT,
                                   env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise RuntimeError(f'Timeout after {timeout}s: {command[0]}; see {log}')
    require(code == 0, f'Command failed ({code}): {command[0]}; see {log}')
    return time.perf_counter() - start


def environment(library_dir=None):
    env = os.environ.copy()
    env.pop('WINDNINJA_SOLVER_CAPTURE', None)
    env.update(WINDNINJA_DATA=str(ROOT / 'data'), OMP_DYNAMIC='FALSE',
               OMP_PROC_BIND='close', OMP_PLACES='cores', OMP_WAIT_POLICY='PASSIVE')
    if library_dir:
        env['LD_LIBRARY_PATH'] = str(library_dir)
    return env


def provenance():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True)
    source_files = git('ls-files', '--cached', '--others', '--exclude-standard').splitlines()
    sources = {p: digest(ROOT / p) for p in source_files
               if (ROOT / p).is_file() and not p.startswith('data/')}
    cpu = next((s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                if s.startswith('model name')), platform.processor())
    return {'utc': dt.datetime.now(dt.timezone.utc).isoformat(), 'head': git('rev-parse', 'HEAD').strip(),
            'status': git('status', '--short'), 'source_sha256': sources,
            'host': platform.node(), 'platform': platform.platform(), 'cpu': cpu,
            'affinity': sorted(os.sched_getaffinity(0)),
            'governors': {str(p): p.read_text().strip() for p in
                          Path('/sys/devices/system/cpu').glob('cpu*/cpufreq/scaling_governor')},
            'omp': {k: v for k, v in environment().items() if k.startswith('OMP_')},
            'compiler': subprocess.check_output(['c++', '--version'], text=True).splitlines()[0]}


def build(out, jobs):
    print('Building Release CPU benchmark...', flush=True)
    run(['cmake', '--preset', 'research-cpu'], out / 'configure.log', timeout=120)
    run(['cmake', '--build', '--preset', 'research-cpu', '--parallel', jobs],
        out / 'build.log', timeout=1800)
    run(['ctest', '--preset', 'research-cpu'], out / 'ctest.log', environment(), timeout=600)
    shutil.copy2(BUILD / 'CMakeCache.txt', out / 'CMakeCache.txt')
    shutil.copy2(BUILD / 'compile_commands.json', out / 'compile_commands.json')
    cache = (BUILD / 'CMakeCache.txt').read_text()
    require('CMAKE_BUILD_TYPE:STRING=Release' in cache, 'Benchmark must use Release')
    # Retain executable and library as a matched pair. RUNPATH is overridden by
    # LD_LIBRARY_PATH when replaying, so future builds cannot change the baseline.
    binaries = out / 'bin'
    binaries.mkdir()
    for source in [BUILD / 'research/solver/solver_bench', BUILD / 'src/cli/WindNinja_cli',
                   BUILD / 'src/ninja/libninja.so']:
        shutil.copy2(source, binaries / source.name)
    return binaries


def config(case, threads, out):
    values = {'num_threads': threads, 'elevation_file': ROOT / 'data' / case['terrain'],
              'initialization_method': 'domainAverageInitialization', 'input_speed': 10,
              'input_speed_units': 'mps', 'input_direction': case['direction'],
              'input_wind_height': 10, 'units_input_wind_height': 'm',
              'output_wind_height': 10, 'units_output_wind_height': 'm',
              'output_speed_units': 'mps', 'vegetation': 'trees', 'mesh_choice': case['mesh'],
              'write_ascii_output': 'true', 'ascii_out_uv': 'true',
              'output_path': out}
    path = out / 'case.cfg'
    path.write_text(''.join(f'{k} = {v}\n' for k, v in values.items()))
    return path


def simulate(binaries, case, threads, out, timeout):
    out.mkdir()
    env = environment(binaries)
    env['WINDNINJA_SOLVER_CAPTURE'] = str(out / 'system.wns')
    wall = run([binaries / 'WindNinja_cli', config(case, threads, out)],
               out / 'cli.log', env, timeout)
    text = (out / 'cli.log').read_text()
    matches = re.findall(r'Solver time was ([0-9.eE+-]+) seconds', text)
    require(len(matches) == 1, 'Expected exactly one solver call')
    require((out / 'system.wns').is_file(), 'Missing captured linear system')
    require(len(list(out.glob('*.asc'))) >= 2, 'Missing wind grids')
    return {'wall_seconds': wall, 'solver_seconds': float(matches[0])}


def replay(binaries, fixture, threads, repeats, out, timeout):
    out.mkdir()
    run([binaries / 'solver_bench', fixture, threads, repeats, out / 'metrics.json',
         out / 'solution.bin'], out / 'replay.log', environment(binaries), timeout)
    metrics = load(out / 'metrics.json')
    samples = metrics['seconds']
    require(len(samples) == repeats and all(math.isfinite(x) and x > 0 for x in samples),
            'Invalid timing samples')
    require(len(metrics['true_residuals']) == repeats and all(
        math.isfinite(r) and r <= metrics['tolerance'] * (1 + 1e-6)
        for r in metrics['true_residuals']), 'True residual gate failed')
    require(metrics['threads'] == threads, 'Thread count mismatch')
    metrics['median_seconds'] = statistics.median(samples)
    metrics['mad_seconds'] = statistics.median(abs(x - metrics['median_seconds']) for x in samples)
    return metrics


def read_solution(path):
    require(sys.byteorder == 'little', 'Fixture format requires little-endian host')
    data = Path(path).read_bytes()
    require(len(data) > 0 and len(data) % 8 == 0, 'Invalid solution size')
    result = array.array('d')
    result.frombytes(data)
    require(all(math.isfinite(v) for v in result), 'Nonfinite solution')
    return result


def compare_solution(reference, candidate, spec):
    a, b = read_solution(reference), read_solution(candidate)
    require(len(a) == len(b), 'Solution dimensions changed')
    denominator = math.sqrt(math.fsum(x*x for x in a))
    relative_l2 = math.sqrt(math.fsum((x-y)**2 for x, y in zip(a, b))) / max(denominator, 1e-30)
    scaled_max = max(abs(x-y) for x, y in zip(a, b)) / max(1.0, max(abs(x) for x in a))
    require(relative_l2 <= spec['solution_relative_l2_limit'], f'Solution L2 mismatch: {relative_l2}')
    require(scaled_max <= spec['solution_scaled_max_limit'], f'Solution max mismatch: {scaled_max}')
    return {'relative_l2': relative_l2, 'scaled_max': scaled_max}


def read_grid(path):
    with Path(path).open() as stream:
        header = {}
        for _ in range(6):
            k, v = next(stream).split()
            header[k.lower()] = float(v)
        values = [float(x) for line in stream for x in line.split()]
    require(len(values) == int(header['ncols'] * header['nrows']), 'Invalid grid dimensions')
    require(all(math.isfinite(x) for x in values), 'Nonfinite wind grid')
    return header, values


def compare_grids(reference, candidate, limit):
    # u/v components avoid angle wrap-around and calm-wind angle instability.
    files = sorted(reference.glob('*_[uv].asc'))
    require(len(files) == 2, 'Expected u and v output grids')
    require({p.name for p in candidate.glob('*_[uv].asc')} == {p.name for p in files},
            'Wind output filenames changed')
    maximum = 0.0
    for file in files:
        ah, av = read_grid(file)
        bh, bv = read_grid(candidate / file.name)
        require(ah == bh, 'Wind grid geometry changed')
        nodata = ah['nodata_value']
        valid_count = 0
        for a, b in zip(av, bv):
            require((a == nodata) == (b == nodata), 'Wind NoData mask changed')
            if a != nodata:
                valid_count += 1
                maximum = max(maximum, abs(a-b))
        require(valid_count > 0, 'Wind grid contains no valid cells')
    require(maximum <= limit, f'Wind component difference {maximum} exceeds {limit} m/s')
    return maximum


def summarize(rows, spec):
    speedup = math.exp(statistics.mean(math.log(row['speedup']) for row in rows))
    stable = all(row['candidate']['mad_seconds'] / row['candidate']['median_seconds'] <= .10
                 and row['reference']['mad_seconds'] / row['reference']['median_seconds'] <= .10
                 for row in rows)
    no_regression = all(row['speedup'] >= 1 / spec['maximum_case_regression'] for row in rows)
    # A candidate is only eligible. A second confirmation is required before keeping.
    eligible = stable and no_regression and speedup >= spec['minimum_speedup']
    return {'solver_geomean_speedup': speedup, 'timings_stable': stable,
            'no_case_regression': no_regression, 'eligible_for_confirmation': eligible,
            'target_100x_reached': speedup >= 100 and stable and no_regression,
            'note': 'Solver replay includes preconditioner setup. CLI wall times are single-run diagnostics.'}


def verify_reference(base):
    manifest = load(base / 'manifest.json')
    for relative, expected in manifest['artifact_sha256'].items():
        require(digest(base / relative) == expected, f'Baseline artifact changed: {relative}')
    for relative, expected in manifest['trusted_sha256'].items():
        require(digest(ROOT / relative) == expected, f'Trusted evaluator changed: {relative}; establish a new baseline')
    for relative, expected in manifest['terrain_sha256'].items():
        require(digest(ROOT / relative) == expected, f'Terrain changed: {relative}')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['baseline', 'experiment'])
    parser.add_argument('name', help='Unique run name; existing runs are never overwritten')
    parser.add_argument('--baseline', default='baseline')
    parser.add_argument('--hypothesis', default='')
    parser.add_argument('--jobs', type=int, default=8)
    parser.add_argument('--timeout', type=int, default=300, help='Per simulation/replay timeout')
    parser.add_argument('--cpus', help='Optional comma-separated CPU IDs (same set for all runs)')
    args = parser.parse_args()
    for name in [args.name, args.baseline]:
        require(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name), 'Invalid run name')
    require(args.jobs > 0 and args.timeout > 0, 'Jobs/timeout must be positive')
    if args.cpus:
        os.sched_setaffinity(0, {int(x) for x in args.cpus.split(',')})
    RESULTS.mkdir(parents=True, exist_ok=True)
    lock = (RESULTS / '.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    out = RESULTS / args.name
    require(not out.exists(), f'Run already exists: {out}')
    out.mkdir()
    report = {'mode': args.mode, 'name': args.name, 'hypothesis': args.hypothesis, 'status': 'running'}
    dump(out / 'report.json', report)
    try:
        spec = load(SPEC)
        require(max(spec['threads']) <= len(os.sched_getaffinity(0)), 'Not enough CPUs for configured thread sweep')
        reference_manifest = None
        if args.mode == 'experiment':
            require(bool(args.hypothesis.strip()), 'Record --hypothesis for an experiment')
            base = RESULTS / args.baseline
            reference_manifest = verify_reference(base)
        before = provenance()
        dump(out / 'provenance.json', before)
        # Preserve dirty/untracked source contents, not just the git commit ID.
        run(['git', 'diff', '--binary', 'HEAD'], out / 'source.patch', timeout=30)
        for relative in before['source_sha256']:
            destination = out / 'source' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, destination)
        bins = build(out, args.jobs)
        require(provenance()['source_sha256'] == before['source_sha256'], 'Sources changed during build')
        rows = []
        for case in spec['cases']:
            for threads in spec['threads']:
                key = f"{case['name']}-t{threads}"
                print(f'{args.mode}: {key}', flush=True)
                case_out = out / key
                case_out.mkdir()
                cli = simulate(bins, case, threads, case_out / 'cli', args.timeout)
                fixture = case_out / 'cli/system.wns'
                if args.mode == 'baseline':
                    metrics = replay(bins, fixture, threads, spec['repeats'], case_out / 'replay', args.timeout)
                    rows.append({'case': key, 'candidate': metrics, 'cli': cli})
                else:
                    base_case = base / key
                    require(digest(fixture) == digest(base_case / 'cli/system.wns'),
                            f'Assembled system changed: {key}')
                    wind_error = compare_grids(base_case / 'cli', case_out / 'cli', spec['wind_absolute_limit_mps'])
                    # Alternate candidate/reference order across cases to reduce order bias.
                    tasks = [('candidate', bins), ('reference', base / 'bin')]
                    if len(rows) % 2: tasks.reverse()
                    measurements = {}
                    for role, binary_dir in tasks:
                        measurements[role] = replay(binary_dir, base_case / 'cli/system.wns', threads,
                                                    spec['repeats'], case_out / role, args.timeout)
                    comparison = compare_solution(base_case / 'replay/solution.bin',
                                                  case_out / 'candidate/solution.bin', spec)
                    compare_solution(base_case / 'replay/solution.bin', case_out / 'reference/solution.bin', spec)
                    candidate, reference = measurements['candidate'], measurements['reference']
                    scale = max(1., max(abs(x) for x in read_solution(case_out / 'candidate/solution.bin')))
                    require(candidate['max_repeat_difference'] / scale <= spec['solution_scaled_max_limit'],
                            'Candidate solutions vary excessively across repetitions')
                    rows.append({'case': key, **measurements, 'cli': cli,
                                 'cli_wall_speedup_vs_original': reference_manifest['cases'][len(rows)]['cli']['wall_seconds'] / cli['wall_seconds'],
                                 'solution_error': comparison, 'wind_max_error_mps': wind_error,
                                 'speedup': reference['median_seconds'] / candidate['median_seconds']})
        require(provenance()['source_sha256'] == before['source_sha256'], 'Sources changed during benchmark')
        report.update(status='passed', cases=rows)
        if args.mode == 'baseline':
            manifest = {'schema': 1, 'cases': rows, 'spec': spec,
                        'trusted_sha256': {str(p.relative_to(ROOT)): digest(p) for p in TRUSTED},
                        'terrain_sha256': {f"data/{c['terrain']}": digest(ROOT / 'data' / c['terrain']) for c in spec['cases']},
                        'artifact_sha256': {str(p.relative_to(out)): digest(p) for p in out.rglob('*')
                                            if p.is_file() and (p.suffix in ('.wns', '.bin', '.asc') or p.parent == bins)}}
            dump(out / 'manifest.json', manifest)
        else:
            verify_reference(base)
            report.update(summarize(rows, spec))
        dump(out / 'report.json', report)
        print(json.dumps({k: v for k, v in report.items() if k != 'cases'}, indent=2))
    except Exception as error:
        report.update(status='failed', error=str(error))
        dump(out / 'report.json', report)
        raise
    finally:
        with (RESULTS / 'experiments.jsonl').open('a') as stream:
            stream.write(json.dumps({k: v for k, v in report.items() if k != 'cases'}, allow_nan=False) + '\n')
    print(f'Report: {out / "report.json"}')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
