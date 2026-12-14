#!/usr/bin/env python3
"""Run a bounded agent propose/build/evaluate/confirm loop in an isolated copy.

No agent runs unless --agent-command is supplied. That command receives its
instructions on stdin; for example, a locally configured coding-agent CLI.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from harness import ROOT, RESULTS, digest, require, run

ALLOWED = ['src/ninja/ninja.cpp', 'src/ninja/preconditioner.cpp', 'src/ninja/preconditioner.h']


def git(tree, *args):
    return subprocess.check_output(['git', '-C', str(tree), *args], text=True)


def commit(tree, message):
    git(tree, 'add', '--all')
    git(tree, '-c', 'user.name=Solver research harness', '-c', 'user.email=solver-research@localhost',
        '-c', 'commit.gpgsign=false', 'commit', '-m', message)


def snapshot(tree):
    files = git(tree, 'ls-files', '--cached', '--others', '--exclude-standard').splitlines()
    return {name: digest(tree / name) for name in files if (tree / name).is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', help='Unique isolated session name')
    parser.add_argument('--agent-command', required=True,
                        help='Command receiving a prompt on stdin, parsed without a shell')
    parser.add_argument('--iterations', type=int, default=3)
    parser.add_argument('--agent-timeout', type=int, default=600)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    require(args.name.isidentifier(), 'Session name must be a Python-style identifier')
    require(1 <= args.iterations <= 20, 'Use 1..20 iterations per session')
    require(args.agent_timeout > 0 and args.jobs > 0, 'Timeout/jobs must be positive')
    command = shlex.split(args.agent_command)
    require(bool(command), 'Empty agent command')
    session = RESULTS / 'sessions' / args.name
    require(not session.exists(), 'Session already exists')
    tree = session / 'worktree'
    tree.mkdir(parents=True)
    files = git(ROOT, 'ls-files', '--cached', '--others', '--exclude-standard').splitlines()
    for name in files:
        if not (ROOT / name).is_file(): continue
        destination = tree / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    git(tree, 'init', '-q')
    commit(tree, 'Snapshot current working tree for isolated solver research')
    log_root = session / 'logs'
    log_root.mkdir()

    def evaluate(name, baseline=None, hypothesis=''):
        cmd = [sys.executable, str(tree / 'research/solver/harness.py'),
               'experiment' if baseline else 'baseline', name, '--jobs', str(args.jobs)]
        if baseline: cmd += ['--baseline', baseline, '--hypothesis', hypothesis]
        # harness.py resolves its own project root; run() keeps logs in this session.
        try:
            run(cmd, log_root / f'{name}.log', timeout=3600)
        except (RuntimeError, ValueError):
            path = tree / 'research/results' / name / 'report.json'
            if not path.exists(): raise
        return json.loads((tree / 'research/results' / name / 'report.json').read_text())

    initial = evaluate('baseline')
    require(initial['status'] == 'passed', 'Isolated baseline failed; inspect session logs')
    incumbent = 'baseline'
    best_speedup = 1.0
    best_cases = {}
    ledger = session / 'decisions.jsonl'
    for index in range(1, args.iterations + 1):
        name = f'trial-{index:03d}'
        before = snapshot(tree)
        head = git(tree, 'rev-parse', 'HEAD').strip()
        saved = {path: (tree / path).read_bytes() for path in ALLOWED}
        prompt = f'''Read research/solver/program.md. Implement exactly one CPU solver optimization.
Only edit these files: {', '.join(ALLOWED)}.
Do not alter capture hooks, evaluator, cases, tolerance, iteration limits, or benchmark build flags.
Do not commit, stage changes, install packages, use the network, or launch another agent.
The controller will build, benchmark, validate and retain/reject your change.
Current accepted reference: research/results/{incumbent}/report.json.
Earlier attempts and logs are in research/results/ and {ledger}.
End your response with your concrete hypothesis and the change you made.
'''
        agent_log = log_root / f'{name}-agent.log'
        print(f'{name}: invoking agent in {tree}', flush=True)
        with agent_log.open('w') as output:
            process = subprocess.Popen(command, cwd=tree, stdin=subprocess.PIPE,
                                       stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                process.communicate(prompt.encode(), timeout=args.agent_timeout)
            except subprocess.TimeoutExpired:
                import signal
                os.killpg(process.pid, signal.SIGTERM)
                try: process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL); process.wait()
        require(git(tree, 'rev-parse', 'HEAD').strip() == head, 'Agent changed git history; session stopped')
        require(not git(tree, 'diff', '--cached', '--name-only').strip(), 'Agent staged changes; session stopped')
        after = snapshot(tree)
        changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
        require(changed <= set(ALLOWED), f'Out-of-scope agent edits; inspect isolated copy: {changed - set(ALLOWED)}')
        require(all((tree / p).is_file() and not (tree / p).is_symlink() for p in ALLOWED),
                'Agent deleted/replaced a solver file; session stopped')
        (log_root / f'{name}.patch').write_text(git(tree, 'diff', '--binary'))
        decision = {'trial': name, 'against': incumbent, 'kept': False, 'agent_exit': process.returncode}
        if changed and process.returncode == 0:
            hypothesis = f'Agent proposal captured in {agent_log}'
            result = evaluate(name, 'baseline', hypothesis)
            decision['result'] = {k:v for k,v in result.items() if k != 'cases'}
            def improves(report):
                return (report.get('eligible_for_confirmation', False)
                        and report['solver_geomean_speedup'] >= best_speedup * 1.05
                        and all(row['speedup'] >= best_cases.get(row['case'], 1.) / 1.05
                                for row in report['cases']))
            if improves(result):
                confirmation = evaluate(name + '-confirm', 'baseline', hypothesis)
                decision['confirmation'] = {k:v for k,v in confirmation.items() if k != 'cases'}
                if improves(confirmation):
                    incumbent = name + '-confirm'
                    best_speedup = confirmation['solver_geomean_speedup']
                    best_cases = {row['case']: row['speedup'] for row in confirmation['cases']}
                    commit(tree, f'Keep verified solver experiment {name}')
                    decision['kept'] = True
        if not decision['kept']:
            # Restore only our three checkpointed files in this private copy.
            for path, content in saved.items(): (tree / path).write_bytes(content)
        with ledger.open('a') as stream: stream.write(json.dumps(decision) + '\n')
        print(json.dumps(decision), flush=True)
    print(f'Completed {args.iterations} bounded trials. Original checkout untouched. Session: {session}')


if __name__ == '__main__':
    try: main()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
