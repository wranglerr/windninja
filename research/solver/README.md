# WindNinja solver autoresearch

Goal: investigate a **100× CPU solver speedup** while preserving numerical results.
This is a target, not an achieved result. Use a Release baseline, never the earlier
Debug build. GPU experiments live separately in `../gpu/`.

## Run locally

From the repository root:

```bash
python3 research/solver/harness.py baseline baseline
python3 research/solver/harness.py experiment unchanged --hypothesis 'Unchanged implementation control'
# Make one solver change, then:
python3 research/solver/harness.py experiment trial-001 --hypothesis 'Describe the change and expected bottleneck'
```

Names must be unique; existing results are never overwritten. Each command
configures/builds `research-cpu`, runs the local CTest suite, and saves its binaries.
Do not edit sources while a benchmark is running. The harness serializes manual
runs with a lock. Keep the laptop plugged in and avoid other CPU-intensive work.
Optional `--cpus 0,1,2,3` fixes the allowed CPU set; choose IDs appropriate to your
machine and use the same set throughout. `--timeout 300` limits each replay or
simulation. `--jobs 8` controls compilation, not solver thread count.

Results are under ignored `research/results/<name>/`:

- `report.json`: pass/fail, per-case metrics, aggregate solver speedup, confirmation eligibility.
- `provenance.json`, `source/`, `source.patch`, `CMakeCache.txt`, `compile_commands.json`: source and build provenance, including uncommitted work.
- `bin/`: a frozen matched executable/library pair, preventing later builds from silently replacing the reference.
- Per-case `cli/`: config, captured matrix, wind grids, and application log.
- Per-case `replay/` (baseline), `candidate/`, `reference/`: raw timings, residuals, solution, logs.
- `experiments.jsonl`: append-only attempt summaries, including failures.

A failed/incomplete run stays available for diagnosis. Use a new name to retry.
A baseline is usable only after `manifest.json` has been written successfully.

## What is measured

The research-only build captures the production linear system **after boundary
conditions**. A replay executable calls the actual `ninja::solve`, including SSOR
setup, allocation, iteration, and cleanup. It does not contain a copied solver.
Every repetition resets the matrix, RHS, and initial guess. Loading, copying inputs,
and independent validation are outside the timed region. One warmup is excluded,
then five samples are recorded. The CLI also runs the full simulation; its solver
and process wall times are reported separately as single-run diagnostics.

The initial suite uses Missoula coarse/medium and Mackay medium with different
wind directions, at one and four threads. It is a starting suite, not evidence of
general performance on all terrains, resolutions, diurnal runs, point matching,
weather-model inputs, or the OpenFOAM solver. Extend it before making broad claims.
Changing the evaluator/cases requires a new baseline.

Experiments re-run the frozen reference binary on the same captured systems as
the candidate. Candidate/reference order alternates between cases. Score is the
geometric mean of median **solver** speedups. A 5% improvement, no case more than
5% slower, and median absolute deviation no greater than 10% of median are needed
to become eligible for confirmation. This is a noise screen, not a confidence
interval; repeat a successful experiment before retaining it. It does not certify
100× end-to-end speedup. Matrix assembly, meshing, and I/O remain outside replay.

## Correctness contract

- Preserve the input matrix, RHS, initial guess, convergence tolerance, and iteration limit.
  Candidate CLI capture must hash-identically match the frozen reference system.
- Recompute `||b-Ax||₂ / ||b||₂` independently using the original matrix and extended
  precision accumulation. Every warmup/sample must meet the fixture tolerance.
  The production solver currently uses `0.1`; do **not** loosen it to claim speed.
- Compare the candidate solution to the original baseline: relative L2 error and
  max error scaled by `max(1,max(abs(x_ref)))` must each be at most `1e-6`.
- Validate real CLI u/v wind grids, geometry, finite values, and NoData masks.
  ASCII output rounds to hundredths; the component gate allows `0.011 m/s` so a
  one-unit rounding change passes. The much tighter solution gate remains active.
- Verify baseline binary, fixture, solution, output-grid, terrain, and evaluator
  hashes before/after experiments. Run the existing local CTest suite as well.

These are strict equivalence gates. A different preconditioner may converge to a
solution that satisfies the residual criterion but differs from the baseline;
that experiment must fail this track until a separate accuracy policy is agreed.
Do not treat the baseline as ground truth for physical accuracy.

Harness regression checks:

```bash
cmake --preset research-cpu
cmake --build --preset research-cpu --parallel 8
python3 -m unittest discover -s research/solver -p 'test_*.py' -v
```

## Bounded automatic agent loop

`program.md` is the research-agent contract. `autoresearch.py` copies the current
checkout (including uncommitted source) into a new private git repository under
`research/results/sessions/<name>/worktree`. It does not edit, reset, or commit in
the original checkout. It invokes an explicitly supplied agent command with a
prompt on stdin, evaluates one change, confirms winners, and restores rejected
changes from its own checkpoint. Patches, logs and decisions are retained.

For example, with an already configured Codex CLI that supports these arguments:

```bash
python3 research/solver/autoresearch.py cpu_session \
  --iterations 3 --agent-timeout 600 \
  --agent-command 'codex exec --sandbox workspace-write -'
```

This command **launches agent sessions and may use paid model quota**. It is not
started by ordinary baseline/experiment commands. There is no background schedule.
Use `--agent-command` for your preferred CLI/wrapper; it must accept a prompt on
stdin and edit the isolated checkout. The maximum is 20 proposals per invocation.
The loop never relaxes correctness gates or installs dependencies. It checks file
scope and git history after each proposal, and stops on an out-of-scope edit.
It is a cooperative research controller, not a security sandbox for untrusted
agents. Review proposed changes; numerical gates alone cannot catch every bug.

The original baseline remains the accuracy and 100× reference throughout a
session. New winners must also improve the current incumbent by 5% with no case
regressing more than 5%. The loop records accepted commits only in its private
repository. Review/copy a winning patch into the main checkout explicitly.

## First experiments

1. Profile Release runs. Inspect serial work in `ninja::mkl_dcsrmv`, SSOR's two
   triangular sweeps, reductions, and OpenMP launch/barrier costs.
2. Test expanded full CSR for row-parallel SpMV, accounting for expansion/setup
   and memory use inside the measured solve. The upper-triangle representation
   currently has a serial scatter pass for the symmetric contribution.
3. Try loop fusion, fewer parallel regions, and allocation/layout improvements.
4. Consider parallel triangular solves or another preconditioner only with
   convergence and output checks. Those are larger algorithmic experiments.

No synthetic speedup or optimization result is claimed by setting up this harness.
