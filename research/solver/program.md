# CPU solver research contract

You are optimizing WindNinja's CPU solver. Read README.md and the latest measured
report first. Target 100× versus the original Release baseline; do not promise it.
Work on exactly one falsifiable hypothesis per experiment. Record both rejected
and successful attempts, including why they failed.

Editable implementation: `src/ninja/ninja.cpp` (solver/kernel routines only),
`src/ninja/preconditioner.cpp`, and `src/ninja/preconditioner.h`.
Do not change equation assembly, input resolution, thread counts, initial guesses,
iteration limits, stopping tolerance, fixture capture hooks, benchmark code,
trusted residual calculation, reference binaries/data, case suite, build flags,
or acceptance gates. Do not hardcode a solution or branch on benchmark filenames.
Do not add cross-run caches to exploit repetitions. Do not launch other agents,
install packages, push commits, or start network/scheduled work.

Measured solver time must include all candidate-required preprocessing,
preconditioner creation, memory conversion/allocation, iterations, and cleanup.
Preserve normal production behavior, cancellation and error reporting. Do not
optimize only the benchmark path. Do not use unsafe floating-point flags.

Inspect a hotspot, state expected impact, implement a small change, then let the
controller build/test/measure it. A failed correctness check rejects the change.
Passing tests with no reproducible improvement also rejects it. Never change a
test or relax tolerance to turn a failure into a win. Compare solver-only and
whole-application time; be precise about which improved.

The controller owns staging, commits, and restoration in its isolated repository.
Do not stage or commit. End your reply with the hypothesis, concrete change, and
any caveats. GPU work belongs to the independent GPU track and cannot be counted
as a CPU improvement.
