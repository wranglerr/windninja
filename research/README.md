# Solver research tracks

- [CPU autoresearch harness](solver/README.md): production-solver replay, frozen
  Release reference, numerical gates, full CLI checks, and a bounded agent loop.
- [Separate GPU prototype](gpu/README.md): FP64 OpenCL SpMV using the same captured
  matrices. It is not yet an accelerated full solver.

## Initial validation

The bundled Missoula coarse/medium and Mackay medium cases passed at one and four
threads. The initial CPU replay medians were:

| Case | Unknowns | 1 thread | 4 threads |
|---|---:|---:|---:|
| Missoula coarse | 77,380 | 0.158 s | 0.202 s |
| Missoula medium | 193,200 | 0.473 s | 0.480 s |
| Mackay medium | 195,800 | 0.476 s | 0.482 s |

An unchanged-code control scored **1.00024×**, passed numerical validation, and
was correctly marked ineligible as an improvement. The existing 38 local CTest
tests and five harness regression tests passed. A deterministic fake proposal
that returned success without solving was rejected for a 9.38 m/s wind-component
error, and the automatic controller restored its private checkout to a clean state.
No model-driven optimization session has been launched yet.

The Intel Arc B390 successfully ran the separate GPU SpMV prototype. See the GPU
README for measured kernel/setup time and its limitations.

The **100× goal remains unachieved**. No solver algorithm changes are included in
this setup. The production hooks compile only with `BUILD_SOLVER_RESEARCH=ON`;
the existing `dev` build remains a normal GUI/CLI build.

Local raw results are in `research/results/baseline`, `research/results/unchanged`,
and `research/results/sessions/rejection_check`. These and all generated matrices,
binaries, private repositories, and outputs are ignored by git.
