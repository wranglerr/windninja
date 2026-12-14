# Separate GPU exploration

This track reuses the CPU harness's `WNSOLV01` matrix fixtures and does not change
the CPU solver. Initial deliverables are a device probe and an FP64 OpenCL sparse
matrix-vector multiply prototype. This is **not yet a GPU CG/SSOR solver**.

```bash
python3 research/gpu/probe.py
python3 research/gpu/spmv.py research/results/baseline/missoula-coarse-t1/cli/system.wns
```

The prototype requires an accessible GPU OpenCL device with `cl_khr_fp64`. It has
no CPU fallback. It expands the symmetric upper CSR to full CSR, uploads inputs,
warms up the kernel, times device events, and checks output against an independent
CPU sum. It reports kernel time, host submit/wait time, setup (including expansion,
reference construction, compilation and upload), and download time separately.
Never label its kernel timing as a complete solver speedup.

Validated locally on Intel Arc B390 with Intel compute runtime `26.40.40196`.
Setup installed `intel-compute-runtime` and its `intel-graphics-compiler`
dependency. The GPU advertises `cl_khr_fp64`. It is accessible outside the coding
sandbox; the sandbox itself does not expose `/dev/dri`, so run GPU commands in a
normal host terminal (or with approved device access).

On the captured 77,380-row Missoula coarse system (1,976,002 full CSR nonzeros),
the initial 20-sample run measured a 0.687 ms median kernel time, 0.744 ms median
host submission/wait time, 0.644 s setup, and 0.560 ms download. Relative L2 error
against the CPU reference was `4.84e-16`. These are exploratory measurements of
**one SpMV**, with warmup/device clock variation; they are not a GPU solver speedup.
Raw output is in `research/results/gpu-spmv-coarse.json` (ignored local artifact).

Next steps:

1. Repeat the probe/prototype on the larger frozen CPU fixtures. Record
   hardware/driver and compare against an equivalently timed CPU SpMV.
2. Implement device-resident CG vectors and reductions, retaining all data on
   device throughout iterations. Include transfers and setup in solver timing.
3. Address SSOR's serial triangular dependencies. Evaluate parallel triangular
   methods or a separate preconditioner experiment with an explicit accuracy
   contract; do not silently replace SSOR with Jacobi and loosen convergence.
4. Reuse independent true-residual and solution/output gates from the CPU track.
5. Report CPU reference versus GPU full solve and end-to-end application results,
   plus separate setup, upload/download, iteration counts, precision and memory.

An integrated GPU may have limited FP64 throughput; the probe only reports the
capability, not whether acceleration is worthwhile. That is an experiment.
