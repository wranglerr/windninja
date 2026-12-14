#pragma OPENCL EXTENSION cl_khr_fp64 : enable

// Full CSR avoids atomics/scatter for the symmetric lower half. The CPU-side
// prototype expands the captured upper triangle once before uploading it.
__kernel void csr_spmv(const int n,
                       __global const int *rows,
                       __global const int *cols,
                       __global const double *values,
                       __global const double *x,
                       __global double *y) {
    const int i = get_global_id(0);
    if (i >= n) return;
    double sum = 0.0;
    for (int j = rows[i]; j < rows[i+1]; ++j)
        sum += values[j] * x[cols[j]];
    y[i] = sum;
}
