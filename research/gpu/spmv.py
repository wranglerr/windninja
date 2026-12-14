#!/usr/bin/env python3
"""Separate GPU SpMV feasibility experiment; NOT a complete accelerated solver."""
import argparse
import array
import ctypes as c
import json
import math
from pathlib import Path
import statistics
import struct
import sys
import time
from probe import library, devices, check


def fixture(path):
    data = Path(path).read_bytes()
    if len(data) < 32 or data[:8] != b'WNSOLV01' or sys.byteorder != 'little':
        raise ValueError('Expected little-endian WNSOLV01 fixture')
    n, nz, _, _, _ = struct.unpack_from('<iiiid', data, 8)
    if n <= 0 or nz < n or len(data) != 32 + 4*(n+1) + 12*nz + 16*n:
        raise ValueError('Invalid fixture size')
    offset = 32
    arrays = []
    for code, count in [('i', n+1), ('i', nz), ('d', nz), ('d', n)]:
        a = array.array(code)
        size = a.itemsize * count
        a.frombytes(data[offset:offset+size]); offset += size
        arrays.append(a)
    rows, cols, values, rhs = arrays
    if rows[0] != 0 or rows[-1] != nz:
        raise ValueError('Invalid row offsets')
    full = [[] for _ in range(n)]
    for i in range(n):
        if not 0 <= rows[i] < rows[i+1] <= nz:
            raise ValueError('Invalid CSR row')
        for k in range(rows[i], rows[i+1]):
            j, a = cols[k], values[k]
            if not i <= j < n or not math.isfinite(a):
                raise ValueError('Invalid upper triangle')
            full[i].append((j, a))
            if i != j: full[j].append((i, a))
    rp, ci, av = array.array('i', [0]), array.array('i'), array.array('d')
    for row in full:
        row.sort()
        for j, a in row: ci.append(j); av.append(a)
        rp.append(len(ci))
    scale = max(1., max(abs(x) for x in rhs))
    x = array.array('d', (value / scale for value in rhs))
    expected = [math.fsum(av[k] * x[ci[k]] for k in range(rp[i], rp[i+1])) for i in range(n)]
    return n, (rp, ci, av, x), expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixture')
    parser.add_argument('--repeats', type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1: raise ValueError('repeats must be positive')
    lib = library()
    available = [(dev, desc) for dev, desc in devices(lib) if desc['fp64']]
    if not available:
        raise RuntimeError('No accessible FP64 OpenCL GPU. Run probe.py; no CPU fallback is used.')
    device, description = available[0]
    vp, uint, sz, ulong = c.c_void_p, c.c_uint, c.c_size_t, c.c_ulong
    signatures = {
        'clCreateContext': (vp, [vp, uint, c.POINTER(vp), vp, vp, c.POINTER(c.c_int)]),
        'clCreateCommandQueue': (vp, [vp, vp, ulong, c.POINTER(c.c_int)]),
        'clCreateBuffer': (vp, [vp, ulong, sz, vp, c.POINTER(c.c_int)]),
        'clCreateProgramWithSource': (vp, [vp, uint, c.POINTER(c.c_char_p), c.POINTER(sz), c.POINTER(c.c_int)]),
        'clBuildProgram': (c.c_int, [vp, uint, c.POINTER(vp), c.c_char_p, vp, vp]),
        'clGetProgramBuildInfo': (c.c_int, [vp, vp, uint, sz, vp, c.POINTER(sz)]),
        'clCreateKernel': (vp, [vp, c.c_char_p, c.POINTER(c.c_int)]),
        'clSetKernelArg': (c.c_int, [vp, uint, sz, vp]),
        'clEnqueueNDRangeKernel': (c.c_int, [vp, vp, uint, c.POINTER(sz), c.POINTER(sz), c.POINTER(sz), uint, vp, c.POINTER(vp)]),
        'clFinish': (c.c_int, [vp]),
        'clGetEventProfilingInfo': (c.c_int, [vp, uint, sz, vp, c.POINTER(sz)]),
        'clEnqueueReadBuffer': (c.c_int, [vp, vp, uint, sz, sz, vp, uint, vp, vp]),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(lib, name); function.restype = result; function.argtypes = arguments
    for kind in ['Context', 'CommandQueue', 'MemObject', 'Program', 'Kernel', 'Event']:
        getattr(lib, 'clRelease' + kind).argtypes = [vp]
    resources = []
    def own(kind, handle, error):
        check(error.value)
        resources.append((kind, handle))
        return handle
    error = c.c_int()
    device_id = vp(device)
    try:
        setup_start = time.perf_counter()
        n, arrays, expected = fixture(args.fixture)
        context = own('Context', lib.clCreateContext(None, 1, c.byref(device_id), None, None, c.byref(error)), error)
        queue = own('CommandQueue', lib.clCreateCommandQueue(context, device_id, 2, c.byref(error)), error)
        source = c.c_char_p(Path(__file__).with_name('spmv.cl').read_bytes())
        program = own('Program', lib.clCreateProgramWithSource(context, 1, c.byref(source), None, c.byref(error)), error)
        code = lib.clBuildProgram(program, 1, c.byref(device_id), b'', None, None)
        if code:
            length = sz()
            lib.clGetProgramBuildInfo(program, device_id, 0x1183, 0, None, c.byref(length))
            log = c.create_string_buffer(length.value)
            lib.clGetProgramBuildInfo(program, device_id, 0x1183, length, log, None)
            raise RuntimeError(log.value.decode(errors='replace'))
        kernel = own('Kernel', lib.clCreateKernel(program, b'csr_spmv', c.byref(error)), error)
        buffers = []
        for a in arrays:
            address, count = a.buffer_info()
            buffers.append(own('MemObject', lib.clCreateBuffer(context, 4 | 32, a.itemsize*count, vp(address), c.byref(error)), error))
        buffers.append(own('MemObject', lib.clCreateBuffer(context, 2, n*8, None, c.byref(error)), error))
        count = c.c_int(n)
        check(lib.clSetKernelArg(kernel, 0, c.sizeof(count), c.byref(count)))
        for index, buffer in enumerate(buffers, 1):
            handle = vp(buffer)
            check(lib.clSetKernelArg(kernel, index, c.sizeof(handle), c.byref(handle)))
        check(lib.clFinish(queue))
        setup_seconds = time.perf_counter() - setup_start
        samples, host_samples = [], []
        global_size = sz(n)
        for run in range(-3, args.repeats):
            event = vp()
            start = time.perf_counter()
            check(lib.clEnqueueNDRangeKernel(queue, kernel, 1, None, c.byref(global_size), None, 0, None, c.byref(event)))
            check(lib.clFinish(queue))
            host_elapsed = time.perf_counter() - start
            begin, end = c.c_ulonglong(), c.c_ulonglong()
            check(lib.clGetEventProfilingInfo(event, 0x1282, 8, c.byref(begin), None))
            check(lib.clGetEventProfilingInfo(event, 0x1283, 8, c.byref(end), None))
            lib.clReleaseEvent(event)
            if run >= 0:
                samples.append((end.value-begin.value)*1e-9)
                host_samples.append(host_elapsed)
        result = (c.c_double * n)()
        start = time.perf_counter()
        check(lib.clEnqueueReadBuffer(queue, buffers[-1], 1, 0, n*8, result, 0, None, None))
        download_seconds = time.perf_counter() - start
        error_norm = math.sqrt(math.fsum((a-b)**2 for a,b in zip(result, expected)))
        relative_error = error_norm / max(1e-30, math.sqrt(math.fsum(x*x for x in expected)))
        if not math.isfinite(relative_error) or relative_error > 1e-10:
            raise RuntimeError(f'GPU SpMV validation failed: {relative_error}')
        print(json.dumps({'track': 'gpu-spmv-prototype', 'device': description, 'n': n,
                          'nnz_full': len(arrays[1]), 'setup_expand_compile_upload_seconds': setup_seconds,
                          'download_seconds': download_seconds, 'kernel_seconds': samples,
                          'kernel_median_seconds': statistics.median(samples),
                          'host_submit_wait_median_seconds': statistics.median(host_samples),
                          'relative_l2_error': relative_error,
                          'note': 'SpMV only; not a solver or end-to-end speedup.'}, indent=2, allow_nan=False))
    finally:
        for kind, handle in reversed(resources):
            getattr(lib, 'clRelease' + kind)(handle)


if __name__ == '__main__':
    try: main()
    except Exception as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
