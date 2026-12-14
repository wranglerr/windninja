#!/usr/bin/env python3
"""Inspect OpenCL GPU devices without installing drivers or using a CPU fallback."""
import ctypes as c
import ctypes.util
import json


def library():
    name = ctypes.util.find_library('OpenCL')
    if not name:
        raise RuntimeError('OpenCL loader not installed')
    lib = c.CDLL(name)
    lib.clGetPlatformIDs.argtypes = [c.c_uint, c.POINTER(c.c_void_p), c.POINTER(c.c_uint)]
    lib.clGetDeviceIDs.argtypes = [c.c_void_p, c.c_ulong, c.c_uint, c.POINTER(c.c_void_p), c.POINTER(c.c_uint)]
    lib.clGetDeviceInfo.argtypes = [c.c_void_p, c.c_uint, c.c_size_t, c.c_void_p, c.POINTER(c.c_size_t)]
    return lib


def check(code):
    if code != 0:
        raise RuntimeError(f'OpenCL error {code}')


def info(lib, device, key):
    size = c.c_size_t()
    check(lib.clGetDeviceInfo(device, key, 0, None, c.byref(size)))
    value = c.create_string_buffer(size.value)
    check(lib.clGetDeviceInfo(device, key, size, value, None))
    return value.value.decode(errors='replace')


def devices(lib):
    count = c.c_uint()
    code = lib.clGetPlatformIDs(0, None, c.byref(count))
    if code == -1001:
        return []
    check(code)
    platforms = (c.c_void_p * count.value)()
    check(lib.clGetPlatformIDs(count, platforms, None))
    result = []
    for platform in platforms:
        n = c.c_uint()
        code = lib.clGetDeviceIDs(platform, 4, 0, None, c.byref(n))  # GPU only
        if code == -1:
            continue
        check(code)
        ids = (c.c_void_p * n.value)()
        check(lib.clGetDeviceIDs(platform, 4, n, ids, None))
        for device in ids:
            result.append((device, {'name': info(lib, device, 0x102B),
                                    'vendor': info(lib, device, 0x102C),
                                    'driver': info(lib, device, 0x102D),
                                    'version': info(lib, device, 0x102F),
                                    'fp64': 'cl_khr_fp64' in info(lib, device, 0x1030).split()}))
    return result


if __name__ == '__main__':
    try:
        found = [description for _, description in devices(library())]
        print(json.dumps({'devices': found, 'ready': any(x['fp64'] for x in found),
                          'note': 'Requires a GPU OpenCL ICD, device access, and FP64 support.'}, indent=2))
    except Exception as exc:
        print(json.dumps({'devices': [], 'ready': False, 'error': str(exc)}, indent=2))
