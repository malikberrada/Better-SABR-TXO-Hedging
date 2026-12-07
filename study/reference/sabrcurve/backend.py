"""C ABI and CUDA Driver API bindings; drivers are loaded only on request."""

import ctypes as ct
import os
import sys
from threading import RLock
from collections import OrderedDict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent / "native"
I, D, P = ct.c_int, ct.c_double, ct.c_void_p
U64, SIZE = ct.c_uint64, ct.c_size_t
SIGNATURES = {
    "surface": [I, I, D, P, P, P, P, P],
    "scenario": [I, I, P, P, P, P, P, P],
    "project": [I, I, P, P, P, P, P],
    "fft": [I, I, I, P, P, P, P, P, P, P, P, P, D, D, P],
    "factor": [I, I, P, P, P, P, D, D, P, P],
    "moment": [I, I, I, D, D, P, P, P, P, P],
    "quote": [I, I, I, I, P, P, P, P, P, P, P],
}


class Cpu:
    name = "cpu"

    def __init__(self):
        filename = (
            "sabrcurve.dll"
            if os.name == "nt"
            else (
                "libsabrcurve.dylib" if sys.platform == "darwin" else "libsabrcurve.so"
            )
        )
        library = ROOT / filename
        if not library.is_file():
            from importlib.util import find_spec
            wheel = find_spec("better_sabr_txo_cpu")
            if wheel is not None and wheel.origin:
                library = Path(wheel.origin).with_name(filename)
        self.lib = ct.CDLL(str(library))
        for name, sig in SIGNATURES.items():
            fn = getattr(self.lib, "sc_" + name)
            fn.argtypes = sig
            fn.restype = None

    def run(self, name, args, outputs, blocks):
        getattr(self.lib, "sc_" + name)(
            *[x.ctypes.data if isinstance(x, np.ndarray) else x for x in args]
        )

    def close(self):
        pass


class Cuda:
    name = "cuda"

    def __init__(self):
        self.lock = RLock()
        self.driver = (
            ct.WinDLL("nvcuda.dll") if os.name == "nt" else ct.CDLL("libcuda.so.1")
        )
        self.context = P()
        self.module = P()
        self.cache = OrderedDict()
        self.functions = {}
        self.device = I()
        self.bind("cuInit", [I], 0)
        self.bind("cuDeviceGet", [ct.POINTER(I), I], ct.byref(self.device), 0)
        self.bind(
            "cuDevicePrimaryCtxRetain",
            [ct.POINTER(P), I],
            ct.byref(self.context),
            self.device,
        )
        try:
            self.bind("cuCtxPushCurrent_v2", [P], self.context)
            try:
                major, minor = I(), I()
                self.bind(
                    "cuDeviceGetAttribute",
                    [ct.POINTER(I), I, I],
                    ct.byref(major),
                    75,
                    self.device,
                )
                self.call("cuDeviceGetAttribute", ct.byref(minor), 76, self.device)
                self.capability = (major.value, minor.value)
                label = ct.create_string_buffer(128)
                self.bind("cuDeviceGetName", [P, I, I], label, 128, self.device)
                self.label = label.value.decode(errors="replace")
                if self.capability < (7, 5):
                    raise RuntimeError(
                        "The bundled GPU images require compute capability 7.5 or later"
                    )
                path = ROOT / (
                    "kernels_sm86.cubin" if self.capability == (8, 6) else "kernels.ptx"
                )
                buf = ct.create_string_buffer(path.read_bytes())
                self.bind(
                    "cuModuleLoadData", [ct.POINTER(P), P], ct.byref(self.module), buf
                )
                for name in SIGNATURES:
                    ptr = P()
                    self.bind(
                        "cuModuleGetFunction",
                        [ct.POINTER(P), P, ct.c_char_p],
                        ct.byref(ptr),
                        self.module,
                        ("sc_" + name).encode(),
                    )
                    self.functions[name] = ptr
                for name, sig in {
                    "cuMemAlloc_v2": [ct.POINTER(U64), SIZE],
                    "cuMemFree_v2": [U64],
                    "cuMemcpyHtoD_v2": [U64, P, SIZE],
                    "cuMemcpyDtoH_v2": [P, U64, SIZE],
                    "cuLaunchKernel": [P]
                    + [ct.c_uint] * 7
                    + [P, ct.POINTER(P), ct.POINTER(P)],
                    "cuCtxSynchronize": [],
                    "cuModuleUnload": [P],
                }.items():
                    getattr(self.driver, name).argtypes = sig
            finally:
                self.pop()
        except Exception:
            self.release()
            raise

    def call(self, name, *args):
        err = getattr(self.driver, name)(*args)
        if err:
            desc = ct.c_char_p()
            self.driver.cuGetErrorString(err, ct.byref(desc))
            raise RuntimeError(
                f"{name} ({err}): {(desc.value or b'unknown CUDA error').decode()}"
            )

    def bind(self, name, sig, *args):
        fn = getattr(self.driver, name)
        fn.argtypes = sig
        fn.restype = I
        self.call(name, *args)

    def pop(self):
        old = P()
        self.bind("cuCtxPopCurrent_v2", [ct.POINTER(P)], ct.byref(old))

    def release(self):
        self.bind("cuDevicePrimaryCtxRelease_v2", [I], self.device)
        self.context = P()

    def run(self, name, args, outputs, blocks):
        with self.lock:
            if not self.context:
                raise RuntimeError("CUDA engine is closed")
            self._run(name, args, outputs, blocks)

    def _run(self, name, args, outputs, blocks):
        self.call("cuCtxPushCurrent_v2", self.context)
        temporary = []
        values = []
        try:
            for idx, (arg, kind) in enumerate(zip(args, SIGNATURES[name])):
                if kind != P:
                    values.append(kind(arg))
                    continue
                key = id(arg)
                readonly = not arg.flags.writeable and idx not in outputs
                if readonly and key in self.cache:
                    allocation = self.cache[key][1]
                    self.cache.move_to_end(key)
                else:
                    allocation = U64()
                    self.call("cuMemAlloc_v2", ct.byref(allocation), arg.nbytes)
                    temporary.append(allocation)
                    if idx not in outputs:
                        self.call(
                            "cuMemcpyHtoD_v2", allocation, arg.ctypes.data, arg.nbytes
                        )
                    if readonly:
                        self.cache[key] = (arg, allocation)
                        temporary.pop()
                values.append(allocation)
            pointers = (P * len(values))(*[ct.addressof(v) for v in values])
            shared = 16 * args[2] if name == "fft" else 0
            self.call(
                "cuLaunchKernel",
                self.functions[name],
                blocks,
                1,
                1,
                128,
                1,
                1,
                shared,
                None,
                pointers,
                None,
            )
            self.call("cuCtxSynchronize")
            for i in outputs:
                self.call(
                    "cuMemcpyDtoH_v2", args[i].ctypes.data, values[i], args[i].nbytes
                )
        finally:
            try:
                for allocation in temporary:
                    self.call("cuMemFree_v2", allocation)
                while len(self.cache) > 12:
                    _, (_, allocation) = self.cache.popitem(last=False)
                    self.call("cuMemFree_v2", allocation)
            finally:
                self.pop()

    def close(self):
        with self.lock:
            self._close()

    def _close(self):
        if not self.context:
            return
        self.call("cuCtxPushCurrent_v2", self.context)
        try:
            for _, p in self.cache.values():
                self.call("cuMemFree_v2", p)
            self.cache.clear()
            self.call("cuModuleUnload", self.module)
        finally:
            self.pop()
            self.release()


def select(name):
    if name not in ("auto", "cpu", "cuda"):
        raise ValueError("backend must be auto, cpu or cuda")
    if name != "cpu":
        try:
            return Cuda()
        except (OSError, RuntimeError) as exc:
            if name == "cuda":
                raise RuntimeError(f"CUDA requested: {exc}") from exc
            result = Cpu()
            result.fallback = str(exc)
            return result
    return Cpu()


def backend_name(requested):
    device = select(requested)
    try:
        return device.name
    finally:
        device.close()
