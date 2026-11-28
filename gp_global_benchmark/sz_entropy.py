"""
sz_entropy.py -- Python ctypes interface to sz_entropy shared library.

Exposes:
    compress(qbs: np.ndarray[int32]) -> bytes
        Huffman+zstd encode pre-quantized int32 bins (QoZ HuffmanEncoder + Lossless_zstd).

    quantize_encode(resid: np.ndarray[float32], eb_abs: float) -> bytes
        QoZ LinearQuantizer (round(resid / 2*eb)) then Huffman+zstd.
        This is the full post-prediction pipeline QoZ uses internally.

    decompress(data: bytes, n: int) -> np.ndarray[int32]

Build the shared library from sz_entropy.cpp before importing:
    # Linux (HPC):
    g++ -O3 -shared -fPIC -std=c++17 -o sz_entropy.so sz_entropy.cpp
    # macOS:
    g++ -O3 -dynamiclib -std=c++17 -o sz_entropy.dylib sz_entropy.cpp
"""

import ctypes, pathlib, sys, numpy as np

_here = pathlib.Path(__file__).parent
if sys.platform == "darwin":
    _lib_path = _here / "sz_entropy.dylib"
else:
    _lib_path = _here / "sz_entropy.so"

_lib = ctypes.CDLL(str(_lib_path))

_lib.sz_huff_zstd_compress.restype  = ctypes.c_int
_lib.sz_huff_zstd_compress.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ctypes.POINTER(ctypes.c_size_t),
]

_lib.sz_huff_zstd_decompress.restype  = ctypes.c_int
_lib.sz_huff_zstd_decompress.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
]

_lib.sz_quantize_encode.restype  = ctypes.c_int
_lib.sz_quantize_encode.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
    ctypes.c_double,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ctypes.POINTER(ctypes.c_size_t),
]

_lib.sz_free.restype  = None
_lib.sz_free.argtypes = [ctypes.c_void_p]


def compress(qbs: np.ndarray) -> bytes:
    qbs = np.ascontiguousarray(qbs, dtype=np.int32)
    out_ptr  = ctypes.POINTER(ctypes.c_uint8)()
    out_size = ctypes.c_size_t(0)
    rc = _lib.sz_huff_zstd_compress(
        qbs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_size_t(qbs.size),
        ctypes.byref(out_ptr), ctypes.byref(out_size),
    )
    if rc != 0:
        raise RuntimeError(f"sz_huff_zstd_compress returned {rc}")
    data = bytes(out_ptr[:out_size.value])
    _lib.sz_free(out_ptr)
    return data


def quantize_encode(resid: np.ndarray, eb_abs: float) -> bytes:
    resid = np.ascontiguousarray(resid, dtype=np.float32)
    out_ptr  = ctypes.POINTER(ctypes.c_uint8)()
    out_size = ctypes.c_size_t(0)
    rc = _lib.sz_quantize_encode(
        resid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_size_t(resid.size),
        ctypes.c_double(eb_abs),
        ctypes.byref(out_ptr), ctypes.byref(out_size),
    )
    if rc != 0:
        raise RuntimeError(f"sz_quantize_encode returned {rc}")
    data = bytes(out_ptr[:out_size.value])
    _lib.sz_free(out_ptr)
    return data


def decompress(data: bytes, n: int) -> np.ndarray:
    buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
    out_ptr = ctypes.POINTER(ctypes.c_int32)()
    rc = _lib.sz_huff_zstd_decompress(
        buf, ctypes.c_size_t(len(data)), ctypes.byref(out_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"sz_huff_zstd_decompress returned {rc}")
    arr = np.ctypeslib.as_array(out_ptr, shape=(n,)).copy()
    _lib.sz_free(out_ptr)
    return arr
