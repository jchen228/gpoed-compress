"""
sz_entropy.py -- Python ctypes interface to sz_entropy.dylib.

Exposes:
    compress(qbs: np.ndarray[int32]) -> bytes
        Huffman+zstd encode pre-quantized int32 bins (QoZ HuffmanEncoder + Lossless_zstd).

    quantize_encode(resid: np.ndarray[float32], eb_abs: float) -> bytes
        QoZ LinearQuantizer (round(resid / 2*eb)) then Huffman+zstd.
        This is the full post-prediction pipeline QoZ uses internally.

    decompress(data: bytes, n: int) -> np.ndarray[int32]

All entropy coding uses QoZ's HuffmanEncoder.hpp and Lossless_zstd.hpp directly.
"""

import ctypes, pathlib, sys, numpy as np

_here = pathlib.Path(__file__).parent
# macOS: .dylib  |  Linux (HPC): .so
_lib_path = _here / ("sz_entropy.dylib" if sys.platform == "darwin" else "sz_entropy.so")
_lib = ctypes.CDLL(str(_lib_path))

# int sz_huff_zstd_compress(const int32_t*, size_t, uint8_t**, size_t*)
_lib.sz_huff_zstd_compress.restype  = ctypes.c_int
_lib.sz_huff_zstd_compress.argtypes = [
    ctypes.POINTER(ctypes.c_int32),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ctypes.POINTER(ctypes.c_size_t),
]

# int sz_huff_zstd_decompress(const uint8_t*, size_t, int32_t**)
_lib.sz_huff_zstd_decompress.restype  = ctypes.c_int
_lib.sz_huff_zstd_decompress.argtypes = [
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
]

# int sz_quantize_encode(const float*, size_t, double, uint8_t**, size_t*)
_lib.sz_quantize_encode.restype  = ctypes.c_int
_lib.sz_quantize_encode.argtypes = [
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
    ctypes.c_double,
    ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
    ctypes.POINTER(ctypes.c_size_t),
]

# void sz_free(void*)
_lib.sz_free.restype  = None
_lib.sz_free.argtypes = [ctypes.c_void_p]


def compress(qbs: np.ndarray) -> bytes:
    """Huffman+zstd encode an already-quantized int32 bin array (QoZ HuffmanEncoder + Lossless_zstd)."""
    qbs = np.ascontiguousarray(qbs, dtype=np.int32)
    n   = qbs.size
    out_ptr  = ctypes.POINTER(ctypes.c_uint8)()
    out_size = ctypes.c_size_t(0)
    rc = _lib.sz_huff_zstd_compress(
        qbs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_size_t(n),
        ctypes.byref(out_ptr),
        ctypes.byref(out_size),
    )
    if rc != 0:
        raise RuntimeError(f"sz_huff_zstd_compress returned {rc}")
    data = bytes(out_ptr[:out_size.value])
    _lib.sz_free(out_ptr)
    return data


def quantize_encode(resid: np.ndarray, eb_abs: float) -> bytes:
    """QoZ LinearQuantizer (round(resid/(2*eb))) then Huffman+zstd.

    This is the full post-prediction pipeline that QoZ uses internally.
    resid must be float32; eb_abs is the absolute error bound.
    """
    resid = np.ascontiguousarray(resid, dtype=np.float32)
    n     = resid.size
    out_ptr  = ctypes.POINTER(ctypes.c_uint8)()
    out_size = ctypes.c_size_t(0)
    rc = _lib.sz_quantize_encode(
        resid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_size_t(n),
        ctypes.c_double(eb_abs),
        ctypes.byref(out_ptr),
        ctypes.byref(out_size),
    )
    if rc != 0:
        raise RuntimeError(f"sz_quantize_encode returned {rc}")
    data = bytes(out_ptr[:out_size.value])
    _lib.sz_free(out_ptr)
    return data


def decompress(data: bytes, n: int) -> np.ndarray:
    """Decode bytes produced by compress() back to an int32 array of length n."""
    buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data)
    out_ptr = ctypes.POINTER(ctypes.c_int32)()
    rc = _lib.sz_huff_zstd_decompress(
        buf,
        ctypes.c_size_t(len(data)),
        ctypes.byref(out_ptr),
    )
    if rc != 0:
        raise RuntimeError(f"sz_huff_zstd_decompress returned {rc}")
    arr = np.ctypeslib.as_array(out_ptr, shape=(n,)).copy()
    _lib.sz_free(out_ptr)
    return arr
