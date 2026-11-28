/*
 * sz_entropy.cpp
 * Thin C wrapper around QoZ's quantizer, HuffmanEncoder, and zstd.
 * All three modules are taken directly from QoZ source headers.
 *
 * Exposed functions:
 *   sz_huff_zstd_compress(bins, n, out_buf, out_size)      -> 0 on success
 *   sz_huff_zstd_decompress(in_buf, in_size, out_bins)     -> 0 on success
 *   sz_quantize_encode(resid, n, eb_abs, out_buf, out_size) -> 0 on success
 *   sz_free(ptr)
 *
 * sz_quantize_encode applies QoZ's LinearQuantizer formula
 * (bin_i = round(resid_i / (2*eb_abs))) then runs HuffmanEncoder + zstd,
 * giving the same quantization + entropy coding pipeline as QoZ internally.
 *
 * Wire format for sz_huff_zstd_compress / sz_quantize_encode output:
 *   [8 bytes] original n (size_t, little-endian)
 *   [4 bytes] huffman tree size (uint32_t)
 *   [tree_size bytes] huffman tree
 *   [rest] zstd-compressed huffman-encoded payload
 */

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <set>
#include <iostream>
#include <cstdio>

#include "QoZ/utils/Config.hpp"
#include "QoZ/encoder/HuffmanEncoder.hpp"
#include "QoZ/lossless/Lossless_zstd.hpp"

extern "C" {

/*
 * Compress an array of int32 quantization bins.
 * On success: allocates *out_buf (caller must call sz_free), sets *out_size, returns 0.
 * On failure: returns non-zero.
 */
int sz_huff_zstd_compress(const int32_t *bins, size_t n,
                           uint8_t **out_buf, size_t *out_size)
{
    if (!bins || n == 0 || !out_buf || !out_size) return 1;

    QoZ::HuffmanEncoder<int32_t> enc;
    enc.preprocess_encode(bins, n, 4);

    // Upper bound for the Huffman-encoded payload:
    //   each symbol takes at most ceil(log2(n)) bits ≈ 32 bits → 4 bytes worst case.
    size_t huff_max = enc.size_est() + n * 4 + 64;
    uint8_t *huff_buf = new uint8_t[huff_max];
    memset(huff_buf, 0, huff_max);
    uint8_t *ptr = huff_buf;

    uint32_t tree_bytes = enc.save(ptr);
    size_t   payload_bytes = enc.encode(bins, n, ptr);
    enc.postprocess_encode();

    size_t huff_total = (ptr - huff_buf);  // tree + payload header + payload

    // zstd-compress the full huffman buffer
    QoZ::Lossless_zstd zstd_coder(3);
    size_t zstd_out_size = 0;
    uint8_t *zstd_out = zstd_coder.compress(huff_buf, huff_total, zstd_out_size);
    delete[] huff_buf;

    // Final buffer: [n:8][tree_bytes:4][zstd_data]
    size_t total = sizeof(size_t) + sizeof(uint32_t) + zstd_out_size;
    uint8_t *result = new uint8_t[total];
    uint8_t *rp = result;

    memcpy(rp, &n, sizeof(size_t));           rp += sizeof(size_t);
    memcpy(rp, &tree_bytes, sizeof(uint32_t)); rp += sizeof(uint32_t);
    memcpy(rp, zstd_out, zstd_out_size);

    zstd_coder.postcompress_data(zstd_out);

    *out_buf  = result;
    *out_size = total;
    return 0;
}

/*
 * Decompress. Allocates *out_bins (caller must call sz_free), returns 0 on success.
 */
int sz_huff_zstd_decompress(const uint8_t *in_buf, size_t in_size,
                              int32_t **out_bins)
{
    if (!in_buf || in_size < sizeof(size_t) + sizeof(uint32_t) || !out_bins) return 1;

    const uint8_t *rp = in_buf;
    size_t   n;
    uint32_t tree_bytes;
    memcpy(&n,          rp, sizeof(size_t));   rp += sizeof(size_t);
    memcpy(&tree_bytes, rp, sizeof(uint32_t)); rp += sizeof(uint32_t);

    // zstd decompress the rest
    size_t zstd_in_size = in_size - sizeof(size_t) - sizeof(uint32_t);
    QoZ::Lossless_zstd zstd_coder(3);
    size_t huff_size = zstd_in_size; // updated by decompress
    uint8_t *huff_buf = zstd_coder.decompress(rp, huff_size);

    // Huffman decode
    QoZ::HuffmanEncoder<int32_t> enc;
    const uint8_t *hp = huff_buf;
    size_t remaining  = huff_size;
    enc.load(hp, remaining);
    std::vector<int32_t> decoded = enc.decode(hp, n);
    enc.postprocess_decode();
    zstd_coder.postdecompress_data(huff_buf);

    int32_t *result = new int32_t[n];
    memcpy(result, decoded.data(), n * sizeof(int32_t));
    *out_bins = result;
    return 0;
}

/*
 * Quantize float32 residuals with QoZ's LinearQuantizer formula, then
 * Huffman-encode and zstd-compress the resulting int32 bins.
 *
 * This is the same post-prediction pipeline QoZ uses internally:
 *   bin_i = round(resid_i / (2 * eb_abs))   [QoZ LinearQuantizer]
 *   → HuffmanEncoder<int32_t>               [QoZ HuffmanEncoder.hpp]
 *   → Lossless_zstd                         [QoZ Lossless_zstd.hpp]
 *
 * On success: allocates *out_buf (caller must call sz_free), sets *out_size, returns 0.
 */
int sz_quantize_encode(const float *resid, size_t n, double eb_abs,
                       uint8_t **out_buf, size_t *out_size)
{
    if (!resid || n == 0 || eb_abs <= 0.0 || !out_buf || !out_size) return 1;

    // QoZ LinearQuantizer: bin = round(resid / delta), delta = 2 * eb_abs
    double delta = 2.0 * eb_abs;
    std::vector<int32_t> bins(n);
    for (size_t i = 0; i < n; i++) {
        bins[i] = static_cast<int32_t>(std::round(static_cast<double>(resid[i]) / delta));
    }
    return sz_huff_zstd_compress(bins.data(), n, out_buf, out_size);
}

void sz_free(void *ptr)
{
    delete[] static_cast<uint8_t *>(ptr);
}

} // extern "C"
