// ===========================================================================
// DeepSeek-V4.1 (mHC + Engram + Sliding/Compressed Sparse MLA + Inverse RoPE
// + Grouped wo_a + 3-bit Affine SLRU MoE + Native MXFP4 DSpark/MTP + Markov)
// and DeepSeek-V3/V3.2/V4 (Absorbed Latent MLA + Grouped Top-K MoE) Kernels
// ===========================================================================
// Compiled into EmlxLinear's shared Metal library alongside linear.metal and
// quant.metal (reuses unpack_bf16_1, seq3_row/seq3_dot/seq3_dot_at,
// quant_ue8m0_to_float, quant_decode_fp4_u16, etc.).

inline float ds_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float ds_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float ds_silu(float x) {
    return x * ds_sigmoid(x);
}

inline float ds_clamped_swiglu_val(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = min(g, limit);
        u = clamp(u, -limit, limit);
    }
    return ds_silu(g) * u;
}

inline uint ds_float_to_ord(float f) {
    uint bits = as_type<uint>(f);
    uint absbits = bits & 0x7fffffffu;
    if (absbits >= 0x7f800000u) return (bits & 0x80000000u) ? 0u : 0xffffffffu;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

inline float ds_read_kv_elem(device const uchar *base, device const float *scales,
                             ulong slot, uint d, uint head_dim, uint kv_mode) {
    ulong idx = slot * head_dim + d;
    if (kv_mode == 0u) {
        return reinterpret_cast<device const float *>(base)[idx];
    } else if (kv_mode == 1u) {
        return float(reinterpret_cast<device const half *>(base)[idx]);
    } else {
        return float(reinterpret_cast<device const char *>(base)[idx]) * scales[slot];
    }
}

inline float4 ds_read_kv_f4(device const uchar *base, device const float *scales,
                            ulong slot, uint d4, uint head_dim, uint kv_mode) {
    ulong idx4 = slot * (head_dim >> 2) + d4;
    if (kv_mode == 0u) {
        return reinterpret_cast<device const float4 *>(base)[idx4];
    } else if (kv_mode == 1u) {
        return float4(reinterpret_cast<device const half4 *>(base)[idx4]);
    } else {
        return float4(reinterpret_cast<device const char4 *>(base)[idx4]) * scales[slot];
    }
}

// ---------------------------------------------------------------------------
// General Dense GEMV/GEMM fallback for F32/F16/BF16 (handles arbitrary cols,
// e.g., hc_fn [24, hc*dim] F32, small synthetic weights, etc.)
// Grid: (rows, count, 1), TG: (256, 1, 1) -> 8 SIMDs split cols for speed!
// ---------------------------------------------------------------------------
struct DsDenseShape {
    uint rows, cols, count, fmt; // fmt: 0=F32, 1=F16, 2=BF16
};

kernel void ds_dense_proj(constant DsDenseShape &s [[buffer(0)]],
                          device const float *x [[buffer(1)]],
                          device const uchar *w [[buffer(2)]],
                          device float *y [[buffer(3)]],
                          device const uint *stop [[buffer(4)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint row = group.x;
    uint tok = group.y;
    if (row >= s.rows || tok >= s.count) return;
    threadgroup float partials[8];
    device const float *xr = x + ulong(tok) * s.cols;
    float acc = 0.0f;
    if (s.fmt == 0u) {
        device const float *wr = reinterpret_cast<device const float *>(w) + ulong(row) * s.cols;
        if ((s.cols & 3u) == 0u) {
            uint c4 = s.cols >> 2;
            auto x4 = reinterpret_cast<device const float4 *>(xr);
            auto w4 = reinterpret_cast<device const float4 *>(wr);
            for (uint i = tid; i < c4; i += 256u) acc += dot(x4[i], w4[i]);
        } else {
            for (uint i = tid; i < s.cols; i += 256u) acc += xr[i] * wr[i];
        }
    } else if (s.fmt == 2u) {
        device const ushort *wr = reinterpret_cast<device const ushort *>(w) + ulong(row) * s.cols;
        if ((s.cols & 3u) == 0u) {
            uint c4 = s.cols >> 2;
            auto x4 = reinterpret_cast<device const float4 *>(xr);
            auto w4 = reinterpret_cast<device const ushort4 *>(wr);
            for (uint i = tid; i < c4; i += 256u) {
                ushort4 bv = w4[i];
#if __METAL_VERSION__ >= 310
                float4 wv = float4(as_type<bfloat4>(bv));
#else
                float4 wv = float4(unpack_bf16_1(bv.x), unpack_bf16_1(bv.y),
                                   unpack_bf16_1(bv.z), unpack_bf16_1(bv.w));
#endif
                acc += dot(x4[i], wv);
            }
        } else {
            for (uint i = tid; i < s.cols; i += 256u) acc += xr[i] * unpack_bf16_1(wr[i]);
        }
    } else {
        device const half *wr = reinterpret_cast<device const half *>(w) + ulong(row) * s.cols;
        for (uint i = tid; i < s.cols; i += 256u) acc += xr[i] * float(wr[i]);
    }
    float sg_sum = simd_sum(acc);
    if (lane == 0u) partials[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0u) y[ulong(tok) * s.rows + row] = tot;
    }
}

// Batched Dense Projection (up to 8 tokens per TG, reads weight row ONCE!)
// Grid: (rows, ceil(count / 8), 1), TG: (256, 1, 1).
kernel void ds_dense_proj_batched(constant DsDenseShape &s [[buffer(0)]],
                                  device const float *x [[buffer(1)]],
                                  device const uchar *w [[buffer(2)]],
                                  device float *y [[buffer(3)]],
                                  device const uint *stop [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint row = group.x;
    uint tok0 = group.y * 8u;
    if (row >= s.rows || tok0 >= s.count) return;
    uint n_tok = min(8u, s.count - tok0);
    threadgroup float partials[8][8];
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (s.fmt == 0u && (s.cols & 3u) == 0u) {
        uint c4 = s.cols >> 2;
        auto w4 = reinterpret_cast<device const float4 *>(
            reinterpret_cast<device const float *>(w) + ulong(row) * s.cols);
        auto x4 = reinterpret_cast<device const float4 *>(x + ulong(tok0) * s.cols);
        for (uint i = tid; i < c4; i += 256u) {
            float4 wv = w4[i];
            for (uint t = 0u; t < n_tok; ++t) {
                acc[t] += dot(x4[ulong(t) * c4 + i], wv);
            }
        }
    } else if (s.fmt == 2u && (s.cols & 3u) == 0u) {
        uint c4 = s.cols >> 2;
        auto w4 = reinterpret_cast<device const ushort4 *>(
            reinterpret_cast<device const ushort *>(w) + ulong(row) * s.cols);
        auto x4 = reinterpret_cast<device const float4 *>(x + ulong(tok0) * s.cols);
        for (uint i = tid; i < c4; i += 256u) {
            ushort4 bv = w4[i];
#if __METAL_VERSION__ >= 310
            float4 wv = float4(as_type<bfloat4>(bv));
#else
            float4 wv = float4(unpack_bf16_1(bv.x), unpack_bf16_1(bv.y),
                               unpack_bf16_1(bv.z), unpack_bf16_1(bv.w));
#endif
            for (uint t = 0u; t < n_tok; ++t) {
                acc[t] += dot(x4[ulong(t) * c4 + i], wv);
            }
        }
    } else {
        for (uint i = tid; i < s.cols; i += 256u) {
            float wv = (s.fmt == 0u)
                ? reinterpret_cast<device const float *>(w)[ulong(row) * s.cols + i]
                : (s.fmt == 2u)
                    ? unpack_bf16_1(reinterpret_cast<device const ushort *>(w)[ulong(row) * s.cols + i])
                    : float(reinterpret_cast<device const half *>(w)[ulong(row) * s.cols + i]);
            for (uint t = 0u; t < n_tok; ++t) {
                acc[t] = fma(x[ulong(tok0 + t) * s.cols + i], wv, acc[t]);
            }
        }
    }
    for (uint t = 0u; t < n_tok; ++t) {
        float sgs = simd_sum(acc[t]);
        if (lane == 0u) partials[t][sg] = sgs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (uint t = 0u; t < n_tok; ++t) {
            float tot = simd_sum(lane < 8u ? partials[t][lane] : 0.0f);
            if (lane == 0u) y[ulong(tok0 + t) * s.rows + row] = tot;
        }
    }
}

// ---------------------------------------------------------------------------
// General Legacy Affine Projection (2/3/4/5/6/8-bit, any group size, F32/F16/BF16 params)
// Grid: (rows, count, 1), TG: (32, 1, 1) (used when a shared weight is non-QuantMatrix affine)
// ---------------------------------------------------------------------------
struct DsAffineShape {
    uint rows, cols, count, bits, group, fmt;
    ulong weight_stride, param_stride;
};

kernel void ds_affine_proj(constant DsAffineShape &s [[buffer(0)]],
                           device const float *x [[buffer(1)]],
                           device const uchar *packed [[buffer(2)]],
                           device float *y [[buffer(3)]],
                           device const uint *stop [[buffer(4)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint row = group.x;
    uint tok = group.y;
    if (row >= s.rows || tok >= s.count) return;
    ulong w_total = ulong(s.rows) * s.weight_stride;
    ulong p_total = ulong(s.rows) * s.param_stride;
    ulong s_off = (w_total + 255ul) & ~255ul;
    ulong b_off = s_off + ((p_total + 255ul) & ~255ul);
    device const uchar *wrow = packed + ulong(row) * s.weight_stride;
    device const uchar *srow = packed + s_off + ulong(row) * s.param_stride;
    device const uchar *brow = packed + b_off + ulong(row) * s.param_stride;
    device const float *xr = x + ulong(tok) * s.cols;
    uint mask = (1u << s.bits) - 1u;
    float sum = 0.0f;
    for (uint col = lane; col < s.cols; col += 32u) {
        uint bit = col * s.bits;
        uint pos = bit >> 3;
        uint lo = wrow[pos];
        uint hi = (pos + 1u < uint(s.weight_stride)) ? wrow[pos + 1u] : 0u;
        uint code = ((lo | (hi << 8)) >> (bit & 7u)) & mask;
        uint g = col / s.group;
        float sc = read_float(srow, g, s.fmt);
        float bi = read_float(brow, g, s.fmt);
        sum = fma(fma(float(code), sc, bi), xr[col], sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) y[ulong(tok) * s.rows + row] = sum;
}

// Fast coalesced batched 6-bit affine g64 projection (BF16 or F16 scales/biases, cols % 128 == 0).
// 128 weights = 2 groups of 64 = 24 uint32 words; each lane owns 4 contiguous 6-bit codes (24 bits)
// inside ONE group via `seq3_extract`! 4 SIMDs/TG x 2 rows = 8 rows/TG, up to 8 tokens/TG!
// Grid: (ceil(rows / 8), ceil(count / 8), 1), TG: (128, 1, 1).
template <uint N>
inline void ds_affine6_g64_proj_run(constant DsAffineShape &s,
                                    device const float4 *x4,
                                    device const uint *w0, device const uint *w1,
                                    device const ushort *sc0, device const ushort *sc1,
                                    device const ushort *bi0, device const ushort *bi1,
                                    device float *y, uint row0, uint tok0,
                                    bool has_r1, uint lane) {
    uint cols4 = s.cols >> 2;
    uint lg = lane >> 4;
    float acc0[N] = {};
    float acc1[N] = {};
    for (uint col = 0u; col < s.cols; col += 128u) {
        uint wb = (col >> 7) * 24u;
        uint gi = (col >> 6) + lg;
        uint raw0 = (lane < 24u) ? w0[wb + lane] : 0u;
        uint raw1 = (lane < 24u) ? w1[wb + lane] : 0u;
        uint p0 = seq3_extract(raw0, lane);
        uint p1 = seq3_extract(raw1, lane);
        float s0_v = (s.fmt == 2u) ? unpack_bf16_1(sc0[gi]) : float(as_type<half>(sc0[gi]));
        float b0_v = (s.fmt == 2u) ? unpack_bf16_1(bi0[gi]) : float(as_type<half>(bi0[gi]));
        float s1_v = (s.fmt == 2u) ? unpack_bf16_1(sc1[gi]) : float(as_type<half>(sc1[gi]));
        float b1_v = (s.fmt == 2u) ? unpack_bf16_1(bi1[gi]) : float(as_type<half>(bi1[gi]));
        float4 w0v = fma(float4(p0 & 63u, (p0 >> 6) & 63u, (p0 >> 12) & 63u, (p0 >> 18) & 63u), s0_v, b0_v);
        float4 w1v = fma(float4(p1 & 63u, (p1 >> 6) & 63u, (p1 >> 12) & 63u, (p1 >> 18) & 63u), s1_v, b1_v);
        uint xo = (col >> 2) + lane;
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < N; ++t) {
            float4 xv = x4[ulong(t) * cols4 + xo];
            acc0[t] += dot(w0v, xv);
            acc1[t] += dot(w1v, xv);
        }
    }
    #pragma clang loop unroll(full)
    for (uint t = 0u; t < N; ++t) {
        float v0 = simd_sum(acc0[t]);
        float v1 = simd_sum(acc1[t]);
        if (lane == 0u) {
            device float *dst = y + ulong(tok0 + t) * s.rows + row0;
            dst[0] = v0;
            if (has_r1) dst[1] = v1;
        }
    }
}

kernel void ds_affine6_g64_proj(constant DsAffineShape &s [[buffer(0)]],
                                device const float *x [[buffer(1)]],
                                device const uchar *packed [[buffer(2)]],
                                device float *y [[buffer(3)]],
                                device const uint *stop [[buffer(4)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint row0 = (group.x * 4u + sg) * 2u;
    uint tok0 = group.y * 8u;
    if (row0 >= s.rows || tok0 >= s.count) return;
    uint row1 = min(row0 + 1u, s.rows - 1u);
    bool has_r1 = (row0 + 1u < s.rows);
    uint n_tok = min(8u, s.count - tok0);

    ulong w_total = ulong(s.rows) * s.weight_stride;
    ulong p_total = ulong(s.rows) * s.param_stride;
    ulong s_off = (w_total + 255ul) & ~255ul;
    ulong b_off = s_off + ((p_total + 255ul) & ~255ul);
    uint w_words = uint(s.weight_stride >> 2);
    uint p_words = s.cols >> 6;
    device const uint *w0 = reinterpret_cast<device const uint *>(packed) + ulong(row0) * w_words;
    device const uint *w1 = reinterpret_cast<device const uint *>(packed) + ulong(row1) * w_words;
    device const ushort *sc0 = reinterpret_cast<device const ushort *>(packed + s_off) + ulong(row0) * p_words;
    device const ushort *sc1 = reinterpret_cast<device const ushort *>(packed + s_off) + ulong(row1) * p_words;
    device const ushort *bi0 = reinterpret_cast<device const ushort *>(packed + b_off) + ulong(row0) * p_words;
    device const ushort *bi1 = reinterpret_cast<device const ushort *>(packed + b_off) + ulong(row1) * p_words;
    device const float4 *x4 = reinterpret_cast<device const float4 *>(x + ulong(tok0) * s.cols);

    if (n_tok == 1u) ds_affine6_g64_proj_run<1>(s, x4, w0, w1, sc0, sc1, bi0, bi1, y, row0, tok0, has_r1, lane);
    else if (n_tok == 2u) ds_affine6_g64_proj_run<2>(s, x4, w0, w1, sc0, sc1, bi0, bi1, y, row0, tok0, has_r1, lane);
    else if (n_tok == 3u) ds_affine6_g64_proj_run<3>(s, x4, w0, w1, sc0, sc1, bi0, bi1, y, row0, tok0, has_r1, lane);
    else if (n_tok == 4u) ds_affine6_g64_proj_run<4>(s, x4, w0, w1, sc0, sc1, bi0, bi1, y, row0, tok0, has_r1, lane);
    else if (n_tok == 5u) ds_affine6_g64_proj_run<5>(s, x4, w0, w1, sc0, sc1, bi0, bi1, y, row0, tok0, has_r1, lane);
    else if (n_tok == 6u) ds_affine6_g64_proj_run<6>(s, x4, w0, w1, sc0, sc1, bi0, bi1, y, row0, tok0, has_r1, lane);
    else if (n_tok == 7u) ds_affine6_g64_proj_run<7>(s, x4, w0, w1, sc0, sc1, bi0, bi1, y, row0, tok0, has_r1, lane);
    else ds_affine6_g64_proj_run<8>(s, x4, w0, w1, sc0, sc1, bi0, bi1, y, row0, tok0, has_r1, lane);
}

// ---------------------------------------------------------------------------
// Hyper-Connections (mHC) + Sinkhorn-Knopp + Pre-Collapse + RMSNorm + Post-Mix
// ---------------------------------------------------------------------------
struct DsHcShape {
    uint dim, hc_mult, count, sinkhorn_iters;
    uint base_off, scale_off, norm_off, pad0;
    float norm_eps, hc_eps;
};

// Computes:
//   1. rsqrt_stream[tok] = rsqrt(mean_{hc*dim}(x^2) + norm_eps)
//   2. collapsed[tok, d] = sum_c pre_in[tok, c] * x[tok, c, d]
//   3. normed_out[tok, d] = rms_norm(collapsed[tok], norm_w, norm_eps)  (if norm_w != null)
// Grid: (count, 1, 1), TG: (256, 1, 1).
kernel void ds_hc_pre_norm(constant DsHcShape &s [[buffer(0)]],
                           device const float *x [[buffer(1)]],
                           device const float *pre_in [[buffer(2)]],
                           device const float *aux [[buffer(3)]],
                           device float *rsqrt_out [[buffer(4)]],
                           device float *normed_out [[buffer(5)]],
                           device atomic_uint *invalid [[buffer(6)]],
                           device const uint *stop [[buffer(7)]],
                           uint tok [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || tok >= s.count) return;
    threadgroup float p_stream[8];
    threadgroup float p_col[8];
    threadgroup float inv_col;
    uint hc = s.hc_mult;
    uint dim = s.dim;
    device const float *xt = x + ulong(tok) * hc * dim;
    device const float *pt = pre_in + ulong(tok) * hc;
    device float *out = normed_out + ulong(tok) * dim;

    float pw[8];
    for (uint c = 0u; c < hc; ++c) pw[c] = pt[c];

    float sq_stream = 0.0f;
    float sq_col = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        float col = 0.0f;
        for (uint c = 0u; c < hc; ++c) {
            float v = xt[ulong(c) * dim + d];
            sq_stream = fma(v, v, sq_stream);
            col = fma(pw[c], v, col);
        }
        out[d] = col;
        sq_col = fma(col, col, sq_col);
    }
    float s_sg = simd_sum(sq_stream);
    float c_sg = simd_sum(sq_col);
    if (lane == 0u) {
        p_stream[sg] = s_sg;
        p_col[sg] = c_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot_s = simd_sum(lane < 8u ? p_stream[lane] : 0.0f);
        float tot_c = simd_sum(lane < 8u ? p_col[lane] : 0.0f);
        if (lane == 0u) {
            if (!isfinite(tot_s) || !isfinite(tot_c)) {
                atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
            }
            if (rsqrt_out != nullptr) {
                rsqrt_out[tok] = rsqrt(tot_s / float(hc * dim) + s.norm_eps);
            }
            inv_col = rsqrt(tot_c / float(dim) + s.norm_eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (s.norm_off != 0xffffffffu) {
        float iv = inv_col;
        device const float *nw = aux + s.norm_off;
        for (uint d = tid; d < dim; d += 256u) {
            out[d] = out[d] * iv * nw[d];
        }
    }
}

// Exact Sinkhorn-Knopp projection matching inference/kernel.py::hc_split_sinkhorn_kernel.
// Grid: (count, 1, 1), TG: (32, 1, 1) — 1 thread per token does 4x4 Sinkhorn in registers (~0.3 us).
kernel void ds_hc_sinkhorn(constant DsHcShape &s [[buffer(0)]],
                           device const float *mixes_raw [[buffer(1)]],
                           device const float *rsqrt_in [[buffer(2)]],
                           device const float *aux [[buffer(3)]],
                           device float *pre_out [[buffer(4)]],
                           device float *post_out [[buffer(5)]],
                           device float *comb_out [[buffer(6)]],
                           device const uint *stop [[buffer(7)]],
                           uint tok [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    if (*stop || tok >= s.count || lane != 0u) return;
    uint hc = s.hc_mult;
    uint mix_hc = (2u + hc) * hc;
    device const float *mr = mixes_raw + ulong(tok) * mix_hc;
    device const float *base = aux + s.base_off;
    device const float *sc = aux + s.scale_off;
    float rs = rsqrt_in[tok];
    float sc0 = sc[0], sc1 = sc[1], sc2 = sc[2];
    float eps = s.hc_eps;

    for (uint j = 0u; j < hc; ++j) {
        pre_out[ulong(tok) * hc + j] = ds_sigmoid(mr[j] * rs * sc0 + base[j]) + eps;
        post_out[ulong(tok) * hc + j] = 2.0f * ds_sigmoid(mr[j + hc] * rs * sc1 + base[j + hc]);
    }
    float comb[64]; // supports hc_mult up to 8
    for (uint j = 0u; j < hc; ++j) {
        float rmax = -INFINITY;
        for (uint k = 0u; k < hc; ++k) {
            uint idx = 2u * hc + j * hc + k;
            float v = mr[idx] * rs * sc2 + base[idx];
            comb[j * hc + k] = v;
            rmax = max(rmax, v);
        }
        float rsum = 0.0f;
        for (uint k = 0u; k < hc; ++k) {
            float e = exp(comb[j * hc + k] - rmax);
            comb[j * hc + k] = e;
            rsum += e;
        }
        float inv_r = 1.0f / rsum;
        for (uint k = 0u; k < hc; ++k) {
            comb[j * hc + k] = comb[j * hc + k] * inv_r + eps;
        }
    }
    // Step 0 col norm
    for (uint k = 0u; k < hc; ++k) {
        float csum = 0.0f;
        for (uint j = 0u; j < hc; ++j) csum += comb[j * hc + k];
        float inv_c = 1.0f / (csum + eps);
        for (uint j = 0u; j < hc; ++j) comb[j * hc + k] *= inv_c;
    }
    // Remaining (sinkhorn_iters - 1) row+col norm steps
    for (uint it = 1u; it < s.sinkhorn_iters; ++it) {
        for (uint j = 0u; j < hc; ++j) {
            float rsum = 0.0f;
            for (uint k = 0u; k < hc; ++k) rsum += comb[j * hc + k];
            float inv_r = 1.0f / (rsum + eps);
            for (uint k = 0u; k < hc; ++k) comb[j * hc + k] *= inv_r;
        }
        for (uint k = 0u; k < hc; ++k) {
            float csum = 0.0f;
            for (uint j = 0u; j < hc; ++j) csum += comb[j * hc + k];
            float inv_c = 1.0f / (csum + eps);
            for (uint j = 0u; j < hc; ++j) comb[j * hc + k] *= inv_c;
        }
    }
    device float *cd = comb_out + ulong(tok) * hc * hc;
    for (uint i = 0u; i < hc * hc; ++i) cd[i] = comb[i];
}

// Expand sublayer output & mix residual in-place:
//   x_new[tok, k, d] = post[tok, k] * sub[tok, d] + sum_j comb[tok, j, k] * resid[tok, j, d]
// Grid: (ceil(dim/256), count, 1), TG: (256, 1, 1).
kernel void ds_hc_post(constant DsHcShape &s [[buffer(0)]],
                       device const float *sub_out [[buffer(1)]],
                       device float *streams [[buffer(2)]],
                       device const float *post_in [[buffer(3)]],
                       device const float *comb_in [[buffer(4)]],
                       device atomic_uint *invalid [[buffer(5)]],
                       device const uint *stop [[buffer(6)]],
                       uint2 pos [[thread_position_in_grid]]) {
    if (*stop) return;
    uint d = pos.x;
    uint tok = pos.y;
    if (d >= s.dim || tok >= s.count) return;
    uint hc = s.hc_mult;
    uint dim = s.dim;
    device float *xt = streams + ulong(tok) * hc * dim;
    device const float *pt = post_in + ulong(tok) * hc;
    device const float *ct = comb_in + ulong(tok) * hc * hc;
    float sv = sub_out[ulong(tok) * dim + d];

    float r[8];
    for (uint j = 0u; j < hc; ++j) r[j] = xt[ulong(j) * dim + d];
    bool bad = !isfinite(sv);
    for (uint k = 0u; k < hc; ++k) {
        float acc = pt[k] * sv;
        for (uint j = 0u; j < hc; ++j) {
            acc = fma(ct[j * hc + k], r[j], acc);
        }
        bad |= !isfinite(acc);
        xt[ulong(k) * dim + d] = acc;
    }
    if (bad) atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
}

// Capture h.mean(dim=hc_mult) into dst[tok, target_idx * dim + d] for DSpark MTP.
struct DsMeanHcShape {
    uint dim, hc_mult, count, dst_stride, dst_off, pad0;
};

kernel void ds_mean_hc(constant DsMeanHcShape &s [[buffer(0)]],
                       device const float *streams [[buffer(1)]],
                       device float *dst [[buffer(2)]],
                       device const uint *stop [[buffer(3)]],
                       uint2 pos [[thread_position_in_grid]]) {
    if (*stop) return;
    uint d = pos.x;
    uint tok = pos.y;
    if (d >= s.dim || tok >= s.count) return;
    device const float *xt = streams + ulong(tok) * s.hc_mult * s.dim;
    float sum = 0.0f;
    for (uint c = 0u; c < s.hc_mult; ++c) sum += xt[ulong(c) * s.dim + d];
    dst[ulong(tok) * s.dst_stride + s.dst_off + d] = sum / float(s.hc_mult);
}

// ---------------------------------------------------------------------------
// Engram Gating Kernel (matches inference/model.py::Engram.forward exactly!)
// kv_in: [count, (hc_mult + 1) * dim] -> key [hc_mult, dim] + value [dim]
// qk_weight: [hc_mult, dim] = q_weight * k_weight (premultiplied at load)
// Grid: (hc_mult, count, 1), TG: (256, 1, 1).
// ---------------------------------------------------------------------------
struct DsEngramShape {
    uint dim, hc_mult, count, pad0;
    float norm_eps, clamp_val;
};

kernel void ds_engram_gate(constant DsEngramShape &s [[buffer(0)]],
                           device float *streams [[buffer(1)]],
                           device const float *kv_in [[buffer(2)]],
                           device const float *qk_weight [[buffer(3)]],
                           device atomic_uint *invalid [[buffer(4)]],
                           device const uint *stop [[buffer(5)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint c = group.x;
    uint tok = group.y;
    if (c >= s.hc_mult || tok >= s.count) return;
    threadgroup float ph[8], pk[8], pd[8], tg_gate;

    uint dim = s.dim;
    device float *h = streams + (ulong(tok) * s.hc_mult + c) * dim;
    device const float *kv = kv_in + ulong(tok) * (s.hc_mult + 1u) * dim;
    device const float *key = kv + ulong(c) * dim;
    device const float *val = kv + ulong(s.hc_mult) * dim;
    device const float *wt = qk_weight + ulong(c) * dim;

    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        float hv = h[d];
        float kv_v = key[d];
        sh = fma(hv, hv, sh);
        sk = fma(kv_v, kv_v, sk);
        sd = fma(hv * wt[d], kv_v, sd);
    }
    float sgh = simd_sum(sh), sgk = simd_sum(sk), sgd = simd_sum(sd);
    if (lane == 0u) { ph[sg] = sgh; pk[sg] = sgk; pd[sg] = sgd; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float th = simd_sum(lane < 8u ? ph[lane] : 0.0f);
        float tk = simd_sum(lane < 8u ? pk[lane] : 0.0f);
        float td = simd_sum(lane < 8u ? pd[lane] : 0.0f);
        if (lane == 0u) {
            float rstd = rsqrt(th / float(dim) + s.norm_eps) * rsqrt(tk / float(dim) + s.norm_eps);
            float dot_v = td * rstd * rsqrt(float(dim));
            float mag = sqrt(max(fabs(dot_v), s.clamp_val));
            float signed_v = copysign(mag, dot_v);
            tg_gate = ds_sigmoid(signed_v);
            if (!isfinite(tg_gate)) atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float g = tg_gate;
    for (uint d = tid; d < dim; d += 256u) {
        h[d] = fma(g, val[d], h[d]);
    }
}

// ---------------------------------------------------------------------------
// Generic RMSNorm (in-place or out-of-place)
// Grid: (count, 1, 1), TG: (256, 1, 1).
// ---------------------------------------------------------------------------
struct DsRmsShape {
    uint width, count, weight_off, pad0;
    float eps;
};

kernel void ds_rms_norm(constant DsRmsShape &s [[buffer(0)]],
                        device const float *x [[buffer(1)]],
                        device const float *aux [[buffer(2)]],
                        device float *y [[buffer(3)]],
                        device atomic_uint *invalid [[buffer(4)]],
                        device const uint *stop [[buffer(5)]],
                        uint tok [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || tok >= s.count) return;
    threadgroup float partials[8], inv;
    device const float *xr = x + ulong(tok) * s.width;
    device const float *wt = aux + s.weight_off;
    device float *yr = y + ulong(tok) * s.width;
    float sq = 0.0f;
    for (uint i = tid; i < s.width; i += 256u) {
        float v = xr[i];
        sq = fma(v, v, sq);
    }
    float sg_s = simd_sum(sq);
    if (lane == 0u) partials[sg] = sg_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0u) {
            if (!isfinite(tot)) atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
            inv = rsqrt(tot / float(s.width) + s.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float iv = inv;
    for (uint i = tid; i < s.width; i += 256u) {
        yr[i] = xr[i] * iv * wt[i];
    }
}

// ---------------------------------------------------------------------------
// Interleaved RoPE on last `rope_dim` elements of Q [count, n_heads, head_dim]
// Uses precomputed inv_freq[rope_dim/2] (covers both standard and YaRN!)
// Grid: (n_heads, count, 1), TG: (rope_dim/2 rounded up to 32, 1, 1).
// ---------------------------------------------------------------------------
struct DsRopeShape {
    uint n_heads, head_dim, rope_dim, count;
    uint base_pos, pos_stride, inverse, pad0;
};

kernel void ds_rope_heads(constant DsRopeShape &s [[buffer(0)]],
                          device float *buf [[buffer(1)]],
                          device const float *inv_freq [[buffer(2)]],
                          device const uint *stop [[buffer(3)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    if (*stop) return;
    uint h = group.x;
    uint tok = group.y;
    uint half_rd = s.rope_dim >> 1;
    if (h >= s.n_heads || tok >= s.count || tid >= half_rd) return;
    uint pos = s.base_pos + tok * s.pos_stride;
    float theta = float(pos) * inv_freq[tid];
    float c = cos(theta);
    float sn = s.inverse ? -sin(theta) : sin(theta);
    ulong base = (ulong(tok) * s.n_heads + h) * s.head_dim + (s.head_dim - s.rope_dim) + tid * 2u;
    float a = buf[base];
    float b = buf[base + 1u];
    buf[base]      = a * c - b * sn;
    buf[base + 1u] = a * sn + b * c;
}

// ---------------------------------------------------------------------------
// Fused KV Norm + Interleaved RoPE + Window/Linear KV Cache Write (FP32/FP16/INT8)
// Also supports saving overwritten ring slots to `backup` during speculative verify!
// Grid: (count, 1, 1), TG: (256, 1, 1).
// ---------------------------------------------------------------------------
struct DsKvWriteShape {
    uint head_dim, rope_dim, count, base_pos;
    uint pos_stride, ring_size, kv_mode, norm_off;
    uint save_backup, write_dst_base, pad0, pad1;
    float eps;
};

kernel void ds_kv_norm_rope_write(constant DsKvWriteShape &s [[buffer(0)]],
                                  device const float *kv_in [[buffer(1)]],
                                  device const float *aux [[buffer(2)]],
                                  device const float *inv_freq [[buffer(3)]],
                                  device uchar *kv_cache [[buffer(4)]],
                                  device float *kv_scales [[buffer(5)]],
                                  device uchar *backup_kv [[buffer(6)]],
                                  device float *backup_scales [[buffer(7)]],
                                  device const uint *stop [[buffer(8)]],
                                  uint tok [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || tok >= s.count) return;
    threadgroup float partials[8], inv, tg_amax;
    threadgroup float tmp[512]; // supports head_dim <= 512 (V4.1 head_dim = 512)
    uint hd = s.head_dim;
    device const float *src = kv_in + ulong(tok) * hd;

    float sq = 0.0f;
    for (uint i = tid; i < hd; i += 256u) {
        float v = src[i];
        tmp[i] = v;
        sq = fma(v, v, sq);
    }
    if (s.norm_off != 0xffffffffu) {
        float sgs = simd_sum(sq);
        if (lane == 0u) partials[sg] = sgs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
            if (lane == 0u) inv = rsqrt(tot / float(hd) + s.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float iv = inv;
        device const float *wt = aux + s.norm_off;
        for (uint i = tid; i < hd; i += 256u) {
            tmp[i] = tmp[i] * iv * wt[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Apply interleaved RoPE on last rope_dim dims
    uint half_rd = s.rope_dim >> 1;
    uint pos = s.base_pos + tok * s.pos_stride;
    if (tid < half_rd) {
        float theta = float(pos) * inv_freq[tid];
        float c = cos(theta), sn = sin(theta);
        uint idx = (hd - s.rope_dim) + tid * 2u;
        float a = tmp[idx], b = tmp[idx + 1u];
        tmp[idx]      = a * c - b * sn;
        tmp[idx + 1u] = a * sn + b * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint dst_slot = (s.ring_size > 0u) ? ((s.write_dst_base + tok) % s.ring_size)
                                       : (s.write_dst_base + tok);

    // Save old ring slot into backup BEFORE overwriting (for exact speculative rollback)
    if (s.save_backup != 0u && s.ring_size > 0u && backup_kv != nullptr) {
        if (s.kv_mode == 0u) {
            auto src_f = reinterpret_cast<device const float *>(kv_cache) + ulong(dst_slot) * hd;
            auto bkp_f = reinterpret_cast<device float *>(backup_kv) + ulong(tok) * hd;
            for (uint i = tid; i < hd; i += 256u) bkp_f[i] = src_f[i];
        } else if (s.kv_mode == 1u) {
            auto src_h = reinterpret_cast<device const half *>(kv_cache) + ulong(dst_slot) * hd;
            auto bkp_h = reinterpret_cast<device half *>(backup_kv) + ulong(tok) * hd;
            for (uint i = tid; i < hd; i += 256u) bkp_h[i] = src_h[i];
        } else {
            auto src_c = reinterpret_cast<device const char *>(kv_cache) + ulong(dst_slot) * hd;
            auto bkp_c = reinterpret_cast<device char *>(backup_kv) + ulong(tok) * hd;
            for (uint i = tid; i < hd; i += 256u) bkp_c[i] = src_c[i];
            if (tid == 0u) backup_scales[tok] = kv_scales[dst_slot];
        }
        threadgroup_barrier(mem_flags::mem_device);
    }

    if (s.kv_mode == 0u) {
        auto dst = reinterpret_cast<device float *>(kv_cache) + ulong(dst_slot) * hd;
        if (s.pad0 == 1u) {
            // Round-trip through FP16 so batched prefill/verify `s_kv` matches sequential FP16 `win_kv` bit-for-bit!
            for (uint i = tid; i < hd; i += 256u) dst[i] = float(half(tmp[i]));
        } else {
            for (uint i = tid; i < hd; i += 256u) dst[i] = tmp[i];
        }
    } else if (s.kv_mode == 1u) {
        auto dst = reinterpret_cast<device half *>(kv_cache) + ulong(dst_slot) * hd;
        for (uint i = tid; i < hd; i += 256u) dst[i] = half(tmp[i]);
    } else {
        float am = 0.0f;
        for (uint i = tid; i < hd; i += 256u) am = max(am, fabs(tmp[i]));
        float sgm = simd_max(am);
        if (lane == 0u) partials[sg] = sgm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gm = simd_max(lane < 8u ? partials[lane] : 0.0f);
            if (lane == 0u) {
                float sc = max(gm / 127.0f, 1e-12f);
                tg_amax = sc;
                kv_scales[dst_slot] = sc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_sc = 1.0f / tg_amax;
        auto dst = reinterpret_cast<device char *>(kv_cache) + ulong(dst_slot) * hd;
        for (uint i = tid; i < hd; i += 256u) {
            dst[i] = char(clamp(rint(tmp[i] * inv_sc), -127.0f, 127.0f));
        }
    }
}

// Restore overwritten sliding-window KV slots `[keep .. count)` after speculative verify!
struct DsRingRestoreShape {
    uint head_dim, start_pos, keep, count;
    uint ring_size, kv_mode, pad0, pad1;
};

kernel void ds_ring_kv_restore(constant DsRingRestoreShape &s [[buffer(0)]],
                               device uchar *kv_cache [[buffer(1)]],
                               device float *kv_scales [[buffer(2)]],
                               device const uchar *backup_kv [[buffer(3)]],
                               device const float *backup_scales [[buffer(4)]],
                               uint2 pos [[thread_position_in_grid]]) {
    uint i = pos.x;
    uint t = s.keep + pos.y;
    if (t >= s.count || i >= s.head_dim) return;
    if (s.start_pos + t < s.ring_size) return; // slot was previously empty
    uint dst_slot = (s.start_pos + t) % s.ring_size;
    if (s.kv_mode == 0u) {
        reinterpret_cast<device float *>(kv_cache)[ulong(dst_slot) * s.head_dim + i] =
            reinterpret_cast<device const float *>(backup_kv)[ulong(t) * s.head_dim + i];
    } else if (s.kv_mode == 1u) {
        reinterpret_cast<device half *>(kv_cache)[ulong(dst_slot) * s.head_dim + i] =
            reinterpret_cast<device const half *>(backup_kv)[ulong(t) * s.head_dim + i];
    } else {
        reinterpret_cast<device char *>(kv_cache)[ulong(dst_slot) * s.head_dim + i] =
            reinterpret_cast<device const char *>(backup_kv)[ulong(t) * s.head_dim + i];
        if (i == 0u) kv_scales[dst_slot] = backup_scales[t];
    }
}

// ---------------------------------------------------------------------------
// Compressor Softmax Pooling (ratio > 1) with per-step state snapshot for rollback!
// kv_raw: [count, head_dim], score_raw: [count, head_dim]
// state_buf: [2 * ratio * head_dim] (kv_state[ratio, hd] followed by score_state[ratio, hd])
// snap_buf: optional [count * 2 * ratio * head_dim] (state AFTER token t)
// latent_out: [n_new_groups, head_dim] (pre-RoPE, post compressor.norm!)
// Grid: (1, 1, 1), TG: (256, 1, 1) (sequential over `count` tokens, parallel over `head_dim`!).
// ---------------------------------------------------------------------------
struct DsCompPoolShape {
    uint head_dim, ratio, count, base_pos;
    uint norm_off, save_snap, pad0, pad1;
    float eps;
};

kernel void ds_compressor_pool(constant DsCompPoolShape &s [[buffer(0)]],
                               device const float *kv_raw [[buffer(1)]],
                               device const float *score_raw [[buffer(2)]],
                               device const float *aux [[buffer(3)]],
                               device float *state_buf [[buffer(4)]],
                               device float *snap_buf [[buffer(5)]],
                               device float *latent_out [[buffer(6)]],
                               device const uint *stop [[buffer(7)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float partials[8], inv;
    threadgroup float pooled[512];
    uint hd = s.head_dim;
    uint r = s.ratio;
    device float *kv_st = state_buf;
    device float *sc_st = state_buf + ulong(r) * hd;
    device const float *nw = aux + s.norm_off;
    uint g_out = 0u;

    for (uint t = 0u; t < s.count; ++t) {
        uint pos = s.base_pos + t;
        uint slot = pos % r;
        device const float *kr = kv_raw + ulong(t) * hd;
        device const float *sr = score_raw + ulong(t) * hd;
        for (uint d = tid; d < hd; d += 256u) {
            kv_st[ulong(slot) * hd + d] = kr[d];
            sc_st[ulong(slot) * hd + d] = sr[d];
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (s.save_snap != 0u && snap_buf != nullptr) {
            device float *sn = snap_buf + ulong(t) * 2u * r * hd;
            for (uint i = tid; i < 2u * r * hd; i += 256u) sn[i] = state_buf[i];
        }
        threadgroup_barrier(mem_flags::mem_device);
        if ((pos + 1u) % r == 0u) {
            float sq = 0.0f;
            for (uint d = tid; d < hd; d += 256u) {
                float mx = -INFINITY;
                for (uint j = 0u; j < r; ++j) mx = max(mx, sc_st[ulong(j) * hd + d]);
                float esum = 0.0f;
                float acc = 0.0f;
                for (uint j = 0u; j < r; ++j) {
                    float w = exp(sc_st[ulong(j) * hd + d] - mx);
                    esum += w;
                    acc = fma(kv_st[ulong(j) * hd + d], w, acc);
                }
                float pv = acc / esum;
                pooled[d] = pv;
                sq = fma(pv, pv, sq);
            }
            float sgs = simd_sum(sq);
            if (lane == 0u) partials[sg] = sgs;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
                if (lane == 0u) inv = rsqrt(tot / float(hd) + s.eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float iv = inv;
            device float *lo = latent_out + ulong(g_out) * hd;
            for (uint d = tid; d < hd; d += 256u) {
                lo[d] = pooled[d] * iv * nw[d];
            }
            ++g_out;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------
// Indexer Scoring + Two-Level Candidate Block Masking + Exact Radix Top-K
// Matches inference/model.py::Indexer.forward & select_candidate_blocks!
// ---------------------------------------------------------------------------
struct DsIdxShape {
    uint count, base_pos, ratio, idx_heads;
    uint idx_dim, idx_topk, score_stride, kv_mode;
    uint uses_candidates, cand_topk_blocks, cand_block_size, pad0;
};

// Grid: (ceil(score_stride / 4), count, 1), TG: (128, 1, 1) -> 1 SIMD per key j.
kernel void ds_idx_score(constant DsIdxShape &s [[buffer(0)]],
                         device const float *q_all [[buffer(1)]],
                         device const float *w_all [[buffer(2)]],
                         device const uchar *idx_k [[buffer(3)]],
                         device const float *idx_k_scales [[buffer(4)]],
                         device const uchar *cand_mask [[buffer(5)]],
                         device float *scores [[buffer(6)]],
                         device const uint *stop [[buffer(7)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint tok = group.y;
    if (tok >= s.count) return;
    uint d4_cnt = s.idx_dim >> 2;
    device const float *wt = w_all + ulong(tok) * s.idx_heads;
    float w_scale = rsqrt(float(s.idx_dim)) * rsqrt(float(s.idx_heads));
    // Hoist TG weight cache + barrier BEFORE any per-simdgroup early return so
    // non-multiple-of-4 clen or divergent cand_mask lanes never diverge on barrier
    // or read uninitialized tg_w!
    threadgroup float tg_w[64];
    bool use_fast = (d4_cnt == 32u && s.idx_heads <= 64u);
    if (use_fast) {
        uint tid = sg * 32u + lane;
        if (tid < s.idx_heads) tg_w[tid] = wt[tid] * w_scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint j = group.x * 4u + sg;
    if (j >= s.score_stride) return;
    uint clen = (s.base_pos + tok + 1u) / s.ratio;
    if (j >= clen) {
        if (lane == 0u) scores[ulong(tok) * s.score_stride + j] = -INFINITY;
        return;
    }
    if (s.uses_candidates != 0u && cand_mask != nullptr) {
        uint cm_stride = s.pad0 ? s.pad0 : ((s.score_stride + s.cand_block_size - 1u) / s.cand_block_size);
        if (cand_mask[ulong(tok) * cm_stride + (j / s.cand_block_size)] == 0u) {
            if (lane == 0u) scores[ulong(tok) * s.score_stride + j] = -INFINITY;
            return;
        }
    }
    float total = 0.0f;
    if (use_fast) {
        // Fast path for idx_dim == 128, idx_heads <= 64: 1 float4/lane + TG-cached scaled weights!
        float4 k4 = ds_read_kv_f4(idx_k, idx_k_scales, j, lane, s.idx_dim, s.kv_mode);
        auto q4 = reinterpret_cast<device const float4 *>(q_all + ulong(tok) * s.idx_heads * s.idx_dim);
        uint h = 0u;
        for (; h + 1u < s.idx_heads; h += 2u) {
            float d0 = simd_sum(dot(q4[h * 32u + lane], k4));
            float d1 = simd_sum(dot(q4[(h + 1u) * 32u + lane], k4));
            total = fma(max(d0, 0.0f), tg_w[h], total);
            total = fma(max(d1, 0.0f), tg_w[h + 1u], total);
        }
        if (h < s.idx_heads) {
            float d0 = simd_sum(dot(q4[h * 32u + lane], k4));
            total = fma(max(d0, 0.0f), tg_w[h], total);
        }
    } else {
        for (uint h = 0u; h < s.idx_heads; ++h) {
            device const float *qh = q_all + (ulong(tok) * s.idx_heads + h) * s.idx_dim;
            float part = 0.0f;
            for (uint d = lane; d < s.idx_dim; d += 32u) {
                part = fma(qh[d], ds_read_kv_elem(idx_k, idx_k_scales, j, d, s.idx_dim, s.kv_mode), part);
            }
            float d = simd_sum(part);
            total = fma(max(d, 0.0f), wt[h] * w_scale, total);
        }
    }
    if (lane == 0u) scores[ulong(tok) * s.score_stride + j] = total;
}

// Level-1 candidate block selection (select_candidate_blocks):
// Max-pool scores over blocks of `cand_block_size`, pin block `(clen - 1)/bs` to +INF,
// keep top `cand_topk_blocks` blocks (exact 32-bit radix + deterministic ascending-index tie-break),
// write bool mask `cand_mask[tok, j]`.
// Grid: (count, 1, 1), TG: (256, 1, 1).
kernel void ds_idx_cand_blocks(constant DsIdxShape &s [[buffer(0)]],
                               device const float *scores [[buffer(1)]],
                               device float *blk_scores [[buffer(2)]],
                               device uchar *cand_mask [[buffer(3)]],
                               device const uint *stop [[buffer(4)]],
                               uint tok [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || tok >= s.count) return;
    uint width = s.score_stride;
    uint bs = s.cand_block_size;
    uint n_blocks = (width + bs - 1u) / bs;
    uint cm_stride = s.pad0 ? s.pad0 : n_blocks;
    uint clen = (s.base_pos + tok + 1u) / s.ratio;
    device const float *sc = scores + ulong(tok) * width;
    device float *bsc = blk_scores + ulong(tok) * n_blocks;
    device uchar *cm = cand_mask + ulong(tok) * cm_stride;

    // 1. Max-pool per block; pin newest reachable block to +INF
    uint last_blk = (clen > 0u) ? ((clen - 1u) / bs) : 0xffffffffu;
    for (uint b = tid; b < n_blocks; b += 256u) {
        if (b == last_blk) {
            bsc[b] = INFINITY;
        } else {
            float mx = -INFINITY;
            uint j0 = b * bs;
            uint j1 = min(j0 + bs, width);
            for (uint j = j0; j < j1; ++j) mx = max(mx, sc[j]);
            bsc[b] = mx;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    uint topk_b = min(s.cand_topk_blocks, n_blocks);
    if (topk_b >= n_blocks) {
        for (uint b = tid; b < n_blocks; b += 256u) {
            cm[b] = (bsc[b] > -INFINITY) ? 1u : 0u;
        }
        return;
    }

    // 2. Exact 4-pass 256-bin radix threshold over n_blocks (all 32 bits)
    threadgroup atomic_uint hist[256];
    threadgroup uint chosen_prefix, remaining;
    threadgroup uint sg_tot[8], sg_off[8], chunk_tot;
    if (tid == 0u) { chosen_prefix = 0u; remaining = topk_b; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint shift = 24u - pass * 8u;
        uint pfx = chosen_prefix;
        for (uint b = tid; b < n_blocks; b += 256u) {
            uint k = ds_float_to_ord(bsc[b]);
            if (pass == 0u || (k >> (shift + 8u)) == pfx) {
                atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint rem = remaining;
            uint bin = 255u;
            for (int i = 255; i >= 0; --i) {
                uint c = atomic_load_explicit(&hist[i], memory_order_relaxed);
                if (c >= rem) { bin = uint(i); break; }
                rem -= c;
            }
            chosen_prefix = (pfx << 8u) | bin;
            remaining = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint thresh = chosen_prefix;
    for (uint b = tid; b < n_blocks; b += 256u) cm[b] = 0u;
    threadgroup_barrier(mem_flags::mem_device);

    uint kept = 0u;
    // Pass A: strictly greater blocks (deterministic ascending index)
    for (uint base = 0u; base < n_blocks && kept < topk_b; base += 256u) {
        uint b = base + tid;
        uint match = 0u;
        if (b < n_blocks) {
            float v = bsc[b];
            if (v > -INFINITY && ds_float_to_ord(v) > thresh) match = 1u;
        }
        uint lp = simd_prefix_exclusive_sum(match);
        uint st = simd_sum(match);
        if (lane == 0u) sg_tot[sg] = st;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u;
            for (uint i = 0u; i < 8u; ++i) { sg_off[i] = acc; acc += sg_tot[i]; }
            chunk_tot = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pos = kept + sg_off[sg] + lp;
        if (match != 0u && pos < topk_b) {
            cm[b] = 1u;
        }
        kept += chunk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Pass B: exact-tie boundary blocks (deterministic lowest-index first)
    for (uint base = 0u; base < n_blocks && kept < topk_b; base += 256u) {
        uint b = base + tid;
        uint match = 0u;
        if (b < n_blocks) {
            float v = bsc[b];
            if (v > -INFINITY && ds_float_to_ord(v) == thresh) match = 1u;
        }
        uint lp = simd_prefix_exclusive_sum(match);
        uint st = simd_sum(match);
        if (lane == 0u) sg_tot[sg] = st;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u;
            for (uint i = 0u; i < 8u; ++i) { sg_off[i] = acc; acc += sg_tot[i]; }
            chunk_tot = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pos = kept + sg_off[sg] + lp;
        if (match != 0u && pos < topk_b) {
            cm[b] = 1u;
        }
        kept += chunk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Exact 4-pass 256-bin 32-bit radix top-k with deterministic ascending-index tie-breaking
// (`topk <= index_topk`, invalid = -1). Matches torch.topk / mx.topk bit-for-bit!
// Grid: (count, 1, 1), TG: (256, 1, 1).
kernel void ds_idx_topk(constant DsIdxShape &s [[buffer(0)]],
                        device const float *scores [[buffer(1)]],
                        device int *indices [[buffer(2)]],
                        device const uint *stop [[buffer(3)]],
                        uint tok [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || tok >= s.count) return;
    uint clen = (s.base_pos + tok + 1u) / s.ratio;
    device int *dst = indices + ulong(tok) * s.idx_topk;
    if (clen <= s.idx_topk) {
        for (uint j = tid; j < s.idx_topk; j += 256u) {
            dst[j] = (j < clen) ? int(j) : -1;
        }
        return;
    }
    device const float *sc = scores + ulong(tok) * s.score_stride;
    threadgroup atomic_uint hist[256];
    threadgroup uint chosen_prefix, remaining;
    threadgroup uint sg_tot[8], sg_off[8], chunk_tot;
    if (tid == 0u) { chosen_prefix = 0u; remaining = s.idx_topk; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 4u; ++pass) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint shift = 24u - pass * 8u;
        uint pfx = chosen_prefix;
        for (uint j = tid; j < clen; j += 256u) {
            uint k = ds_float_to_ord(sc[j]);
            if (pass == 0u || (k >> (shift + 8u)) == pfx) {
                atomic_fetch_add_explicit(&hist[(k >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint rem = remaining;
            uint bin = 255u;
            for (int i = 255; i >= 0; --i) {
                uint c = atomic_load_explicit(&hist[i], memory_order_relaxed);
                if (c >= rem) { bin = uint(i); break; }
                rem -= c;
            }
            chosen_prefix = (pfx << 8u) | bin;
            remaining = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint thresh = chosen_prefix;
    for (uint j = tid; j < s.idx_topk; j += 256u) dst[j] = -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint out_cnt = 0u;
    // Pass A: strictly greater keys
    for (uint base = 0u; base < clen && out_cnt < s.idx_topk; base += 256u) {
        uint j = base + tid;
        uint match = 0u;
        if (j < clen) {
            float v = sc[j];
            if (v > -INFINITY && ds_float_to_ord(v) > thresh) match = 1u;
        }
        uint lp = simd_prefix_exclusive_sum(match);
        uint st = simd_sum(match);
        if (lane == 0u) sg_tot[sg] = st;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u;
            for (uint i = 0u; i < 8u; ++i) { sg_off[i] = acc; acc += sg_tot[i]; }
            chunk_tot = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pos = out_cnt + sg_off[sg] + lp;
        if (match != 0u && pos < s.idx_topk) dst[pos] = int(j);
        out_cnt += chunk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Pass B: exact-tie boundary keys (deterministic lowest-index first)
    for (uint base = 0u; base < clen && out_cnt < s.idx_topk; base += 256u) {
        uint j = base + tid;
        uint match = 0u;
        if (j < clen) {
            float v = sc[j];
            if (v > -INFINITY && ds_float_to_ord(v) == thresh) match = 1u;
        }
        uint lp = simd_prefix_exclusive_sum(match);
        uint st = simd_sum(match);
        if (lane == 0u) sg_tot[sg] = st;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint acc = 0u;
            for (uint i = 0u; i < 8u; ++i) { sg_off[i] = acc; acc += sg_tot[i]; }
            chunk_tot = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pos = out_cnt + sg_off[sg] + lp;
        if (match != 0u && pos < s.idx_topk) dst[pos] = int(j);
        out_cnt += chunk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// Unified DeepSeek-V4.1 Sparse Attention + FUSED Inverse RoPE Epilogue!
// Attends in ONE single online-softmax pass over:
//   (1) Sliding window KV ring (`window_size` slots; or bidirectional `win_valid + draft_len` for DSpark!)
//   (2) Compressed KV (`compress_ratio > 0`: either direct `0..clen` or indexed `topk_idxs[tok, 0..idx_topk]`)
// Initializes online softmax with `m = attn_sink[h], l = 1.0, acc = 0` (exact & overflow-safe!).
// Applies INVERSE interleaved RoPE on `o[tok, h, -rope_dim:]` in registers before storing!
// Grid: (n_heads, count, 1), TG: (256, 1, 1) -> 8 SIMDs parallelize across KV positions!
// ---------------------------------------------------------------------------
struct DsAttnShape {
    uint n_heads, head_dim, rope_dim, count;
    uint base_pos, window_size, compress_ratio, idx_topk;
    uint use_indices, kv_mode, sink_off, dspark_mode;
    uint dspark_win_valid, pad0, pad1, pad2;
    float scale;
};

kernel void ds_v41_sparse_attn(constant DsAttnShape &s [[buffer(0)]],
                               device const float *q_buf [[buffer(1)]],
                               device const uchar *win_kv [[buffer(2)]],
                               device const float *win_scales [[buffer(3)]],
                               device const uchar *comp_kv [[buffer(4)]],
                               device const float *comp_scales [[buffer(5)]],
                               device const int *comp_idxs [[buffer(6)]],
                               device const float *aux [[buffer(7)]],
                               device const float *inv_freq [[buffer(8)]],
                               device float *o_buf [[buffer(9)]],
                               device atomic_uint *invalid [[buffer(10)]],
                               device const uint *stop [[buffer(11)]],
                               device const float *new_win_kv [[buffer(12)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint head = group.x;
    uint tok = group.y;
    if (head >= s.n_heads || tok >= s.count) return;
    uint pos = s.base_pos + tok;
    float scale = s.scale;
    float sink = aux[s.sink_off + head];

    device const float *q_ptr = q_buf + (ulong(tok) * s.n_heads + head) * 512u;

    // Determine window positions and compressed positions for this token
    uint win_start = (pos + 1u > s.window_size) ? (pos + 1u - s.window_size) : 0u;
    uint win_len = (s.dspark_mode != 0u) ? (s.dspark_win_valid + s.count) : (pos + 1u - win_start);
    uint comp_len = 0u;
    bool use_idx = false;
    if (s.compress_ratio > 0u && s.dspark_mode == 0u) {
        uint clen = (pos + 1u) / s.compress_ratio;
        use_idx = (s.use_indices != 0u) && (clen > s.idx_topk);
        comp_len = use_idx ? s.idx_topk : clen;
    }
    uint total_kv = win_len + comp_len;

    // Fast path for real V4.1 head_dim == 512 (ONLY 10.2 KB TG SRAM for max GPU occupancy!)
    auto q4 = reinterpret_cast<device const float4 *>(q_ptr);
    float4 qa = q4[lane];
    float4 qb = q4[lane + 32u];
    float4 qc = q4[lane + 64u];
    float4 qd = q4[lane + 96u];

    float m_val = (sg == 0u) ? sink : -INFINITY;
    float l_val = (sg == 0u) ? 1.0f : 0.0f;
    float4 oa = float4(0.0f), ob = float4(0.0f), oc = float4(0.0f), od = float4(0.0f);

    for (uint step = sg; step < total_kv; step += 8u) {
        device const uchar *kv_base;
        device const float *kv_sc;
        ulong slot;
        uint km = s.kv_mode;
        if (step < win_len) {
            if (s.dspark_mode != 0u) {
                if (step < s.dspark_win_valid) {
                    kv_base = win_kv;
                    kv_sc = win_scales;
                    slot = step;
                } else {
                    kv_base = comp_kv;
                    kv_sc = comp_scales;
                    slot = step - s.dspark_win_valid;
                    km = 0u;
                }
            } else {
                uint p = win_start + step;
                if (s.pad0 != 0u && p >= s.base_pos) {
                    kv_base = reinterpret_cast<device const uchar *>(new_win_kv);
                    kv_sc = win_scales;
                    slot = p - s.base_pos;
                    km = 0u;
                } else {
                    kv_base = win_kv;
                    kv_sc = win_scales;
                    slot = p % s.window_size;
                }
            }
        } else {
            uint ci = step - win_len;
            int idx_v = use_idx ? comp_idxs[ulong(tok) * s.idx_topk + ci] : int(ci);
            if (idx_v < 0) continue;
            kv_base = comp_kv;
            kv_sc = comp_scales;
            slot = ulong(idx_v);
        }
        float4 ka = ds_read_kv_f4(kv_base, kv_sc, slot, lane,       512u, km);
        float4 kb = ds_read_kv_f4(kv_base, kv_sc, slot, lane + 32u, 512u, km);
        float4 kc = ds_read_kv_f4(kv_base, kv_sc, slot, lane + 64u, 512u, km);
        float4 kd = ds_read_kv_f4(kv_base, kv_sc, slot, lane + 96u, 512u, km);

        float dot_v = dot(qa, ka) + dot(qb, kb) + dot(qc, kc) + dot(qd, kd);
        float sc = simd_sum(dot_v) * scale;
        float m_new = max(m_val, sc);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
        float w = exp(sc - m_new);
        oa = oa * alpha + w * ka;
        ob = ob * alpha + w * kb;
        oc = oc * alpha + w * kc;
        od = od * alpha + w * kd;
        l_val = l_val * alpha + w;
        m_val = m_new;
    }

    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o[8][128];
    if (lane == 0u) { tg_m[sg] = m_val; tg_l[sg] = l_val; }
    tg_o[sg][lane]       = oa;
    tg_o[sg][lane + 32u] = ob;
    tg_o[sg][lane + 64u] = oc;
    tg_o[sg][lane + 96u] = od;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float out_f[512];
    if (tid < 128u) {
        float gm = tg_m[0];
        #pragma clang loop unroll(full)
        for (uint k = 1u; k < 8u; ++k) gm = max(gm, tg_m[k]);
        float gl = 0.0f;
        float4 sum4 = float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            if (tg_l[k] > 0.0f) {
                float c = exp(tg_m[k] - gm);
                gl += tg_l[k] * c;
                sum4 += tg_o[k][tid] * c;
            }
        }
        float4 res = sum4 / gl;
        out_f[tid * 4u + 0u] = res.x;
        out_f[tid * 4u + 1u] = res.y;
        out_f[tid * 4u + 2u] = res.z;
        out_f[tid * 4u + 3u] = res.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rd = s.rope_dim >> 1;
    if (tid < half_rd) {
        float theta = float(pos) * inv_freq[tid];
        float c = cos(theta), sn = sin(theta);
        uint idx = (512u - s.rope_dim) + tid * 2u;
        float a = out_f[idx], b = out_f[idx + 1u];
        out_f[idx]      =  a * c + b * sn;
        out_f[idx + 1u] = -a * sn + b * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *dst = o_buf + (ulong(tok) * s.n_heads + head) * 512u;
    bool bad = false;
    for (uint i = tid; i < 512u; i += 256u) {
        float v = out_f[i];
        bad |= !isfinite(v);
        dst[i] = v;
    }
    if (simd_any(bad) && lane == 0u) {
        atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
    }
}

// General path for arbitrary head_dim <= 512 (synthetic tests!)
kernel void ds_v41_sparse_attn_gen(constant DsAttnShape &s [[buffer(0)]],
                                   device const float *q_buf [[buffer(1)]],
                                   device const uchar *win_kv [[buffer(2)]],
                                   device const float *win_scales [[buffer(3)]],
                                   device const uchar *comp_kv [[buffer(4)]],
                                   device const float *comp_scales [[buffer(5)]],
                                   device const int *comp_idxs [[buffer(6)]],
                                   device const float *aux [[buffer(7)]],
                                   device const float *inv_freq [[buffer(8)]],
                                   device float *o_buf [[buffer(9)]],
                                   device atomic_uint *invalid [[buffer(10)]],
                                   device const uint *stop [[buffer(11)]],
                                   device const float *new_win_kv [[buffer(12)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint head = group.x;
    uint tok = group.y;
    if (head >= s.n_heads || tok >= s.count) return;
    uint hd = s.head_dim;
    uint pos = s.base_pos + tok;
    float scale = s.scale;
    float sink = aux[s.sink_off + head];
    device const float *q_ptr = q_buf + (ulong(tok) * s.n_heads + head) * hd;

    uint win_start = (pos + 1u > s.window_size) ? (pos + 1u - s.window_size) : 0u;
    uint win_len = (s.dspark_mode != 0u) ? (s.dspark_win_valid + s.count) : (pos + 1u - win_start);
    uint comp_len = 0u;
    bool use_idx = false;
    if (s.compress_ratio > 0u && s.dspark_mode == 0u) {
        uint clen = (pos + 1u) / s.compress_ratio;
        use_idx = (s.use_indices != 0u) && (clen > s.idx_topk);
        comp_len = use_idx ? s.idx_topk : clen;
    }
    uint total_kv = win_len + comp_len;

    threadgroup float tg_m[8], tg_l[8];
    threadgroup float tg_o_gen[8][512];
    float m_val = (sg == 0u) ? sink : -INFINITY;
    float l_val = (sg == 0u) ? 1.0f : 0.0f;
    for (uint d = lane; d < hd; d += 32u) tg_o_gen[sg][d] = 0.0f;

    for (uint step = sg; step < total_kv; step += 8u) {
        device const uchar *kv_base;
        device const float *kv_sc;
        ulong slot;
        uint km = s.kv_mode;
        if (step < win_len) {
            if (s.dspark_mode != 0u) {
                if (step < s.dspark_win_valid) {
                    kv_base = win_kv; kv_sc = win_scales; slot = step;
                } else {
                    kv_base = comp_kv; kv_sc = comp_scales; slot = step - s.dspark_win_valid; km = 0u;
                }
            } else {
                uint p = win_start + step;
                if (s.pad0 != 0u && p >= s.base_pos) {
                    kv_base = reinterpret_cast<device const uchar *>(new_win_kv);
                    kv_sc = win_scales;
                    slot = p - s.base_pos;
                    km = 0u;
                } else {
                    kv_base = win_kv; kv_sc = win_scales; slot = p % s.window_size;
                }
            }
        } else {
            uint ci = step - win_len;
            int idx_v = use_idx ? comp_idxs[ulong(tok) * s.idx_topk + ci] : int(ci);
            if (idx_v < 0) continue;
            kv_base = comp_kv; kv_sc = comp_scales; slot = ulong(idx_v);
        }
        float part = 0.0f;
        for (uint d = lane; d < hd; d += 32u) {
            part = fma(q_ptr[d], ds_read_kv_elem(kv_base, kv_sc, slot, d, hd, km), part);
        }
        float sc = simd_sum(part) * scale;
        float m_new = max(m_val, sc);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
        float w = exp(sc - m_new);
        for (uint d = lane; d < hd; d += 32u) {
            float kv_v = ds_read_kv_elem(kv_base, kv_sc, slot, d, hd, km);
            tg_o_gen[sg][d] = tg_o_gen[sg][d] * alpha + w * kv_v;
        }
        l_val = l_val * alpha + w;
        m_val = m_new;
    }
    if (lane == 0u) { tg_m[sg] = m_val; tg_l[sg] = l_val; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float out_g[512];
    float gm = tg_m[0];
    for (uint k = 1u; k < 8u; ++k) gm = max(gm, tg_m[k]);
    float gl = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        if (tg_l[k] > 0.0f) gl += tg_l[k] * exp(tg_m[k] - gm);
    }
    for (uint d = tid; d < hd; d += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            if (tg_l[k] > 0.0f) acc += tg_o_gen[k][d] * exp(tg_m[k] - gm);
        }
        out_g[d] = acc / gl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_rd = s.rope_dim >> 1;
    if (tid < half_rd) {
        float theta = float(pos) * inv_freq[tid];
        float c = cos(theta), sn = sin(theta);
        uint idx = (hd - s.rope_dim) + tid * 2u;
        float a = out_g[idx], b = out_g[idx + 1u];
        out_g[idx]      =  a * c + b * sn;
        out_g[idx + 1u] = -a * sn + b * c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *dst = o_buf + (ulong(tok) * s.n_heads + head) * hd;
    bool bad = false;
    for (uint d = tid; d < hd; d += 256u) {
        float v = out_g[d];
        bad |= !isfinite(v);
        dst[d] = v;
    }
    if (simd_any(bad) && lane == 0u) {
        atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
    }
}

// ---------------------------------------------------------------------------
// Grouped Low-Rank Output Projection wo_a:
//   o:    [count, o_groups, group_in]
//   wo_a: [o_groups * o_lora_rank, group_in] (BF16 or F32)
//   out:  [count, o_groups * o_lora_rank]
// Fast decode/verify 4-row/SIMD kernel for BF16 when group_in % 128 == 0!
// Grid: (ceil(total_rows / 4), count, 1), TG: (32, 1, 1) (fast) or (total_rows, count, 1) (general).
// ---------------------------------------------------------------------------
struct DsWoAShape {
    uint o_groups, o_lora_rank, group_in, count, fmt, pad0; // fmt: 0=F32, 2=BF16
};

// Fast decode/verify 4-SIMD/TG (16 rows/TG, 4 rows/SIMD, 2x unrolled 16B loads!) for BF16 wo_a!
// Grid: (ceil(total_rows / 16), count, 1), TG: (128, 1, 1).
kernel void ds_wo_a_grouped_bf16_r4(constant DsWoAShape &s [[buffer(0)]],
                                    device const float *o_in [[buffer(1)]],
                                    device const ushort *wo_a [[buffer(2)]],
                                    device float *y_out [[buffer(3)]],
                                    device const uint *stop [[buffer(4)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint row0 = (group.x * 4u + sg) * 4u;
    uint tok = group.y;
    uint total_rows = s.o_groups * s.o_lora_rank;
    if (row0 >= total_rows || tok >= s.count) return;
    uint g = row0 / s.o_lora_rank;
    uint gin = s.group_in;
    uint gin4 = gin >> 2;
    auto x4 = reinterpret_cast<device const float4 *>(
        o_in + (ulong(tok) * s.o_groups + g) * gin);
    auto w0 = reinterpret_cast<device const ushort4 *>(wo_a + ulong(row0 + 0u) * gin);
    auto w1 = reinterpret_cast<device const ushort4 *>(wo_a + ulong(row0 + 1u) * gin);
    auto w2 = reinterpret_cast<device const ushort4 *>(wo_a + ulong(row0 + 2u) * gin);
    auto w3 = reinterpret_cast<device const ushort4 *>(wo_a + ulong(row0 + 3u) * gin);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint c4 = lane;
    for (; c4 + 32u < gin4; c4 += 64u) {
        float4 xa = x4[c4];
        float4 xb = x4[c4 + 32u];
#if __METAL_VERSION__ >= 310
        a0 += dot(float4(as_type<bfloat4>(w0[c4])), xa) + dot(float4(as_type<bfloat4>(w0[c4 + 32u])), xb);
        a1 += dot(float4(as_type<bfloat4>(w1[c4])), xa) + dot(float4(as_type<bfloat4>(w1[c4 + 32u])), xb);
        a2 += dot(float4(as_type<bfloat4>(w2[c4])), xa) + dot(float4(as_type<bfloat4>(w2[c4 + 32u])), xb);
        a3 += dot(float4(as_type<bfloat4>(w3[c4])), xa) + dot(float4(as_type<bfloat4>(w3[c4 + 32u])), xb);
#else
        ushort4 b0a = w0[c4], b1a = w1[c4], b2a = w2[c4], b3a = w3[c4];
        ushort4 b0b = w0[c4 + 32u], b1b = w1[c4 + 32u], b2b = w2[c4 + 32u], b3b = w3[c4 + 32u];
        a0 += dot(float4(unpack_bf16_1(b0a.x), unpack_bf16_1(b0a.y), unpack_bf16_1(b0a.z), unpack_bf16_1(b0a.w)), xa)
            + dot(float4(unpack_bf16_1(b0b.x), unpack_bf16_1(b0b.y), unpack_bf16_1(b0b.z), unpack_bf16_1(b0b.w)), xb);
        a1 += dot(float4(unpack_bf16_1(b1a.x), unpack_bf16_1(b1a.y), unpack_bf16_1(b1a.z), unpack_bf16_1(b1a.w)), xa)
            + dot(float4(unpack_bf16_1(b1b.x), unpack_bf16_1(b1b.y), unpack_bf16_1(b1b.z), unpack_bf16_1(b1b.w)), xb);
        a2 += dot(float4(unpack_bf16_1(b2a.x), unpack_bf16_1(b2a.y), unpack_bf16_1(b2a.z), unpack_bf16_1(b2a.w)), xa)
            + dot(float4(unpack_bf16_1(b2b.x), unpack_bf16_1(b2b.y), unpack_bf16_1(b2b.z), unpack_bf16_1(b2b.w)), xb);
        a3 += dot(float4(unpack_bf16_1(b3a.x), unpack_bf16_1(b3a.y), unpack_bf16_1(b3a.z), unpack_bf16_1(b3a.w)), xa)
            + dot(float4(unpack_bf16_1(b3b.x), unpack_bf16_1(b3b.y), unpack_bf16_1(b3b.z), unpack_bf16_1(b3b.w)), xb);
#endif
    }
    if (c4 < gin4) {
        float4 xv = x4[c4];
#if __METAL_VERSION__ >= 310
        a0 += dot(float4(as_type<bfloat4>(w0[c4])), xv);
        a1 += dot(float4(as_type<bfloat4>(w1[c4])), xv);
        a2 += dot(float4(as_type<bfloat4>(w2[c4])), xv);
        a3 += dot(float4(as_type<bfloat4>(w3[c4])), xv);
#else
        ushort4 b0 = w0[c4], b1 = w1[c4], b2 = w2[c4], b3 = w3[c4];
        a0 += dot(float4(unpack_bf16_1(b0.x), unpack_bf16_1(b0.y), unpack_bf16_1(b0.z), unpack_bf16_1(b0.w)), xv);
        a1 += dot(float4(unpack_bf16_1(b1.x), unpack_bf16_1(b1.y), unpack_bf16_1(b1.z), unpack_bf16_1(b1.w)), xv);
        a2 += dot(float4(unpack_bf16_1(b2.x), unpack_bf16_1(b2.y), unpack_bf16_1(b2.z), unpack_bf16_1(b2.w)), xv);
        a3 += dot(float4(unpack_bf16_1(b3.x), unpack_bf16_1(b3.y), unpack_bf16_1(b3.z), unpack_bf16_1(b3.w)), xv);
#endif
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0u) {
        device float *dst = y_out + ulong(tok) * total_rows + row0;
        dst[0] = a0; dst[1] = a1; dst[2] = a2; dst[3] = a3;
    }
}

// Batched BF16 Grouped wo_a (up to 8 tokens/TG, 16 rows/TG, reads 67 MB wo_a ONCE!)
// Eliminates Mx redundant reads at verify M=2..8 AND avoids 24 group_slice dispatches!
// Grid: (ceil(total_rows / 16), ceil(count / 8), 1), TG: (128, 1, 1).
kernel void ds_wo_a_grouped_bf16_batched(constant DsWoAShape &s [[buffer(0)]],
                                         device const float *o_in [[buffer(1)]],
                                         device const ushort *wo_a [[buffer(2)]],
                                         device float *y_out [[buffer(3)]],
                                         device const uint *stop [[buffer(4)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint row0 = (group.x * 4u + sg) * 4u;
    uint tok0 = group.y * 8u;
    uint total_rows = s.o_groups * s.o_lora_rank;
    if (row0 >= total_rows || tok0 >= s.count) return;
    uint n_tok = min(8u, s.count - tok0);
    uint g = row0 / s.o_lora_rank;
    uint gin = s.group_in;
    uint gin4 = gin >> 2;
    ulong tok_stride4 = (ulong(s.o_groups) * gin) >> 2;
    auto x4_base = reinterpret_cast<device const float4 *>(
        o_in + (ulong(tok0) * s.o_groups + g) * gin);
    auto w0 = reinterpret_cast<device const ushort4 *>(wo_a + ulong(row0 + 0u) * gin);
    auto w1 = reinterpret_cast<device const ushort4 *>(wo_a + ulong(row0 + 1u) * gin);
    auto w2 = reinterpret_cast<device const ushort4 *>(wo_a + ulong(row0 + 2u) * gin);
    auto w3 = reinterpret_cast<device const ushort4 *>(wo_a + ulong(row0 + 3u) * gin);

    float acc[8][4] = {};
    for (uint c4 = lane; c4 < gin4; c4 += 32u) {
#if __METAL_VERSION__ >= 310
        float4 v0 = float4(as_type<bfloat4>(w0[c4]));
        float4 v1 = float4(as_type<bfloat4>(w1[c4]));
        float4 v2 = float4(as_type<bfloat4>(w2[c4]));
        float4 v3 = float4(as_type<bfloat4>(w3[c4]));
#else
        ushort4 b0 = w0[c4], b1 = w1[c4], b2 = w2[c4], b3 = w3[c4];
        float4 v0 = float4(unpack_bf16_1(b0.x), unpack_bf16_1(b0.y), unpack_bf16_1(b0.z), unpack_bf16_1(b0.w));
        float4 v1 = float4(unpack_bf16_1(b1.x), unpack_bf16_1(b1.y), unpack_bf16_1(b1.z), unpack_bf16_1(b1.w));
        float4 v2 = float4(unpack_bf16_1(b2.x), unpack_bf16_1(b2.y), unpack_bf16_1(b2.z), unpack_bf16_1(b2.w));
        float4 v3 = float4(unpack_bf16_1(b3.x), unpack_bf16_1(b3.y), unpack_bf16_1(b3.z), unpack_bf16_1(b3.w));
#endif
        for (uint t = 0u; t < n_tok; ++t) {
            float4 xv = x4_base[ulong(t) * tok_stride4 + c4];
            acc[t][0] += dot(v0, xv);
            acc[t][1] += dot(v1, xv);
            acc[t][2] += dot(v2, xv);
            acc[t][3] += dot(v3, xv);
        }
    }
    for (uint t = 0u; t < n_tok; ++t) {
        float r0 = simd_sum(acc[t][0]);
        float r1 = simd_sum(acc[t][1]);
        float r2 = simd_sum(acc[t][2]);
        float r3 = simd_sum(acc[t][3]);
        if (lane == 0u) {
            device float *dst = y_out + ulong(tok0 + t) * total_rows + row0;
            dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
        }
    }
}

kernel void ds_wo_a_grouped_gen(constant DsWoAShape &s [[buffer(0)]],
                                device const float *o_in [[buffer(1)]],
                                device const uchar *wo_a [[buffer(2)]],
                                device float *y_out [[buffer(3)]],
                                device const uint *stop [[buffer(4)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint row = group.x;
    uint tok = group.y;
    uint total_rows = s.o_groups * s.o_lora_rank;
    if (row >= total_rows || tok >= s.count) return;
    uint g = row / s.o_lora_rank;
    uint gin = s.group_in;
    device const float *xr = o_in + (ulong(tok) * s.o_groups + g) * gin;
    float sum = 0.0f;
    if (s.fmt == 0u) {
        device const float *wr = reinterpret_cast<device const float *>(wo_a) + ulong(row) * gin;
        for (uint i = lane; i < gin; i += 32u) sum = fma(xr[i], wr[i], sum);
    } else if (s.fmt == 2u) {
        device const ushort *wr = reinterpret_cast<device const ushort *>(wo_a) + ulong(row) * gin;
        for (uint i = lane; i < gin; i += 32u) sum = fma(xr[i], unpack_bf16_1(wr[i]), sum);
    } else {
        device const half *wr = reinterpret_cast<device const half *>(wo_a) + ulong(row) * gin;
        for (uint i = lane; i < gin; i += 32u) sum = fma(xr[i], float(wr[i]), sum);
    }
    sum = simd_sum(sum);
    if (lane == 0u) y_out[ulong(tok) * total_rows + row] = sum;
}

// ---------------------------------------------------------------------------
// Clamped SwiGLU & Vector Add
// ---------------------------------------------------------------------------
struct DsSwiGluShape {
    uint count_elems;
    float limit;
};

kernel void ds_clamped_swiglu(constant DsSwiGluShape &s [[buffer(0)]],
                              device const float *gate [[buffer(1)]],
                              device const float *up [[buffer(2)]],
                              device float *out [[buffer(3)]],
                              device const uint *stop [[buffer(4)]],
                              uint i [[thread_position_in_grid]]) {
    if (*stop || i >= s.count_elems) return;
    out[i] = ds_clamped_swiglu_val(gate[i], up[i], s.limit);
}

kernel void ds_vec_add(constant uint &n [[buffer(0)]],
                       device float *dst [[buffer(1)]],
                       device const float *src [[buffer(2)]],
                       device const uint *stop [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (*stop || i >= n) return;
    dst[i] += src[i];
}

// Gather/scatter group slice `g` between [count, o_groups, width] and contiguous [count, width]
// so batched prefill (count >= 8) runs full Metal 4.1 NAX on every wo_a group!
struct DsGroupSliceShape {
    uint count, o_groups, width, g, to_contig, pad0;
};

kernel void ds_group_slice(constant DsGroupSliceShape &s [[buffer(0)]],
                           device float *interleaved [[buffer(1)]],
                           device float *contig [[buffer(2)]],
                           device const uint *stop [[buffer(3)]],
                           uint3 pos [[thread_position_in_grid]]) {
    if (*stop) return;
    uint c = pos.x;
    uint tok = pos.y;
    uint gi = (s.pad0 != 0u) ? pos.z : 0u;
    if (s.pad0 != 0u && gi >= s.pad0) return;
    uint g = s.g + gi;
    if (c >= s.width || tok >= s.count || g >= s.o_groups) return;
    ulong i_idx = (ulong(tok) * s.o_groups + g) * s.width + c;
    ulong c_idx = (s.pad0 != 0u)
        ? ((ulong(gi) * s.count + tok) * s.width + c)
        : (ulong(tok) * s.width + c);
    if (s.to_contig != 0u) contig[c_idx] = interleaved[i_idx];
    else interleaved[i_idx] = contig[c_idx];
}

// Copy compressor snapshot slot (keep - 1) back into compressor state_buf on speculative rollback!
struct DsCompRestoreShape {
    uint floats_per_snap, snap_idx, pad0, pad1;
};

kernel void ds_comp_restore(constant DsCompRestoreShape &s [[buffer(0)]],
                            device float *state_buf [[buffer(1)]],
                            device const float *snap_buf [[buffer(2)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= s.floats_per_snap) return;
    state_buf[i] = snap_buf[ulong(s.snap_idx) * s.floats_per_snap + i];
}

// ---------------------------------------------------------------------------
// DeepSeek MoE Router + Indirect 3-Plane [w1, w3, w2] Expert Execution
// Supports:
//   score_func: 0 = sqrtsoftplus (V4.1), 1 = sigmoid (V3/V3.2), 2 = softmax
//   grouped top-k: n_group > 1 && topk_group < n_group (DeepSeek-V3)
//   expert_kind: 0 = 3-bit affine g64 BF16 (V4.1 backbone)
//                1 = MXFP4 g32 UE8M0 (V4.1 MTP)
//                2 = 4-bit affine g64 BF16 (V3 MLX 4-bit)
//                3 = 8-bit affine g64 BF16 (V3 MLX 8-bit)
//                4 = BF16 dense (synthetic tests / unquantized)
// ---------------------------------------------------------------------------
struct DsExpertPlane3 {
    device const uint *w1;
    device const uint *w3;
    device const uint *w2;
};

struct DsMoeShape {
    uint experts, top_k, hidden, inter;
    uint count, bias_off, has_bias, layer_id;
    uint score_func, norm_topk, n_group, topk_group;
    uint expert_kind, add_shared, filter_mode, pad1; // filter_mode: 0=all, 1=hits-only, 2=misses-only (add into mixture)
    float route_scale, swiglu_limit;
};

// Grid: (count, 1, 1), TG: (256, 1, 1) — handles up to 512 experts (2 per thread)!
kernel void ds_moe_select(constant DsMoeShape &s [[buffer(0)]],
                          device const float *logits [[buffer(1)]],
                          device const float *aux [[buffer(2)]],
                          device const DsExpertPlane3 *table [[buffer(3)]],
                          device uint *ids [[buffer(4)]],
                          device float *weights [[buffer(5)]],
                          device DsExpertPlane3 *selected [[buffer(6)]],
                          device atomic_uint *status [[buffer(7)]],
                          device atomic_uint *stop [[buffer(8)]],
                          uint tok [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    uint cur_stop = atomic_load_explicit(stop, memory_order_relaxed);
    if (cur_stop != 0u && cur_stop < s.layer_id) {
        if (tid == 0u) atomic_fetch_or_explicit(status, 2u, memory_order_relaxed);
        return;
    }
    if (tok >= s.count) return;

    // Fast miss-resolution path after overlap_hits: previously-HIT slots (w1 != nullptr)
    // become nullptr (already accumulated), previously-MISS slots resolve from updated table!
    if (s.filter_mode == 2u) {
        if (tid < s.top_k) {
            ulong slot = ulong(tok) * s.top_k + tid;
            if (selected[slot].w1 != nullptr) {
                selected[slot] = {nullptr, nullptr, nullptr};
            } else {
                uint eid = ids[slot];
                DsExpertPlane3 pl = table[eid];
                if (pl.w1 == nullptr || pl.w3 == nullptr || pl.w2 == nullptr) {
                    atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
                    atomic_store_explicit(stop, s.layer_id, memory_order_relaxed);
                    selected[slot] = {nullptr, nullptr, nullptr};
                } else {
                    selected[slot] = pl;
                }
            }
        }
        return;
    }
    threadgroup float tg_scores[512];
    threadgroup float tg_sel[512];
    threadgroup float tg_part[8];
    threadgroup uint sg_ids[8];
    threadgroup uint chosen_id[16];
    threadgroup float chosen_prob[16];
    threadgroup uint tg_bad;

    if (tid == 0u) tg_bad = 0u;
    device const float *row = logits + ulong(tok) * s.experts;
    device const float *bias = (s.has_bias != 0u) ? (aux + s.bias_off) : nullptr;

    // 1. Compute scores (handling softmax max/sum if score_func == 2)
    float local_max = -INFINITY;
    for (uint e = tid; e < s.experts; e += 256u) {
        float lv = row[e];
        if (!isfinite(lv)) tg_bad = 1u;
        local_max = max(local_max, lv);
    }
    if (s.score_func == 2u) {
        float sgm = simd_max(local_max);
        if (lane == 0u) tg_part[sg] = sgm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gm = tg_part[0];
        for (uint k = 1u; k < 8u; ++k) gm = max(gm, tg_part[k]);
        float lsum = 0.0f;
        for (uint e = tid; e < s.experts; e += 256u) {
            float ev = exp(row[e] - gm);
            tg_scores[e] = ev;
            lsum += ev;
        }
        float sgs = simd_sum(lsum);
        if (lane == 0u) tg_part[sg] = sgs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gs = 0.0f;
        for (uint k = 0u; k < 8u; ++k) gs += tg_part[k];
        float inv_gs = 1.0f / gs;
        for (uint e = tid; e < s.experts; e += 256u) {
            float p = tg_scores[e] * inv_gs;
            tg_scores[e] = p;
            tg_sel[e] = (bias != nullptr) ? (p + bias[e]) : p;
        }
    } else {
        for (uint e = tid; e < s.experts; e += 256u) {
            float lv = row[e];
            float p = (s.score_func == 0u) ? sqrt(ds_softplus(lv)) : ds_sigmoid(lv);
            tg_scores[e] = p;
            tg_sel[e] = (bias != nullptr) ? (p + bias[e]) : p;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_bad != 0u) {
        if (tid == 0u) {
            atomic_fetch_or_explicit(status, 4u, memory_order_relaxed);
            atomic_store_explicit(stop, s.layer_id, memory_order_relaxed);
        }
        return;
    }

    // 2. Optional DeepSeek-V3 grouped top-k mask (n_group > 1 && topk_group < n_group)
    if (s.n_group > 1u && s.topk_group < s.n_group && tid == 0u) {
        uint per_g = s.experts / s.n_group;
        float gscore[64];
        bool gkeep[64];
        for (uint g = 0u; g < s.n_group; ++g) {
            float m1 = -INFINITY, m2 = -INFINITY;
            for (uint j = 0u; j < per_g; ++j) {
                float v = tg_sel[g * per_g + j];
                if (v > m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
            }
            gscore[g] = (per_g >= 2u) ? (m1 + m2) : m1;
            gkeep[g] = false;
        }
        for (uint r = 0u; r < s.topk_group; ++r) {
            float best = -INFINITY;
            uint bi = 0u;
            for (uint g = 0u; g < s.n_group; ++g) {
                if (!gkeep[g] && gscore[g] > best) { best = gscore[g]; bi = g; }
            }
            gkeep[bi] = true;
        }
        for (uint g = 0u; g < s.n_group; ++g) {
            if (!gkeep[g]) {
                for (uint j = 0u; j < per_g; ++j) tg_sel[g * per_g + j] = -INFINITY;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Exact top_k with lowest-ID tie-break (parallel 8-SIMD reduction per rank!)
    for (uint r = 0u; r < s.top_k; ++r) {
        float best = -INFINITY;
        uint bid = s.experts;
        for (uint e = tid; e < s.experts; e += 256u) {
            float v = tg_sel[e];
            if (v > best || (v == best && e < bid)) { best = v; bid = e; }
        }
        float sgm = simd_max(best);
        uint sgid = simd_min((best == sgm) ? bid : s.experts);
        if (lane == 0u) {
            tg_part[sg] = sgm;
            sg_ids[sg] = sgid;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gm = tg_part[0];
            uint gid = sg_ids[0];
            for (uint k = 1u; k < 8u; ++k) {
                if (tg_part[k] > gm || (tg_part[k] == gm && sg_ids[k] < gid)) {
                    gm = tg_part[k];
                    gid = sg_ids[k];
                }
            }
            chosen_id[r] = gid;
            chosen_prob[r] = tg_scores[gid];
            tg_sel[gid] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Normalize weights & resolve table pointers
    if (tid == 0u) {
        float mass = 0.0f;
        for (uint r = 0u; r < s.top_k; ++r) mass += chosen_prob[r];
        float denom = (s.norm_topk != 0u && s.top_k > 1u) ? (mass + 1e-20f) : 1.0f;
        ulong base = ulong(tok) * s.top_k;
        for (uint r = 0u; r < s.top_k; ++r) {
            uint eid = chosen_id[r];
            ids[base + r] = eid;
            weights[base + r] = (chosen_prob[r] / denom) * s.route_scale;
            DsExpertPlane3 pl = table[eid];
            if (pl.w1 == nullptr || pl.w3 == nullptr || pl.w2 == nullptr) {
                atomic_fetch_or_explicit(status, 1u, memory_order_relaxed);
                atomic_store_explicit(stop, s.layer_id, memory_order_relaxed);
                selected[base + r] = {nullptr, nullptr, nullptr};
            } else {
                selected[base + r] = pl;
            }
        }
    }
}

// Pure router top-k kernel for single-pass layer-by-layer prefill (no miss table/stop!)
// Grid: (count, 1, 1), TG: (256, 1, 1).
kernel void ds_moe_select_only(constant DsMoeShape &s [[buffer(0)]],
                               device const float *logits [[buffer(1)]],
                               device const float *aux [[buffer(2)]],
                               device uint *ids [[buffer(3)]],
                               device float *weights [[buffer(4)]],
                               device atomic_uint *invalid [[buffer(5)]],
                               uint tok [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    if (tok >= s.count) return;
    threadgroup float tg_scores[512];
    threadgroup float tg_sel[512];
    threadgroup float tg_part[8];
    threadgroup uint sg_ids[8];
    threadgroup uint chosen_id[16];
    threadgroup float chosen_prob[16];
    threadgroup uint tg_bad;

    if (tid == 0u) tg_bad = 0u;
    device const float *row = logits + ulong(tok) * s.experts;
    device const float *bias = (s.has_bias != 0u) ? (aux + s.bias_off) : nullptr;

    float local_max = -INFINITY;
    for (uint e = tid; e < s.experts; e += 256u) {
        float lv = row[e];
        if (!isfinite(lv)) tg_bad = 1u;
        local_max = max(local_max, lv);
    }
    if (s.score_func == 2u) {
        float sgm = simd_max(local_max);
        if (lane == 0u) tg_part[sg] = sgm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gm = tg_part[0];
        for (uint k = 1u; k < 8u; ++k) gm = max(gm, tg_part[k]);
        float lsum = 0.0f;
        for (uint e = tid; e < s.experts; e += 256u) {
            float ev = exp(row[e] - gm);
            tg_scores[e] = ev;
            lsum += ev;
        }
        float sgs = simd_sum(lsum);
        if (lane == 0u) tg_part[sg] = sgs;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gs = 0.0f;
        for (uint k = 0u; k < 8u; ++k) gs += tg_part[k];
        float inv_gs = 1.0f / gs;
        for (uint e = tid; e < s.experts; e += 256u) {
            float p = tg_scores[e] * inv_gs;
            tg_scores[e] = p;
            tg_sel[e] = (bias != nullptr) ? (p + bias[e]) : p;
        }
    } else {
        for (uint e = tid; e < s.experts; e += 256u) {
            float lv = row[e];
            float p = (s.score_func == 0u) ? sqrt(ds_softplus(lv)) : ds_sigmoid(lv);
            tg_scores[e] = p;
            tg_sel[e] = (bias != nullptr) ? (p + bias[e]) : p;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_bad != 0u) {
        if (tid == 0u) atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
        return;
    }
    for (uint r = 0u; r < s.top_k; ++r) {
        float best = -INFINITY;
        uint bid = s.experts;
        for (uint e = tid; e < s.experts; e += 256u) {
            float v = tg_sel[e];
            if (v > best || (v == best && e < bid)) { best = v; bid = e; }
        }
        float sgm = simd_max(best);
        uint sgid = simd_min((best == sgm) ? bid : s.experts);
        if (lane == 0u) { tg_part[sg] = sgm; sg_ids[sg] = sgid; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gm = tg_part[0];
            uint gid = sg_ids[0];
            for (uint k = 1u; k < 8u; ++k) {
                if (tg_part[k] > gm || (tg_part[k] == gm && sg_ids[k] < gid)) {
                    gm = tg_part[k]; gid = sg_ids[k];
                }
            }
            chosen_id[r] = gid;
            chosen_prob[r] = tg_scores[gid];
            tg_sel[gid] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float mass = 0.0f;
        for (uint r = 0u; r < s.top_k; ++r) mass += chosen_prob[r];
        float denom = (s.norm_topk != 0u && s.top_k > 1u) ? (mass + 1e-20f) : 1.0f;
        ulong base = ulong(tok) * s.top_k;
        for (uint r = 0u; r < s.top_k; ++r) {
            ids[base + r] = chosen_id[r];
            weights[base + r] = (chosen_prob[r] / denom) * s.route_scale;
        }
    }
}

// Bucket grouper for count > 1 (deduplicates expert weight reads across up to 8 tokens in verify & prefill!)
struct DsExpertGroup3 {
    DsExpertPlane3 plane;
    uint n; // 1..8 slots sharing this expert
    uint pad;
    uint slots[8];
};

kernel void ds_moe_group(constant DsMoeShape &s [[buffer(0)]],
                         device const uint *ids [[buffer(1)]],
                         device const DsExpertPlane3 *selected [[buffer(2)]],
                         device DsExpertGroup3 *groups [[buffer(3)]],
                         device uint *group_count [[buffer(4)]],
                         device const uint *stop [[buffer(5)]],
                         uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    threadgroup uchar b_cnt[512];
    threadgroup ushort b_gid[512];
    for (uint i = lane; i < 512u; i += 32u) b_cnt[i] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint total_slots = s.count * s.top_k;
        uint ng = 0u;
        for (uint slot = 0u; slot < total_slots; ++slot) {
            if (selected[slot].w1 == nullptr) continue;
            uint eid = ids[slot];
            uchar cnt = b_cnt[eid];
            if (cnt == 0u || cnt == 8u) {
                uint g = ng++;
                b_gid[eid] = ushort(g);
                b_cnt[eid] = 1u;
                groups[g].plane = selected[slot];
                groups[g].n = 1u;
                groups[g].pad = 0u;
                groups[g].slots[0] = slot;
            } else {
                uint g = b_gid[eid];
                groups[g].slots[cnt] = slot;
                groups[g].n = uint(cnt) + 1u;
                b_cnt[eid] = cnt + 1u;
            }
        }
        *group_count = ng;
    }
}

// Helper: 3-bit affine g64 BF16 row descriptor from slabbed expert buffer
inline Seq3Row ds_u3_row(device const uint *base, uint row, uint cols, uint rows) {
    ulong w_words = ulong(rows) * ((cols >> 5) * 3u);
    ulong p_count = ulong(rows) * (cols >> 6);
    auto scales = reinterpret_cast<device const ushort *>(base + w_words);
    return seq3_row(base, scales, scales + p_count, cols, row);
}

// General dot product for any expert_kind (0=u3, 1=mxfp4, 2=u4, 3=u8, 4=bf16)
inline float ds_expert_dot_gen(device const uint *base, device const float *x,
                               uint row, uint cols, uint rows, uint kind, uint lane) {
    float acc = 0.0f;
    if (kind == 0u) {
        // 3-bit affine g64 BF16 (contiguous [weight | scales | biases] matching ExpertCache)
        ulong w_bytes = ulong(rows) * ((ulong(cols) * 3ul) >> 3);
        ulong p_bytes = ulong(rows) * (cols >> 6) * 2ul;
        ulong s_off = w_bytes;
        ulong b_off = w_bytes + p_bytes;
        device const uchar *wb = reinterpret_cast<device const uchar *>(base) + ulong(row) * ((ulong(cols) * 3ul) >> 3);
        device const ushort *sb = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(base) + s_off) + ulong(row) * (cols >> 6);
        device const ushort *bb = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(base) + b_off) + ulong(row) * (cols >> 6);
        uint w_stride = (cols * 3u) >> 3;
        for (uint col = lane; col < cols; col += 32u) {
            uint bit = col * 3u;
            uint pos = bit >> 3;
            uint pair = uint(wb[pos]) | ((pos + 1u < w_stride) ? (uint(wb[pos + 1u]) << 8) : 0u);
            uint code = (pair >> (bit & 7u)) & 7u;
            uint g = col >> 6;
            acc = fma(fma(float(code), unpack_bf16_1(sb[g]), unpack_bf16_1(bb[g])), x[col], acc);
        }
    } else if (kind == 1u) {
        // MXFP4 g32 UE8M0
        uint w_stride = cols >> 3;
        uint s_stride = cols >> 5;
        device const uint *wr = base + ulong(row) * w_stride;
        device const uchar *sr = reinterpret_cast<device const uchar *>(base + ulong(rows) * w_stride) + ulong(row) * s_stride;
        auto x4 = reinterpret_cast<device const float4 *>(x);
        for (uint wi = lane; wi < w_stride; wi += 32u) {
            uint pk = wr[wi];
            float sc = quant_ue8m0_to_float(sr[wi >> 2]);
            uint xoff4 = wi * 2u;
            float d = dot(float4(quant_decode_fp4_u16(ushort(pk))), x4[xoff4])
                    + dot(float4(quant_decode_fp4_u16(ushort(pk >> 16))), x4[xoff4 + 1u]);
            acc = fma(d, sc, acc);
        }
    } else if (kind == 2u) {
        // 4-bit affine g64 BF16 (contiguous [weight | scales | biases] matching ExpertCache)
        uint w_stride = cols >> 3;
        uint p_stride = cols >> 6;
        ulong w_bytes = ulong(rows) * w_stride * 4ul;
        ulong p_bytes = ulong(rows) * p_stride * 2ul;
        ulong s_off = w_bytes;
        ulong b_off = w_bytes + p_bytes;
        device const uint *wr = base + ulong(row) * w_stride;
        device const ushort *sb = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(base) + s_off) + ulong(row) * p_stride;
        device const ushort *bb = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(base) + b_off) + ulong(row) * p_stride;
        auto x4 = reinterpret_cast<device const float4 *>(x);
        for (uint wi = lane; wi < w_stride; wi += 32u) {
            uint pk = wr[wi];
            uint g = wi >> 3;
            float sc = unpack_bf16_1(sb[g]);
            float bi = unpack_bf16_1(bb[g]);
            float4 lo = fma(float4(pk & 15u, (pk >> 4) & 15u, (pk >> 8) & 15u, (pk >> 12) & 15u), sc, bi);
            float4 hi = fma(float4((pk >> 16) & 15u, (pk >> 20) & 15u, (pk >> 24) & 15u, (pk >> 28) & 15u), sc, bi);
            acc += dot(lo, x4[wi * 2u]) + dot(hi, x4[wi * 2u + 1u]);
        }
    } else if (kind == 3u) {
        // 8-bit affine g64 BF16 (contiguous [weight | scales | biases] matching ExpertCache)
        uint w_stride = cols >> 2;
        uint p_stride = cols >> 6;
        ulong w_bytes = ulong(rows) * cols;
        ulong p_bytes = ulong(rows) * p_stride * 2ul;
        ulong s_off = w_bytes;
        ulong b_off = w_bytes + p_bytes;
        device const uint *wr = base + ulong(row) * w_stride;
        device const ushort *sb = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(base) + s_off) + ulong(row) * p_stride;
        device const ushort *bb = reinterpret_cast<device const ushort *>(reinterpret_cast<device const uchar *>(base) + b_off) + ulong(row) * p_stride;
        auto x4 = reinterpret_cast<device const float4 *>(x);
        for (uint wi = lane; wi < w_stride; wi += 32u) {
            uint pk = wr[wi];
            uint g = wi >> 4;
            float sc = unpack_bf16_1(sb[g]);
            float bi = unpack_bf16_1(bb[g]);
            float4 wv = fma(float4(as_type<uchar4>(pk)), sc, bi);
            acc += dot(wv, x4[wi]);
        }
    } else {
        // BF16 dense
        device const ushort *wr = reinterpret_cast<device const ushort *>(base) + ulong(row) * cols;
        for (uint col = lane; col < cols; col += 32u) {
            acc = fma(unpack_bf16_1(wr[col]), x[col], acc);
        }
    }
    return simd_sum(acc);
}

// ---------------------------------------------------------------------------
// FUSED 3-bit Affine w1 + w3 + Clamped SwiGLU (count == 1 decode fast path!)
// Each SIMD owns 2 rows of BOTH w1 and w3 (4 Seq3Rows total), reading x ONCE!
// Grid: (ceil(inter / 2), count * top_k, 1), TG: (32, 1, 1).
// ---------------------------------------------------------------------------
kernel void ds_moe_w13_swiglu_u3(constant DsMoeShape &s [[buffer(0)]],
                                 device const DsExpertPlane3 *selected [[buffer(1)]],
                                 device const float *x_in [[buffer(2)]],
                                 device float *hidden [[buffer(3)]],
                                 device const uint *stop [[buffer(4)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint row = group.x * 2u;
    uint slot = group.y;
    if (row >= s.inter || slot >= s.count * s.top_k) return;
    uint tok = slot / s.top_k;
    device const float *xt = x_in + ulong(tok) * s.hidden;
    device const uint *w1 = selected[slot].w1;
    device const uint *w3 = selected[slot].w3;
    if (w1 == nullptr || w3 == nullptr) return;
    if ((s.hidden & 255u) == 0u && row + 1u < s.inter) {
        Seq3Row tile[4] = {
            ds_u3_row(w1, row + 0u, s.hidden, s.inter),
            ds_u3_row(w1, row + 1u, s.hidden, s.inter),
            ds_u3_row(w3, row + 0u, s.hidden, s.inter),
            ds_u3_row(w3, row + 1u, s.hidden, s.inter),
        };
        float sum[1][4] = {};
        if ((s.hidden & 511u) == 0u) {
            seq3_dot<4, 1, 2>(xt, tile, s.hidden, lane, sum);
        } else {
            seq3_dot<4, 1, 1>(xt, tile, s.hidden, lane, sum);
        }
        if (lane == 0u) {
            device float *dst = hidden + ulong(slot) * s.inter + row;
            dst[0] = ds_clamped_swiglu_val(sum[0][0], sum[0][2], s.swiglu_limit);
            dst[1] = ds_clamped_swiglu_val(sum[0][1], sum[0][3], s.swiglu_limit);
        }
    } else {
        for (uint r = 0u; r < 2u && row + r < s.inter; ++r) {
            float g = ds_expert_dot_gen(w1, xt, row + r, s.hidden, s.inter, 0u, lane);
            float u = ds_expert_dot_gen(w3, xt, row + r, s.hidden, s.inter, 0u, lane);
            if (lane == 0u) {
                hidden[ulong(slot) * s.inter + row + r] = ds_clamped_swiglu_val(g, u, s.swiglu_limit);
            }
        }
    }
}

// Grouped FUSED 3-bit Affine w1 + w3 + Clamped SwiGLU (count > 1 verify / prefill!)
template <uint N>
inline void ds_moe_w13_u3_grp_run(device const float *x_in, thread const Seq3Row (&tile)[4],
                                  thread const DsExpertGroup3 &grp, constant DsMoeShape &s,
                                  device float *hidden, uint row, uint lane) {
    uint inputs[N];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < N; ++i) inputs[i] = grp.slots[i] / s.top_k;
    float sum[N][4] = {};
    // Keep exact single-accumulator K-reduction order matching `ds_moe_w13_swiglu_u3`
    // so M=1 decode and M=2..8 verify produce bit-for-bit identical MoE activations!
    seq3_dot_at<4, N, 1>(x_in, inputs, tile, s.hidden, lane, sum);
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < N; ++i) {
            device float *dst = hidden + ulong(grp.slots[i]) * s.inter + row;
            dst[0] = ds_clamped_swiglu_val(sum[i][0], sum[i][2], s.swiglu_limit);
            dst[1] = ds_clamped_swiglu_val(sum[i][1], sum[i][3], s.swiglu_limit);
        }
    }
}

kernel void ds_moe_w13_swiglu_u3_grp(constant DsMoeShape &s [[buffer(0)]],
                                     device const DsExpertGroup3 *groups [[buffer(1)]],
                                     device const uint *group_count [[buffer(2)]],
                                     device const float *x_in [[buffer(3)]],
                                     device float *hidden [[buffer(4)]],
                                     device const uint *stop [[buffer(5)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint g = group.y;
    if (g >= *group_count) return;
    uint row = group.x * 2u;
    if (row >= s.inter) return;
    DsExpertGroup3 grp = groups[g];
    if ((s.hidden & 255u) == 0u && row + 1u < s.inter) {
        Seq3Row tile[4] = {
            ds_u3_row(grp.plane.w1, row + 0u, s.hidden, s.inter),
            ds_u3_row(grp.plane.w1, row + 1u, s.hidden, s.inter),
            ds_u3_row(grp.plane.w3, row + 0u, s.hidden, s.inter),
            ds_u3_row(grp.plane.w3, row + 1u, s.hidden, s.inter),
        };
        if (grp.n == 8u) ds_moe_w13_u3_grp_run<8>(x_in, tile, grp, s, hidden, row, lane);
        else if (grp.n == 7u) ds_moe_w13_u3_grp_run<7>(x_in, tile, grp, s, hidden, row, lane);
        else if (grp.n == 6u) ds_moe_w13_u3_grp_run<6>(x_in, tile, grp, s, hidden, row, lane);
        else if (grp.n == 5u) ds_moe_w13_u3_grp_run<5>(x_in, tile, grp, s, hidden, row, lane);
        else if (grp.n == 4u) ds_moe_w13_u3_grp_run<4>(x_in, tile, grp, s, hidden, row, lane);
        else if (grp.n == 3u) ds_moe_w13_u3_grp_run<3>(x_in, tile, grp, s, hidden, row, lane);
        else if (grp.n == 2u) ds_moe_w13_u3_grp_run<2>(x_in, tile, grp, s, hidden, row, lane);
        else ds_moe_w13_u3_grp_run<1>(x_in, tile, grp, s, hidden, row, lane);
    } else {
        for (uint i = 0u; i < grp.n; ++i) {
            uint slot = grp.slots[i];
            device const float *xt = x_in + ulong(slot / s.top_k) * s.hidden;
            for (uint r = 0u; r < 2u && row + r < s.inter; ++r) {
                float gv = ds_expert_dot_gen(grp.plane.w1, xt, row + r, s.hidden, s.inter, 0u, lane);
                float uv = ds_expert_dot_gen(grp.plane.w3, xt, row + r, s.hidden, s.inter, 0u, lane);
                if (lane == 0u) hidden[ulong(slot) * s.inter + row + r] = ds_clamped_swiglu_val(gv, uv, s.swiglu_limit);
            }
        }
    }
}

// FUSED 3-bit Affine w2 + Weighted Combine + Shared Expert Add (count == 1 decode!)
// 4 rows per TG (seq3_dot<4,1,1> halves hidden L1 reads & doubles register reuse!)
// Grid: (ceil(hidden / 4), count, 1), TG: (top_k * 32, 1, 1) -> SIMD `sg` owns rank `sg`!
kernel void ds_moe_w2_combine_u3(constant DsMoeShape &s [[buffer(0)]],
                                 device const DsExpertPlane3 *selected [[buffer(1)]],
                                 device const float *weights [[buffer(2)]],
                                 device const float *hidden [[buffer(3)]],
                                 device const float *shared_out [[buffer(4)]],
                                 device float *mixture [[buffer(5)]],
                                 device atomic_uint *invalid [[buffer(6)]],
                                 device const uint *stop [[buffer(7)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float p0[16], p1[16], p2[16], p3[16], tg_w[16];
    uint row = group.x * 4u;
    uint tok = group.y;
    if (row >= s.hidden || tok >= s.count || sg >= s.top_k) return;
    uint slot = tok * s.top_k + sg;
    device const uint *w2 = selected[slot].w2;
    device const float *ht = hidden + ulong(slot) * s.inter;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    if (w2 != nullptr) {
        if ((s.inter & 255u) == 0u && row + 3u < s.hidden) {
            Seq3Row tile[4] = {
                ds_u3_row(w2, row + 0u, s.inter, s.hidden),
                ds_u3_row(w2, row + 1u, s.inter, s.hidden),
                ds_u3_row(w2, row + 2u, s.inter, s.hidden),
                ds_u3_row(w2, row + 3u, s.inter, s.hidden),
            };
            float sum[1][4] = {};
            seq3_dot<4, 1, 1>(ht, tile, s.inter, lane, sum);
            r0 = sum[0][0]; r1 = sum[0][1]; r2 = sum[0][2]; r3 = sum[0][3];
        } else {
            r0 = ds_expert_dot_gen(w2, ht, row, s.inter, s.hidden, 0u, lane);
            if (row + 1u < s.hidden) r1 = ds_expert_dot_gen(w2, ht, row + 1u, s.inter, s.hidden, 0u, lane);
            if (row + 2u < s.hidden) r2 = ds_expert_dot_gen(w2, ht, row + 2u, s.inter, s.hidden, 0u, lane);
            if (row + 3u < s.hidden) r3 = ds_expert_dot_gen(w2, ht, row + 3u, s.inter, s.hidden, 0u, lane);
        }
    }
    if (lane == 0u) {
        p0[sg] = r0; p1[sg] = r1; p2[sg] = r2; p3[sg] = r3; tg_w[sg] = weights[slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u) {
        uint out_r = row + lane;
        if (out_r < s.hidden) {
            ulong idx = ulong(tok) * s.hidden + out_r;
            float total = (s.filter_mode == 2u)
                ? mixture[idx]
                : ((s.add_shared != 0u && shared_out != nullptr) ? shared_out[idx] : 0.0f);
            for (uint r = 0u; r < s.top_k; ++r) {
                float pv = (lane == 0u) ? p0[r] : (lane == 1u) ? p1[r] : (lane == 2u) ? p2[r] : p3[r];
                total = fma(pv, tg_w[r], total);
            }
            if (!isfinite(total)) {
                atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
            }
            mixture[idx] = total;
        }
    }
}

// Grouped 3-bit Affine w2 (count > 1 verify / prefill!)
template <uint N>
inline void ds_moe_w2_u3_grp_run(device const float *hidden, thread const Seq3Row (&tile)[4],
                                 thread const DsExpertGroup3 &grp, constant DsMoeShape &s,
                                 device float *slot_out, uint row, uint lane) {
    uint inputs[N];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < N; ++i) inputs[i] = grp.slots[i];
    float sum[N][4] = {};
    seq3_dot_at<4, N, 1>(hidden, inputs, tile, s.inter, lane, sum);
    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < N; ++i) {
            device float *dst = slot_out + ulong(grp.slots[i]) * s.hidden + row;
            dst[0] = sum[i][0]; dst[1] = sum[i][1]; dst[2] = sum[i][2]; dst[3] = sum[i][3];
        }
    }
}

kernel void ds_moe_w2_u3_grp(constant DsMoeShape &s [[buffer(0)]],
                             device const DsExpertGroup3 *groups [[buffer(1)]],
                             device const uint *group_count [[buffer(2)]],
                             device const float *hidden [[buffer(3)]],
                             device float *slot_out [[buffer(4)]],
                             device const uint *stop [[buffer(5)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint g = group.y;
    if (g >= *group_count) return;
    uint row = group.x * 4u;
    if (row >= s.hidden) return;
    DsExpertGroup3 grp = groups[g];
    if ((s.inter & 255u) == 0u && row + 3u < s.hidden) {
        Seq3Row tile[4] = {
            ds_u3_row(grp.plane.w2, row + 0u, s.inter, s.hidden),
            ds_u3_row(grp.plane.w2, row + 1u, s.inter, s.hidden),
            ds_u3_row(grp.plane.w2, row + 2u, s.inter, s.hidden),
            ds_u3_row(grp.plane.w2, row + 3u, s.inter, s.hidden),
        };
        if (grp.n == 8u) ds_moe_w2_u3_grp_run<8>(hidden, tile, grp, s, slot_out, row, lane);
        else if (grp.n == 7u) ds_moe_w2_u3_grp_run<7>(hidden, tile, grp, s, slot_out, row, lane);
        else if (grp.n == 6u) ds_moe_w2_u3_grp_run<6>(hidden, tile, grp, s, slot_out, row, lane);
        else if (grp.n == 5u) ds_moe_w2_u3_grp_run<5>(hidden, tile, grp, s, slot_out, row, lane);
        else if (grp.n == 4u) ds_moe_w2_u3_grp_run<4>(hidden, tile, grp, s, slot_out, row, lane);
        else if (grp.n == 3u) ds_moe_w2_u3_grp_run<3>(hidden, tile, grp, s, slot_out, row, lane);
        else if (grp.n == 2u) ds_moe_w2_u3_grp_run<2>(hidden, tile, grp, s, slot_out, row, lane);
        else ds_moe_w2_u3_grp_run<1>(hidden, tile, grp, s, slot_out, row, lane);
    } else {
        for (uint i = 0u; i < grp.n; ++i) {
            uint slot = grp.slots[i];
            device const float *ht = hidden + ulong(slot) * s.inter;
            for (uint r = 0u; r < 4u && row + r < s.hidden; ++r) {
                float v = ds_expert_dot_gen(grp.plane.w2, ht, row + r, s.inter, s.hidden, 0u, lane);
                if (lane == 0u) slot_out[ulong(slot) * s.hidden + row + r] = v;
            }
        }
    }
}

// Reduce grouped slot outputs + add shared_out (respects selected[slot].w1 != nullptr & filter_mode!)
kernel void ds_moe_reduce_add(constant DsMoeShape &s [[buffer(0)]],
                              device const float *slot_out [[buffer(1)]],
                              device const float *weights [[buffer(2)]],
                              device const float *shared_out [[buffer(3)]],
                              device float *mixture [[buffer(4)]],
                              device atomic_uint *invalid [[buffer(5)]],
                              device const uint *stop [[buffer(6)]],
                              device const DsExpertPlane3 *selected [[buffer(7)]],
                              uint2 pos [[thread_position_in_grid]]) {
    if (*stop) return;
    uint row = pos.x;
    uint tok = pos.y;
    if (row >= s.hidden || tok >= s.count) return;
    uint base_slot = tok * s.top_k;
    ulong idx = ulong(tok) * s.hidden + row;
    float total = (s.filter_mode == 2u)
        ? mixture[idx]
        : ((s.add_shared != 0u && shared_out != nullptr) ? shared_out[idx] : 0.0f);
    for (uint r = 0u; r < s.top_k; ++r) {
        if (s.filter_mode != 0u && selected[base_slot + r].w1 == nullptr) continue;
        total = fma(slot_out[ulong(base_slot + r) * s.hidden + row], weights[base_slot + r], total);
    }
    if (!isfinite(total)) atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
    mixture[idx] = total;
}

// ---------------------------------------------------------------------------
// FUSED MXFP4 (4-bit E2M1 + UE8M0 g32) w1 + w3 + Clamped SwiGLU & w2 Combine
// (Used by DeepSeek-V4.1's 3 native DSpark/MTP layers AND MXFP4 V3/V4 models!)
// Grid: (ceil(inter / 2), count * top_k, 1), TG: (32, 1, 1).
// ---------------------------------------------------------------------------
kernel void ds_moe_w13_swiglu_mxfp4(constant DsMoeShape &s [[buffer(0)]],
                                    device const DsExpertPlane3 *selected [[buffer(1)]],
                                    device const float *x_in [[buffer(2)]],
                                    device float *hidden [[buffer(3)]],
                                    device const uint *stop [[buffer(4)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint row = group.x * 2u;
    uint slot = group.y;
    if (row >= s.inter || slot >= s.count * s.top_k) return;
    uint tok = slot / s.top_k;
    device const float *xt = x_in + ulong(tok) * s.hidden;
    device const uint *w1_base = selected[slot].w1;
    device const uint *w3_base = selected[slot].w3;
    if (w1_base == nullptr || w3_base == nullptr) return;
    if ((s.hidden & 255u) == 0u && row + 1u < s.inter) {
        uint ws = s.hidden >> 3;
        uint ss = s.hidden >> 5;
        device const uint *g0 = w1_base + ulong(row) * ws;
        device const uchar *gs0 = reinterpret_cast<device const uchar *>(w1_base + ulong(s.inter) * ws) + ulong(row) * ss;
        device const uint *u0 = w3_base + ulong(row) * ws;
        device const uchar *us0 = reinterpret_cast<device const uchar *>(w3_base + ulong(s.inter) * ws) + ulong(row) * ss;
        auto x4 = reinterpret_cast<device const float4 *>(xt);
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        uint lg = lane >> 2;
        for (uint col = 0u; col < s.hidden; col += 256u) {
            uint wi = (col >> 3) + lane;
            uint gi = (col >> 5) + lg;
            uint xoff4 = (col >> 2) + lane * 2u;
            float4 xa = x4[xoff4], xb = x4[xoff4 + 1u];

            uint pg0 = g0[wi], pg1 = g0[ws + wi];
            uint pu0 = u0[wi], pu1 = u0[ws + wi];
            float dg0 = dot(float4(quant_decode_fp4_u16(ushort(pg0))), xa)
                      + dot(float4(quant_decode_fp4_u16(ushort(pg0 >> 16))), xb);
            float dg1 = dot(float4(quant_decode_fp4_u16(ushort(pg1))), xa)
                      + dot(float4(quant_decode_fp4_u16(ushort(pg1 >> 16))), xb);
            float du0 = dot(float4(quant_decode_fp4_u16(ushort(pu0))), xa)
                      + dot(float4(quant_decode_fp4_u16(ushort(pu0 >> 16))), xb);
            float du1 = dot(float4(quant_decode_fp4_u16(ushort(pu1))), xa)
                      + dot(float4(quant_decode_fp4_u16(ushort(pu1 >> 16))), xb);
            ag0 = fma(dg0, quant_ue8m0_to_float(gs0[gi]),      ag0);
            ag1 = fma(dg1, quant_ue8m0_to_float(gs0[ss + gi]), ag1);
            au0 = fma(du0, quant_ue8m0_to_float(us0[gi]),      au0);
            au1 = fma(du1, quant_ue8m0_to_float(us0[ss + gi]), au1);
        }
        ag0 = simd_sum(ag0); ag1 = simd_sum(ag1);
        au0 = simd_sum(au0); au1 = simd_sum(au1);
        if (lane == 0u) {
            device float *dst = hidden + ulong(slot) * s.inter + row;
            dst[0] = ds_clamped_swiglu_val(ag0, au0, s.swiglu_limit);
            dst[1] = ds_clamped_swiglu_val(ag1, au1, s.swiglu_limit);
        }
    } else {
        for (uint r = 0u; r < 2u && row + r < s.inter; ++r) {
            float gv = ds_expert_dot_gen(w1_base, xt, row + r, s.hidden, s.inter, 1u, lane);
            float uv = ds_expert_dot_gen(w3_base, xt, row + r, s.hidden, s.inter, 1u, lane);
            if (lane == 0u) hidden[ulong(slot) * s.inter + row + r] = ds_clamped_swiglu_val(gv, uv, s.swiglu_limit);
        }
    }
}

// Grouped FUSED MXFP4 w1 + w3 + Clamped SwiGLU (deduplicates MTP expert reads across draft block!)
// Grid: (ceil(inter / 8), max_g, 1), TG: (128, 1, 1) -> 4 SIMDs x 2 rows = 8 rows/TG!
kernel void ds_moe_w13_mxfp4_grp(constant DsMoeShape &s [[buffer(0)]],
                                 device const DsExpertGroup3 *groups [[buffer(1)]],
                                 device const uint *group_count [[buffer(2)]],
                                 device const float *x_in [[buffer(3)]],
                                 device float *hidden [[buffer(4)]],
                                 device const uint *stop [[buffer(5)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint g = group.y;
    if (g >= *group_count) return;
    uint row = (group.x * 4u + sg) * 2u;
    if (row >= s.inter) return;
    DsExpertGroup3 grp = groups[g];
    device const uint *w1_base = grp.plane.w1;
    device const uint *w3_base = grp.plane.w3;
    if (w1_base == nullptr || w3_base == nullptr) return;
    uint n = grp.n;
    if ((s.hidden & 255u) == 0u && row + 1u < s.inter) {
        uint ws = s.hidden >> 3;
        uint ss = s.hidden >> 5;
        uint cols4 = s.hidden >> 2;
        device const uint *g0 = w1_base + ulong(row) * ws;
        device const uchar *gs0 = reinterpret_cast<device const uchar *>(w1_base + ulong(s.inter) * ws) + ulong(row) * ss;
        device const uint *u0 = w3_base + ulong(row) * ws;
        device const uchar *us0 = reinterpret_cast<device const uchar *>(w3_base + ulong(s.inter) * ws) + ulong(row) * ss;
        auto x4 = reinterpret_cast<device const float4 *>(x_in);
        uint toks[8];
        for (uint i = 0u; i < n; ++i) toks[i] = grp.slots[i] / s.top_k;
        float ag0[8] = {}, ag1[8] = {}, au0[8] = {}, au1[8] = {};
        uint lg = lane >> 2;
        for (uint col = 0u; col < s.hidden; col += 256u) {
            uint wi = (col >> 3) + lane;
            uint gi = (col >> 5) + lg;
            uint xoff4 = (col >> 2) + lane * 2u;
            uint pg0 = g0[wi], pg1 = g0[ws + wi];
            uint pu0 = u0[wi], pu1 = u0[ws + wi];
            float sg0 = quant_ue8m0_to_float(gs0[gi]), sg1 = quant_ue8m0_to_float(gs0[ss + gi]);
            float su0 = quant_ue8m0_to_float(us0[gi]), su1 = quant_ue8m0_to_float(us0[ss + gi]);
            float4 wg0a = float4(quant_decode_fp4_u16(ushort(pg0))) * sg0;
            float4 wg0b = float4(quant_decode_fp4_u16(ushort(pg0 >> 16))) * sg0;
            float4 wg1a = float4(quant_decode_fp4_u16(ushort(pg1))) * sg1;
            float4 wg1b = float4(quant_decode_fp4_u16(ushort(pg1 >> 16))) * sg1;
            float4 wu0a = float4(quant_decode_fp4_u16(ushort(pu0))) * su0;
            float4 wu0b = float4(quant_decode_fp4_u16(ushort(pu0 >> 16))) * su0;
            float4 wu1a = float4(quant_decode_fp4_u16(ushort(pu1))) * su1;
            float4 wu1b = float4(quant_decode_fp4_u16(ushort(pu1 >> 16))) * su1;
            for (uint i = 0u; i < n; ++i) {
                ulong base4 = ulong(toks[i]) * cols4 + xoff4;
                float4 xa = x4[base4], xb = x4[base4 + 1u];
                ag0[i] += dot(wg0a, xa) + dot(wg0b, xb);
                ag1[i] += dot(wg1a, xa) + dot(wg1b, xb);
                au0[i] += dot(wu0a, xa) + dot(wu0b, xb);
                au1[i] += dot(wu1a, xa) + dot(wu1b, xb);
            }
        }
        for (uint i = 0u; i < n; ++i) {
            float g0s = simd_sum(ag0[i]), g1s = simd_sum(ag1[i]);
            float u0s = simd_sum(au0[i]), u1s = simd_sum(au1[i]);
            if (lane == 0u) {
                device float *dst = hidden + ulong(grp.slots[i]) * s.inter + row;
                dst[0] = ds_clamped_swiglu_val(g0s, u0s, s.swiglu_limit);
                dst[1] = ds_clamped_swiglu_val(g1s, u1s, s.swiglu_limit);
            }
        }
    } else {
        for (uint i = 0u; i < n; ++i) {
            uint slot = grp.slots[i];
            device const float *xt = x_in + ulong(slot / s.top_k) * s.hidden;
            for (uint r = 0u; r < 2u && row + r < s.inter; ++r) {
                float gv = ds_expert_dot_gen(w1_base, xt, row + r, s.hidden, s.inter, 1u, lane);
                float uv = ds_expert_dot_gen(w3_base, xt, row + r, s.hidden, s.inter, 1u, lane);
                if (lane == 0u) hidden[ulong(slot) * s.inter + row + r] = ds_clamped_swiglu_val(gv, uv, s.swiglu_limit);
            }
        }
    }
}

// Grouped Vectorized 4-row/SIMD MXFP4 w2 (replaces slow ungrouped 1-row moe_w2_gen on MTP!)
// Grid: (ceil(hidden / 16), max_g, 1), TG: (128, 1, 1) -> 4 SIMDs x 4 rows = 16 rows/TG!
kernel void ds_moe_w2_mxfp4_grp(constant DsMoeShape &s [[buffer(0)]],
                                device const DsExpertGroup3 *groups [[buffer(1)]],
                                device const uint *group_count [[buffer(2)]],
                                device const float *hidden [[buffer(3)]],
                                device float *slot_out [[buffer(4)]],
                                device const uint *stop [[buffer(5)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint g = group.y;
    if (g >= *group_count) return;
    uint row = (group.x * 4u + sg) * 4u;
    if (row >= s.hidden) return;
    DsExpertGroup3 grp = groups[g];
    device const uint *w2_base = grp.plane.w2;
    if (w2_base == nullptr) return;
    uint n = grp.n;
    if ((s.inter & 255u) == 0u && row + 3u < s.hidden) {
        uint ws = s.inter >> 3;
        uint ss = s.inter >> 5;
        uint cols4 = s.inter >> 2;
        device const uint *w0 = w2_base + ulong(row) * ws;
        device const uchar *s0 = reinterpret_cast<device const uchar *>(w2_base + ulong(s.hidden) * ws) + ulong(row) * ss;
        auto h4 = reinterpret_cast<device const float4 *>(hidden);
        float a0[8] = {}, a1[8] = {}, a2[8] = {}, a3[8] = {};
        uint lg = lane >> 2;
        for (uint col = 0u; col < s.inter; col += 256u) {
            uint wi = (col >> 3) + lane;
            uint gi = (col >> 5) + lg;
            uint xoff4 = (col >> 2) + lane * 2u;
            uint p0 = w0[wi], p1 = w0[ws + wi], p2 = w0[2u * ws + wi], p3 = w0[3u * ws + wi];
            float sc0 = quant_ue8m0_to_float(s0[gi]);
            float sc1 = quant_ue8m0_to_float(s0[ss + gi]);
            float sc2 = quant_ue8m0_to_float(s0[2u * ss + gi]);
            float sc3 = quant_ue8m0_to_float(s0[3u * ss + gi]);
            float4 w0a = float4(quant_decode_fp4_u16(ushort(p0))) * sc0;
            float4 w0b = float4(quant_decode_fp4_u16(ushort(p0 >> 16))) * sc0;
            float4 w1a = float4(quant_decode_fp4_u16(ushort(p1))) * sc1;
            float4 w1b = float4(quant_decode_fp4_u16(ushort(p1 >> 16))) * sc1;
            float4 w2a = float4(quant_decode_fp4_u16(ushort(p2))) * sc2;
            float4 w2b = float4(quant_decode_fp4_u16(ushort(p2 >> 16))) * sc2;
            float4 w3a = float4(quant_decode_fp4_u16(ushort(p3))) * sc3;
            float4 w3b = float4(quant_decode_fp4_u16(ushort(p3 >> 16))) * sc3;
            for (uint i = 0u; i < n; ++i) {
                ulong base4 = ulong(grp.slots[i]) * cols4 + xoff4;
                float4 xa = h4[base4], xb = h4[base4 + 1u];
                a0[i] += dot(w0a, xa) + dot(w0b, xb);
                a1[i] += dot(w1a, xa) + dot(w1b, xb);
                a2[i] += dot(w2a, xa) + dot(w2b, xb);
                a3[i] += dot(w3a, xa) + dot(w3b, xb);
            }
        }
        for (uint i = 0u; i < n; ++i) {
            float r0 = simd_sum(a0[i]), r1 = simd_sum(a1[i]), r2 = simd_sum(a2[i]), r3 = simd_sum(a3[i]);
            if (lane == 0u) {
                device float *dst = slot_out + ulong(grp.slots[i]) * s.hidden + row;
                dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
            }
        }
    } else {
        for (uint i = 0u; i < n; ++i) {
            uint slot = grp.slots[i];
            device const float *ht = hidden + ulong(slot) * s.inter;
            for (uint r = 0u; r < 4u && row + r < s.hidden; ++r) {
                float v = ds_expert_dot_gen(w2_base, ht, row + r, s.inter, s.hidden, 1u, lane);
                if (lane == 0u) slot_out[ulong(slot) * s.hidden + row + r] = v;
            }
        }
    }
}

// Generic multi-format w1+w3+SwiGLU & w2+combine (for u4, u8, bf16, and mxfp4 w2!)
kernel void ds_moe_w13_swiglu_gen(constant DsMoeShape &s [[buffer(0)]],
                                  device const DsExpertPlane3 *selected [[buffer(1)]],
                                  device const float *x_in [[buffer(2)]],
                                  device float *hidden [[buffer(3)]],
                                  device const uint *stop [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint row = group.x;
    uint slot = group.y;
    if (row >= s.inter || slot >= s.count * s.top_k) return;
    uint tok = slot / s.top_k;
    device const float *xt = x_in + ulong(tok) * s.hidden;
    if (selected[slot].w1 == nullptr || selected[slot].w3 == nullptr) return;
    float g = ds_expert_dot_gen(selected[slot].w1, xt, row, s.hidden, s.inter, s.expert_kind, lane);
    float u = ds_expert_dot_gen(selected[slot].w3, xt, row, s.hidden, s.inter, s.expert_kind, lane);
    if (lane == 0u) {
        hidden[ulong(slot) * s.inter + row] = ds_clamped_swiglu_val(g, u, s.swiglu_limit);
    }
}

kernel void ds_moe_w2_combine_gen(constant DsMoeShape &s [[buffer(0)]],
                                  device const DsExpertPlane3 *selected [[buffer(1)]],
                                  device const float *weights [[buffer(2)]],
                                  device const float *hidden [[buffer(3)]],
                                  device const float *shared_out [[buffer(4)]],
                                  device float *mixture [[buffer(5)]],
                                  device atomic_uint *invalid [[buffer(6)]],
                                  device const uint *stop [[buffer(7)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float parts[16], tg_w[16];
    uint row = group.x;
    uint tok = group.y;
    if (row >= s.hidden || tok >= s.count || sg >= s.top_k) return;
    uint slot = tok * s.top_k + sg;
    device const float *ht = hidden + ulong(slot) * s.inter;
    float v = (selected[slot].w2 != nullptr)
        ? ds_expert_dot_gen(selected[slot].w2, ht, row, s.inter, s.hidden, s.expert_kind, lane)
        : 0.0f;
    if (lane == 0u) { parts[sg] = v; tg_w[sg] = weights[slot]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        ulong idx = ulong(tok) * s.hidden + row;
        float total = (s.filter_mode == 2u)
            ? mixture[idx]
            : ((s.add_shared != 0u && shared_out != nullptr) ? shared_out[idx] : 0.0f);
        for (uint r = 0u; r < s.top_k; ++r) total = fma(parts[r], tg_w[r], total);
        if (!isfinite(total)) atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
        mixture[idx] = total;
    }
}

// ---------------------------------------------------------------------------
// Zero-Sync GPU DSpark Markov Head RNN (5 sequential steps in 1 single CB!)
// For step i in 0..block_size:
//   tok_prev = out_ids[i]
//   emb = markov_embed[tok_prev] (BF16 [rank], only 512 bytes -> 100% L1 hit!)
//   logit[v] = base_logits[i, v] + dot(markov_head[v], emb)
//   out_ids[i + 1] = argmax_v logit[v] (lowest-ID tie-break!)
// ---------------------------------------------------------------------------
struct DsMarkovShape {
    uint vocab, rank, step, n_tiles;
};

// Coalesced high-bandwidth Markov step: 1 SIMD per vocab row (4 SIMDs/TG, 256 rows/TG)
// gives 100% coalesced 256B cacheline bursts along rank=256 (~6-8x faster than strided)!
// Grid: (ceil(vocab / 256), 1, 1), TG: (128, 1, 1).
kernel void ds_markov_step_tiles(constant DsMarkovShape &s [[buffer(0)]],
                                 device const float *base_logits [[buffer(1)]],
                                 device const ushort *m_embed [[buffer(2)]],
                                 device const ushort *m_head [[buffer(3)]],
                                 device const uint *out_ids [[buffer(4)]],
                                 device uint2 *tiles [[buffer(5)]],
                                 device const uint *stop [[buffer(6)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float emb_tg[512]; // supports markov_rank <= 512 (V4.1 rank = 256)
    threadgroup uint2 sg_best[4];
    uint prev_id = out_ids[s.step];
    device const ushort *er = m_embed + ulong(prev_id) * s.rank;
    for (uint k = tid; k < s.rank; k += 128u) emb_tg[k] = unpack_bf16_1(er[k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint v_start = group * 256u;
    uint v_end = min(v_start + 256u, s.vocab);
    device const float *bl = base_logits + ulong(s.step) * s.vocab;
    uint best_key = 0u, best_id = s.vocab;

    uint r4 = s.rank >> 2;
    if ((s.rank & 3u) == 0u && r4 == 64u) {
        // Fast path for V4.1 rank == 256: 1 SIMD/row, 2 coalesced ushort4 loads per lane!
        float4 ea = float4(emb_tg[lane * 4u], emb_tg[lane * 4u + 1u],
                           emb_tg[lane * 4u + 2u], emb_tg[lane * 4u + 3u]);
        float4 eb = float4(emb_tg[(lane + 32u) * 4u], emb_tg[(lane + 32u) * 4u + 1u],
                           emb_tg[(lane + 32u) * 4u + 2u], emb_tg[(lane + 32u) * 4u + 3u]);
        for (uint v = v_start + sg; v < v_end; v += 4u) {
            auto hr4 = reinterpret_cast<device const ushort4 *>(m_head + ulong(v) * 256ul);
            ushort4 ba = hr4[lane];
            ushort4 bb = hr4[lane + 32u];
#if __METAL_VERSION__ >= 310
            float part = dot(float4(as_type<bfloat4>(ba)), ea) + dot(float4(as_type<bfloat4>(bb)), eb);
#else
            float4 ha = float4(unpack_bf16_1(ba.x), unpack_bf16_1(ba.y), unpack_bf16_1(ba.z), unpack_bf16_1(ba.w));
            float4 hb = float4(unpack_bf16_1(bb.x), unpack_bf16_1(bb.y), unpack_bf16_1(bb.z), unpack_bf16_1(bb.w));
            float part = dot(ha, ea) + dot(hb, eb);
#endif
            float d = simd_sum(part);
            if (lane == 0u) {
                uint key = ds_float_to_ord(bl[v] + d);
                if (key > best_key || (key == best_key && v < best_id)) {
                    best_key = key;
                    best_id = v;
                }
            }
        }
    } else if ((s.rank & 3u) == 0u) {
        for (uint v = v_start + sg; v < v_end; v += 4u) {
            auto hr4 = reinterpret_cast<device const ushort4 *>(m_head + ulong(v) * s.rank);
            float part = 0.0f;
            for (uint k4 = lane; k4 < r4; k4 += 32u) {
                ushort4 bv = hr4[k4];
#if __METAL_VERSION__ >= 310
                float4 hv = float4(as_type<bfloat4>(bv));
#else
                float4 hv = float4(unpack_bf16_1(bv.x), unpack_bf16_1(bv.y), unpack_bf16_1(bv.z), unpack_bf16_1(bv.w));
#endif
                float4 ev = float4(emb_tg[k4 * 4u], emb_tg[k4 * 4u + 1u],
                                   emb_tg[k4 * 4u + 2u], emb_tg[k4 * 4u + 3u]);
                part += dot(hv, ev);
            }
            float d = simd_sum(part);
            if (lane == 0u) {
                uint key = ds_float_to_ord(bl[v] + d);
                if (key > best_key || (key == best_key && v < best_id)) {
                    best_key = key;
                    best_id = v;
                }
            }
        }
    } else {
        for (uint v = v_start + sg; v < v_end; v += 4u) {
            device const ushort *hr = m_head + ulong(v) * s.rank;
            float part = 0.0f;
            for (uint k = lane; k < s.rank; k += 32u) part = fma(unpack_bf16_1(hr[k]), emb_tg[k], part);
            float d = simd_sum(part);
            if (lane == 0u) {
                uint key = ds_float_to_ord(bl[v] + d);
                if (key > best_key || (key == best_key && v < best_id)) {
                    best_key = key;
                    best_id = v;
                }
            }
        }
    }
    if (lane == 0u) sg_best[sg] = uint2(best_key, best_id);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint pk = sg_best[0].x, wi = sg_best[0].y;
        for (uint k = 1u; k < 4u; ++k) {
            uint2 tv = sg_best[k];
            if (tv.x > pk || (tv.x == pk && tv.y < wi)) { pk = tv.x; wi = tv.y; }
        }
        tiles[group] = uint2(pk, wi);
    }
}

// DSpark trained confidence head: confidence[i] = dot([x_unnorm[i], markov_embed[out_ids[i]]], w_conf)
// Grid: (n_steps, 1, 1), TG: (256, 1, 1).
struct DsConfShape {
    uint dim, rank, n_steps, pad0;
};

kernel void ds_dspark_confidence(constant DsConfShape &s [[buffer(0)]],
                                 device const float *x_unnorm [[buffer(1)]],
                                 device const ushort *m_embed [[buffer(2)]],
                                 device const uint *out_ids [[buffer(3)]],
                                 device const float *w_conf [[buffer(4)]],
                                 device float *conf_out [[buffer(5)]],
                                 device const uint *stop [[buffer(6)]],
                                 uint step [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || step >= s.n_steps) return;
    threadgroup float partials[8];
    device const float *xr = x_unnorm + ulong(step) * s.dim;
    float acc = 0.0f;
    for (uint d = tid; d < s.dim; d += 256u) {
        acc = fma(xr[d], w_conf[d], acc);
    }
    uint prev_id = out_ids[step];
    device const ushort *er = m_embed + ulong(prev_id) * s.rank;
    device const float *wm = w_conf + s.dim;
    for (uint k = tid; k < s.rank; k += 256u) {
        acc = fma(unpack_bf16_1(er[k]), wm[k], acc);
    }
    float sgs = simd_sum(acc);
    if (lane == 0u) partials[sg] = sgs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0u) conf_out[step] = tot;
    }
}

kernel void ds_markov_step_pick(constant DsMarkovShape &s [[buffer(0)]],
                                device const uint2 *tiles [[buffer(1)]],
                                device uint *out_ids [[buffer(2)]],
                                device const uint *stop [[buffer(3)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup uint2 sg_best[8];
    uint bk = 0u, bid = s.vocab;
    for (uint i = tid; i < s.n_tiles; i += 256u) {
        uint2 tv = tiles[i];
        if (tv.x > bk || (tv.x == bk && tv.y < bid)) { bk = tv.x; bid = tv.y; }
    }
    uint pk = simd_max(bk);
    uint wi = simd_min((bk == pk) ? bid : s.vocab);
    if (lane == 0u) sg_best[sg] = uint2(pk, wi);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint gk = 0u, gid = s.vocab;
        for (uint k = 0u; k < 8u; ++k) {
            uint2 tv = sg_best[k];
            if (tv.x > gk || (tv.x == gk && tv.y < gid)) { gk = tv.x; gid = tv.y; }
        }
        out_ids[s.step + 1u] = gid;
    }
}

// Stop-aware greedy argmax tiles + picker for single-CB decode & verify!
struct DsGreedyShape {
    uint vocab, n_tiles, count, pad0;
};

kernel void ds_greedy_tiles(constant DsGreedyShape &s [[buffer(0)]],
                            device const uint *logits [[buffer(1)]],
                            device uint2 *tiles [[buffer(2)]],
                            device const uint *stop [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (*stop) return;
    uint tok = group.y;
    if (tok >= s.count || group.x >= s.n_tiles) return;
    uint best = 0u, token = s.vocab;
    uint start = group.x * 512u;
    uint end = min(start + 512u, s.vocab);
    for (uint id = start + lane; id < end; id += 32u) {
        uint bits = logits[ulong(tok) * s.vocab + id];
        uint absbits = bits & 0x7fffffffu;
        uint key = absbits >= 0x7f800000u ? 0xffffffffu :
                   (bits > 0x80000000u ? ~bits : (absbits | 0x80000000u));
        if (key > best || (key == best && id < token)) { best = key; token = id; }
    }
    uint peak = simd_max(best);
    uint winner = simd_min((best == peak) ? token : s.vocab);
    if (lane == 0u) tiles[ulong(tok) * s.n_tiles + group.x] = uint2(peak, winner);
}

kernel void ds_greedy_pick(constant DsGreedyShape &s [[buffer(0)]],
                           device const uint2 *tiles [[buffer(1)]],
                           device uint *out_ids [[buffer(2)]],
                           device atomic_uint *invalid [[buffer(3)]],
                           device const uint *stop [[buffer(4)]],
                           uint tok [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || tok >= s.count) return;
    threadgroup uint2 sg_best[8];
    uint bk = 0u, bid = s.vocab;
    device const uint2 *row = tiles + ulong(tok) * s.n_tiles;
    for (uint i = tid; i < s.n_tiles; i += 256u) {
        uint2 tv = row[i];
        if (tv.x > bk || (tv.x == bk && tv.y < bid)) { bk = tv.x; bid = tv.y; }
    }
    uint pk = simd_max(bk);
    uint wi = simd_min((bk == pk) ? bid : s.vocab);
    if (lane == 0u) sg_best[sg] = uint2(pk, wi);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint gk = 0u, gid = s.vocab;
        for (uint k = 0u; k < 8u; ++k) {
            uint2 tv = sg_best[k];
            if (tv.x > gk || (tv.x == gk && tv.y < gid)) { gk = tv.x; gid = tv.y; }
        }
        if (gk == 0xffffffffu) {
            atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
        }
        out_ids[tok] = gid;
    }
}

// ---------------------------------------------------------------------------
// Standard DeepSeek-V3 / V3.2 / V4 Compressed-Latent Absorbed MLA Kernels!
// Stores ONLY c_kv [kv_lora_rank=512] + k_pe [qk_rope_head_dim=64] per token!
// ---------------------------------------------------------------------------
struct DsV3MlaShape {
    uint n_heads, qk_nope, qk_rope, v_dim, kv_rank;
    uint count, base_pos, kv_mode, kv_norm_off, pad0;
    float scale, eps;
};

// Write c_kv (post kv_a_layernorm) and k_pe (post interleaved RoPE) into latent KV cache!
// kv_a_in: [count, kv_rank + qk_rope]
// Grid: (count, 1, 1), TG: (256, 1, 1).
kernel void ds_v3_mla_kv_write(constant DsV3MlaShape &s [[buffer(0)]],
                               device const float *kv_a_in [[buffer(1)]],
                               device const float *aux [[buffer(2)]],
                               device const float *inv_freq [[buffer(3)]],
                               device uchar *ckv_cache [[buffer(4)]],
                               device float *ckv_scales [[buffer(5)]],
                               device uchar *kpe_cache [[buffer(6)]],
                               device const uint *stop [[buffer(7)]],
                               uint tok [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || tok >= s.count) return;
    threadgroup float partials[8], inv, tg_sc;
    threadgroup float tmp[512];
    uint stride = s.kv_rank + s.qk_rope;
    device const float *src = kv_a_in + ulong(tok) * stride;
    uint pos = s.base_pos + tok;

    // 1. RMSNorm on c_kv [0..kv_rank]
    float sq = 0.0f;
    for (uint i = tid; i < s.kv_rank; i += 256u) {
        float v = src[i];
        tmp[i] = v;
        sq = fma(v, v, sq);
    }
    float sgs = simd_sum(sq);
    if (lane == 0u) partials[sg] = sgs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = simd_sum(lane < 8u ? partials[lane] : 0.0f);
        if (lane == 0u) inv = rsqrt(tot / float(s.kv_rank) + s.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float iv = inv;
    device const float *nw = aux + s.kv_norm_off;
    for (uint i = tid; i < s.kv_rank; i += 256u) tmp[i] = tmp[i] * iv * nw[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Store c_kv into cache (FP32 / FP16 / INT8)
    if (s.kv_mode == 0u) {
        auto dst = reinterpret_cast<device float *>(ckv_cache) + ulong(pos) * s.kv_rank;
        for (uint i = tid; i < s.kv_rank; i += 256u) dst[i] = tmp[i];
    } else if (s.kv_mode == 1u) {
        auto dst = reinterpret_cast<device half *>(ckv_cache) + ulong(pos) * s.kv_rank;
        for (uint i = tid; i < s.kv_rank; i += 256u) dst[i] = half(tmp[i]);
    } else {
        float am = 0.0f;
        for (uint i = tid; i < s.kv_rank; i += 256u) am = max(am, fabs(tmp[i]));
        float sgm = simd_max(am);
        if (lane == 0u) partials[sg] = sgm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float gm = simd_max(lane < 8u ? partials[lane] : 0.0f);
            if (lane == 0u) { tg_sc = max(gm / 127.0f, 1e-12f); ckv_scales[pos] = tg_sc; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_sc = 1.0f / tg_sc;
        auto dst = reinterpret_cast<device char *>(ckv_cache) + ulong(pos) * s.kv_rank;
        for (uint i = tid; i < s.kv_rank; i += 256u) dst[i] = char(clamp(rint(tmp[i] * inv_sc), -127.0f, 127.0f));
    }

    // 2. Interleaved RoPE on k_pe [kv_rank .. kv_rank + qk_rope] and store FP32/FP16
    uint half_rd = s.qk_rope >> 1;
    if (tid < half_rd) {
        float theta = float(pos) * inv_freq[tid];
        float c = cos(theta), sn = sin(theta);
        float a = src[s.kv_rank + tid * 2u];
        float b = src[s.kv_rank + tid * 2u + 1u];
        float ra = a * c - b * sn;
        float rb = a * sn + b * c;
        if (s.kv_mode == 0u) {
            auto dst = reinterpret_cast<device float *>(kpe_cache) + ulong(pos) * s.qk_rope;
            dst[tid * 2u] = ra; dst[tid * 2u + 1u] = rb;
        } else {
            auto dst = reinterpret_cast<device half *>(kpe_cache) + ulong(pos) * s.qk_rope;
            dst[tid * 2u] = half(ra); dst[tid * 2u + 1u] = half(rb);
        }
    }
}

// Matrix-Absorbed MLA Flash Attention directly over cached (c_kv, k_pe):
//   q_absorb: [count, n_heads, kv_rank] = q_nope @ W_UK^T
//   q_pe:     [count, n_heads, qk_rope] (already RoPE'd)
//   o_latent: [count, n_heads, kv_rank] -> then multiply per-head by W_UV -> o_proj!
// Grid: (n_heads, count, 1), TG: (256, 1, 1) -> 8 SIMDs parallelize across seq_len!
kernel void ds_v3_mla_flash(constant DsV3MlaShape &s [[buffer(0)]],
                            device const float *q_absorb [[buffer(1)]],
                            device const float *q_pe [[buffer(2)]],
                            device const uchar *ckv_cache [[buffer(3)]],
                            device const float *ckv_scales [[buffer(4)]],
                            device const uchar *kpe_cache [[buffer(5)]],
                            device float *o_latent [[buffer(6)]],
                            device atomic_uint *invalid [[buffer(7)]],
                            device const uint *stop [[buffer(8)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint head = group.x;
    uint tok = group.y;
    if (head >= s.n_heads || tok >= s.count) return;
    uint seq_len = s.base_pos + tok + 1u;
    uint kvr = s.kv_rank;
    uint qkr = s.qk_rope;
    device const float *qa = q_absorb + (ulong(tok) * s.n_heads + head) * kvr;
    device const float *qp = q_pe + (ulong(tok) * s.n_heads + head) * qkr;

    threadgroup float tg_m[8], tg_l[8];
    threadgroup float tg_o[8][512]; // supports kv_lora_rank <= 512
    float m_val = -INFINITY;
    float l_val = 0.0f;
    for (uint d = lane; d < kvr; d += 32u) tg_o[sg][d] = 0.0f;

    for (uint p = sg; p < seq_len; p += 8u) {
        float dot_c = 0.0f;
        for (uint d = lane; d < kvr; d += 32u) {
            dot_c = fma(qa[d], ds_read_kv_elem(ckv_cache, ckv_scales, p, d, kvr, s.kv_mode), dot_c);
        }
        float dot_r = 0.0f;
        uint kpe_mode = (s.kv_mode == 0u) ? 0u : 1u;
        for (uint d = lane; d < qkr; d += 32u) {
            dot_r = fma(qp[d], ds_read_kv_elem(kpe_cache, nullptr, p, d, qkr, kpe_mode), dot_r);
        }
        float sc = simd_sum(dot_c + dot_r) * s.scale;
        float m_new = max(m_val, sc);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
        float w = exp(sc - m_new);
        for (uint d = lane; d < kvr; d += 32u) {
            float cv = ds_read_kv_elem(ckv_cache, ckv_scales, p, d, kvr, s.kv_mode);
            tg_o[sg][d] = tg_o[sg][d] * alpha + w * cv;
        }
        l_val = l_val * alpha + w;
        m_val = m_new;
    }
    if (lane == 0u) { tg_m[sg] = m_val; tg_l[sg] = l_val; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gm = tg_m[0];
    for (uint k = 1u; k < 8u; ++k) gm = max(gm, tg_m[k]);
    float gl = 0.0f;
    for (uint k = 0u; k < 8u; ++k) {
        if (tg_l[k] > 0.0f) gl += tg_l[k] * exp(tg_m[k] - gm);
    }
    device float *dst = o_latent + (ulong(tok) * s.n_heads + head) * kvr;
    bool bad = false;
    for (uint d = tid; d < kvr; d += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            if (tg_l[k] > 0.0f) acc += tg_o[k][d] * exp(tg_m[k] - gm);
        }
        float v = acc / gl;
        bad |= !isfinite(v);
        dst[d] = v;
    }
    if (simd_any(bad) && lane == 0u) {
        atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
    }
}

// Per-head projection helper for DeepSeek-V3 absorbed MLA:
//   mode 0 (absorb Q): q_in [count, n_heads, qk_nope+qk_rope] ->
//                      q_absorb [count, n_heads, kv_rank] = q_nope @ W_UK[h]^T (W_UK is [kv_rank, qk_nope] per head)
//                      and q_pe [count, n_heads, qk_rope] = RoPE(q_rope)
//   mode 1 (unabsorb O): o_lat [count, n_heads, kv_rank] ->
//                      o_out [count, n_heads, v_dim] = o_lat @ W_UV[h]^T (W_UV is [v_dim, kv_rank] per head)
// Grid: (n_heads, count, 1), TG: (256, 1, 1).
struct DsV3HeadMatShape {
    uint n_heads, in_dim, out_dim, in_stride;
    uint rope_dim, count, base_pos, mode;
};

kernel void ds_v3_head_proj(constant DsV3HeadMatShape &s [[buffer(0)]],
                            device const float *x_in [[buffer(1)]],
                            device const float *w_heads [[buffer(2)]],
                            device const float *inv_freq [[buffer(3)]],
                            device float *y_out [[buffer(4)]],
                            device float *q_pe_out [[buffer(5)]],
                            device const uint *stop [[buffer(6)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    if (*stop) return;
    uint h = group.x;
    uint tok = group.y;
    if (h >= s.n_heads || tok >= s.count) return;
    device const float *xr = x_in + (ulong(tok) * s.n_heads + h) * s.in_stride;
    device const float *wh = w_heads + ulong(h) * s.out_dim * s.in_dim;
    device float *yr = y_out + (ulong(tok) * s.n_heads + h) * s.out_dim;

    for (uint r = tid; r < s.out_dim; r += 256u) {
        device const float *wr = wh + ulong(r) * s.in_dim;
        float acc = 0.0f;
        for (uint c = 0u; c < s.in_dim; ++c) acc = fma(xr[c], wr[c], acc);
        yr[r] = acc;
    }
    if (s.mode == 0u && q_pe_out != nullptr) {
        uint half_rd = s.rope_dim >> 1;
        if (tid < half_rd) {
            uint pos = s.base_pos + tok;
            float theta = float(pos) * inv_freq[tid];
            float c = cos(theta), sn = sin(theta);
            float a = xr[s.in_dim + tid * 2u];
            float b = xr[s.in_dim + tid * 2u + 1u];
            device float *qp = q_pe_out + (ulong(tok) * s.n_heads + h) * s.rope_dim;
            qp[tid * 2u]      = a * c - b * sn;
            qp[tid * 2u + 1u] = a * sn + b * c;
        }
    }
}

#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// ---------------------------------------------------------------------------
// Metal 4.1 NAX FlashAttention for DeepSeek-V4.1 MQA (head_dim == 512, BM=16 heads/TG)
// Shares 1 KV tile across 16 Q heads (16x less KV bandwidth + hardware tensor_ops::matmul2d)
// with exact attention sink, sliding+compressed sparse KV, and fused inverse RoPE on dc==7!
// Grid: (n_heads / 16, count, 1), TG: (128, 1, 1) (NSG = 4).
// ---------------------------------------------------------------------------
kernel void ds_v41_sparse_attn_nax(constant DsAttnShape &s [[buffer(0)]],
                                   device const float *q_buf [[buffer(1)]],
                                   device const uchar *win_kv [[buffer(2)]],
                                   device const float *win_scales [[buffer(3)]],
                                   device const uchar *comp_kv [[buffer(4)]],
                                   device const float *comp_scales [[buffer(5)]],
                                   device const int *comp_idxs [[buffer(6)]],
                                   device const float *aux [[buffer(7)]],
                                   device const float *inv_freq [[buffer(8)]],
                                   device float *o_buf [[buffer(9)]],
                                   device atomic_uint *invalid [[buffer(10)]],
                                   device const uint *stop [[buffer(11)]],
                                   device const float *new_win_kv [[buffer(12)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    constexpr int BM = 16, BK = 64, BD = 64, NSG = 4;
    uint h0 = group.x * uint(BM);
    uint tok = group.y;
    if (h0 + uint(BM) > s.n_heads || tok >= s.count) return;
    uint pos = s.base_pos + tok;

    uint win_start = (pos + 1u > s.window_size) ? (pos + 1u - s.window_size) : 0u;
    uint win_len = (s.dspark_mode != 0u) ? (s.dspark_win_valid + s.count) : (pos + 1u - win_start);
    uint comp_len = 0u;
    bool use_idx = false;
    if (s.compress_ratio > 0u && s.dspark_mode == 0u) {
        uint clen = (pos + 1u) / s.compress_ratio;
        use_idx = (s.use_indices != 0u) && (clen > s.idx_topk);
        comp_len = use_idx ? s.idx_topk : clen;
    }
    uint total_kv = win_len + comp_len;

    threadgroup half tg_q[BM * 512];   // 16 KB: 16 heads x 512 dims loaded ONCE!
    threadgroup uint4 smem[512];       // 8 KB: tg_kv[64*64] half aliased with tg_s[16*64] float
    threadgroup half *tg_kv = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half4 *tg_kv4 = reinterpret_cast<threadgroup half4 *>(smem);
    threadgroup float *tg_s = reinterpret_cast<threadgroup float *>(smem);
    threadgroup half tg_p[BM * BK];    // 2 KB
    threadgroup uchar tg_src[BK];      // 64 B: 0=invalid, 1=new_win_kv(F32), 2=win_kv, 3=comp_kv
    threadgroup uint tg_slot[BK];      // 256 B
    threadgroup float tg_m[BM];        // 64 B
    threadgroup float tg_l[BM];        // 64 B
    threadgroup float tg_alpha[BM];    // 64 B

    // Load 16 Q heads [16, 512] into tg_q once (coalesced float4 -> half4)
    device const float4 *q4 = reinterpret_cast<device const float4 *>(
        q_buf + (ulong(tok) * s.n_heads + h0) * 512ul);
    threadgroup half4 *tg_q4 = reinterpret_cast<threadgroup half4 *>(tg_q);
    for (uint idx = tid; idx < 2048u; idx += 128u) {
        tg_q4[idx] = half4(q4[idx]);
    }
    if (tid < uint(BM)) {
        tg_m[tid] = aux[s.sink_off + h0 + tid];
        tg_l[tid] = 1.0f;
        tg_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    auto tQ0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_q, dextents<int, 2>(BD, BM), array<int, 2>{1, 512});
    auto tKV = tensor<threadgroup half, extents<int, BD, BK>, tensor_inline>(tg_kv, extents<int, BD, BK>());
    auto tP  = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_p, extents<int, BK, BM>());
    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tKV), float>();
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    auto o4 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    auto o5 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    auto o6 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();
    auto o7 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV), float>();

    uchar o_row[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
            o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
            o_row[i] = uchar(o0.get_multidimensional_index(i)[1]);
        }
    }

    uint r_base = tid >> 4;   // 0..7 (16 adjacent lanes load 1 full 64-half row = 128B coalesced!)
    uint c4 = tid & 15u;      // 0..15

    for (uint k0 = 0u; k0 < total_kv; k0 += uint(BK)) {
        uint k_len = min(uint(BK), total_kv - k0);
        if (tid < uint(BK)) {
            if (tid < k_len) {
                uint step = k0 + tid;
                if (step < win_len) {
                    if (s.dspark_mode != 0u) {
                        if (step < s.dspark_win_valid) {
                            tg_src[tid] = 2u;
                            tg_slot[tid] = step;
                        } else {
                            tg_src[tid] = 4u; // draft_kv FP32 in comp_kv!
                            tg_slot[tid] = step - s.dspark_win_valid;
                        }
                    } else {
                        uint p = win_start + step;
                        if (s.pad0 != 0u && p >= s.base_pos) {
                            tg_src[tid] = 1u;
                            tg_slot[tid] = p - s.base_pos;
                        } else {
                            tg_src[tid] = 2u;
                            tg_slot[tid] = p % s.window_size;
                        }
                    }
                } else {
                    uint ci = step - win_len;
                    int idx_v = use_idx ? comp_idxs[ulong(tok) * s.idx_topk + ci] : int(ci);
                    if (idx_v < 0) {
                        tg_src[tid] = 0u;
                        tg_slot[tid] = 0u;
                    } else {
                        tg_src[tid] = 3u;
                        tg_slot[tid] = uint(idx_v);
                    }
                }
            } else {
                tg_src[tid] = 0u;
                tg_slot[tid] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. S[16, 64] = Q[16, 512] @ K[64, 512]^T across 8 x 64-dim chunks
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }
        for (int dc = 0; dc < 8; ++dc) {
            uint d4 = uint(dc) * 16u + c4;
            #pragma clang loop unroll(full)
            for (uint rb = 0u; rb < 64u; rb += 8u) {
                uint r = rb + r_base;
                uchar src = tg_src[r];
                uint sl = tg_slot[r];
                half4 v = half4(0.0h);
                if (src == 1u) {
                    v = half4(reinterpret_cast<device const float4 *>(new_win_kv)[ulong(sl) * 128ul + d4]);
                } else if (src == 2u) {
                    v = (s.kv_mode == 1u)
                        ? reinterpret_cast<device const half4 *>(win_kv)[ulong(sl) * 128ul + d4]
                        : half4(ds_read_kv_f4(win_kv, win_scales, sl, d4, 512u, s.kv_mode));
                } else if (src == 3u) {
                    v = (s.kv_mode == 1u)
                        ? reinterpret_cast<device const half4 *>(comp_kv)[ulong(sl) * 128ul + d4]
                        : half4(ds_read_kv_f4(comp_kv, comp_scales, sl, d4, 512u, s.kv_mode));
                } else if (src == 4u) {
                    v = half4(reinterpret_cast<device const float4 *>(comp_kv)[ulong(sl) * 128ul + d4]);
                }
                tg_kv4[r * 16u + c4] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tQc = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(
                tg_q + uint(dc) * 64u, dextents<int, 2>(BD, BM), array<int, 2>{1, 512});
            op_qk.run(tQc, tKV, s_acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto tS = tensor<threadgroup float, extents<int, BK, BM>, tensor_inline>(tg_s, extents<int, BK, BM>());
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Exact FP32 online softmax over all 16 Q heads (4 SIMDs x 4 heads, 2 KV cols/lane)
        for (uint r = sg; r < uint(BM); r += 4u) {
            bool va = (tg_src[lane] != 0u);
            bool vb = (tg_src[lane + 32u] != 0u);
            float sa = va ? (tg_s[r * 64u + lane] * s.scale) : -INFINITY;
            float sb = vb ? (tg_s[r * 64u + lane + 32u] * s.scale) : -INFINITY;
            float m_tile = simd_max(max(sa, sb));
            float m_old = tg_m[r];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            tg_p[r * 64u + lane] = half(pa);
            tg_p[r * 64u + lane + 32u] = half(pb);
            if (lane == 0u) {
                tg_m[r] = m_new;
                tg_alpha[r] = alpha;
                tg_l[r] = tg_l[r] * alpha + l_tile;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale O accumulators and run O[16, 512] += P[16, 64] @ KV[64, 512]
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                float al = tg_alpha[o_row[i]];
                o0[i] *= al; o1[i] *= al; o2[i] *= al; o3[i] *= al;
                o4[i] *= al; o5[i] *= al; o6[i] *= al; o7[i] *= al;
            }
        }
        for (int dc = 0; dc < 8; ++dc) {
            uint d4 = uint(dc) * 16u + c4;
            #pragma clang loop unroll(full)
            for (uint rb = 0u; rb < 64u; rb += 8u) {
                uint r = rb + r_base;
                uchar src = tg_src[r];
                uint sl = tg_slot[r];
                half4 v = half4(0.0h);
                if (src == 1u) {
                    v = half4(reinterpret_cast<device const float4 *>(new_win_kv)[ulong(sl) * 128ul + d4]);
                } else if (src == 2u) {
                    v = (s.kv_mode == 1u)
                        ? reinterpret_cast<device const half4 *>(win_kv)[ulong(sl) * 128ul + d4]
                        : half4(ds_read_kv_f4(win_kv, win_scales, sl, d4, 512u, s.kv_mode));
                } else if (src == 3u) {
                    v = (s.kv_mode == 1u)
                        ? reinterpret_cast<device const half4 *>(comp_kv)[ulong(sl) * 128ul + d4]
                        : half4(ds_read_kv_f4(comp_kv, comp_scales, sl, d4, 512u, s.kv_mode));
                } else if (src == 4u) {
                    v = half4(reinterpret_cast<device const float4 *>(comp_kv)[ulong(sl) * 128ul + d4]);
                }
                tg_kv4[r * 16u + c4] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dc == 0)      op_pv.run(tP, tKV, o0);
            else if (dc == 1) op_pv.run(tP, tKV, o1);
            else if (dc == 2) op_pv.run(tP, tKV, o2);
            else if (dc == 3) op_pv.run(tP, tKV, o3);
            else if (dc == 4) op_pv.run(tP, tKV, o4);
            else if (dc == 5) op_pv.run(tP, tKV, o5);
            else if (dc == 6) op_pv.run(tP, tKV, o6);
            else              op_pv.run(tP, tKV, o7);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 4. Normalize by tg_l + FUSED inverse RoPE on dc == 7 (dims 448..511) + store float4!
    auto tO = tensor<threadgroup float, extents<int, BD, BM>, tensor_inline>(tg_s, extents<int, BD, BM>());
    device float4 *out4 = reinterpret_cast<device float4 *>(o_buf + (ulong(tok) * s.n_heads + h0) * 512ul);
    for (int dc = 0; dc < 8; ++dc) {
        if (dc == 0)      o0.store(tO);
        else if (dc == 1) o1.store(tO);
        else if (dc == 2) o2.store(tO);
        else if (dc == 3) o3.store(tO);
        else if (dc == 4) o4.store(tO);
        else if (dc == 5) o5.store(tO);
        else if (dc == 6) o6.store(tO);
        else              o7.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint d4 = uint(dc) * 16u;
        if (dc < 7 || s.rope_dim == 0u) {
            for (uint idx = tid; idx < 256u; idx += 128u) {
                uint h = idx >> 4;
                uint c4_o = idx & 15u;
                float inv_l = 1.0f / tg_l[h];
                float4 y = reinterpret_cast<threadgroup const float4 *>(tg_s)[idx] * inv_l;
                if (!isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w)) {
                    atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
                }
                out4[ulong(h) * 128ul + d4 + c4_o] = y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint idx = tid; idx < 256u; idx += 128u) {
                uint h = idx >> 4;
                float inv_l = 1.0f / tg_l[h];
                reinterpret_cast<threadgroup float4 *>(tg_s)[idx] *= inv_l;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint half_rd = s.rope_dim >> 1;
            uint start_c = 64u - s.rope_dim;
            for (uint p = tid; p < uint(BM) * half_rd; p += 128u) {
                uint h = p / half_rd;
                uint k = p % half_rd;
                float theta = float(pos) * inv_freq[k];
                float cs = cos(theta), sn = sin(theta);
                uint idx = h * 64u + start_c + k * 2u;
                float a = tg_s[idx], b = tg_s[idx + 1u];
                tg_s[idx]      =  a * cs + b * sn;
                tg_s[idx + 1u] = -a * sn + b * cs;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 256u; idx += 128u) {
                uint h = idx >> 4;
                uint c4_o = idx & 15u;
                float4 y = reinterpret_cast<threadgroup const float4 *>(tg_s)[idx];
                if (!isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w)) {
                    atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
                }
                out4[ulong(h) * 128ul + d4 + c4_o] = y;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Metal 4.1 NAX Wide-Head FlashAttention for DeepSeek-V4.1 Prefill (head_dim == 512, BM=32, NSG=8)
// Reads pre-cast L1-cached `device half *q_f16` (0 KB tg_q!) + double-buffered `tg_kv[2][64*64]`
// -> 2x less KV bandwidth (2 TGs/tok instead of 4), half the barriers, and 2x faster KV gather!
// Grid: (n_heads / 32, count, 1), TG: (256, 1, 1) (NSG = 8).
// ---------------------------------------------------------------------------
kernel void ds_v41_sparse_attn_nax_32(constant DsAttnShape &s [[buffer(0)]],
                                      device const half *q_f16 [[buffer(1)]],
                                      device const uchar *win_kv [[buffer(2)]],
                                      device const float *win_scales [[buffer(3)]],
                                      device const uchar *comp_kv [[buffer(4)]],
                                      device const float *comp_scales [[buffer(5)]],
                                      device const int *comp_idxs [[buffer(6)]],
                                      device const float *aux [[buffer(7)]],
                                      device const float *inv_freq [[buffer(8)]],
                                      device float *o_buf [[buffer(9)]],
                                      device atomic_uint *invalid [[buffer(10)]],
                                      device const uint *stop [[buffer(11)]],
                                      device const float *new_win_kv [[buffer(12)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    constexpr int BM = 32, BK = 64, BD = 64, NSG = 8;
    uint h0 = group.x * uint(BM);
    uint tok = group.y;
    if (h0 + uint(BM) > s.n_heads || tok >= s.count) return;
    uint pos = s.base_pos + tok;

    uint win_start = (pos + 1u > s.window_size) ? (pos + 1u - s.window_size) : 0u;
    uint win_len = (s.dspark_mode != 0u) ? (s.dspark_win_valid + s.count) : (pos + 1u - win_start);
    uint comp_len = 0u;
    bool use_idx = false;
    if (s.compress_ratio > 0u && s.dspark_mode == 0u) {
        uint clen = (pos + 1u) / s.compress_ratio;
        use_idx = (s.use_indices != 0u) && (clen > s.idx_topk);
        comp_len = use_idx ? s.idx_topk : clen;
    }
    uint total_kv = win_len + comp_len;

    // 16 KB double-buffered tg_kv[2][64*64] half, aliased with tg_s[32*64] float (8 KB)!
    threadgroup uint4 smem[1024];
    threadgroup half *tg_kv0 = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half *tg_kv1 = reinterpret_cast<threadgroup half *>(smem + 512);
    threadgroup half4 *tg_kv4_0 = reinterpret_cast<threadgroup half4 *>(smem);
    threadgroup half4 *tg_kv4_1 = reinterpret_cast<threadgroup half4 *>(smem + 512);
    threadgroup float *tg_s = reinterpret_cast<threadgroup float *>(smem);
    threadgroup half tg_p[BM * BK];    // 4 KB
    threadgroup uchar tg_src[BK];      // 64 B
    threadgroup uint tg_slot[BK];      // 256 B
    threadgroup float tg_m[BM];        // 128 B
    threadgroup float tg_l[BM];        // 128 B
    threadgroup float tg_alpha[BM];    // 128 B

    if (tid < uint(BM)) {
        tg_m[tid] = aux[s.sink_off + h0 + tid];
        tg_l[tid] = 1.0f;
        tg_alpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = mpp::tensor_ops::matmul2d_descriptor(
        BM, BK, BD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = mpp::tensor_ops::matmul2d_descriptor(
        BM, BD, BK, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc_qk, execution_simdgroups<NSG>> op_qk;
    mpp::tensor_ops::matmul2d<desc_pv, execution_simdgroups<NSG>> op_pv;

    device half *q_base = const_cast<device half *>(q_f16 + (ulong(tok) * s.n_heads + h0) * 512ul);
    auto tQ0  = tensor<device half, dextents<int, 2>, tensor_inline>(q_base, dextents<int, 2>(BD, BM), array<int, 2>{1, 512});
    auto tKV0 = tensor<threadgroup half, extents<int, BD, BK>, tensor_inline>(tg_kv0, extents<int, BD, BK>());
    auto tKV1 = tensor<threadgroup half, extents<int, BD, BK>, tensor_inline>(tg_kv1, extents<int, BD, BK>());
    auto tP   = tensor<threadgroup half, extents<int, BK, BM>, tensor_inline>(tg_p, extents<int, BK, BM>());
    auto s_acc = op_qk.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tKV0), float>();
    auto o0 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV0), float>();
    auto o1 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV0), float>();
    auto o2 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV0), float>();
    auto o3 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV0), float>();
    auto o4 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV0), float>();
    auto o5 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV0), float>();
    auto o6 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV0), float>();
    auto o7 = op_pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tKV0), float>();

    uchar o_row[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
        if (o0.is_valid_element(i)) {
            o0[i] = 0.0f; o1[i] = 0.0f; o2[i] = 0.0f; o3[i] = 0.0f;
            o4[i] = 0.0f; o5[i] = 0.0f; o6[i] = 0.0f; o7[i] = 0.0f;
            o_row[i] = uchar(o0.get_multidimensional_index(i)[1]);
        }
    }

    uint r_base = tid >> 4;   // 0..15 (16 adjacent lanes load 1 full 64-half row = 128B coalesced!)
    uint c4 = tid & 15u;      // 0..15
    auto load_kv = [&](int dc, int buf_idx) {
        uint d4 = uint(dc) * 16u + c4;
        threadgroup half4 *dst4 = (buf_idx == 0) ? tg_kv4_0 : tg_kv4_1;
        #pragma clang loop unroll(full)
        for (uint rb = 0u; rb < 64u; rb += 16u) {
            uint r = rb + r_base;
            uchar src = tg_src[r];
            uint sl = tg_slot[r];
            half4 v = half4(0.0h);
            if (src == 1u) {
                v = half4(reinterpret_cast<device const float4 *>(new_win_kv)[ulong(sl) * 128ul + d4]);
            } else if (src == 2u) {
                v = (s.kv_mode == 1u)
                    ? reinterpret_cast<device const half4 *>(win_kv)[ulong(sl) * 128ul + d4]
                    : half4(ds_read_kv_f4(win_kv, win_scales, sl, d4, 512u, s.kv_mode));
            } else if (src == 3u) {
                v = (s.kv_mode == 1u)
                    ? reinterpret_cast<device const half4 *>(comp_kv)[ulong(sl) * 128ul + d4]
                    : half4(ds_read_kv_f4(comp_kv, comp_scales, sl, d4, 512u, s.kv_mode));
            } else if (src == 4u) {
                v = half4(reinterpret_cast<device const float4 *>(comp_kv)[ulong(sl) * 128ul + d4]);
            }
            dst4[r * 16u + c4] = v;
        }
    };

    for (uint k0 = 0u; k0 < total_kv; k0 += uint(BK)) {
        uint k_len = min(uint(BK), total_kv - k0);
        if (tid < uint(BK)) {
            if (tid < k_len) {
                uint step = k0 + tid;
                if (step < win_len) {
                    if (s.dspark_mode != 0u) {
                        if (step < s.dspark_win_valid) {
                            tg_src[tid] = 2u;
                            tg_slot[tid] = step;
                        } else {
                            tg_src[tid] = 4u;
                            tg_slot[tid] = step - s.dspark_win_valid;
                        }
                    } else {
                        uint p = win_start + step;
                        if (s.pad0 != 0u && p >= s.base_pos) {
                            tg_src[tid] = 1u;
                            tg_slot[tid] = p - s.base_pos;
                        } else {
                            tg_src[tid] = 2u;
                            tg_slot[tid] = p % s.window_size;
                        }
                    }
                } else {
                    uint ci = step - win_len;
                    int idx_v = use_idx ? comp_idxs[ulong(tok) * s.idx_topk + ci] : int(ci);
                    if (idx_v < 0) {
                        tg_src[tid] = 0u;
                        tg_slot[tid] = 0u;
                    } else {
                        tg_src[tid] = 3u;
                        tg_slot[tid] = uint(idx_v);
                    }
                }
            } else {
                tg_src[tid] = 0u;
                tg_slot[tid] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 1. S[32, 64] = Q[32, 512] @ K[64, 512]^T with double-buffered tg_kv!
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }
        load_kv(0, 0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int buf = 0;
        for (int dc = 0; dc < 8; ++dc) {
            auto tQc = tensor<device half, dextents<int, 2>, tensor_inline>(
                q_base + uint(dc) * 64u, dextents<int, 2>(BD, BM), array<int, 2>{1, 512});
            if (buf == 0) op_qk.run(tQc, tKV0, s_acc);
            else          op_qk.run(tQc, tKV1, s_acc);
            if (dc + 1 < 8) {
                load_kv(dc + 1, buf ^ 1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                buf ^= 1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tS = tensor<threadgroup float, extents<int, BK, BM>, tensor_inline>(tg_s, extents<int, BK, BM>());
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Exact FP32 online softmax over all 32 Q heads (8 SIMDs x 4 heads, 2 KV cols/lane)
        for (uint r = sg; r < uint(BM); r += 8u) {
            bool va = (tg_src[lane] != 0u);
            bool vb = (tg_src[lane + 32u] != 0u);
            float sa = va ? (tg_s[r * 64u + lane] * s.scale) : -INFINITY;
            float sb = vb ? (tg_s[r * 64u + lane + 32u] * s.scale) : -INFINITY;
            float m_tile = simd_max(max(sa, sb));
            float m_old = tg_m[r];
            float m_new = max(m_old, m_tile);
            float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            float pa = (va && isfinite(m_new)) ? exp(sa - m_new) : 0.0f;
            float pb = (vb && isfinite(m_new)) ? exp(sb - m_new) : 0.0f;
            float l_tile = simd_sum(pa + pb);
            tg_p[r * 64u + lane] = half(pa);
            tg_p[r * 64u + lane + 32u] = half(pb);
            if (lane == 0u) {
                tg_m[r] = m_new;
                tg_alpha[r] = alpha;
                tg_l[r] = tg_l[r] * alpha + l_tile;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale O accumulators and run O[32, 512] += P[32, 64] @ KV[64, 512] (double-buffered!)
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < o0.get_capacity(); ++i) {
            if (o0.is_valid_element(i)) {
                float al = tg_alpha[o_row[i]];
                o0[i] *= al; o1[i] *= al; o2[i] *= al; o3[i] *= al;
                o4[i] *= al; o5[i] *= al; o6[i] *= al; o7[i] *= al;
            }
        }
        load_kv(0, 0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf = 0;
        for (int dc = 0; dc < 8; ++dc) {
            if (buf == 0) {
                if (dc == 0)      op_pv.run(tP, tKV0, o0);
                else if (dc == 1) op_pv.run(tP, tKV0, o1);
                else if (dc == 2) op_pv.run(tP, tKV0, o2);
                else if (dc == 3) op_pv.run(tP, tKV0, o3);
                else if (dc == 4) op_pv.run(tP, tKV0, o4);
                else if (dc == 5) op_pv.run(tP, tKV0, o5);
                else if (dc == 6) op_pv.run(tP, tKV0, o6);
                else              op_pv.run(tP, tKV0, o7);
            } else {
                if (dc == 0)      op_pv.run(tP, tKV1, o0);
                else if (dc == 1) op_pv.run(tP, tKV1, o1);
                else if (dc == 2) op_pv.run(tP, tKV1, o2);
                else if (dc == 3) op_pv.run(tP, tKV1, o3);
                else if (dc == 4) op_pv.run(tP, tKV1, o4);
                else if (dc == 5) op_pv.run(tP, tKV1, o5);
                else if (dc == 6) op_pv.run(tP, tKV1, o6);
                else              op_pv.run(tP, tKV1, o7);
            }
            if (dc + 1 < 8) {
                load_kv(dc + 1, buf ^ 1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                buf ^= 1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Normalize by tg_l + FUSED inverse RoPE on dc == 7 (dims 448..511) + store float4!
    auto tO = tensor<threadgroup float, extents<int, BD, BM>, tensor_inline>(tg_s, extents<int, BD, BM>());
    device float4 *out4 = reinterpret_cast<device float4 *>(o_buf + (ulong(tok) * s.n_heads + h0) * 512ul);
    for (int dc = 0; dc < 8; ++dc) {
        if (dc == 0)      o0.store(tO);
        else if (dc == 1) o1.store(tO);
        else if (dc == 2) o2.store(tO);
        else if (dc == 3) o3.store(tO);
        else if (dc == 4) o4.store(tO);
        else if (dc == 5) o5.store(tO);
        else if (dc == 6) o6.store(tO);
        else              o7.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint d4 = uint(dc) * 16u;
        if (dc < 7 || s.rope_dim == 0u) {
            for (uint idx = tid; idx < 512u; idx += 256u) {
                uint h = idx >> 4;
                uint c4_o = idx & 15u;
                float inv_l = 1.0f / tg_l[h];
                float4 y = reinterpret_cast<threadgroup const float4 *>(tg_s)[idx] * inv_l;
                if (!isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w)) {
                    atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
                }
                out4[ulong(h) * 128ul + d4 + c4_o] = y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint idx = tid; idx < 512u; idx += 256u) {
                uint h = idx >> 4;
                float inv_l = 1.0f / tg_l[h];
                reinterpret_cast<threadgroup float4 *>(tg_s)[idx] *= inv_l;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint half_rd = s.rope_dim >> 1;
            uint start_c = 64u - s.rope_dim;
            for (uint p = tid; p < uint(BM) * half_rd; p += 256u) {
                uint h = p / half_rd;
                uint k = p % half_rd;
                float theta = float(pos) * inv_freq[k];
                float cs = cos(theta), sn = sin(theta);
                uint idx = h * 64u + start_c + k * 2u;
                float a = tg_s[idx], b = tg_s[idx + 1u];
                tg_s[idx]      =  a * cs + b * sn;
                tg_s[idx + 1u] = -a * sn + b * cs;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint idx = tid; idx < 512u; idx += 256u) {
                uint h = idx >> 4;
                uint c4_o = idx & 15u;
                float4 y = reinterpret_cast<threadgroup const float4 *>(tg_s)[idx];
                if (!isfinite(y.x) || !isfinite(y.y) || !isfinite(y.z) || !isfinite(y.w)) {
                    atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
                }
                out4[ulong(h) * 128ul + d4 + c4_o] = y;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Metal 4.1 NAX Batched DSA Indexer Scoring: BM=64 tokens x BN=64 keys, BD=64 (idx_dim=128)
// Replaces O(N^2) scalar SIMT ds_idx_score on prefill (64x less K bandwidth + candidate skip!)
// Grid: (ceil(score_stride / 64), ceil(count / 64), 1), TG: (256, 1, 1) (NSG = 8).
// ---------------------------------------------------------------------------
kernel void ds_idx_score_nax(constant DsIdxShape &s [[buffer(0)]],
                             device const float *q_all [[buffer(1)]],
                             device const float *w_all [[buffer(2)]],
                             device const uchar *idx_k [[buffer(3)]],
                             device const float *idx_k_scales [[buffer(4)]],
                             device const uchar *cand_mask [[buffer(5)]],
                             device float *scores [[buffer(6)]],
                             device const uint *stop [[buffer(7)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    if (*stop) return;
    constexpr int BM = 64, BN = 64, BD = 64, NSG = 8;
    uint j0 = group.x * uint(BN);
    uint t0 = group.y * uint(BM);
    if (t0 >= s.count || j0 >= s.score_stride) return;
    uint t_len = min(uint(BM), s.count - t0);
    uint c_len = min(uint(BN), s.score_stride - j0);
    uint max_clen = (s.base_pos + t0 + t_len) / s.ratio;

    // Upper-triangle causal tile: all keys j >= max_clen -> write -INFINITY and exit!
    if (j0 >= max_clen) {
        for (uint idx = tid; idx < uint(BM * BN); idx += 256u) {
            uint r = idx >> 6;
            uint c = idx & 63u;
            if (r < t_len && c < c_len) {
                scores[ulong(t0 + r) * s.score_stride + (j0 + c)] = -INFINITY;
            }
        }
        return;
    }

    // Optional level-2 candidate block early-skip if entire 64x64 tile is masked out!
    uint cm_stride = (s.uses_candidates != 0u)
        ? (s.pad0 ? s.pad0 : ((s.score_stride + s.cand_block_size - 1u) / s.cand_block_size))
        : 0u;
    threadgroup atomic_uint any_active;
    if (s.uses_candidates != 0u && cand_mask != nullptr) {
        if (tid == 0u) atomic_store_explicit(&any_active, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint local_act = 0u;
        for (uint idx = tid; idx < uint(BM * BN); idx += 256u) {
            uint r = idx >> 6;
            uint c = idx & 63u;
            if (r < t_len && c < c_len &&
                cand_mask[ulong(t0 + r) * cm_stride + ((j0 + c) / s.cand_block_size)] != 0u) {
                local_act = 1u;
            }
        }
        if (local_act != 0u) atomic_store_explicit(&any_active, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&any_active, memory_order_relaxed) == 0u) {
            for (uint idx = tid; idx < uint(BM * BN); idx += 256u) {
                uint r = idx >> 6;
                uint c = idx & 63u;
                if (r < t_len && c < c_len) {
                    scores[ulong(t0 + r) * s.score_stride + (j0 + c)] = -INFINITY;
                }
            }
            return;
        }
    }

    uint k_len = min(uint(BN), max_clen - j0);
    threadgroup uint smem[4096];  // 16 KB: tg_q[64 * 128] half aliased with tg_out[64 * 64] float
    threadgroup float tg_w[BM];   // 256 B
    threadgroup half *tg_q = reinterpret_cast<threadgroup half *>(smem);
    threadgroup half4 *tg_q4 = reinterpret_cast<threadgroup half4 *>(smem);
    threadgroup float *tg_out = reinterpret_cast<threadgroup float *>(smem);

    device half *idx_k_h = const_cast<device half *>(reinterpret_cast<device const half *>(idx_k));
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BD, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tQ0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_q, dextents<int, 2>(BD, BM), array<int, 2>{1, 128});
    auto tQ1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(tg_q + 64u, dextents<int, 2>(BD, BM), array<int, 2>{1, 128});
    auto tK0 = tensor<device half, dextents<int, 2>, tensor_inline>(
        idx_k_h + ulong(j0) * 128ul, dextents<int, 2>(BD, int(k_len)), array<int, 2>{1, 128});
    auto tK1 = tensor<device half, dextents<int, 2>, tensor_inline>(
        idx_k_h + ulong(j0) * 128ul + 64ul, dextents<int, 2>(BD, int(k_len)), array<int, 2>{1, 128});

    auto tot = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
    auto s_acc = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK0), float>();
    uchar row_id[32];
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
        if (tot.is_valid_element(i)) {
            tot[i] = 0.0f;
            row_id[i] = uchar(tot.get_multidimensional_index(i)[1]);
        }
    }

    float d_scale = rsqrt(128.0f);
    float h_scale = rsqrt(float(s.idx_heads));
    uint q_tok_stride = s.idx_heads * 128u;

    for (uint h = 0u; h < s.idx_heads; ++h) {
        if (tid < uint(BM)) {
            tg_w[tid] = (tid < t_len) ? (w_all[ulong(t0 + tid) * s.idx_heads + h] * h_scale) : 0.0f;
        }
        for (uint idx = tid; idx < 2048u; idx += 256u) {
            uint r = idx >> 5;
            uint c4 = idx & 31u;
            if (r < t_len) {
                device const float4 *src4 = reinterpret_cast<device const float4 *>(
                    q_all + ulong(t0 + r) * q_tok_stride + ulong(h) * 128u);
                tg_q4[idx] = half4(src4[c4] * d_scale);
            } else {
                tg_q4[idx] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < s_acc.get_capacity(); ++i) {
            if (s_acc.is_valid_element(i)) s_acc[i] = 0.0f;
        }
        op.run(tQ0, tK0, s_acc);
        op.run(tQ1, tK1, s_acc);

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < tot.get_capacity(); ++i) {
            if (tot.is_valid_element(i)) {
                tot[i] = fma(max(s_acc[i], 0.0f), tg_w[row_id[i]], tot[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    auto tOut = tensor<threadgroup float, extents<int, BN, BM>, tensor_inline>(tg_out, extents<int, BN, BM>());
    tot.store(tOut);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < uint(BM * BN); idx += 256u) {
        uint r = idx >> 6;
        uint c = idx & 63u;
        if (r < t_len && c < c_len) {
            uint j = j0 + c;
            uint clen = (s.base_pos + t0 + r + 1u) / s.ratio;
            bool ok = (j < clen);
            if (ok && s.uses_candidates != 0u && cand_mask != nullptr) {
                ok = (cand_mask[ulong(t0 + r) * cm_stride + (j / s.cand_block_size)] != 0u);
            }
            scores[ulong(t0 + r) * s.score_stride + j] = ok ? tg_out[idx] : -INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------
// Direct-Strided Metal 4.1 NAX Grouped BF16 wo_a (1 dispatch, 0 group_slice!)
// Grid: (ceil(o_lora_rank / 64), ceil(count / 64), o_groups), TG: (128, 1, 1).
// ---------------------------------------------------------------------------
#if __METAL_VERSION__ >= 410
kernel void ds_wo_a_grouped_bf16_nax(constant DsWoAShape &s [[buffer(0)]],
                                     device const float *o_in [[buffer(1)]],
                                     device bfloat *wo_a [[buffer(2)]],
                                     device float *y_out [[buffer(3)]],
                                     device const uint *stop [[buffer(4)]],
                                     uint3 tgid [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    if (*stop) return;
    constexpr int BM = 64, BN = 64, BK = 64;
    uint g = tgid.z;
    int m0 = int(tgid.y) * BM;
    int n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(s.count) - m0);
    int n_rem = min(BN, int(s.o_lora_rank) - n0);
    if (g >= s.o_groups || m_rem <= 0 || n_rem <= 0) return;

    uint gin = s.group_in;
    ulong in_tok_stride = ulong(s.o_groups) * gin;
    ulong out_tok_stride = ulong(s.o_groups) * s.o_lora_rank;
    device bfloat *w_base = wo_a + ulong(g * s.o_lora_rank + uint(n0)) * gin;

    threadgroup bfloat A_tg[2][64 * 64]; // 16 KB double-buffered [BM=64, BK=64]
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA0 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(A_tg[0], dextents<int, 2>(BK, m_rem), array<int, 2>{1, BK});
    auto tA1 = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(A_tg[1], dextents<int, 2>(BK, m_rem), array<int, 2>{1, BK});
    auto tB_proto = tensor<device bfloat, dextents<int, 2>, tensor_inline>(w_base, dextents<int, 2>(BK, n_rem), array<int, 2>{1, int(gin)});
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB_proto), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    auto load_a = [&](int k_off, int buf_idx) {
        uint r_base = tid >> 4; // 0..7
        uint c4 = tid & 15u;    // 0..15 (16 * 4 = 64 floats)
        threadgroup bfloat4 *dst4 = reinterpret_cast<threadgroup bfloat4 *>(A_tg[buf_idx]);
        #pragma clang loop unroll(full)
        for (uint rb = 0u; rb < 64u; rb += 8u) {
            uint r = rb + r_base;
            bfloat4 bv = bfloat4(0.0bf);
            if (int(r) < m_rem) {
                ulong src_off = ulong(m0 + int(r)) * in_tok_stride + ulong(g) * gin + uint(k_off) + c4 * 4u;
                float4 fv = *reinterpret_cast<device const float4 *>(o_in + src_off);
                bv = bfloat4(fv);
            }
            dst4[r * 16u + c4] = bv;
        }
    };

    load_a(0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int buf = 0;
    for (uint k = 0u; k < gin; k += uint(BK)) {
        auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            w_base + k, dextents<int, 2>(BK, n_rem), array<int, 2>{1, int(gin)});
        if (buf == 0) op.run(tA0, tB, cT);
        else          op.run(tA1, tB, cT);
        if (k + uint(BK) < gin) {
            load_a(int(k + uint(BK)), buf ^ 1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        y_out + ulong(m0) * out_tok_stride + ulong(g * s.o_lora_rank + uint(n0)),
        dextents<int, 2>(n_rem, m_rem), array<int, 2>{1, int(out_tok_stride)});
    cT.store(tC);
}
#endif // __METAL_VERSION__ >= 410

// ---------------------------------------------------------------------------
// Metal 4.1 NAX 3-Bit Affine g64 BF16 MoE GEMM for Single-Pass Prefill!
// Exact 1 scale group (64 weights) = 1 BK=64 tile -> ZERO shuffles, ZERO spills!
// ---------------------------------------------------------------------------
struct DsPrefillTile {
    uint exp_idx;
    uint row_start;
    uint m_count;
    uint n_start;
};

struct DsPrefillMoeShape {
    uint hidden, inter, n_tiles, pad0;
    float swiglu_limit;
    uint pad1, pad2, pad3;
};

// Dequant 64 output rows x 64 weights (exact 1 group of 64!) of 3-bit affine g64 BF16 -> half[64*64]
inline void ds_u3_dequant_tile_64(device const uint *base, uint rows, uint cols,
                                  uint n0, uint k0, threadgroup half *W_tg, uint tid) {
    uint r_local = tid >> 1; // 0..63 (all 64 output rows in 1 pass!)
    uint half_k  = tid & 1u; // 0 = weights 0..31 (words 0..2), 1 = weights 32..63 (words 3..5)
    uint row_g = min(n0 + r_local, rows - 1u);
    uint w_row_words = (cols >> 5) * 3u;
    uint p_row_stride = cols >> 6;
    ulong w_total_words = ulong(rows) * w_row_words;
    ulong p_total = ulong(rows) * p_row_stride;

    device const uint *wr = base + ulong(row_g) * w_row_words + ((k0 >> 5) + half_k) * 3u;
    device const ushort *scales = reinterpret_cast<device const ushort *>(base + w_total_words);
    device const ushort *biases = scales + p_total;
    ulong gi = ulong(row_g) * p_row_stride + (k0 >> 6);

    float sc_f = unpack_bf16_1(scales[gi]);
    float bi_f = unpack_bf16_1(biases[gi]);
    half sc = half(sc_f);
    half bi = half(bi_f);

    uint u0 = wr[0];
    uint u1 = wr[1];
    uint u2 = wr[2];

    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + half_k * 32u);
    // 32 3-bit codes packed in (u0, u1, u2):
    //   0..9 in u0[0..29], 10 straddles u0[30..31]|u1[0], 11..20 in u1[1..30],
    //   21 straddles u1[31]|u2[0..1], 22..31 in u2[2..31]
    uint c10 = (u0 >> 30) | ((u1 & 1u) << 2);
    uint c21 = (u1 >> 31) | ((u2 & 3u) << 1);
    dst4[0] = fma(half4(u0 & 7u, (u0 >> 3) & 7u, (u0 >> 6) & 7u, (u0 >> 9) & 7u), sc, bi);
    dst4[1] = fma(half4((u0 >> 12) & 7u, (u0 >> 15) & 7u, (u0 >> 18) & 7u, (u0 >> 21) & 7u), sc, bi);
    dst4[2] = fma(half4((u0 >> 24) & 7u, (u0 >> 27) & 7u, c10, (u1 >> 1) & 7u), sc, bi);
    dst4[3] = fma(half4((u1 >> 4) & 7u, (u1 >> 7) & 7u, (u1 >> 10) & 7u, (u1 >> 13) & 7u), sc, bi);
    dst4[4] = fma(half4((u1 >> 16) & 7u, (u1 >> 19) & 7u, (u1 >> 22) & 7u, (u1 >> 25) & 7u), sc, bi);
    dst4[5] = fma(half4((u1 >> 28) & 7u, c21, (u2 >> 2) & 7u, (u2 >> 5) & 7u), sc, bi);
    dst4[6] = fma(half4((u2 >> 8) & 7u, (u2 >> 11) & 7u, (u2 >> 14) & 7u, (u2 >> 17) & 7u), sc, bi);
    dst4[7] = fma(half4((u2 >> 20) & 7u, (u2 >> 23) & 7u, (u2 >> 26) & 7u, (u2 >> 29) & 7u), sc, bi);
}

template <int BM>
inline void ds_prefill_u3_w13_nax_impl(constant DsPrefillMoeShape &s,
                                       device const DsExpertPlane3 *planes,
                                       device const DsPrefillTile *tiles,
                                       device half *x_packed,
                                       device half *h_packed,
                                       threadgroup half (*W_tg)[64 * 64],
                                       uint tile_id, uint tid) {
    if (tile_id >= s.n_tiles) return;
    DsPrefillTile tile = tiles[tile_id];
    uint m_rem = tile.m_count;
    uint n0 = tile.n_start;
    uint n_rem = min(64u, s.inter - n0);
    if (m_rem == 0u || n_rem == 0u) return;
    DsExpertPlane3 pl = planes[tile.exp_idx];
    if (pl.w1 == nullptr || pl.w3 == nullptr) return;

    constexpr int BN = 64, BK = 64;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA_proto = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_packed, dextents<int, 2>(BK, int(m_rem)), array<int, 2>{1, int(s.hidden)});
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[0], dextents<int, 2>(BK, BN));
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[1], dextents<int, 2>(BK, BN));
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA_proto), decltype(tW0), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA_proto), decltype(tW1), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
    }

    device half *a_base = x_packed + ulong(tile.row_start) * s.hidden;
    for (uint k = 0u; k < s.hidden; k += 64u) {
        ds_u3_dequant_tile_64(pl.w1, s.inter, s.hidden, n0, k, W_tg[0], tid);
        ds_u3_dequant_tile_64(pl.w3, s.inter, s.hidden, n0, k, W_tg[1], tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            a_base + k, dextents<int, 2>(BK, int(m_rem)), array<int, 2>{1, int(s.hidden)});
        op.run(tA, tW0, cG);
        op.run(tA, tW1, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint col = n0 + uint(idx[0]);
            if (r < m_rem && col < s.inter) {
                float v = ds_clamped_swiglu_val(cG[i], cU[i], s.swiglu_limit);
                h_packed[ulong(tile.row_start + r) * s.inter + col] = half(clamp(v, -65504.0f, 65504.0f));
            }
        }
    }
}

kernel void ds_prefill_u3_w13_nax_64(constant DsPrefillMoeShape &s [[buffer(0)]],
                                     device const DsExpertPlane3 *planes [[buffer(1)]],
                                     device const DsPrefillTile *tiles [[buffer(2)]],
                                     device half *x_packed [[buffer(3)]],
                                     device half *h_packed [[buffer(4)]],
                                     uint tile_id [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    ds_prefill_u3_w13_nax_impl<64>(s, planes, tiles, x_packed, h_packed, W_tg, tile_id, tid);
}

kernel void ds_prefill_u3_w13_nax_16(constant DsPrefillMoeShape &s [[buffer(0)]],
                                     device const DsExpertPlane3 *planes [[buffer(1)]],
                                     device const DsPrefillTile *tiles [[buffer(2)]],
                                     device half *x_packed [[buffer(3)]],
                                     device half *h_packed [[buffer(4)]],
                                     uint tile_id [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    ds_prefill_u3_w13_nax_impl<16>(s, planes, tiles, x_packed, h_packed, W_tg, tile_id, tid);
}

// Wide BM=128, NSG=8 (256 threads) NAX 3-bit fused w1+w3+SwiGLU for 16K/32K prefill:
// threads 0..127 dequant w1 & threads 128..255 dequant w3 CONCURRENTLY while amortizing
// each dequant tile across 128 tokens (4x less dequant work, identical 16 KB smem & regs!).
kernel void ds_prefill_u3_w13_nax_128(constant DsPrefillMoeShape &s [[buffer(0)]],
                                      device const DsExpertPlane3 *planes [[buffer(1)]],
                                      device const DsPrefillTile *tiles [[buffer(2)]],
                                      device half *x_packed [[buffer(3)]],
                                      device half *h_packed [[buffer(4)]],
                                      uint tile_id [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
    if (tile_id >= s.n_tiles) return;
    DsPrefillTile tile = tiles[tile_id];
    uint m_rem = tile.m_count;
    uint n0 = tile.n_start;
    uint n_rem = min(64u, s.inter - n0);
    if (m_rem == 0u || n_rem == 0u) return;
    DsExpertPlane3 pl = planes[tile.exp_idx];
    if (pl.w1 == nullptr || pl.w3 == nullptr) return;

    threadgroup half W_tg[2][64 * 64];
    constexpr int BM = 128, BN = 64, BK = 64;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<8>> op;

    auto tA_proto = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_packed, dextents<int, 2>(BK, int(m_rem)), array<int, 2>{1, int(s.hidden)});
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[0], dextents<int, 2>(BK, BN));
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[1], dextents<int, 2>(BK, BN));
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA_proto), decltype(tW0), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA_proto), decltype(tW1), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
    }

    device half *a_base = x_packed + ulong(tile.row_start) * s.hidden;
    for (uint k = 0u; k < s.hidden; k += 64u) {
        if (tid < 128u) {
            ds_u3_dequant_tile_64(pl.w1, s.inter, s.hidden, n0, k, W_tg[0], tid);
        } else {
            ds_u3_dequant_tile_64(pl.w3, s.inter, s.hidden, n0, k, W_tg[1], tid - 128u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            a_base + k, dextents<int, 2>(BK, int(m_rem)), array<int, 2>{1, int(s.hidden)});
        op.run(tA, tW0, cG);
        op.run(tA, tW1, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint col = n0 + uint(idx[0]);
            if (r < m_rem && col < s.inter) {
                float v = ds_clamped_swiglu_val(cG[i], cU[i], s.swiglu_limit);
                h_packed[ulong(tile.row_start + r) * s.inter + col] = half(clamp(v, -65504.0f, 65504.0f));
            }
        }
    }
}

template <int BM>
inline void ds_prefill_u3_w2_nax_impl(constant DsPrefillMoeShape &s,
                                      device const DsExpertPlane3 *planes,
                                      device const DsPrefillTile *tiles,
                                      device half *h_packed,
                                      device float *y_packed,
                                      threadgroup half (*W_tg)[64 * 64],
                                      uint tile_id, uint tid) {
    if (tile_id >= s.n_tiles) return;
    DsPrefillTile tile = tiles[tile_id];
    uint m_rem = tile.m_count;
    uint n0 = tile.n_start;
    uint n_rem = min(64u, s.hidden - n0);
    if (m_rem == 0u || n_rem == 0u) return;
    DsExpertPlane3 pl = planes[tile.exp_idx];
    if (pl.w2 == nullptr) return;

    constexpr int BN = 64, BK = 64;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto tA_proto = tensor<device half, dextents<int, 2>, tensor_inline>(
        h_packed, dextents<int, 2>(BK, int(m_rem)), array<int, 2>{1, int(s.inter)});
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[0], dextents<int, 2>(BK, BN));
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[1], dextents<int, 2>(BK, BN));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA_proto), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    ds_u3_dequant_tile_64(pl.w2, s.hidden, s.inter, n0, 0u, W_tg[0], tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half *a_base = h_packed + ulong(tile.row_start) * s.inter;
    int buf = 0;
    for (uint k = 0u; k < s.inter; k += 64u) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            a_base + k, dextents<int, 2>(BK, int(m_rem)), array<int, 2>{1, int(s.inter)});
        if (buf == 0) op.run(tA, tW0, cT);
        else          op.run(tA, tW1, cT);
        uint nk = k + 64u;
        if (nk < s.inter) {
            ds_u3_dequant_tile_64(pl.w2, s.hidden, s.inter, n0, nk, W_tg[buf ^ 1], tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        y_packed + ulong(tile.row_start) * s.hidden + n0,
        dextents<int, 2>(int(n_rem), int(m_rem)), array<int, 2>{1, int(s.hidden)});
    cT.store(tC);
}

kernel void ds_prefill_u3_w2_nax_64(constant DsPrefillMoeShape &s [[buffer(0)]],
                                    device const DsExpertPlane3 *planes [[buffer(1)]],
                                    device const DsPrefillTile *tiles [[buffer(2)]],
                                    device half *h_packed [[buffer(3)]],
                                    device float *y_packed [[buffer(4)]],
                                    uint tile_id [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    ds_prefill_u3_w2_nax_impl<64>(s, planes, tiles, h_packed, y_packed, W_tg, tile_id, tid);
}

kernel void ds_prefill_u3_w2_nax_16(constant DsPrefillMoeShape &s [[buffer(0)]],
                                    device const DsExpertPlane3 *planes [[buffer(1)]],
                                    device const DsPrefillTile *tiles [[buffer(2)]],
                                    device half *h_packed [[buffer(3)]],
                                    device float *y_packed [[buffer(4)]],
                                    uint tile_id [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    ds_prefill_u3_w2_nax_impl<16>(s, planes, tiles, h_packed, y_packed, W_tg, tile_id, tid);
}

// Wide BM=128, NSG=8 (256 threads) double-buffered NAX 3-bit w2 for 16K/32K prefill!
kernel void ds_prefill_u3_w2_nax_128(constant DsPrefillMoeShape &s [[buffer(0)]],
                                     device const DsExpertPlane3 *planes [[buffer(1)]],
                                     device const DsPrefillTile *tiles [[buffer(2)]],
                                     device half *h_packed [[buffer(3)]],
                                     device float *y_packed [[buffer(4)]],
                                     uint tile_id [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    if (tile_id >= s.n_tiles) return;
    DsPrefillTile tile = tiles[tile_id];
    uint m_rem = tile.m_count;
    uint n0 = tile.n_start;
    uint n_rem = min(64u, s.hidden - n0);
    if (m_rem == 0u || n_rem == 0u) return;
    DsExpertPlane3 pl = planes[tile.exp_idx];
    if (pl.w2 == nullptr) return;

    threadgroup half W_tg[2][64 * 64];
    constexpr int BM = 128, BN = 64, BK = 64;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<8>> op;

    auto tA_proto = tensor<device half, dextents<int, 2>, tensor_inline>(
        h_packed, dextents<int, 2>(BK, int(m_rem)), array<int, 2>{1, int(s.inter)});
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[0], dextents<int, 2>(BK, BN));
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[1], dextents<int, 2>(BK, BN));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA_proto), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    if (tid < 128u) {
        ds_u3_dequant_tile_64(pl.w2, s.hidden, s.inter, n0, 0u, W_tg[0], tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half *a_base = h_packed + ulong(tile.row_start) * s.inter;
    int buf = 0;
    for (uint k = 0u; k < s.inter; k += 64u) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            a_base + k, dextents<int, 2>(BK, int(m_rem)), array<int, 2>{1, int(s.inter)});
        if (buf == 0) op.run(tA, tW0, cT);
        else          op.run(tA, tW1, cT);
        uint nk = k + 64u;
        if (nk < s.inter) {
            if (tid < 128u) {
                ds_u3_dequant_tile_64(pl.w2, s.hidden, s.inter, n0, nk, W_tg[buf ^ 1], tid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        y_packed + ulong(tile.row_start) * s.hidden + n0,
        dextents<int, 2>(int(n_rem), int(m_rem)), array<int, 2>{1, int(s.hidden)});
    cT.store(tC);
}
#endif // __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

// ---------------------------------------------------------------------------
// Single-Pass Prefill Gather, Deterministic Scatter-Add, and Metal 3.2 SIMT Fallback
// ---------------------------------------------------------------------------
struct DsGatherShape {
    uint dim, total_rows, pad0, pad1;
};

kernel void ds_prefill_gather_f16(constant DsGatherShape &s [[buffer(0)]],
                                  device const float *full_xnorm [[buffer(1)]],
                                  device const uint *row_toks [[buffer(2)]],
                                  device half *x_packed [[buffer(3)]],
                                  uint2 pos [[thread_position_in_grid]]) {
    uint d = pos.x;
    uint row = pos.y;
    if (d >= s.dim || row >= s.total_rows) return;
    uint tok = row_toks[row];
    float v = full_xnorm[ulong(tok) * s.dim + d];
    x_packed[ulong(row) * s.dim + d] = half(clamp(v, -65504.0f, 65504.0f));
}

struct DsScatterTok {
    uint tok;
    uint n;
    uint rows[6];
    float wts[6];
};

struct DsScatterShape {
    uint dim, n_touched, pad0, pad1;
};

kernel void ds_prefill_scatter_add(constant DsScatterShape &s [[buffer(0)]],
                                   device const DsScatterTok *meta [[buffer(1)]],
                                   device const float *y_packed [[buffer(2)]],
                                   device float *full_sub [[buffer(3)]],
                                   device atomic_uint *invalid [[buffer(4)]],
                                   uint2 pos [[thread_position_in_grid]]) {
    uint d = pos.x;
    uint idx = pos.y;
    if (d >= s.dim || idx >= s.n_touched) return;
    DsScatterTok m = meta[idx];
    ulong dst_i = ulong(m.tok) * s.dim + d;
    float acc = full_sub[dst_i];
    for (uint i = 0u; i < m.n; ++i) {
        acc = fma(y_packed[ulong(m.rows[i]) * s.dim + d], m.wts[i], acc);
    }
    if (!isfinite(acc)) atomic_fetch_or_explicit(invalid, 1u << (m.tok & 31u), memory_order_relaxed);
    full_sub[dst_i] = acc;
}

struct DsPrefillSimtTile {
    uint exp_idx;
    uint row_start;
    uint m_count;
    uint n_start;
};

struct DsPrefillSimtShape {
    uint hidden, inter, n_tiles, pad0;
    float swiglu_limit;
    uint pad1, pad2, pad3;
};

// Metal 3.2 SIMT fallback for single-pass layer-by-layer prefill (reads full_xnorm via row_toks!)
// Grid: (ceil(inter / 2), n_tiles, 1), TG: (32, 1, 1) where each tile holds up to 8 rows!
kernel void ds_prefill_u3_w13_simt(constant DsPrefillSimtShape &s [[buffer(0)]],
                                   device const DsExpertPlane3 *planes [[buffer(1)]],
                                   device const DsPrefillSimtTile *tiles [[buffer(2)]],
                                   device const uint *row_toks [[buffer(3)]],
                                   device const float *full_xnorm [[buffer(4)]],
                                   device float *h_packed_f32 [[buffer(5)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    uint tid_idx = group.y;
    if (tid_idx >= s.n_tiles) return;
    uint row = group.x * 2u;
    if (row >= s.inter) return;
    DsPrefillSimtTile t = tiles[tid_idx];
    DsExpertPlane3 pl = planes[t.exp_idx];
    if (pl.w1 == nullptr || pl.w3 == nullptr || t.m_count == 0u) return;
    uint n = min(t.m_count, 8u);
    if ((s.hidden & 255u) == 0u && row + 1u < s.inter) {
        Seq3Row rtile[4] = {
            ds_u3_row(pl.w1, row + 0u, s.hidden, s.inter),
            ds_u3_row(pl.w1, row + 1u, s.hidden, s.inter),
            ds_u3_row(pl.w3, row + 0u, s.hidden, s.inter),
            ds_u3_row(pl.w3, row + 1u, s.hidden, s.inter),
        };
        uint inputs[8];
        for (uint i = 0u; i < n; ++i) inputs[i] = row_toks[t.row_start + i];
        for (uint i = n; i < 8u; ++i) inputs[i] = inputs[0];
        if (n == 8u) {
            float sum[8][4] = {};
            seq3_dot_at<4, 8, 1>(full_xnorm, inputs, rtile, s.hidden, lane, sum);
            if (lane == 0u) {
                for (uint i = 0u; i < 8u; ++i) {
                    device float *dst = h_packed_f32 + ulong(t.row_start + i) * s.inter + row;
                    dst[0] = ds_clamped_swiglu_val(sum[i][0], sum[i][2], s.swiglu_limit);
                    dst[1] = ds_clamped_swiglu_val(sum[i][1], sum[i][3], s.swiglu_limit);
                }
            }
        } else if (n >= 4u) {
            uint in4[4] = {inputs[0], inputs[1], inputs[2], inputs[3]};
            float sum[4][4] = {};
            seq3_dot_at<4, 4, 1>(full_xnorm, in4, rtile, s.hidden, lane, sum);
            if (lane == 0u) {
                for (uint i = 0u; i < 4u; ++i) {
                    device float *dst = h_packed_f32 + ulong(t.row_start + i) * s.inter + row;
                    dst[0] = ds_clamped_swiglu_val(sum[i][0], sum[i][2], s.swiglu_limit);
                    dst[1] = ds_clamped_swiglu_val(sum[i][1], sum[i][3], s.swiglu_limit);
                }
            }
            for (uint i = 4u; i < n; ++i) {
                uint in1[1] = {inputs[i]};
                float s1[1][4] = {};
                seq3_dot_at<4, 1, 1>(full_xnorm, in1, rtile, s.hidden, lane, s1);
                if (lane == 0u) {
                    device float *dst = h_packed_f32 + ulong(t.row_start + i) * s.inter + row;
                    dst[0] = ds_clamped_swiglu_val(s1[0][0], s1[0][2], s.swiglu_limit);
                    dst[1] = ds_clamped_swiglu_val(s1[0][1], s1[0][3], s.swiglu_limit);
                }
            }
        } else {
            for (uint i = 0u; i < n; ++i) {
                uint in1[1] = {inputs[i]};
                float s1[1][4] = {};
                seq3_dot_at<4, 1, 1>(full_xnorm, in1, rtile, s.hidden, lane, s1);
                if (lane == 0u) {
                    device float *dst = h_packed_f32 + ulong(t.row_start + i) * s.inter + row;
                    dst[0] = ds_clamped_swiglu_val(s1[0][0], s1[0][2], s.swiglu_limit);
                    dst[1] = ds_clamped_swiglu_val(s1[0][1], s1[0][3], s.swiglu_limit);
                }
            }
        }
    } else {
        for (uint i = 0u; i < n; ++i) {
            device const float *xt = full_xnorm + ulong(row_toks[t.row_start + i]) * s.hidden;
            for (uint r = 0u; r < 2u && row + r < s.inter; ++r) {
                float gv = ds_expert_dot_gen(pl.w1, xt, row + r, s.hidden, s.inter, 0u, lane);
                float uv = ds_expert_dot_gen(pl.w3, xt, row + r, s.hidden, s.inter, 0u, lane);
                if (lane == 0u) h_packed_f32[ulong(t.row_start + i) * s.inter + row + r] =
                    ds_clamped_swiglu_val(gv, uv, s.swiglu_limit);
            }
        }
    }
}

kernel void ds_prefill_u3_w2_simt(constant DsPrefillSimtShape &s [[buffer(0)]],
                                  device const DsExpertPlane3 *planes [[buffer(1)]],
                                  device const DsPrefillSimtTile *tiles [[buffer(2)]],
                                  device const float *h_packed_f32 [[buffer(3)]],
                                  device float *y_packed [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint tid_idx = group.y;
    if (tid_idx >= s.n_tiles) return;
    uint row = group.x * 4u;
    if (row >= s.hidden) return;
    DsPrefillSimtTile t = tiles[tid_idx];
    DsExpertPlane3 pl = planes[t.exp_idx];
    if (pl.w2 == nullptr || t.m_count == 0u) return;
    uint n = min(t.m_count, 8u);
    if ((s.inter & 255u) == 0u && row + 3u < s.hidden) {
        Seq3Row rtile[4] = {
            ds_u3_row(pl.w2, row + 0u, s.inter, s.hidden),
            ds_u3_row(pl.w2, row + 1u, s.inter, s.hidden),
            ds_u3_row(pl.w2, row + 2u, s.inter, s.hidden),
            ds_u3_row(pl.w2, row + 3u, s.inter, s.hidden),
        };
        device const float *hb = h_packed_f32 + ulong(t.row_start) * s.inter;
        if (n == 8u) {
            float sum[8][4] = {};
            seq3_dot<4, 8, 1>(hb, rtile, s.inter, lane, sum);
            if (lane == 0u) {
                for (uint i = 0u; i < 8u; ++i) {
                    device float *dst = y_packed + ulong(t.row_start + i) * s.hidden + row;
                    dst[0] = sum[i][0]; dst[1] = sum[i][1]; dst[2] = sum[i][2]; dst[3] = sum[i][3];
                }
            }
        } else if (n >= 4u) {
            float sum[4][4] = {};
            seq3_dot<4, 4, 1>(hb, rtile, s.inter, lane, sum);
            if (lane == 0u) {
                for (uint i = 0u; i < 4u; ++i) {
                    device float *dst = y_packed + ulong(t.row_start + i) * s.hidden + row;
                    dst[0] = sum[i][0]; dst[1] = sum[i][1]; dst[2] = sum[i][2]; dst[3] = sum[i][3];
                }
            }
            for (uint i = 4u; i < n; ++i) {
                float s1[1][4] = {};
                seq3_dot<4, 1, 1>(hb + ulong(i) * s.inter, rtile, s.inter, lane, s1);
                if (lane == 0u) {
                    device float *dst = y_packed + ulong(t.row_start + i) * s.hidden + row;
                    dst[0] = s1[0][0]; dst[1] = s1[0][1]; dst[2] = s1[0][2]; dst[3] = s1[0][3];
                }
            }
        } else {
            for (uint i = 0u; i < n; ++i) {
                float s1[1][4] = {};
                seq3_dot<4, 1, 1>(hb + ulong(i) * s.inter, rtile, s.inter, lane, s1);
                if (lane == 0u) {
                    device float *dst = y_packed + ulong(t.row_start + i) * s.hidden + row;
                    dst[0] = s1[0][0]; dst[1] = s1[0][1]; dst[2] = s1[0][2]; dst[3] = s1[0][3];
                }
            }
        }
    } else {
        for (uint i = 0u; i < n; ++i) {
            device const float *ht = h_packed_f32 + ulong(t.row_start + i) * s.inter;
            for (uint r = 0u; r < 4u && row + r < s.hidden; ++r) {
                float v = ds_expert_dot_gen(pl.w2, ht, row + r, s.inter, s.hidden, 0u, lane);
                if (lane == 0u) y_packed[ulong(t.row_start + i) * s.hidden + row + r] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Stop-Aware Metal 4.1 Hardware NAX MXFP8 / BF16 / Fused Clamped-SwiGLU Kernels
// Enables multi-layer single-CB verify (M=2..8) at 100% NAX with zero CPU waits!
// ---------------------------------------------------------------------------
#if __METAL_VERSION__ >= 410 && defined(__HAVE_TENSOR__) && defined(__HAVE_TENSOR_MULTIPLANE__) && defined(__HAVE_PACKED_NUMERIC__)

struct DsStopCastParams {
    uint count;
    uint pad0;
    ulong stop_addr;
};

kernel void ds_cast_f32_to_f16_stop(device const float *src [[buffer(0)]],
                                    device half *dst [[buffer(1)]],
                                    constant DsStopCastParams &p [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count || (p.stop_addr != 0ul && *reinterpret_cast<device const uint *>(p.stop_addr) != 0u)) return;
    dst[gid] = half(clamp(src[gid], -65504.0f, 65504.0f));
}

kernel void ds_cast_f32_to_bf16_stop(device const float *src [[buffer(0)]],
                                     device bfloat *dst [[buffer(1)]],
                                     constant DsStopCastParams &p [[buffer(2)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count || (p.stop_addr != 0ul && *reinterpret_cast<device const uint *>(p.stop_addr) != 0u)) return;
    dst[gid] = bfloat(src[gid]);
}

kernel void ds_reduce_splitk_stop(device const float *Part [[buffer(0)]],
                                  device float *C [[buffer(1)]],
                                  constant QuantMatParams &p [[buffer(2)]],
                                  uint gid [[thread_position_in_grid]]) {
    if (quant_stopped(p)) return;
    uint total = p.M * p.N;
    if (gid >= total) return;
    float s = 0.0f;
    for (uint sp = 0u; sp < p.splits; ++sp) s += Part[ulong(sp) * total + gid];
    C[gid] = s * p.tensor_scale;
}

template <int BM, int BN>
inline void ds_nax_mxfp8_stop_impl(device half *A, device uchar *W, device uchar *WS,
                                   device float *C, constant QuantMatParams &p, uint3 tgid) {
    if (quant_stopped(p)) return;
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    int splits = max(1, int(p.splits));
    int k_chunk = K / splits;
    int k0 = int(tgid.z) * k_chunk;
    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
        A + ulong(m0) * K + k0, dextents<int, 2>(k_chunk, m_rem), array<int, 2>{1, K});
    auto b_scales = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(
        WS + ulong(n0) * (K >> 5) + (k0 >> 5));
    using WPtr = typename tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline,
                                 tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>::data_handle_type;
    auto tB = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline,
                     tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(W + ulong(n0) * K + k0),
        dextents<int, 2>(k_chunk, n_rem), array<int, 2>{1, K}, b_scales);
    device float *dst = C + ulong(tgid.z) * p.M * N;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        dst + ulong(m0) * N + n0, dextents<int, 2>(n_rem, m_rem), array<int, 2>{1, N});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}

kernel void ds_nax_mxfp8_16x64_stop(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                    device uchar *WS [[buffer(2)]], device float *C [[buffer(3)]],
                                    constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    ds_nax_mxfp8_stop_impl<16, 64>(A, W, WS, C, p, tgid);
}

kernel void ds_nax_mxfp8_64x64_stop(device half *A [[buffer(0)]], device uchar *W [[buffer(1)]],
                                    device uchar *WS [[buffer(2)]], device float *C [[buffer(3)]],
                                    constant QuantMatParams &p [[buffer(4)]], uint3 tgid [[threadgroup_position_in_grid]]) {
    ds_nax_mxfp8_stop_impl<64, 64>(A, W, WS, C, p, tgid);
}

template <int BM, int BN>
inline void ds_nax_bf16_stop_impl(device bfloat *A, device bfloat *W, device float *C,
                                  constant QuantMatParams &p, uint3 tgid) {
    if (quant_stopped(p)) return;
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    int splits = max(1, int(p.splits));
    int k_chunk = K / splits;
    int k0 = int(tgid.z) * k_chunk;
    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        A + ulong(m0) * K + k0, dextents<int, 2>(k_chunk, m_rem), array<int, 2>{1, K});
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        W + ulong(n0) * K + k0, dextents<int, 2>(k_chunk, n_rem), array<int, 2>{1, K});
    device float *dst = C + ulong(tgid.z) * p.M * N;
    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        dst + ulong(m0) * N + n0, dextents<int, 2>(n_rem, m_rem), array<int, 2>{1, N});
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    op.run(tA, tB, tC);
}

kernel void ds_nax_bf16_16x64_stop(device bfloat *A [[buffer(0)]], device bfloat *W [[buffer(1)]],
                                   device float *C [[buffer(2)]], constant QuantMatParams &p [[buffer(3)]],
                                   uint3 tgid [[threadgroup_position_in_grid]]) {
    ds_nax_bf16_stop_impl<16, 64>(A, W, C, p, tgid);
}

kernel void ds_nax_bf16_64x64_stop(device bfloat *A [[buffer(0)]], device bfloat *W [[buffer(1)]],
                                   device float *C [[buffer(2)]], constant QuantMatParams &p [[buffer(3)]],
                                   uint3 tgid [[threadgroup_position_in_grid]]) {
    ds_nax_bf16_stop_impl<64, 64>(A, W, C, p, tgid);
}

// Fused Stop-Aware MXFP8 Shared-Expert w1 + w3 + Clamped SwiGLU (1 dispatch, 0 barriers!)
template <int BM, int BN>
inline void ds_nax_swiglu_mxfp8_stop_impl(device half *A, device uchar *WG, device uchar *SG,
                                          device uchar *WU, device uchar *SU,
                                          device float *Y, constant QuantMatParams &p, uint2 tgid) {
    if (quant_stopped(p)) return;
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    int m_rem = min(BM, int(p.M) - m0), n_rem = min(BN, int(p.N) - n0);
    if (m_rem <= 0 || n_rem <= 0) return;
    int K = int(p.K), N = int(p.N);
    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(A + ulong(m0) * K, dextents<int, 2>(K, m_rem));
    auto sg_sc = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(SG + ulong(n0) * (K >> 5));
    auto su_sc = tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>(SU + ulong(n0) * (K >> 5));
    using WPtr = typename tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline,
                                 tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>::data_handle_type;
    auto tG = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline,
                     tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(WG + ulong(n0) * K), dextents<int, 2>(K, n_rem), sg_sc);
    auto tU = tensor<device metal_fp8_e4m3_format, dextents<int, 2>, tensor_inline,
                     tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1>>(
        reinterpret_cast<WPtr>(WU + ulong(n0) * K), dextents<int, 2>(K, n_rem), su_sc);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, static_cast<int>(dynamic_extent), false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tG), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tU), float>();
    op.run(tA, tG, cG);
    op.run(tA, tU, cU);
    float limit = p.clamp_scale;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            int r = m0 + idx[1], col = n0 + idx[0];
            if (r < int(p.M) && col < N) {
                Y[ulong(r) * N + col] = ds_clamped_swiglu_val(cG[i], cU[i], limit);
            }
        }
    }
}

kernel void ds_nax_swiglu_mxfp8_16x64_stop(device half *A [[buffer(0)]],
                                           device uchar *WG [[buffer(1)]], device uchar *SG [[buffer(2)]],
                                           device uchar *WU [[buffer(3)]], device uchar *SU [[buffer(4)]],
                                           device float *Y [[buffer(5)]], constant QuantMatParams &p [[buffer(6)]],
                                           uint2 tgid [[threadgroup_position_in_grid]]) {
    ds_nax_swiglu_mxfp8_stop_impl<16, 64>(A, WG, SG, WU, SU, Y, p, tgid);
}

kernel void ds_nax_swiglu_mxfp8_64x64_stop(device half *A [[buffer(0)]],
                                           device uchar *WG [[buffer(1)]], device uchar *SG [[buffer(2)]],
                                           device uchar *WU [[buffer(3)]], device uchar *SU [[buffer(4)]],
                                           device float *Y [[buffer(5)]], constant QuantMatParams &p [[buffer(6)]],
                                           uint2 tgid [[threadgroup_position_in_grid]]) {
    ds_nax_swiglu_mxfp8_stop_impl<64, 64>(A, WG, SG, WU, SU, Y, p, tgid);
}
#endif // __METAL_VERSION__ >= 410 && ...

// ===========================================================================
// Native JANGT (v2_halfbits Viterbi Trellis L=12, V=2, H128) &
// JANGH (jangtq2 2/3/4-bit Odd-Cubic Lloyd-Max + H32) Kernels
// Zero intermediate materialization.
// ===========================================================================

struct DsJangProjParam {
    uint kind;       // 0=none, 1=JANGT, 2=JANGH
    uint kbits_x4;   // JANGT: 4=1.0, 5=1.25, 6=1.5, ..., 12=3.0, 14=3.5; JANGH: bits (2/3/4)
    uint w_words;    // uint32 words per row
    uint n_out_eff;  // JANGT: 0=no outliers, else n_out_disk (1..8)
    uint has_cs;     // JANGT: 1 if per-expert jt_cs present inside plane
    uint has_rot;    // 1 if WHT active (H128 for JANGT, H32 for JANGH)
    uint off_scale;  // byte offset inside plane to jt_scale (F32) or tq2_scales (F16)
    uint off_wout;   // byte offset inside plane to jt_wout (F16 [N, n_out_eff])
    uint off_ocol;   // byte offset inside plane to jt_ocol (I32 [n_out_eff])
    uint off_cs;     // byte offset inside plane to jt_cs (F32 [kin])
    uint mult;       // JANGT 0-LUT hash multiplier
    uint p_sum;      // bits per 4 steps (8 weights = 1 lane in 256-weight tile)
    uint d1, d2, d3; // bit offsets of steps 1, 2, 3 within aligned word a0
    uint xrot_by_slot; // 0 = index x_rot/x_sum by tok, 1 = index by slot
    float mu0, mu1, isd0, isd1;
};

struct DsWhtShape {
    uint cols, n_rows, has_su, check_sel;
    uint plane_idx, n_out_eff, has_cs, off_ocol;
    uint off_cs, pad0, pad1, pad2;
};

inline float4 ds_wht128_lane4(float4 v, uint lane) {
    float a0 = v.x + v.y, a1 = v.x - v.y;
    float a2 = v.z + v.w, a3 = v.z - v.w;
    float v0 = a0 + a2;
    float v1 = a1 + a3;
    float v2 = a0 - a2;
    float v3 = a1 - a3;
    #pragma clang loop unroll(full)
    for (uint s = 1u; s < 32u; s <<= 1u) {
        float u0 = simd_shuffle_xor(v0, s);
        float u1 = simd_shuffle_xor(v1, s);
        float u2 = simd_shuffle_xor(v2, s);
        float u3 = simd_shuffle_xor(v3, s);
        bool hi = (lane & s) != 0u;
        v0 = hi ? (u0 - v0) : (v0 + u0);
        v1 = hi ? (u1 - v1) : (v1 + u1);
        v2 = hi ? (u2 - v2) : (v2 + u2);
        v3 = hi ? (u3 - v3) : (v3 + u3);
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    return float4(v0, v1, v2, v3) * INV_SQRT128;
}

inline float ds_wht32_lane1(float v, uint lane) {
    #pragma clang loop unroll(full)
    for (uint s = 1u; s < 32u; s <<= 1u) {
        float u = simd_shuffle_xor(v, s);
        v = ((lane & s) != 0u) ? (u - v) : (v + u);
    }
    constexpr float INV_SQRT32 = 0.17677669529663687f;
    return v * INV_SQRT32;
}

// Orthonormal blockwise WHT-128 on `n_rows` rows + optional `su` multiply + (SE, SO) sums!
// Grid: (n_rows, 1, 1), TG: (256, 1, 1) (8 SIMDs loop over cols/128 blocks).
kernel void ds_wht128_rows(constant DsWhtShape &s [[buffer(0)]],
                           device const float *x_in [[buffer(1)]],
                           device const float *su [[buffer(2)]],
                           device float *x_rot [[buffer(3)]],
                           device float2 *x_sum [[buffer(4)]],
                           device const uint *stop [[buffer(5)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || row >= s.n_rows) return;
    threadgroup float tg_se[8], tg_so[8];
    uint n_blocks = s.cols >> 7;
    auto src4 = reinterpret_cast<device const float4 *>(x_in + ulong(row) * s.cols);
    auto su4  = reinterpret_cast<device const float4 *>(su);
    auto dst4 = reinterpret_cast<device float4 *>(x_rot + ulong(row) * s.cols);
    float lse = 0.0f, lso = 0.0f;
    for (uint b = sg; b < n_blocks; b += 8u) {
        uint idx4 = (b << 5) + lane;
        float4 v = src4[idx4];
        if (s.has_su != 0u) v *= su4[idx4];
        float4 r = ds_wht128_lane4(v, lane);
        dst4[idx4] = r;
        lse += r.x + r.z;
        lso += r.y + r.w;
    }
    float sse = simd_sum(lse);
    float sso = simd_sum(lso);
    if (lane == 0u) { tg_se[sg] = sse; tg_so[sg] = sso; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gse = simd_sum(lane < 8u ? tg_se[lane] : 0.0f);
        float gso = simd_sum(lane < 8u ? tg_so[lane] : 0.0f);
        if (lane == 0u) x_sum[row] = float2(gse, gso);
    }
}

// Per-slot WHT-128 fusing `su * cs[e]` + per-expert `ocol[e]` zeroing + (SE, SO) sums!
// Used for down_proj (`plane_idx == 2`) and fallback per-expert gate/up (`plane_idx == 0/1`).
// Grid: (n_rows, 1, 1), TG: (256, 1, 1).
kernel void ds_wht128_slots(constant DsWhtShape &s [[buffer(0)]],
                            device const float *x_in [[buffer(1)]],
                            device const DsExpertPlane3 *selected [[buffer(2)]],
                            device const float *su [[buffer(3)]],
                            device float *x_rot [[buffer(4)]],
                            device float2 *x_sum [[buffer(5)]],
                            device const uint *stop [[buffer(6)]],
                            uint slot [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || slot >= s.n_rows) return;
    DsExpertPlane3 pl = selected[slot];
    device const uint *p_raw = (s.plane_idx == 0u) ? pl.w1 : (s.plane_idx == 1u) ? pl.w3 : pl.w2;
    if (p_raw == nullptr) return;
    device const uchar *p_bytes = reinterpret_cast<device const uchar *>(p_raw);
    threadgroup int tg_oc[8];
    threadgroup float tg_se[8], tg_so[8];
    uint n_oc = min(s.n_out_eff, 8u);
    if (tid < n_oc) {
        device const int *oc_ptr = reinterpret_cast<device const int *>(p_bytes + s.off_ocol);
        tg_oc[tid] = oc_ptr[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // For plane_idx 0/1 (gate/up per-expert fallback), x_in is indexed by tok = slot / top_k (passed in pad0).
    uint src_row = (s.pad0 > 0u) ? (slot / s.pad0) : slot;
    auto src4 = reinterpret_cast<device const float4 *>(x_in + ulong(src_row) * s.cols);
    auto su4  = reinterpret_cast<device const float4 *>(su);
    auto cs4  = (s.has_cs != 0u) ? reinterpret_cast<device const float4 *>(p_bytes + s.off_cs) : nullptr;
    auto dst4 = reinterpret_cast<device float4 *>(x_rot + ulong(slot) * s.cols);
    uint n_blocks = s.cols >> 7;
    float lse = 0.0f, lso = 0.0f;
    for (uint b = sg; b < n_blocks; b += 8u) {
        uint idx4 = (b << 5) + lane;
        float4 v = src4[idx4];
        if (s.has_su != 0u) v *= su4[idx4];
        if (cs4 != nullptr) v *= cs4[idx4];
        if (n_oc > 0u) {
            uint k0 = idx4 << 2;
            for (uint j = 0u; j < n_oc; ++j) {
                int c = tg_oc[j];
                if (c >= 0) {
                    uint cu = uint(c);
                    if (cu >= k0 && cu < k0 + 4u) {
                        uint r = cu - k0;
                        if (r == 0u) v.x = 0.0f;
                        else if (r == 1u) v.y = 0.0f;
                        else if (r == 2u) v.z = 0.0f;
                        else v.w = 0.0f;
                    }
                }
            }
        }
        float4 r = ds_wht128_lane4(v, lane);
        dst4[idx4] = r;
        lse += r.x + r.z;
        lso += r.y + r.w;
    }
    float sse = simd_sum(lse);
    float sso = simd_sum(lso);
    if (lane == 0u) { tg_se[sg] = sse; tg_so[sg] = sso; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gse = simd_sum(lane < 8u ? tg_se[lane] : 0.0f);
        float gso = simd_sum(lane < 8u ? tg_so[lane] : 0.0f);
        if (lane == 0u) x_sum[slot] = float2(gse, gso);
    }
}

// Orthonormal blockwise WHT-32 on `n_rows` rows (for JANGH experts!).
// Grid: (n_rows, 1, 1), TG: (256, 1, 1) (8 SIMDs loop over cols/32 blocks).
kernel void ds_wht32_rows(constant DsWhtShape &s [[buffer(0)]],
                          device const float *x_in [[buffer(1)]],
                          device float *x_rot [[buffer(2)]],
                          device const uint *stop [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop || row >= s.n_rows) return;
    uint n_blocks = s.cols >> 5;
    device const float *src = x_in + ulong(row) * s.cols;
    device float *dst = x_rot + ulong(row) * s.cols;
    for (uint b = sg; b < n_blocks; b += 8u) {
        uint idx = (b << 5) + lane;
        dst[idx] = ds_wht32_lane1(src[idx], lane);
    }
}

inline half2 ds_jangt_decode_raw_h(uint s, uint mult) {
    uint p = ((s * mult) & 0x8FFF8FFFu) | 0x30003000u;
    return as_type<half2>(p);
}

inline float2 ds_jangt_decode_raw(uint s, uint mult) {
    return float2(ds_jangt_decode_raw_h(s, mult));
}

inline void ds_jangt_extract_4(device const uint *row_w, uint m, constant DsJangProjParam &jp,
                               thread uint &s0, thread uint &s1, thread uint &s2, thread uint &s3) {
    uint bit0 = m * jp.p_sum;
    uint wi = bit0 >> 5;
    uint sh = bit0 & 31u;
    uint w0 = (wi < jp.w_words) ? row_w[wi] : 0u;
    uint w1 = (wi + 1u < jp.w_words) ? row_w[wi + 1u] : 0u;
    uint a0 = uint((ulong(w0) | (ulong(w1) << 32)) >> sh);
    s0 = a0 & 0xFFFu;
    s1 = (a0 >> jp.d1) & 0xFFFu;
    s2 = (a0 >> jp.d2) & 0xFFFu;
    if (jp.d3 <= 20u) {
        s3 = (a0 >> jp.d3) & 0xFFFu;
    } else {
        uint bit3 = bit0 + jp.d3;
        uint wi3 = bit3 >> 5;
        uint sh3 = bit3 & 31u;
        uint w3_0 = (wi3 < jp.w_words) ? row_w[wi3] : 0u;
        uint w3_1 = (wi3 + 1u < jp.w_words) ? row_w[wi3 + 1u] : 0u;
        uint a3 = uint((ulong(w3_0) | (ulong(w3_1) << 32)) >> sh3);
        s3 = a3 & 0xFFFu;
    }
}

// Balanced 2-way FMA tree (cuts serial FMA latency in half vs 4-deep chain!).
inline float ds_jangt_dot4(float a0, float a1, float a2, float a3, float b0, float b1, float b2, float b3) {
    return fma(a0, b0, a1 * b1) + fma(a2, b2, a3 * b3);
}

inline float ds_jangt_outlier_add(device const uchar *p_bytes, constant DsJangProjParam &jp,
                                  device const float *x_raw, uint max_cols, uint row, float y) {
    if (jp.n_out_eff == 0u) return y;
    device const int *oc = reinterpret_cast<device const int *>(p_bytes + jp.off_ocol);
    device const half *wo = reinterpret_cast<device const half *>(p_bytes + jp.off_wout) + ulong(row) * jp.n_out_eff;
    for (uint j = 0u; j < jp.n_out_eff; ++j) {
        int c = oc[j];
        if (c >= 0 && uint(c) < max_cols) y = fma(x_raw[uint(c)], float(wo[j]), y);
    }
    return y;
}

// ---------------------------------------------------------------------------
// Fused JANGT w1 + w3 + Clamped SwiGLU (M=1 decode fast path: 4 SIMDs x 2 rows = 8 rows/TG!)
// Works with ZERO tail on BOTH kin=5120 (20x256) and kin=2304 (9x256) and any kin % 256 == 0!
// Grid: (ceil(inter / 8), count * top_k, 1), TG: (128, 1, 1).
// ---------------------------------------------------------------------------
kernel void ds_moe_w13_swiglu_jangt(constant DsMoeShape &s [[buffer(0)]],
                                    constant DsJangProjParam &pg [[buffer(1)]],
                                    constant DsJangProjParam &pu [[buffer(2)]],
                                    device const DsExpertPlane3 *selected [[buffer(3)]],
                                    device const float *x_raw [[buffer(4)]],
                                    device const float *x_rot_g [[buffer(5)]],
                                    device const float2 *x_sum_g [[buffer(6)]],
                                    device const float *x_rot_u [[buffer(7)]],
                                    device const float2 *x_sum_u [[buffer(8)]],
                                    device float *hidden [[buffer(9)]],
                                    device const uint *stop [[buffer(10)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint row = (group.x * 4u + sg) * 2u;
    uint slot = group.y;
    if (row >= s.inter || slot >= s.count * s.top_k) return;
    device const uint *w1 = selected[slot].w1;
    device const uint *w3 = selected[slot].w3;
    if (w1 == nullptr || w3 == nullptr) return;
    uint tok = slot / s.top_k;
    uint idx_g = (pg.xrot_by_slot != 0u) ? slot : tok;
    uint idx_u = (pu.xrot_by_slot != 0u) ? slot : tok;
    bool same_xr = (pg.xrot_by_slot == 0u && pu.xrot_by_slot == 0u);
    auto xg4 = reinterpret_cast<device const float4 *>(x_rot_g + ulong(idx_g) * s.hidden);
    auto xu4 = same_xr ? xg4 : reinterpret_cast<device const float4 *>(x_rot_u + ulong(idx_u) * s.hidden);

    bool has_r1 = (row + 1u < s.inter);
    uint r1 = has_r1 ? (row + 1u) : row;
    device const uint *wg0 = w1 + ulong(row) * pg.w_words;
    device const uint *wg1 = w1 + ulong(r1)  * pg.w_words;
    device const uint *wu0 = w3 + ulong(row) * pu.w_words;
    device const uint *wu1 = w3 + ulong(r1)  * pu.w_words;

    float ag0_e = 0.0f, ag0_o = 0.0f, ag1_e = 0.0f, ag1_o = 0.0f;
    float au0_e = 0.0f, au0_o = 0.0f, au1_e = 0.0f, au1_o = 0.0f;
    uint n_tiles = s.hidden >> 8;
    for (uint ti = 0u; ti < n_tiles; ++ti) {
        uint m = (ti << 5) + lane;
        uint xb = m << 1;
        float4 g_x0 = xg4[xb], g_x1 = xg4[xb + 1u];
        float4 u_x0 = same_xr ? g_x0 : xu4[xb];
        float4 u_x1 = same_xr ? g_x1 : xu4[xb + 1u];

        uint s0, s1, s2, s3;
        ds_jangt_extract_4(wg0, m, pg, s0, s1, s2, s3);
        float2 d0 = ds_jangt_decode_raw(s0, pg.mult);
        float2 d1 = ds_jangt_decode_raw(s1, pg.mult);
        float2 d2 = ds_jangt_decode_raw(s2, pg.mult);
        float2 d3 = ds_jangt_decode_raw(s3, pg.mult);
        ag0_e += ds_jangt_dot4(d0.x, d1.x, d2.x, d3.x, g_x0.x, g_x0.z, g_x1.x, g_x1.z);
        ag0_o += ds_jangt_dot4(d0.y, d1.y, d2.y, d3.y, g_x0.y, g_x0.w, g_x1.y, g_x1.w);

        ds_jangt_extract_4(wg1, m, pg, s0, s1, s2, s3);
        d0 = ds_jangt_decode_raw(s0, pg.mult);
        d1 = ds_jangt_decode_raw(s1, pg.mult);
        d2 = ds_jangt_decode_raw(s2, pg.mult);
        d3 = ds_jangt_decode_raw(s3, pg.mult);
        ag1_e += ds_jangt_dot4(d0.x, d1.x, d2.x, d3.x, g_x0.x, g_x0.z, g_x1.x, g_x1.z);
        ag1_o += ds_jangt_dot4(d0.y, d1.y, d2.y, d3.y, g_x0.y, g_x0.w, g_x1.y, g_x1.w);

        ds_jangt_extract_4(wu0, m, pu, s0, s1, s2, s3);
        d0 = ds_jangt_decode_raw(s0, pu.mult);
        d1 = ds_jangt_decode_raw(s1, pu.mult);
        d2 = ds_jangt_decode_raw(s2, pu.mult);
        d3 = ds_jangt_decode_raw(s3, pu.mult);
        au0_e += ds_jangt_dot4(d0.x, d1.x, d2.x, d3.x, u_x0.x, u_x0.z, u_x1.x, u_x1.z);
        au0_o += ds_jangt_dot4(d0.y, d1.y, d2.y, d3.y, u_x0.y, u_x0.w, u_x1.y, u_x1.w);

        ds_jangt_extract_4(wu1, m, pu, s0, s1, s2, s3);
        d0 = ds_jangt_decode_raw(s0, pu.mult);
        d1 = ds_jangt_decode_raw(s1, pu.mult);
        d2 = ds_jangt_decode_raw(s2, pu.mult);
        d3 = ds_jangt_decode_raw(s3, pu.mult);
        au1_e += ds_jangt_dot4(d0.x, d1.x, d2.x, d3.x, u_x0.x, u_x0.z, u_x1.x, u_x1.z);
        au1_o += ds_jangt_dot4(d0.y, d1.y, d2.y, d3.y, u_x0.y, u_x0.w, u_x1.y, u_x1.w);
    }
    ag0_e = simd_sum(ag0_e); ag0_o = simd_sum(ag0_o);
    ag1_e = simd_sum(ag1_e); ag1_o = simd_sum(ag1_o);
    au0_e = simd_sum(au0_e); au0_o = simd_sum(au0_o);
    au1_e = simd_sum(au1_e); au1_o = simd_sum(au1_o);
    if (lane == 0u) {
        float2 sg_sum = x_sum_g[idx_g];
        float2 su_sum = same_xr ? sg_sum : x_sum_u[idx_u];
        device const uchar *b1 = reinterpret_cast<device const uchar *>(w1);
        device const uchar *b3 = reinterpret_cast<device const uchar *>(w3);
        device const float *sc_g = reinterpret_cast<device const float *>(b1 + pg.off_scale);
        device const float *sc_u = reinterpret_cast<device const float *>(b3 + pu.off_scale);
        device const float *xr_tok = x_raw + ulong(tok) * s.hidden;

        float g0 = ((ag0_e - pg.mu0 * sg_sum.x) * pg.isd0 + (ag0_o - pg.mu1 * sg_sum.y) * pg.isd1) * sc_g[row];
        float u0 = ((au0_e - pu.mu0 * su_sum.x) * pu.isd0 + (au0_o - pu.mu1 * su_sum.y) * pu.isd1) * sc_u[row];
        g0 = ds_jangt_outlier_add(b1, pg, xr_tok, s.hidden, row, g0);
        u0 = ds_jangt_outlier_add(b3, pu, xr_tok, s.hidden, row, u0);
        device float *dst = hidden + ulong(slot) * s.inter + row;
        dst[0] = ds_clamped_swiglu_val(g0, u0, s.swiglu_limit);
        if (has_r1) {
            float g1 = ((ag1_e - pg.mu0 * sg_sum.x) * pg.isd0 + (ag1_o - pg.mu1 * sg_sum.y) * pg.isd1) * sc_g[r1];
            float u1 = ((au1_e - pu.mu0 * su_sum.x) * pu.isd0 + (au1_o - pu.mu1 * su_sum.y) * pu.isd1) * sc_u[r1];
            g1 = ds_jangt_outlier_add(b1, pg, xr_tok, s.hidden, r1, g1);
            u1 = ds_jangt_outlier_add(b3, pu, xr_tok, s.hidden, r1, u1);
            dst[1] = ds_clamped_swiglu_val(g1, u1, s.swiglu_limit);
        }
    }
}

// Grouped Fused JANGT w1 + w3 + Clamped SwiGLU (count > 1 verify / MTP / overlap_hits!)
// Reads each unique expert ONCE across N in 1..8 slots, bit-exact K-order matching M=1!
// Grid: (ceil(inter / 4), max_g, 1), TG: (128, 1, 1) -> 4 SIMDs x 1 row = 4 rows/TG!
template <uint N>
inline void ds_moe_w13_jangt_grp_run(constant DsMoeShape &s, constant DsJangProjParam &pg,
                                     constant DsJangProjParam &pu, thread const DsExpertGroup3 &grp,
                                     device const float *x_raw,
                                     device const float *x_rot_g, device const float2 *x_sum_g,
                                     device const float *x_rot_u, device const float2 *x_sum_u,
                                     device float *hidden, uint row, uint lane) {
    uint idx_g[N], idx_u[N], toks[N];
    bool same_xr = (pg.xrot_by_slot == 0u && pu.xrot_by_slot == 0u);
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < N; ++i) {
        uint sl = grp.slots[i];
        uint tk = sl / s.top_k;
        toks[i] = tk;
        idx_g[i] = (pg.xrot_by_slot != 0u) ? sl : tk;
        idx_u[i] = (pu.xrot_by_slot != 0u) ? sl : tk;
    }
    device const uint *wg = grp.plane.w1 + ulong(row) * pg.w_words;
    device const uint *wu = grp.plane.w3 + ulong(row) * pu.w_words;
    auto xg4 = reinterpret_cast<device const float4 *>(x_rot_g);
    auto xu4 = same_xr ? xg4 : reinterpret_cast<device const float4 *>(x_rot_u);
    uint cols4 = s.hidden >> 2;
    uint n_tiles = s.hidden >> 8;

    float ag_e[N] = {}, ag_o[N] = {}, au_e[N] = {}, au_o[N] = {};
    for (uint ti = 0u; ti < n_tiles; ++ti) {
        uint m = (ti << 5) + lane;
        uint xb = m << 1;
        uint s0, s1, s2, s3;
        ds_jangt_extract_4(wg, m, pg, s0, s1, s2, s3);
        float2 g0 = ds_jangt_decode_raw(s0, pg.mult);
        float2 g1 = ds_jangt_decode_raw(s1, pg.mult);
        float2 g2 = ds_jangt_decode_raw(s2, pg.mult);
        float2 g3 = ds_jangt_decode_raw(s3, pg.mult);

        ds_jangt_extract_4(wu, m, pu, s0, s1, s2, s3);
        float2 u0 = ds_jangt_decode_raw(s0, pu.mult);
        float2 u1 = ds_jangt_decode_raw(s1, pu.mult);
        float2 u2 = ds_jangt_decode_raw(s2, pu.mult);
        float2 u3 = ds_jangt_decode_raw(s3, pu.mult);

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < N; ++i) {
            ulong bg = ulong(idx_g[i]) * cols4 + xb;
            float4 gx0 = xg4[bg], gx1 = xg4[bg + 1u];
            ag_e[i] += ds_jangt_dot4(g0.x, g1.x, g2.x, g3.x, gx0.x, gx0.z, gx1.x, gx1.z);
            ag_o[i] += ds_jangt_dot4(g0.y, g1.y, g2.y, g3.y, gx0.y, gx0.w, gx1.y, gx1.w);
            float4 ux0 = gx0, ux1 = gx1;
            if (!same_xr) {
                ulong bu = ulong(idx_u[i]) * cols4 + xb;
                ux0 = xu4[bu]; ux1 = xu4[bu + 1u];
            }
            au_e[i] += ds_jangt_dot4(u0.x, u1.x, u2.x, u3.x, ux0.x, ux0.z, ux1.x, ux1.z);
            au_o[i] += ds_jangt_dot4(u0.y, u1.y, u2.y, u3.y, ux0.y, ux0.w, ux1.y, ux1.w);
        }
    }
    device const uchar *b1 = reinterpret_cast<device const uchar *>(grp.plane.w1);
    device const uchar *b3 = reinterpret_cast<device const uchar *>(grp.plane.w3);
    float sc_g = reinterpret_cast<device const float *>(b1 + pg.off_scale)[row];
    float sc_u = reinterpret_cast<device const float *>(b3 + pu.off_scale)[row];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < N; ++i) {
        float ge = simd_sum(ag_e[i]), go = simd_sum(ag_o[i]);
        float ue = simd_sum(au_e[i]), uo = simd_sum(au_o[i]);
        if (lane == 0u) {
            float2 sg_sum = x_sum_g[idx_g[i]];
            float2 su_sum = same_xr ? sg_sum : x_sum_u[idx_u[i]];
            device const float *xr_tok = x_raw + ulong(toks[i]) * s.hidden;
            float gv = ((ge - pg.mu0 * sg_sum.x) * pg.isd0 + (go - pg.mu1 * sg_sum.y) * pg.isd1) * sc_g;
            float uv = ((ue - pu.mu0 * su_sum.x) * pu.isd0 + (uo - pu.mu1 * su_sum.y) * pu.isd1) * sc_u;
            gv = ds_jangt_outlier_add(b1, pg, xr_tok, s.hidden, row, gv);
            uv = ds_jangt_outlier_add(b3, pu, xr_tok, s.hidden, row, uv);
            hidden[ulong(grp.slots[i]) * s.inter + row] = ds_clamped_swiglu_val(gv, uv, s.swiglu_limit);
        }
    }
}

kernel void ds_moe_w13_swiglu_jangt_grp(constant DsMoeShape &s [[buffer(0)]],
                                        constant DsJangProjParam &pg [[buffer(1)]],
                                        constant DsJangProjParam &pu [[buffer(2)]],
                                        device const DsExpertGroup3 *groups [[buffer(3)]],
                                        device const uint *group_count [[buffer(4)]],
                                        device const float *x_raw [[buffer(5)]],
                                        device const float *x_rot_g [[buffer(6)]],
                                        device const float2 *x_sum_g [[buffer(7)]],
                                        device const float *x_rot_u [[buffer(8)]],
                                        device const float2 *x_sum_u [[buffer(9)]],
                                        device float *hidden [[buffer(10)]],
                                        device const uint *stop [[buffer(11)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint g = group.y;
    if (g >= *group_count) return;
    uint row = group.x * 4u + sg;
    if (row >= s.inter) return;
    DsExpertGroup3 grp = groups[g];
    if (grp.plane.w1 == nullptr || grp.plane.w3 == nullptr) return;
    if (grp.n == 8u) ds_moe_w13_jangt_grp_run<8>(s, pg, pu, grp, x_raw, x_rot_g, x_sum_g, x_rot_u, x_sum_u, hidden, row, lane);
    else if (grp.n == 7u) ds_moe_w13_jangt_grp_run<7>(s, pg, pu, grp, x_raw, x_rot_g, x_sum_g, x_rot_u, x_sum_u, hidden, row, lane);
    else if (grp.n == 6u) ds_moe_w13_jangt_grp_run<6>(s, pg, pu, grp, x_raw, x_rot_g, x_sum_g, x_rot_u, x_sum_u, hidden, row, lane);
    else if (grp.n == 5u) ds_moe_w13_jangt_grp_run<5>(s, pg, pu, grp, x_raw, x_rot_g, x_sum_g, x_rot_u, x_sum_u, hidden, row, lane);
    else if (grp.n == 4u) ds_moe_w13_jangt_grp_run<4>(s, pg, pu, grp, x_raw, x_rot_g, x_sum_g, x_rot_u, x_sum_u, hidden, row, lane);
    else if (grp.n == 3u) ds_moe_w13_jangt_grp_run<3>(s, pg, pu, grp, x_raw, x_rot_g, x_sum_g, x_rot_u, x_sum_u, hidden, row, lane);
    else if (grp.n == 2u) ds_moe_w13_jangt_grp_run<2>(s, pg, pu, grp, x_raw, x_rot_g, x_sum_g, x_rot_u, x_sum_u, hidden, row, lane);
    else ds_moe_w13_jangt_grp_run<1>(s, pg, pu, grp, x_raw, x_rot_g, x_sum_g, x_rot_u, x_sum_u, hidden, row, lane);
}

// ---------------------------------------------------------------------------
// Fused JANGT w2 + Weighted Combine + Shared Add (M=1 decode fast path!)
// 4 rows per TG, 1 SIMD per top_k rank (reads h_rot[slot] ONCE across 4 rows!).
// Grid: (ceil(hidden / 4), count, 1), TG: (top_k * 32, 1, 1).
// ---------------------------------------------------------------------------
kernel void ds_moe_w2_combine_jangt(constant DsMoeShape &s [[buffer(0)]],
                                    constant DsJangProjParam &pd [[buffer(1)]],
                                    device const DsExpertPlane3 *selected [[buffer(2)]],
                                    device const float *weights [[buffer(3)]],
                                    device const float *h_raw [[buffer(4)]],
                                    device const float *h_rot [[buffer(5)]],
                                    device const float2 *h_sum [[buffer(6)]],
                                    device const float *shared_out [[buffer(7)]],
                                    device float *mixture [[buffer(8)]],
                                    device atomic_uint *invalid [[buffer(9)]],
                                    device const uint *stop [[buffer(10)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float p0[16], p1[16], p2[16], p3[16], tg_w[16];
    uint row = group.x * 4u;
    uint tok = group.y;
    if (row >= s.hidden || tok >= s.count || sg >= s.top_k) return;
    uint slot = tok * s.top_k + sg;
    device const uint *w2 = selected[slot].w2;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    if (w2 != nullptr) {
        uint row1 = min(row + 1u, s.hidden - 1u);
        uint row2 = min(row + 2u, s.hidden - 1u);
        uint row3 = min(row + 3u, s.hidden - 1u);
        device const uint *wr0 = w2 + ulong(row)  * pd.w_words;
        device const uint *wr1 = w2 + ulong(row1) * pd.w_words;
        device const uint *wr2 = w2 + ulong(row2) * pd.w_words;
        device const uint *wr3 = w2 + ulong(row3) * pd.w_words;
        auto h4 = reinterpret_cast<device const float4 *>(h_rot + ulong(slot) * s.inter);
        float a0_e = 0.0f, a0_o = 0.0f, a1_e = 0.0f, a1_o = 0.0f;
        float a2_e = 0.0f, a2_o = 0.0f, a3_e = 0.0f, a3_o = 0.0f;
        uint n_tiles = s.inter >> 8;
        for (uint ti = 0u; ti < n_tiles; ++ti) {
            uint m = (ti << 5) + lane;
            uint xb = m << 1;
            float4 x0 = h4[xb], x1 = h4[xb + 1u];
            uint s0, s1, s2, s3;

            ds_jangt_extract_4(wr0, m, pd, s0, s1, s2, s3);
            float2 d0 = ds_jangt_decode_raw(s0, pd.mult);
            float2 d1 = ds_jangt_decode_raw(s1, pd.mult);
            float2 d2 = ds_jangt_decode_raw(s2, pd.mult);
            float2 d3 = ds_jangt_decode_raw(s3, pd.mult);
            a0_e += ds_jangt_dot4(d0.x, d1.x, d2.x, d3.x, x0.x, x0.z, x1.x, x1.z);
            a0_o += ds_jangt_dot4(d0.y, d1.y, d2.y, d3.y, x0.y, x0.w, x1.y, x1.w);

            ds_jangt_extract_4(wr1, m, pd, s0, s1, s2, s3);
            d0 = ds_jangt_decode_raw(s0, pd.mult);
            d1 = ds_jangt_decode_raw(s1, pd.mult);
            d2 = ds_jangt_decode_raw(s2, pd.mult);
            d3 = ds_jangt_decode_raw(s3, pd.mult);
            a1_e += ds_jangt_dot4(d0.x, d1.x, d2.x, d3.x, x0.x, x0.z, x1.x, x1.z);
            a1_o += ds_jangt_dot4(d0.y, d1.y, d2.y, d3.y, x0.y, x0.w, x1.y, x1.w);

            ds_jangt_extract_4(wr2, m, pd, s0, s1, s2, s3);
            d0 = ds_jangt_decode_raw(s0, pd.mult);
            d1 = ds_jangt_decode_raw(s1, pd.mult);
            d2 = ds_jangt_decode_raw(s2, pd.mult);
            d3 = ds_jangt_decode_raw(s3, pd.mult);
            a2_e += ds_jangt_dot4(d0.x, d1.x, d2.x, d3.x, x0.x, x0.z, x1.x, x1.z);
            a2_o += ds_jangt_dot4(d0.y, d1.y, d2.y, d3.y, x0.y, x0.w, x1.y, x1.w);

            ds_jangt_extract_4(wr3, m, pd, s0, s1, s2, s3);
            d0 = ds_jangt_decode_raw(s0, pd.mult);
            d1 = ds_jangt_decode_raw(s1, pd.mult);
            d2 = ds_jangt_decode_raw(s2, pd.mult);
            d3 = ds_jangt_decode_raw(s3, pd.mult);
            a3_e += ds_jangt_dot4(d0.x, d1.x, d2.x, d3.x, x0.x, x0.z, x1.x, x1.z);
            a3_o += ds_jangt_dot4(d0.y, d1.y, d2.y, d3.y, x0.y, x0.w, x1.y, x1.w);
        }
        a0_e = simd_sum(a0_e); a0_o = simd_sum(a0_o);
        a1_e = simd_sum(a1_e); a1_o = simd_sum(a1_o);
        a2_e = simd_sum(a2_e); a2_o = simd_sum(a2_o);
        a3_e = simd_sum(a3_e); a3_o = simd_sum(a3_o);
        if (lane == 0u) {
            float2 hs = h_sum[slot];
            device const uchar *b2 = reinterpret_cast<device const uchar *>(w2);
            device const float *sc = reinterpret_cast<device const float *>(b2 + pd.off_scale);
            device const float *hr = h_raw + ulong(slot) * s.inter;
            r0 = ds_jangt_outlier_add(b2, pd, hr, s.inter, row,  ((a0_e - pd.mu0 * hs.x) * pd.isd0 + (a0_o - pd.mu1 * hs.y) * pd.isd1) * sc[row]);
            r1 = ds_jangt_outlier_add(b2, pd, hr, s.inter, row1, ((a1_e - pd.mu0 * hs.x) * pd.isd0 + (a1_o - pd.mu1 * hs.y) * pd.isd1) * sc[row1]);
            r2 = ds_jangt_outlier_add(b2, pd, hr, s.inter, row2, ((a2_e - pd.mu0 * hs.x) * pd.isd0 + (a2_o - pd.mu1 * hs.y) * pd.isd1) * sc[row2]);
            r3 = ds_jangt_outlier_add(b2, pd, hr, s.inter, row3, ((a3_e - pd.mu0 * hs.x) * pd.isd0 + (a3_o - pd.mu1 * hs.y) * pd.isd1) * sc[row3]);
        }
    }
    if (lane == 0u) {
        p0[sg] = r0; p1[sg] = r1; p2[sg] = r2; p3[sg] = r3; tg_w[sg] = weights[slot];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u) {
        uint out_r = row + lane;
        if (out_r < s.hidden) {
            ulong idx = ulong(tok) * s.hidden + out_r;
            float total = (s.filter_mode == 2u)
                ? mixture[idx]
                : ((s.add_shared != 0u && shared_out != nullptr) ? shared_out[idx] : 0.0f);
            for (uint r = 0u; r < s.top_k; ++r) {
                float pv = (lane == 0u) ? p0[r] : (lane == 1u) ? p1[r] : (lane == 2u) ? p2[r] : p3[r];
                total = fma(pv, tg_w[r], total);
            }
            if (!isfinite(total)) atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
            mixture[idx] = total;
        }
    }
}

// Grouped JANGT w2 (count > 1 verify / MTP / overlap_hits! 4 SIMDs x 2 rows = 8 rows/TG!)
template <uint N>
inline void ds_moe_w2_jangt_grp_run(constant DsMoeShape &s, constant DsJangProjParam &pd,
                                    thread const DsExpertGroup3 &grp,
                                    device const float *h_raw, device const float *h_rot,
                                    device const float2 *h_sum, device float *slot_out,
                                    uint row, uint lane) {
    bool has_r1 = (row + 1u < s.hidden);
    uint r1 = has_r1 ? (row + 1u) : row;
    device const uint *wr0 = grp.plane.w2 + ulong(row) * pd.w_words;
    device const uint *wr1 = grp.plane.w2 + ulong(r1)  * pd.w_words;
    auto h4 = reinterpret_cast<device const float4 *>(h_rot);
    uint cols4 = s.inter >> 2;
    uint n_tiles = s.inter >> 8;

    float a0_e[N] = {}, a0_o[N] = {}, a1_e[N] = {}, a1_o[N] = {};
    for (uint ti = 0u; ti < n_tiles; ++ti) {
        uint m = (ti << 5) + lane;
        uint xb = m << 1;
        uint s0, s1, s2, s3;
        ds_jangt_extract_4(wr0, m, pd, s0, s1, s2, s3);
        float2 d00 = ds_jangt_decode_raw(s0, pd.mult);
        float2 d01 = ds_jangt_decode_raw(s1, pd.mult);
        float2 d02 = ds_jangt_decode_raw(s2, pd.mult);
        float2 d03 = ds_jangt_decode_raw(s3, pd.mult);

        ds_jangt_extract_4(wr1, m, pd, s0, s1, s2, s3);
        float2 d10 = ds_jangt_decode_raw(s0, pd.mult);
        float2 d11 = ds_jangt_decode_raw(s1, pd.mult);
        float2 d12 = ds_jangt_decode_raw(s2, pd.mult);
        float2 d13 = ds_jangt_decode_raw(s3, pd.mult);

        #pragma clang loop unroll(full)
        for (uint i = 0u; i < N; ++i) {
            ulong base4 = ulong(grp.slots[i]) * cols4 + xb;
            float4 x0 = h4[base4], x1 = h4[base4 + 1u];
            a0_e[i] += ds_jangt_dot4(d00.x, d01.x, d02.x, d03.x, x0.x, x0.z, x1.x, x1.z);
            a0_o[i] += ds_jangt_dot4(d00.y, d01.y, d02.y, d03.y, x0.y, x0.w, x1.y, x1.w);
            a1_e[i] += ds_jangt_dot4(d10.x, d11.x, d12.x, d13.x, x0.x, x0.z, x1.x, x1.z);
            a1_o[i] += ds_jangt_dot4(d10.y, d11.y, d12.y, d13.y, x0.y, x0.w, x1.y, x1.w);
        }
    }
    device const uchar *b2 = reinterpret_cast<device const uchar *>(grp.plane.w2);
    device const float *sc = reinterpret_cast<device const float *>(b2 + pd.off_scale);
    float sc0 = sc[row], sc1 = sc[r1];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < N; ++i) {
        float e0 = simd_sum(a0_e[i]), o0 = simd_sum(a0_o[i]);
        float e1 = simd_sum(a1_e[i]), o1 = simd_sum(a1_o[i]);
        if (lane == 0u) {
            uint sl = grp.slots[i];
            float2 hs = h_sum[sl];
            device const float *hr = h_raw + ulong(sl) * s.inter;
            device float *dst = slot_out + ulong(sl) * s.hidden + row;
            float y0 = ((e0 - pd.mu0 * hs.x) * pd.isd0 + (o0 - pd.mu1 * hs.y) * pd.isd1) * sc0;
            dst[0] = ds_jangt_outlier_add(b2, pd, hr, s.inter, row, y0);
            if (has_r1) {
                float y1 = ((e1 - pd.mu0 * hs.x) * pd.isd0 + (o1 - pd.mu1 * hs.y) * pd.isd1) * sc1;
                dst[1] = ds_jangt_outlier_add(b2, pd, hr, s.inter, r1, y1);
            }
        }
    }
}

kernel void ds_moe_w2_jangt_grp(constant DsMoeShape &s [[buffer(0)]],
                                constant DsJangProjParam &pd [[buffer(1)]],
                                device const DsExpertGroup3 *groups [[buffer(2)]],
                                device const uint *group_count [[buffer(3)]],
                                device const float *h_raw [[buffer(4)]],
                                device const float *h_rot [[buffer(5)]],
                                device const float2 *h_sum [[buffer(6)]],
                                device float *slot_out [[buffer(7)]],
                                device const uint *stop [[buffer(8)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint g = group.y;
    if (g >= *group_count) return;
    uint row = (group.x * 4u + sg) * 2u;
    if (row >= s.hidden) return;
    DsExpertGroup3 grp = groups[g];
    if (grp.plane.w2 == nullptr) return;
    if (grp.n == 8u) ds_moe_w2_jangt_grp_run<8>(s, pd, grp, h_raw, h_rot, h_sum, slot_out, row, lane);
    else if (grp.n == 7u) ds_moe_w2_jangt_grp_run<7>(s, pd, grp, h_raw, h_rot, h_sum, slot_out, row, lane);
    else if (grp.n == 6u) ds_moe_w2_jangt_grp_run<6>(s, pd, grp, h_raw, h_rot, h_sum, slot_out, row, lane);
    else if (grp.n == 5u) ds_moe_w2_jangt_grp_run<5>(s, pd, grp, h_raw, h_rot, h_sum, slot_out, row, lane);
    else if (grp.n == 4u) ds_moe_w2_jangt_grp_run<4>(s, pd, grp, h_raw, h_rot, h_sum, slot_out, row, lane);
    else if (grp.n == 3u) ds_moe_w2_jangt_grp_run<3>(s, pd, grp, h_raw, h_rot, h_sum, slot_out, row, lane);
    else if (grp.n == 2u) ds_moe_w2_jangt_grp_run<2>(s, pd, grp, h_raw, h_rot, h_sum, slot_out, row, lane);
    else ds_moe_w2_jangt_grp_run<1>(s, pd, grp, h_raw, h_rot, h_sum, slot_out, row, lane);
}

// ---------------------------------------------------------------------------
// JANGH (2/3/4-bit Odd-Cubic Lloyd-Max + Optional WHT-32) Decode & Grouped Kernels
// ---------------------------------------------------------------------------
inline float ds_jangh_level(uint q, uint bits) {
    if (bits == 2u) {
        constexpr float CB2[4] = {-1.5104438f, -0.45283124f, 0.45283124f, 1.5104438f};
        return CB2[q & 3u];
    }
    float half_lv = float((1u << bits) - 1u) * 0.5f;
    float u = float(q) - half_lv;
    float a = (bits == 3u) ? 0.47124999999999995f : 0.2405f;
    float b = (bits == 3u) ? 0.011599999999999997f : 0.002100000000000002f;
    return u * fma(b, u * u, a);
}

inline float4 ds_jangh_decode4(device const uint *wr, uint col0, uint bits) {
    uint mask = (1u << bits) - 1u;
    uint bit0 = col0 * bits;
    uint wi = bit0 >> 5;
    uint sh = bit0 & 31u;
    uint w0 = wr[wi];
    uint w1 = (sh + bits * 4u > 32u) ? wr[wi + 1u] : 0u;
    uint a0 = (sh == 0u) ? w0 : ((w0 >> sh) | (w1 << (32u - sh)));
    return float4(
        ds_jangh_level(a0 & mask, bits),
        ds_jangh_level((a0 >> bits) & mask, bits),
        ds_jangh_level((a0 >> (bits * 2u)) & mask, bits),
        ds_jangh_level((a0 >> (bits * 3u)) & mask, bits));
}

// Single-token JANGH w1 + w3 + Clamped SwiGLU (4 SIMDs x 2 rows = 8 rows/TG!)
kernel void ds_moe_w13_swiglu_jangh(constant DsMoeShape &s [[buffer(0)]],
                                    constant DsJangProjParam &pg [[buffer(1)]],
                                    constant DsJangProjParam &pu [[buffer(2)]],
                                    device const DsExpertPlane3 *selected [[buffer(3)]],
                                    device const float *x_rot [[buffer(4)]],
                                    device float *hidden [[buffer(5)]],
                                    device const uint *stop [[buffer(6)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint row = (group.x * 4u + sg) * 2u;
    uint slot = group.y;
    if (row >= s.inter || slot >= s.count * s.top_k) return;
    device const uint *w1 = selected[slot].w1;
    device const uint *w3 = selected[slot].w3;
    if (w1 == nullptr || w3 == nullptr) return;
    uint tok = slot / s.top_k;
    auto x4 = reinterpret_cast<device const float4 *>(x_rot + ulong(tok) * s.hidden);
    bool has_r1 = (row + 1u < s.inter);
    uint r1 = has_r1 ? (row + 1u) : row;
    device const uint *wg0 = w1 + ulong(row) * pg.w_words;
    device const uint *wg1 = w1 + ulong(r1)  * pg.w_words;
    device const uint *wu0 = w3 + ulong(row) * pu.w_words;
    device const uint *wu1 = w3 + ulong(r1)  * pu.w_words;
    uint bg = pg.kbits_x4, bu = pu.kbits_x4;
    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint col = lane * 4u; col < s.hidden; col += 128u) {
        float4 xv = x4[col >> 2];
        ag0 += dot(ds_jangh_decode4(wg0, col, bg), xv);
        ag1 += dot(ds_jangh_decode4(wg1, col, bg), xv);
        au0 += dot(ds_jangh_decode4(wu0, col, bu), xv);
        au1 += dot(ds_jangh_decode4(wu1, col, bu), xv);
    }
    ag0 = simd_sum(ag0); ag1 = simd_sum(ag1);
    au0 = simd_sum(au0); au1 = simd_sum(au1);
    if (lane == 0u) {
        device const half *scg = reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(w1) + pg.off_scale);
        device const half *scu = reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(w3) + pu.off_scale);
        device float *dst = hidden + ulong(slot) * s.inter + row;
        dst[0] = ds_clamped_swiglu_val(ag0 * float(scg[row]), au0 * float(scu[row]), s.swiglu_limit);
        if (has_r1) dst[1] = ds_clamped_swiglu_val(ag1 * float(scg[r1]), au1 * float(scu[r1]), s.swiglu_limit);
    }
}

kernel void ds_moe_w13_swiglu_jangh_grp(constant DsMoeShape &s [[buffer(0)]],
                                        constant DsJangProjParam &pg [[buffer(1)]],
                                        constant DsJangProjParam &pu [[buffer(2)]],
                                        device const DsExpertGroup3 *groups [[buffer(3)]],
                                        device const uint *group_count [[buffer(4)]],
                                        device const float *x_rot [[buffer(5)]],
                                        device float *hidden [[buffer(6)]],
                                        device const uint *stop [[buffer(7)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint g = group.y;
    if (g >= *group_count) return;
    uint row = group.x * 4u + sg;
    if (row >= s.inter) return;
    DsExpertGroup3 grp = groups[g];
    if (grp.plane.w1 == nullptr || grp.plane.w3 == nullptr) return;
    uint n = grp.n;
    uint toks[8];
    for (uint i = 0u; i < n; ++i) toks[i] = grp.slots[i] / s.top_k;
    device const uint *wg = grp.plane.w1 + ulong(row) * pg.w_words;
    device const uint *wu = grp.plane.w3 + ulong(row) * pu.w_words;
    auto x4 = reinterpret_cast<device const float4 *>(x_rot);
    uint cols4 = s.hidden >> 2;
    uint bg = pg.kbits_x4, bu = pu.kbits_x4;
    float ag[8] = {}, au[8] = {};
    for (uint col = lane * 4u; col < s.hidden; col += 128u) {
        float4 vg = ds_jangh_decode4(wg, col, bg);
        float4 vu = ds_jangh_decode4(wu, col, bu);
        uint c4 = col >> 2;
        for (uint i = 0u; i < n; ++i) {
            float4 xv = x4[ulong(toks[i]) * cols4 + c4];
            ag[i] += dot(vg, xv);
            au[i] += dot(vu, xv);
        }
    }
    float scg = float(reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(grp.plane.w1) + pg.off_scale)[row]);
    float scu = float(reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(grp.plane.w3) + pu.off_scale)[row]);
    for (uint i = 0u; i < n; ++i) {
        float gv = simd_sum(ag[i]) * scg;
        float uv = simd_sum(au[i]) * scu;
        if (lane == 0u) hidden[ulong(grp.slots[i]) * s.inter + row] = ds_clamped_swiglu_val(gv, uv, s.swiglu_limit);
    }
}

kernel void ds_moe_w2_combine_jangh(constant DsMoeShape &s [[buffer(0)]],
                                    constant DsJangProjParam &pd [[buffer(1)]],
                                    device const DsExpertPlane3 *selected [[buffer(2)]],
                                    device const float *weights [[buffer(3)]],
                                    device const float *h_rot [[buffer(4)]],
                                    device const float *shared_out [[buffer(5)]],
                                    device float *mixture [[buffer(6)]],
                                    device atomic_uint *invalid [[buffer(7)]],
                                    device const uint *stop [[buffer(8)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    threadgroup float p0[16], p1[16], p2[16], p3[16], tg_w[16];
    uint row = group.x * 4u;
    uint tok = group.y;
    if (row >= s.hidden || tok >= s.count || sg >= s.top_k) return;
    uint slot = tok * s.top_k + sg;
    device const uint *w2 = selected[slot].w2;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    if (w2 != nullptr) {
        uint row1 = min(row + 1u, s.hidden - 1u);
        uint row2 = min(row + 2u, s.hidden - 1u);
        uint row3 = min(row + 3u, s.hidden - 1u);
        device const uint *wr0 = w2 + ulong(row)  * pd.w_words;
        device const uint *wr1 = w2 + ulong(row1) * pd.w_words;
        device const uint *wr2 = w2 + ulong(row2) * pd.w_words;
        device const uint *wr3 = w2 + ulong(row3) * pd.w_words;
        auto h4 = reinterpret_cast<device const float4 *>(h_rot + ulong(slot) * s.inter);
        uint bd = pd.kbits_x4;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint col = lane * 4u; col < s.inter; col += 128u) {
            float4 hv = h4[col >> 2];
            a0 += dot(ds_jangh_decode4(wr0, col, bd), hv);
            a1 += dot(ds_jangh_decode4(wr1, col, bd), hv);
            a2 += dot(ds_jangh_decode4(wr2, col, bd), hv);
            a3 += dot(ds_jangh_decode4(wr3, col, bd), hv);
        }
        a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
        if (lane == 0u) {
            device const half *sc = reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(w2) + pd.off_scale);
            r0 = a0 * float(sc[row]);
            r1 = a1 * float(sc[row1]);
            r2 = a2 * float(sc[row2]);
            r3 = a3 * float(sc[row3]);
        }
    }
    if (lane == 0u) { p0[sg] = r0; p1[sg] = r1; p2[sg] = r2; p3[sg] = r3; tg_w[sg] = weights[slot]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u) {
        uint out_r = row + lane;
        if (out_r < s.hidden) {
            ulong idx = ulong(tok) * s.hidden + out_r;
            float total = (s.filter_mode == 2u)
                ? mixture[idx]
                : ((s.add_shared != 0u && shared_out != nullptr) ? shared_out[idx] : 0.0f);
            for (uint r = 0u; r < s.top_k; ++r) {
                float pv = (lane == 0u) ? p0[r] : (lane == 1u) ? p1[r] : (lane == 2u) ? p2[r] : p3[r];
                total = fma(pv, tg_w[r], total);
            }
            if (!isfinite(total)) atomic_fetch_or_explicit(invalid, 1u << (tok & 31u), memory_order_relaxed);
            mixture[idx] = total;
        }
    }
}

kernel void ds_moe_w2_jangh_grp(constant DsMoeShape &s [[buffer(0)]],
                                constant DsJangProjParam &pd [[buffer(1)]],
                                device const DsExpertGroup3 *groups [[buffer(2)]],
                                device const uint *group_count [[buffer(3)]],
                                device const float *h_rot [[buffer(4)]],
                                device float *slot_out [[buffer(5)]],
                                device const uint *stop [[buffer(6)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
    if (*stop) return;
    uint g = group.y;
    if (g >= *group_count) return;
    uint row = (group.x * 4u + sg) * 2u;
    if (row >= s.hidden) return;
    DsExpertGroup3 grp = groups[g];
    if (grp.plane.w2 == nullptr) return;
    uint n = grp.n;
    bool has_r1 = (row + 1u < s.hidden);
    uint r1 = has_r1 ? (row + 1u) : row;
    device const uint *wr0 = grp.plane.w2 + ulong(row) * pd.w_words;
    device const uint *wr1 = grp.plane.w2 + ulong(r1)  * pd.w_words;
    auto h4 = reinterpret_cast<device const float4 *>(h_rot);
    uint cols4 = s.inter >> 2;
    uint bd = pd.kbits_x4;
    float a0[8] = {}, a1[8] = {};
    for (uint col = lane * 4u; col < s.inter; col += 128u) {
        float4 v0 = ds_jangh_decode4(wr0, col, bd);
        float4 v1 = ds_jangh_decode4(wr1, col, bd);
        uint c4 = col >> 2;
        for (uint i = 0u; i < n; ++i) {
            float4 hv = h4[ulong(grp.slots[i]) * cols4 + c4];
            a0[i] += dot(v0, hv);
            a1[i] += dot(v1, hv);
        }
    }
    device const half *sc = reinterpret_cast<device const half *>(reinterpret_cast<device const uchar *>(grp.plane.w2) + pd.off_scale);
    float sc0 = float(sc[row]), sc1 = float(sc[r1]);
    for (uint i = 0u; i < n; ++i) {
        float y0 = simd_sum(a0[i]) * sc0;
        float y1 = simd_sum(a1[i]) * sc1;
        if (lane == 0u) {
            device float *dst = slot_out + ulong(grp.slots[i]) * s.hidden + row;
            dst[0] = y0;
            if (has_r1) dst[1] = y1;
        }
    }
}

// ---------------------------------------------------------------------------
// Single-Pass Prefill JANGT Gather/Rotate + Metal 4.1 NAX (BM=128/64/16) + SIMT Fallback!
// ---------------------------------------------------------------------------

// Gather `full_xnorm[row_toks[row]] * su (* cs, zero ocol)` -> WHT-128 -> `x_packed` (FP16 for NAX)!
// `s.pad0 == 0` uses `w1` (gate_proj), `s.pad0 == 1` uses `w3` (up_proj).
// Grid: (total_rows, 1, 1), TG: (256, 1, 1).
kernel void ds_prefill_gather_wht128_f16(constant DsGatherShape &s [[buffer(0)]],
                                         constant DsJangProjParam &jp [[buffer(1)]],
                                         device const DsExpertPlane3 *planes [[buffer(2)]],
                                         device const uint *row_exp [[buffer(3)]],
                                         device const float *full_xnorm [[buffer(4)]],
                                         device const float *su [[buffer(5)]],
                                         device const uint *row_toks [[buffer(6)]],
                                         device half *x_packed [[buffer(7)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= s.total_rows) return;
    threadgroup int tg_oc[8];
    uint n_oc = (jp.xrot_by_slot != 0u) ? min(jp.n_out_eff, 8u) : 0u;
    device const uchar *bp = nullptr;
    if (jp.xrot_by_slot != 0u && (jp.has_cs != 0u || n_oc > 0u)) {
        DsExpertPlane3 pl = planes[row_exp[row]];
        device const uint *wp = (s.pad0 == 0u) ? pl.w1 : pl.w3;
        bp = reinterpret_cast<device const uchar *>(wp);
        if (bp != nullptr && tid < n_oc) {
            tg_oc[tid] = reinterpret_cast<device const int *>(bp + jp.off_ocol)[tid];
        } else if (tid < n_oc) {
            tg_oc[tid] = -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint tok = row_toks[row];
    auto src4 = reinterpret_cast<device const float4 *>(full_xnorm + ulong(tok) * s.dim);
    auto su4  = reinterpret_cast<device const float4 *>(su);
    auto cs4  = (jp.has_cs != 0u && bp != nullptr) ? reinterpret_cast<device const float4 *>(bp + jp.off_cs) : nullptr;
    auto dst4 = reinterpret_cast<device half4 *>(x_packed + ulong(row) * s.dim);
    uint n_blocks = s.dim >> 7;
    for (uint b = sg; b < n_blocks; b += 8u) {
        uint idx4 = (b << 5) + lane;
        float4 v = src4[idx4] * su4[idx4];
        if (cs4 != nullptr) v *= cs4[idx4];
        if (n_oc > 0u) {
            uint k0 = idx4 << 2;
            for (uint j = 0u; j < n_oc; ++j) {
                int c = tg_oc[j];
                if (c >= 0) {
                    uint cu = uint(c);
                    if (cu >= k0 && cu < k0 + 4u) {
                        uint r = cu - k0;
                        if (r == 0u) v.x = 0.0f;
                        else if (r == 1u) v.y = 0.0f;
                        else if (r == 2u) v.z = 0.0f;
                        else v.w = 0.0f;
                    }
                }
            }
        }
        float4 r = ds_wht128_lane4(v, lane);
        dst4[idx4] = half4(clamp(r, -65504.0f, 65504.0f));
    }
}

// Same for Metal 3.2 SIMT fallback: writes FP32 `x_packed_f32` + `(SE, SO)` in `x_sum`!
kernel void ds_prefill_gather_wht128_f32(constant DsGatherShape &s [[buffer(0)]],
                                         constant DsJangProjParam &jp [[buffer(1)]],
                                         device const DsExpertPlane3 *planes [[buffer(2)]],
                                         device const uint *row_exp [[buffer(3)]],
                                         device const float *full_xnorm [[buffer(4)]],
                                         device const float *su [[buffer(5)]],
                                         device const uint *row_toks [[buffer(6)]],
                                         device float *x_packed_f32 [[buffer(7)]],
                                         device float2 *x_sum [[buffer(8)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= s.total_rows) return;
    threadgroup float tg_se[8], tg_so[8];
    threadgroup int tg_oc[8];
    uint n_oc = (jp.xrot_by_slot != 0u) ? min(jp.n_out_eff, 8u) : 0u;
    device const uchar *bp = nullptr;
    if (jp.xrot_by_slot != 0u && (jp.has_cs != 0u || n_oc > 0u)) {
        DsExpertPlane3 pl = planes[row_exp[row]];
        device const uint *wp = (s.pad0 == 0u) ? pl.w1 : pl.w3;
        bp = reinterpret_cast<device const uchar *>(wp);
        if (bp != nullptr && tid < n_oc) {
            tg_oc[tid] = reinterpret_cast<device const int *>(bp + jp.off_ocol)[tid];
        } else if (tid < n_oc) {
            tg_oc[tid] = -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint tok = row_toks[row];
    auto src4 = reinterpret_cast<device const float4 *>(full_xnorm + ulong(tok) * s.dim);
    auto su4  = reinterpret_cast<device const float4 *>(su);
    auto cs4  = (jp.has_cs != 0u && bp != nullptr) ? reinterpret_cast<device const float4 *>(bp + jp.off_cs) : nullptr;
    auto dst4 = reinterpret_cast<device float4 *>(x_packed_f32 + ulong(row) * s.dim);
    uint n_blocks = s.dim >> 7;
    float lse = 0.0f, lso = 0.0f;
    for (uint b = sg; b < n_blocks; b += 8u) {
        uint idx4 = (b << 5) + lane;
        float4 v = src4[idx4] * su4[idx4];
        if (cs4 != nullptr) v *= cs4[idx4];
        if (n_oc > 0u) {
            uint k0 = idx4 << 2;
            for (uint j = 0u; j < n_oc; ++j) {
                int c = tg_oc[j];
                if (c >= 0) {
                    uint cu = uint(c);
                    if (cu >= k0 && cu < k0 + 4u) {
                        uint r = cu - k0;
                        if (r == 0u) v.x = 0.0f;
                        else if (r == 1u) v.y = 0.0f;
                        else if (r == 2u) v.z = 0.0f;
                        else v.w = 0.0f;
                    }
                }
            }
        }
        float4 r = ds_wht128_lane4(v, lane);
        dst4[idx4] = r;
        lse += r.x + r.z;
        lso += r.y + r.w;
    }
    float sse = simd_sum(lse), sso = simd_sum(lso);
    if (lane == 0u) { tg_se[sg] = sse; tg_so[sg] = sso; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gse = simd_sum(lane < 8u ? tg_se[lane] : 0.0f);
        float gso = simd_sum(lane < 8u ? tg_so[lane] : 0.0f);
        if (lane == 0u) x_sum[row] = float2(gse, gso);
    }
}

// In-place per-row `mb_h` (FP16) -> save `<=8` raw outliers in `mb_hout` -> `* su * cs` (zero ocol) -> WHT-128 -> FP16 `mb_h`!
// Grid: (total_rows, 1, 1), TG: (256, 1, 1).
kernel void ds_prefill_jangt_hrot_f16(constant DsGatherShape &s [[buffer(0)]],
                                      constant DsJangProjParam &pd [[buffer(1)]],
                                      device const DsExpertPlane3 *planes [[buffer(2)]],
                                      device const uint *row_exp [[buffer(3)]],
                                      device const float *su [[buffer(4)]],
                                      device half *mb_h [[buffer(5)]],
                                      device float *mb_hout [[buffer(6)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= s.total_rows) return;
    device const uint *w2 = planes[row_exp[row]].w2;
    if (w2 == nullptr) return;
    device const uchar *b2 = reinterpret_cast<device const uchar *>(w2);
    device half *h_row = mb_h + ulong(row) * s.dim;
    threadgroup int tg_oc[8];
    uint n_oc = min(pd.n_out_eff, 8u);
    if (tid < n_oc) {
        int c = reinterpret_cast<device const int *>(b2 + pd.off_ocol)[tid];
        tg_oc[tid] = c;
        mb_hout[ulong(row) * 8ul + tid] = (c >= 0 && uint(c) < s.dim) ? float(h_row[uint(c)]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto h4  = reinterpret_cast<device half4 *>(h_row);
    auto su4 = reinterpret_cast<device const float4 *>(su);
    auto cs4 = (pd.has_cs != 0u) ? reinterpret_cast<device const float4 *>(b2 + pd.off_cs) : nullptr;
    uint n_blocks = s.dim >> 7;
    for (uint b = sg; b < n_blocks; b += 8u) {
        uint idx4 = (b << 5) + lane;
        float4 v = float4(h4[idx4]) * su4[idx4];
        if (cs4 != nullptr) v *= cs4[idx4];
        if (n_oc > 0u) {
            uint k0 = idx4 << 2;
            for (uint j = 0u; j < n_oc; ++j) {
                int c = tg_oc[j];
                if (c >= 0) {
                    uint cu = uint(c);
                    if (cu >= k0 && cu < k0 + 4u) {
                        uint r = cu - k0;
                        if (r == 0u) v.x = 0.0f;
                        else if (r == 1u) v.y = 0.0f;
                        else if (r == 2u) v.z = 0.0f;
                        else v.w = 0.0f;
                    }
                }
            }
        }
        float4 r = ds_wht128_lane4(v, lane);
        h4[idx4] = half4(clamp(r, -65504.0f, 65504.0f));
    }
}

// Same for Metal 3.2 SIMT fallback on FP32 `mb_h_f32` + `(SE, SO)` in `mb_hsum`!
kernel void ds_prefill_jangt_hrot_f32(constant DsGatherShape &s [[buffer(0)]],
                                      constant DsJangProjParam &pd [[buffer(1)]],
                                      device const DsExpertPlane3 *planes [[buffer(2)]],
                                      device const uint *row_exp [[buffer(3)]],
                                      device const float *su [[buffer(4)]],
                                      device float *mb_h [[buffer(5)]],
                                      device float *mb_hout [[buffer(6)]],
                                      device float2 *mb_hsum [[buffer(7)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= s.total_rows) return;
    device const uint *w2 = planes[row_exp[row]].w2;
    if (w2 == nullptr) return;
    device const uchar *b2 = reinterpret_cast<device const uchar *>(w2);
    device float *h_row = mb_h + ulong(row) * s.dim;
    threadgroup int tg_oc[8];
    threadgroup float tg_se[8], tg_so[8];
    uint n_oc = min(pd.n_out_eff, 8u);
    if (tid < n_oc) {
        int c = reinterpret_cast<device const int *>(b2 + pd.off_ocol)[tid];
        tg_oc[tid] = c;
        mb_hout[ulong(row) * 8ul + tid] = (c >= 0 && uint(c) < s.dim) ? h_row[uint(c)] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto h4  = reinterpret_cast<device float4 *>(h_row);
    auto su4 = reinterpret_cast<device const float4 *>(su);
    auto cs4 = (pd.has_cs != 0u) ? reinterpret_cast<device const float4 *>(b2 + pd.off_cs) : nullptr;
    uint n_blocks = s.dim >> 7;
    float lse = 0.0f, lso = 0.0f;
    for (uint b = sg; b < n_blocks; b += 8u) {
        uint idx4 = (b << 5) + lane;
        float4 v = h4[idx4] * su4[idx4];
        if (cs4 != nullptr) v *= cs4[idx4];
        if (n_oc > 0u) {
            uint k0 = idx4 << 2;
            for (uint j = 0u; j < n_oc; ++j) {
                int c = tg_oc[j];
                if (c >= 0) {
                    uint cu = uint(c);
                    if (cu >= k0 && cu < k0 + 4u) {
                        uint r = cu - k0;
                        if (r == 0u) v.x = 0.0f;
                        else if (r == 1u) v.y = 0.0f;
                        else if (r == 2u) v.z = 0.0f;
                        else v.w = 0.0f;
                    }
                }
            }
        }
        float4 r = ds_wht128_lane4(v, lane);
        h4[idx4] = r;
        lse += r.x + r.z;
        lso += r.y + r.w;
    }
    float sse = simd_sum(lse), sso = simd_sum(lso);
    if (lane == 0u) { tg_se[sg] = sse; tg_so[sg] = sso; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gse = simd_sum(lane < 8u ? tg_se[lane] : 0.0f);
        float gso = simd_sum(lane < 8u ? tg_so[lane] : 0.0f);
        if (lane == 0u) mb_hsum[row] = float2(gse, gso);
    }
}

#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
// Dequantize 64 rows x 64 columns of UNIT-VARIANCE JANGT `(raw - mu) * isd` -> `W_tg[64*64]` half!
// Per-row `jt_scale` is applied in FP32 in the NAX epilogue -> full 11-bit FP16 dynamic range!
inline void ds_jangt_dequant_tile_64(device const uint *base, constant DsJangProjParam &jp,
                                     uint rows, uint n0, uint k0, threadgroup half *W_tg, uint tid) {
    uint r_local = tid >> 1; // 0..63
    uint half_k  = tid & 1u; // 0 = cols 0..31, 1 = cols 32..63
    uint row_g   = min(n0 + r_local, rows - 1u);
    device const uint *wr = base + ulong(row_g) * jp.w_words;
    uint m0 = (k0 + half_k * 32u) >> 3; // 4 steps per m, 4 iterations = 16 steps = 32 weights!
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + half_k * 32u);
    half2 isd_h = half2(half(jp.isd0), half(jp.isd1));
    half2 off_h = half2(half(-jp.mu0 * jp.isd0), half(-jp.mu1 * jp.isd1));
    uint mult = jp.mult;
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 4u; ++q) {
        uint s0, s1, s2, s3;
        ds_jangt_extract_4(wr, m0 + q, jp, s0, s1, s2, s3);
        half2 d0 = fma(ds_jangt_decode_raw_h(s0, mult), isd_h, off_h);
        half2 d1 = fma(ds_jangt_decode_raw_h(s1, mult), isd_h, off_h);
        half2 d2 = fma(ds_jangt_decode_raw_h(s2, mult), isd_h, off_h);
        half2 d3 = fma(ds_jangt_decode_raw_h(s3, mult), isd_h, off_h);
        dst4[q * 2u + 0u] = half4(d0, d1);
        dst4[q * 2u + 1u] = half4(d2, d3);
    }
}

// 256-thread version for NSG=8 w2_nax_128: all 256 threads cooperate (2x faster W_tg dequant!).
inline void ds_jangt_dequant_tile_64_256(device const uint *base, constant DsJangProjParam &jp,
                                         uint rows, uint n0, uint k0, threadgroup half *W_tg, uint tid) {
    uint r_local = tid >> 2; // 0..63
    uint q_blk   = tid & 3u; // 0..3 -> 16 weights = 2 iterations of 8 weights!
    uint row_g   = min(n0 + r_local, rows - 1u);
    device const uint *wr = base + ulong(row_g) * jp.w_words;
    uint m0 = (k0 + q_blk * 16u) >> 3;
    threadgroup half4 *dst4 = reinterpret_cast<threadgroup half4 *>(W_tg + r_local * 64u + q_blk * 16u);
    half2 isd_h = half2(half(jp.isd0), half(jp.isd1));
    half2 off_h = half2(half(-jp.mu0 * jp.isd0), half(-jp.mu1 * jp.isd1));
    uint mult = jp.mult;
    #pragma clang loop unroll(full)
    for (uint q = 0u; q < 2u; ++q) {
        uint s0, s1, s2, s3;
        ds_jangt_extract_4(wr, m0 + q, jp, s0, s1, s2, s3);
        half2 d0 = fma(ds_jangt_decode_raw_h(s0, mult), isd_h, off_h);
        half2 d1 = fma(ds_jangt_decode_raw_h(s1, mult), isd_h, off_h);
        half2 d2 = fma(ds_jangt_decode_raw_h(s2, mult), isd_h, off_h);
        half2 d3 = fma(ds_jangt_decode_raw_h(s3, mult), isd_h, off_h);
        dst4[q * 2u + 0u] = half4(d0, d1);
        dst4[q * 2u + 1u] = half4(d2, d3);
    }
}

template <int BM, int NSG>
inline void ds_prefill_jangt_w13_nax_impl(constant DsPrefillMoeShape &s,
                                          constant DsJangProjParam &pg,
                                          constant DsJangProjParam &pu,
                                          device const DsExpertPlane3 *planes,
                                          device const DsPrefillTile *tiles,
                                          device const uint *row_toks,
                                          device const float *full_xnorm,
                                          device half *x_packed_g,
                                          device half *x_packed_u,
                                          device half *h_packed,
                                          threadgroup half (*W_tg)[64 * 64],
                                          threadgroup int *tg_oc_g,
                                          threadgroup int *tg_oc_u,
                                          uint tile_id, uint tid) {
    if (tile_id >= s.n_tiles) return;
    DsPrefillTile tile = tiles[tile_id];
    uint m_rem = tile.m_count;
    uint n0 = tile.n_start;
    uint n_rem = min(64u, s.inter - n0);
    if (m_rem == 0u || n_rem == 0u) return;
    DsExpertPlane3 pl = planes[tile.exp_idx];
    if (pl.w1 == nullptr || pl.w3 == nullptr) return;

    device const uchar *b1 = reinterpret_cast<device const uchar *>(pl.w1);
    device const uchar *b3 = reinterpret_cast<device const uchar *>(pl.w3);
    uint nog = min(pg.n_out_eff, 8u);
    uint nou = min(pu.n_out_eff, 8u);
    if (tid < nog) tg_oc_g[tid] = reinterpret_cast<device const int *>(b1 + pg.off_ocol)[tid];
    if (tid < nou) tg_oc_u[tid] = reinterpret_cast<device const int *>(b3 + pu.off_ocol)[tid];

    constexpr int BN = 64, BK = 64;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA_proto = tensor<device half, dextents<int, 2>, tensor_inline>(
        x_packed_g, dextents<int, 2>(BK, int(m_rem)), array<int, 2>{1, int(s.hidden)});
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[0], dextents<int, 2>(BK, BN));
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[1], dextents<int, 2>(BK, BN));
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA_proto), decltype(tW0), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA_proto), decltype(tW1), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }
    }

    device half *ag_base = x_packed_g + ulong(tile.row_start) * s.hidden;
    device half *au_base = x_packed_u + ulong(tile.row_start) * s.hidden;
    for (uint k = 0u; k < s.hidden; k += 64u) {
        if (NSG == 8) {
            if (tid < 128u) ds_jangt_dequant_tile_64(pl.w1, pg, s.inter, n0, k, W_tg[0], tid);
            else            ds_jangt_dequant_tile_64(pl.w3, pu, s.inter, n0, k, W_tg[1], tid - 128u);
        } else {
            ds_jangt_dequant_tile_64(pl.w1, pg, s.inter, n0, k, W_tg[0], tid);
            ds_jangt_dequant_tile_64(pl.w3, pu, s.inter, n0, k, W_tg[1], tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tAg = tensor<device half, dextents<int, 2>, tensor_inline>(
            ag_base + k, dextents<int, 2>(BK, int(m_rem)), array<int, 2>{1, int(s.hidden)});
        op.run(tAg, tW0, cG);
        if (x_packed_u == x_packed_g) {
            op.run(tAg, tW1, cU);
        } else {
            auto tAu = tensor<device half, dextents<int, 2>, tensor_inline>(
                au_base + k, dextents<int, 2>(BK, int(m_rem)), array<int, 2>{1, int(s.hidden)});
            op.run(tAu, tW1, cU);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device const float *sc_g = reinterpret_cast<device const float *>(b1 + pg.off_scale);
    device const float *sc_u = reinterpret_cast<device const float *>(b3 + pu.off_scale);
    device const half *wo_g = (nog > 0u) ? reinterpret_cast<device const half *>(b1 + pg.off_wout) : nullptr;
    device const half *wo_u = (nou > 0u) ? reinterpret_cast<device const half *>(b3 + pu.off_wout) : nullptr;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint col = n0 + uint(idx[0]);
            if (r < m_rem && col < s.inter) {
                float gv = cG[i] * sc_g[col];
                float uv = cU[i] * sc_u[col];
                if (nog > 0u || nou > 0u) {
                    uint tok = row_toks[tile.row_start + r];
                    device const float *xr = full_xnorm + ulong(tok) * s.hidden;
                    for (uint j = 0u; j < nog; ++j) {
                        int c = tg_oc_g[j];
                        if (c >= 0 && uint(c) < s.hidden) gv = fma(xr[uint(c)], float(wo_g[ulong(col) * pg.n_out_eff + j]), gv);
                    }
                    for (uint j = 0u; j < nou; ++j) {
                        int c = tg_oc_u[j];
                        if (c >= 0 && uint(c) < s.hidden) uv = fma(xr[uint(c)], float(wo_u[ulong(col) * pu.n_out_eff + j]), uv);
                    }
                }
                float v = ds_clamped_swiglu_val(gv, uv, s.swiglu_limit);
                h_packed[ulong(tile.row_start + r) * s.inter + col] = half(clamp(v, -65504.0f, 65504.0f));
            }
        }
    }
}

kernel void ds_prefill_jangt_w13_nax_128(constant DsPrefillMoeShape &s [[buffer(0)]],
                                         constant DsJangProjParam &pg [[buffer(1)]],
                                         constant DsJangProjParam &pu [[buffer(2)]],
                                         device const DsExpertPlane3 *planes [[buffer(3)]],
                                         device const DsPrefillTile *tiles [[buffer(4)]],
                                         device const uint *row_toks [[buffer(5)]],
                                         device const float *full_xnorm [[buffer(6)]],
                                         device half *x_packed_g [[buffer(7)]],
                                         device half *x_packed_u [[buffer(8)]],
                                         device half *h_packed [[buffer(9)]],
                                         uint tile_id [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    threadgroup int tg_oc_g[8], tg_oc_u[8];
    ds_prefill_jangt_w13_nax_impl<128, 8>(s, pg, pu, planes, tiles, row_toks, full_xnorm, x_packed_g, x_packed_u, h_packed, W_tg, tg_oc_g, tg_oc_u, tile_id, tid);
}

kernel void ds_prefill_jangt_w13_nax_64(constant DsPrefillMoeShape &s [[buffer(0)]],
                                        constant DsJangProjParam &pg [[buffer(1)]],
                                        constant DsJangProjParam &pu [[buffer(2)]],
                                        device const DsExpertPlane3 *planes [[buffer(3)]],
                                        device const DsPrefillTile *tiles [[buffer(4)]],
                                        device const uint *row_toks [[buffer(5)]],
                                        device const float *full_xnorm [[buffer(6)]],
                                        device half *x_packed_g [[buffer(7)]],
                                        device half *x_packed_u [[buffer(8)]],
                                        device half *h_packed [[buffer(9)]],
                                        uint tile_id [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    threadgroup int tg_oc_g[8], tg_oc_u[8];
    ds_prefill_jangt_w13_nax_impl<64, 4>(s, pg, pu, planes, tiles, row_toks, full_xnorm, x_packed_g, x_packed_u, h_packed, W_tg, tg_oc_g, tg_oc_u, tile_id, tid);
}

kernel void ds_prefill_jangt_w13_nax_16(constant DsPrefillMoeShape &s [[buffer(0)]],
                                        constant DsJangProjParam &pg [[buffer(1)]],
                                        constant DsJangProjParam &pu [[buffer(2)]],
                                        device const DsExpertPlane3 *planes [[buffer(3)]],
                                        device const DsPrefillTile *tiles [[buffer(4)]],
                                        device const uint *row_toks [[buffer(5)]],
                                        device const float *full_xnorm [[buffer(6)]],
                                        device half *x_packed_g [[buffer(7)]],
                                        device half *x_packed_u [[buffer(8)]],
                                        device half *h_packed [[buffer(9)]],
                                        uint tile_id [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    threadgroup int tg_oc_g[8], tg_oc_u[8];
    ds_prefill_jangt_w13_nax_impl<16, 4>(s, pg, pu, planes, tiles, row_toks, full_xnorm, x_packed_g, x_packed_u, h_packed, W_tg, tg_oc_g, tg_oc_u, tile_id, tid);
}

template <int BM, int NSG>
inline void ds_prefill_jangt_w2_nax_impl(constant DsPrefillMoeShape &s,
                                         constant DsJangProjParam &pd,
                                         device const DsExpertPlane3 *planes,
                                         device const DsPrefillTile *tiles,
                                         device half *h_packed,
                                         device const float *mb_hout,
                                         device float *y_packed,
                                         threadgroup half (*W_tg)[64 * 64],
                                         threadgroup int *tg_oc_d,
                                         uint tile_id, uint tid) {
    if (tile_id >= s.n_tiles) return;
    DsPrefillTile tile = tiles[tile_id];
    uint m_rem = tile.m_count;
    uint n0 = tile.n_start;
    uint n_rem = min(64u, s.hidden - n0);
    if (m_rem == 0u || n_rem == 0u) return;
    DsExpertPlane3 pl = planes[tile.exp_idx];
    if (pl.w2 == nullptr) return;

    device const uchar *b2 = reinterpret_cast<device const uchar *>(pl.w2);
    uint nod = min(pd.n_out_eff, 8u);
    if (tid < nod) tg_oc_d[tid] = reinterpret_cast<device const int *>(b2 + pd.off_ocol)[tid];

    constexpr int BN = 64, BK = 64;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        BM, BN, BK, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<NSG>> op;

    auto tA_proto = tensor<device half, dextents<int, 2>, tensor_inline>(
        h_packed, dextents<int, 2>(BK, int(m_rem)), array<int, 2>{1, int(s.inter)});
    auto tW0 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[0], dextents<int, 2>(BK, BN));
    auto tW1 = tensor<threadgroup half, dextents<int, 2>, tensor_inline>(W_tg[1], dextents<int, 2>(BK, BN));
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA_proto), decltype(tW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    if (NSG == 8) ds_jangt_dequant_tile_64_256(pl.w2, pd, s.hidden, n0, 0u, W_tg[0], tid);
    else          ds_jangt_dequant_tile_64(pl.w2, pd, s.hidden, n0, 0u, W_tg[0], tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device half *a_base = h_packed + ulong(tile.row_start) * s.inter;
    int buf = 0;
    for (uint k = 0u; k < s.inter; k += 64u) {
        auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
            a_base + k, dextents<int, 2>(BK, int(m_rem)), array<int, 2>{1, int(s.inter)});
        if (buf == 0) op.run(tA, tW0, cT);
        else          op.run(tA, tW1, cT);
        uint nk = k + 64u;
        if (nk < s.inter) {
            if (NSG == 8) ds_jangt_dequant_tile_64_256(pl.w2, pd, s.hidden, n0, nk, W_tg[buf ^ 1], tid);
            else          ds_jangt_dequant_tile_64(pl.w2, pd, s.hidden, n0, nk, W_tg[buf ^ 1], tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf ^= 1;
        }
    }

    device const float *sc_d = reinterpret_cast<device const float *>(b2 + pd.off_scale);
    device const half *wo_d = (nod > 0u) ? reinterpret_cast<device const half *>(b2 + pd.off_wout) : nullptr;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            uint r = uint(idx[1]);
            uint col = n0 + uint(idx[0]);
            if (r < m_rem && col < s.hidden) {
                float yv = cT[i] * sc_d[col];
                if (nod > 0u) {
                    device const float *ho = mb_hout + ulong(tile.row_start + r) * 8ul;
                    for (uint j = 0u; j < nod; ++j) {
                        if (tg_oc_d[j] >= 0) yv = fma(ho[j], float(wo_d[ulong(col) * pd.n_out_eff + j]), yv);
                    }
                }
                y_packed[ulong(tile.row_start + r) * s.hidden + col] = yv;
            }
        }
    }
}

kernel void ds_prefill_jangt_w2_nax_128(constant DsPrefillMoeShape &s [[buffer(0)]],
                                        constant DsJangProjParam &pd [[buffer(1)]],
                                        device const DsExpertPlane3 *planes [[buffer(2)]],
                                        device const DsPrefillTile *tiles [[buffer(3)]],
                                        device half *h_packed [[buffer(4)]],
                                        device const float *mb_hout [[buffer(5)]],
                                        device float *y_packed [[buffer(6)]],
                                        uint tile_id [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    threadgroup int tg_oc_d[8];
    ds_prefill_jangt_w2_nax_impl<128, 8>(s, pd, planes, tiles, h_packed, mb_hout, y_packed, W_tg, tg_oc_d, tile_id, tid);
}

kernel void ds_prefill_jangt_w2_nax_64(constant DsPrefillMoeShape &s [[buffer(0)]],
                                       constant DsJangProjParam &pd [[buffer(1)]],
                                       device const DsExpertPlane3 *planes [[buffer(2)]],
                                       device const DsPrefillTile *tiles [[buffer(3)]],
                                       device half *h_packed [[buffer(4)]],
                                       device const float *mb_hout [[buffer(5)]],
                                       device float *y_packed [[buffer(6)]],
                                       uint tile_id [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    threadgroup int tg_oc_d[8];
    ds_prefill_jangt_w2_nax_impl<64, 4>(s, pd, planes, tiles, h_packed, mb_hout, y_packed, W_tg, tg_oc_d, tile_id, tid);
}

kernel void ds_prefill_jangt_w2_nax_16(constant DsPrefillMoeShape &s [[buffer(0)]],
                                       constant DsJangProjParam &pd [[buffer(1)]],
                                       device const DsExpertPlane3 *planes [[buffer(2)]],
                                       device const DsPrefillTile *tiles [[buffer(3)]],
                                       device half *h_packed [[buffer(4)]],
                                       device const float *mb_hout [[buffer(5)]],
                                       device float *y_packed [[buffer(6)]],
                                       uint tile_id [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half W_tg[2][64 * 64];
    threadgroup int tg_oc_d[8];
    ds_prefill_jangt_w2_nax_impl<16, 4>(s, pd, planes, tiles, h_packed, mb_hout, y_packed, W_tg, tg_oc_d, tile_id, tid);
}
#endif // __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)

// Metal 3.2 SIMT Fallbacks for Single-Pass JANGT Prefill (exact FP32!)
// Grid: (ceil(inter / 4), n_tiles, 1), TG: (128, 1, 1), each tile holds 1..8 rows.
kernel void ds_prefill_jangt_w13_simt(constant DsPrefillSimtShape &s [[buffer(0)]],
                                      constant DsJangProjParam &pg [[buffer(1)]],
                                      constant DsJangProjParam &pu [[buffer(2)]],
                                      device const DsExpertPlane3 *planes [[buffer(3)]],
                                      device const DsPrefillSimtTile *tiles [[buffer(4)]],
                                      device const uint *row_toks [[buffer(5)]],
                                      device const float *full_xnorm [[buffer(6)]],
                                      device const float *x_packed_g [[buffer(7)]],
                                      device const float2 *x_sum_g [[buffer(8)]],
                                      device const float *x_packed_u [[buffer(9)]],
                                      device const float2 *x_sum_u [[buffer(10)]],
                                      device float *h_packed_f32 [[buffer(11)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint sg [[simdgroup_index_in_threadgroup]]) {
    uint tid_idx = group.y;
    if (tid_idx >= s.n_tiles) return;
    uint row = group.x * 4u + sg;
    if (row >= s.inter) return;
    DsPrefillSimtTile t = tiles[tid_idx];
    DsExpertPlane3 pl = planes[t.exp_idx];
    if (pl.w1 == nullptr || pl.w3 == nullptr || t.m_count == 0u) return;
    uint n = min(t.m_count, 8u);
    device const uint *wg = pl.w1 + ulong(row) * pg.w_words;
    device const uint *wu = pl.w3 + ulong(row) * pu.w_words;
    auto xg4 = reinterpret_cast<device const float4 *>(x_packed_g);
    auto xu4 = reinterpret_cast<device const float4 *>(x_packed_u);
    bool same_x = (x_packed_g == x_packed_u);
    uint cols4 = s.hidden >> 2;
    uint n_tiles = s.hidden >> 8;

    float ag_e[8] = {}, ag_o[8] = {}, au_e[8] = {}, au_o[8] = {};
    for (uint ti = 0u; ti < n_tiles; ++ti) {
        uint m = (ti << 5) + lane;
        uint xb = m << 1;
        uint s0, s1, s2, s3;
        ds_jangt_extract_4(wg, m, pg, s0, s1, s2, s3);
        float2 g0 = ds_jangt_decode_raw(s0, pg.mult);
        float2 g1 = ds_jangt_decode_raw(s1, pg.mult);
        float2 g2 = ds_jangt_decode_raw(s2, pg.mult);
        float2 g3 = ds_jangt_decode_raw(s3, pg.mult);
        ds_jangt_extract_4(wu, m, pu, s0, s1, s2, s3);
        float2 u0 = ds_jangt_decode_raw(s0, pu.mult);
        float2 u1 = ds_jangt_decode_raw(s1, pu.mult);
        float2 u2 = ds_jangt_decode_raw(s2, pu.mult);
        float2 u3 = ds_jangt_decode_raw(s3, pu.mult);
        for (uint i = 0u; i < n; ++i) {
            ulong base4 = ulong(t.row_start + i) * cols4 + xb;
            float4 gx0 = xg4[base4], gx1 = xg4[base4 + 1u];
            ag_e[i] = fma(g0.x, gx0.x, fma(g1.x, gx0.z, fma(g2.x, gx1.x, fma(g3.x, gx1.z, ag_e[i]))));
            ag_o[i] = fma(g0.y, gx0.y, fma(g1.y, gx0.w, fma(g2.y, gx1.y, fma(g3.y, gx1.w, ag_o[i]))));
            float4 ux0 = same_x ? gx0 : xu4[base4];
            float4 ux1 = same_x ? gx1 : xu4[base4 + 1u];
            au_e[i] = fma(u0.x, ux0.x, fma(u1.x, ux0.z, fma(u2.x, ux1.x, fma(u3.x, ux1.z, au_e[i]))));
            au_o[i] = fma(u0.y, ux0.y, fma(u1.y, ux0.w, fma(u2.y, ux1.y, fma(u3.y, ux1.w, au_o[i]))));
        }
    }
    device const uchar *b1 = reinterpret_cast<device const uchar *>(pl.w1);
    device const uchar *b3 = reinterpret_cast<device const uchar *>(pl.w3);
    float sc_g = reinterpret_cast<device const float *>(b1 + pg.off_scale)[row];
    float sc_u = reinterpret_cast<device const float *>(b3 + pu.off_scale)[row];
    for (uint i = 0u; i < n; ++i) {
        float ge = simd_sum(ag_e[i]), go = simd_sum(ag_o[i]);
        float ue = simd_sum(au_e[i]), uo = simd_sum(au_o[i]);
        if (lane == 0u) {
            uint ri = t.row_start + i;
            float2 xsg = x_sum_g[ri];
            float2 xsu = same_x ? xsg : x_sum_u[ri];
            device const float *xr_tok = full_xnorm + ulong(row_toks[ri]) * s.hidden;
            float gv = ((ge - pg.mu0 * xsg.x) * pg.isd0 + (go - pg.mu1 * xsg.y) * pg.isd1) * sc_g;
            float uv = ((ue - pu.mu0 * xsu.x) * pu.isd0 + (uo - pu.mu1 * xsu.y) * pu.isd1) * sc_u;
            gv = ds_jangt_outlier_add(b1, pg, xr_tok, s.hidden, row, gv);
            uv = ds_jangt_outlier_add(b3, pu, xr_tok, s.hidden, row, uv);
            h_packed_f32[ulong(ri) * s.inter + row] = ds_clamped_swiglu_val(gv, uv, s.swiglu_limit);
        }
    }
}

kernel void ds_prefill_jangt_w2_simt(constant DsPrefillSimtShape &s [[buffer(0)]],
                                     constant DsJangProjParam &pd [[buffer(1)]],
                                     device const DsExpertPlane3 *planes [[buffer(2)]],
                                     device const DsPrefillSimtTile *tiles [[buffer(3)]],
                                     device const float *h_packed_f32 [[buffer(4)]],
                                     device const float *mb_hout [[buffer(5)]],
                                     device const float2 *mb_hsum [[buffer(6)]],
                                     device float *y_packed [[buffer(7)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]]) {
    uint tid_idx = group.y;
    if (tid_idx >= s.n_tiles) return;
    uint row = group.x * 4u + sg;
    if (row >= s.hidden) return;
    DsPrefillSimtTile t = tiles[tid_idx];
    DsExpertPlane3 pl = planes[t.exp_idx];
    if (pl.w2 == nullptr || t.m_count == 0u) return;
    uint n = min(t.m_count, 8u);
    device const uint *wr = pl.w2 + ulong(row) * pd.w_words;
    auto h4 = reinterpret_cast<device const float4 *>(h_packed_f32);
    uint cols4 = s.inter >> 2;
    uint n_tiles = s.inter >> 8;

    float ae[8] = {}, ao[8] = {};
    for (uint ti = 0u; ti < n_tiles; ++ti) {
        uint m = (ti << 5) + lane;
        uint xb = m << 1;
        uint s0, s1, s2, s3;
        ds_jangt_extract_4(wr, m, pd, s0, s1, s2, s3);
        float2 d0 = ds_jangt_decode_raw(s0, pd.mult);
        float2 d1 = ds_jangt_decode_raw(s1, pd.mult);
        float2 d2 = ds_jangt_decode_raw(s2, pd.mult);
        float2 d3 = ds_jangt_decode_raw(s3, pd.mult);
        for (uint i = 0u; i < n; ++i) {
            ulong base4 = ulong(t.row_start + i) * cols4 + xb;
            float4 x0 = h4[base4], x1 = h4[base4 + 1u];
            ae[i] = fma(d0.x, x0.x, fma(d1.x, x0.z, fma(d2.x, x1.x, fma(d3.x, x1.z, ae[i]))));
            ao[i] = fma(d0.y, x0.y, fma(d1.y, x0.w, fma(d2.y, x1.y, fma(d3.y, x1.w, ao[i]))));
        }
    }
    device const uchar *b2 = reinterpret_cast<device const uchar *>(pl.w2);
    float sc = reinterpret_cast<device const float *>(b2 + pd.off_scale)[row];
    device const int *oc = (pd.n_out_eff > 0u) ? reinterpret_cast<device const int *>(b2 + pd.off_ocol) : nullptr;
    device const half *wo = (pd.n_out_eff > 0u) ? (reinterpret_cast<device const half *>(b2 + pd.off_wout) + ulong(row) * pd.n_out_eff) : nullptr;
    for (uint i = 0u; i < n; ++i) {
        float ev = simd_sum(ae[i]), ov = simd_sum(ao[i]);
        if (lane == 0u) {
            uint ri = t.row_start + i;
            float2 hs = mb_hsum[ri];
            float yv = ((ev - pd.mu0 * hs.x) * pd.isd0 + (ov - pd.mu1 * hs.y) * pd.isd1) * sc;
            if (pd.n_out_eff > 0u) {
                uint nod = min(pd.n_out_eff, 8u);
                device const float *ho = mb_hout + ulong(ri) * 8ul;
                for (uint j = 0u; j < nod; ++j) {
                    if (oc[j] >= 0) yv = fma(ho[j], float(wo[j]), yv);
                }
            }
            y_packed[ulong(ri) * s.hidden + row] = yv;
        }
    }
}
